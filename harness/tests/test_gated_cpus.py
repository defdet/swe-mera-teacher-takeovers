"""The model's commands see the container's CPU quota (gated 0.3.4): with Harbor's `cpus: 2`, nproc counted the host's 48
CPUs and `make -j$(nproc)` thrashed a 4 GB container. Needs harbor and openai: run in the runner image.

    remote/runner-python.sh harness/tests/test_gated_cpus.py
"""

import asyncio
import json
import os
import pathlib
import shlex
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_gated_vclock import AgentContext, FakeEnv, Script, gated, kinds, make_agent, reply  # noqa: E402

SHOW = "nproc; echo omp=${OMP_NUM_THREADS:-} py=${PYTHON_CPU_COUNT:-} xd=${PYTEST_XDIST_AUTO_NUM_WORKERS:-}"
ALL = "env OMP_NUM_THREADS=2 PYTHON_CPU_COUNT=2 PYTEST_XDIST_AUTO_NUM_WORKERS=2"


def probe(quota="200000 100000", nproc="48", nl="\n", **preset):
    """CPU_PROBE's output for a container: Harbor's cpus: 2 by default."""
    return nl.join([f"quota {quota}", f"nproc {nproc}", *(f"{v} {preset.get(v, '')}" for v in gated.CPU_VARS)]) + nl


def test_parse_cpu_probe():
    p = gated.parse_cpu_probe
    assert p(probe()) == (2, 48, {})  # cgroup v2, Harbor cpus: 2
    assert p(probe("150000 100000")) == (2, 48, {})  # 1.5 CPUs: rounded up
    assert p(probe("400000 100000")) == (4, 48, {})  # v1 quota/period, same line shape
    assert p(probe("max 100000")) == (None, 48, {})  # no limit
    assert p(probe("-1 100000")) == (None, 48, {})  # v1 no limit
    assert p(probe(" ")) == (None, 48, {})  # no cgroup files
    assert p(probe(nproc="")) == (2, None, {})  # no env -u: nproc unknown
    assert p(probe(OMP_NUM_THREADS="8")) == (2, 48, {"OMP_NUM_THREADS": "8"})  # the image sets its own
    assert p(probe(nl="\r\n", PYTHON_CPU_COUNT="4")) == (2, 48, {"PYTHON_CPU_COUNT": "4"})  # CRLF
    # a profile's noise around the lines
    assert p("bash: warning: setlocale: LC_ALL: cannot change locale\n" + probe() + "done \n") == (2, 48, {})
    assert p("") == (None, None, {}) and p("garbage") == (None, None, {})


class ProbeEnv(FakeEnv):
    """FakeEnv whose CPU probe returns a scripted cgroup (the local one is the test machine's); probe=None: the
    exec raises, as Harbor's does when the container is gone."""

    def __init__(self, root, probe, rc=0):
        super().__init__(root)
        self.probe, self.rc = probe, rc

    async def exec(self, command, cwd=None, timeout_sec=None, **kw):
        if "cpu.max" in command:
            if self.probe is None:
                raise RuntimeError("exec failed")
            return await super().exec(f"printf %s {shlex.quote(self.probe)}; exit {self.rc}", cwd, timeout_sec)
        return await super().exec(command, cwd, timeout_sec, **kw)


def run_with_probe(probe, rc=0, commands=(SHOW,), gate=((SHOW, 30),)):
    """A run whose bash tool runs `commands`, then model_exec (the gate's repro/regression commands) runs each
    (command, timeout) of `gate`. -> agent, events, the first tool output, the gate's outputs and rcs, messages"""
    with tempfile.TemporaryDirectory() as t:
        tmp = pathlib.Path(t)
        replies = [reply(1000 + i, 50, c) for i, c in enumerate(commands)]
        agent, env, logs = make_agent(gated, tmp, Script(replies), max_steps=len(commands))
        env = ProbeEnv(env.root, probe, rc)

        async def go():
            await agent.setup(env)
            await asyncio.wait_for(agent.run("fix it", env, AgentContext()), 60)
            return [await agent.model_exec(env, c, timeout) for c, timeout in gate]

        gate_results = asyncio.run(go())
        events = [json.loads(line) for line in (logs / "events.jsonl").read_text().splitlines()]
        tool_out = (logs / "outputs" / "step_001.txt").read_text()
        messages = json.loads((logs / "messages.json").read_text())
        return agent, events, tool_out, gate_results, messages


def show(probe, rc=0):
    agent, events, tool_out, [(gate_out, _)], messages = run_with_probe(probe, rc)
    return agent, events, tool_out, gate_out, messages


def test_quota_reaches_the_models_commands():
    agent, events, tool_out, gate_out, messages = show(probe())
    assert tool_out.split() == ["2", "omp=2", "py=2", "xd=2"], tool_out
    assert gate_out.split() == ["2", "omp=2", "py=2", "xd=2"], gate_out
    [ev] = kinds(events, "cpu_limit")
    assert ev["quota"] == 2 and ev["nproc"] == 48 and ev["preset"] is None and ev["exec_env"] == ALL, ev
    # the model sees its own command, not the wrapper
    calls = [c for m in messages if m.get("role") == "assistant" for c in m.get("tool_calls") or []]
    assert json.loads(calls[0]["function"]["arguments"])["command"] == SHOW
    assert agent.version() == "0.3.6"


def test_the_images_own_settings_win():
    agent, events, tool_out, gate_out, _ = show(probe(OMP_NUM_THREADS="8"))
    assert agent.exec_env == "env PYTHON_CPU_COUNT=2 PYTEST_XDIST_AUTO_NUM_WORKERS=2 ", agent.exec_env
    assert "omp= py=2 xd=2" in tool_out and "omp= py=2 xd=2" in gate_out, tool_out  # (this machine sets no OMP)
    [ev] = kinds(events, "cpu_limit")
    assert ev["preset"] == {"OMP_NUM_THREADS": "8"} and ev["exec_env"] == agent.exec_env.strip(), ev


def test_left_alone():
    every = {v: "3" for v in gated.CPU_VARS}
    for name, p, rc, preset in (("no limit", probe("max 100000"), 0, None),
                                ("quota above nproc's count", probe("9600000 100000"), 0, None),
                                ("quota = nproc's count", probe("4800000 100000"), 0, None),
                                ("nproc unknown", probe(nproc=""), 0, None),
                                ("the image sets all", probe(**every), 0, every),
                                ("probe failed", probe(), 1, None),
                                ("exec raised", None, 0, None)):
        agent, events, tool_out, gate_out, _ = show(p, rc)
        assert agent.exec_env == "" and "omp= py= xd=" in tool_out and "omp= py= xd=" in gate_out, (name, tool_out)
        [ev] = kinds(events, "cpu_limit")
        assert ev["exec_env"] is None and ev["preset"] == preset, (name, ev)


def test_a_second_run_starts_clean():
    """exec_env is set per run(): a run without a quota after one with it keeps nothing."""
    with tempfile.TemporaryDirectory() as t:
        agent, env, logs = make_agent(gated, pathlib.Path(t), Script([reply(1000, 50)]), max_steps=1)

        async def go():
            await agent.cpu_limit(ProbeEnv(env.root, probe()))
            first = agent.exec_env
            await agent.cpu_limit(ProbeEnv(env.root, probe("max 100000")))
            return first, agent.exec_env

        assert asyncio.run(go()) == (ALL + " ", "")


def test_exit_codes_and_timeouts_pass_through():
    agent, events, _, gate, messages = run_with_probe(probe(), commands=("exit 7",),
                                                      gate=(("exit 7", 30), ("sleep 30", 1)))
    assert agent.exec_env == ALL + " "
    tool_results = [m["content"] for m in messages if m.get("role") == "tool"]
    assert tool_results[0].startswith("exit code: 7"), tool_results[0][:100]
    assert [e["rc"] for e in kinds(events, "exec")] == [7]
    assert [rc for _, rc in gate] == [7, 124], gate


def test_probe_against_this_machine():
    """The real probe on a real cgroup (the runner container's): nproc without the image's OMP_NUM_THREADS, and that
    preset reported."""

    class OmpEnv(FakeEnv):
        async def exec(self, command, cwd=None, timeout_sec=None, **kw):
            return await super().exec(f"export OMP_NUM_THREADS=3; {command}", cwd, timeout_sec, **kw)

    with tempfile.TemporaryDirectory() as t:
        agent, env, logs = make_agent(gated, pathlib.Path(t), Script([reply(1000, 50)]), max_steps=1)
        for e, preset in ((env, {}), (OmpEnv(env.root), {"OMP_NUM_THREADS": "3"})):
            out, rc = asyncio.run(agent.hx(e, gated.CPU_PROBE, timeout=30))
            quota, cpus, got = gated.parse_cpu_probe(out)
            assert rc == 0 and cpus == len(os.sched_getaffinity(0)) and got == preset, out
            print("this machine:", out.replace("\n", " | "), "->", (quota, cpus, got))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
