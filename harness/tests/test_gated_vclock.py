"""Tests for the virtual clock of swemera_agents.gated (needs harbor and openai: run in the runner image).

    remote/runner-python.sh harness/tests/test_gated_vclock.py          (or any python that has harbor installed)
    SWEMERA_ORIG_GATED=/path/to/gated_orig.py ...                 also runs the flag-off differential test

The agent runs for real (bash through a local fake environment in a temp dir, real clock); only the LLM client is
scripted: fixed token counts per call, an optional real latency, optionally a hang or transient errors.
"""

import asyncio
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import httpx  # noqa: E402
import openai  # noqa: E402

from harbor.models.agent.context import AgentContext  # noqa: E402
from swemera_agents import gated  # noqa: E402


class FakeEnv:
    """Runs the agent's commands locally; /testbed is a temp git repo."""

    def __init__(self, root: pathlib.Path):
        self.root = root

    async def exec(self, command, cwd=None, timeout_sec=None, **kw):
        cwd = self.root if cwd in (None, "/testbed") else cwd
        p = await asyncio.create_subprocess_exec("bash", "-c", command, cwd=cwd, stdout=subprocess.PIPE,
                                                 stderr=subprocess.PIPE)
        out, err = await p.communicate()
        return SimpleNamespace(stdout=out.decode(), stderr=err.decode(), return_code=p.returncode)

    async def upload_file(self, local, remote):
        pathlib.Path(remote).write_bytes(pathlib.Path(local).read_bytes())

    async def download_file(self, remote, local):
        pathlib.Path(local).write_bytes(pathlib.Path(remote).read_bytes())


def make_repo(path: pathlib.Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    for cmd in (["git", "init", "-q"], ["git", "commit", "-q", "--allow-empty", "-m", "base"]):
        subprocess.run(cmd, cwd=path, env=env, check=True, capture_output=True)


def reply(prompt_tokens, completion_tokens, command="true", name="bash"):
    call = SimpleNamespace(id="call_1", type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps({"command": command})))
    message = SimpleNamespace(content="", tool_calls=[call], model_extra={"reasoning": "r"})
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
                           usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens))


class Script:
    """create(**kw): call k returns replies[k] (the last one repeats) after `latency` real seconds."""

    def __init__(self, replies, latency=0.0, hang_at=None, errors=()):
        self.replies, self.latency, self.hang_at, self.errors = replies, latency, hang_at, list(errors)
        self.calls = 0

    async def create(self, **kw):
        k = self.calls
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        if self.hang_at is not None and k >= self.hang_at:
            await asyncio.sleep(3600)
        await asyncio.sleep(self.latency)
        return self.replies[min(k, len(self.replies) - 1)]


def make_agent(module, tmp: pathlib.Path, script: Script, **kwargs):
    logs = tmp / "job" / "trial" / "agent"
    logs.mkdir(parents=True)
    root = tmp / "testbed"
    make_repo(root)
    agent = module.GatedAgent(logs_dir=logs, model_name="openai/local", api_base="http://unused/v1", **kwargs)
    agent.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=script.create)))
    return agent, FakeEnv(root), logs


def run_agent(module, script, timeout=60, **kwargs):
    with tempfile.TemporaryDirectory() as t:
        tmp = pathlib.Path(t)
        agent, env, logs = make_agent(module, tmp, script, **kwargs)

        async def go():
            await agent.setup(env)
            await asyncio.wait_for(agent.run("fix it", env, AgentContext()), timeout)

        asyncio.run(go())
        events = [json.loads(line) for line in (logs / "events.jsonl").read_text().splitlines()]
        messages = json.loads((logs / "messages.json").read_text())
        agent.trajectory = json.loads((logs / "trajectory.json").read_text())
        return agent, events, messages


def kinds(events, kind):
    return [e for e in events if e["event"] == kind]


# model constants for the arithmetic below: w 25 ms/token, no KV term, prefill 6000 tok/s, c0 0.3 s
CONSTS = dict(vclock=True, vclock_w_ms=25.0, vclock_kv_ms=0.0, vclock_prefill_tps=6000.0, vclock_c0_s=0.3)


def expected_charges(prompts, completion):
    out, prev = [], None
    for p in prompts:
        cached = 0 if prev is None else min(p, 400 * (prev // 400))
        out.append(0.3 + (p - cached) / 6000 + completion * 25 / 1000)
        prev = p
    return out


def test_charge_formula():
    with tempfile.TemporaryDirectory() as t:
        agent, _, _ = make_agent(gated, pathlib.Path(t), Script([]), vclock=True)
    c = agent.vclock_charge(3000, 400)  # defaults: w 21, kv 5.2, Rp 6000, c0 0.3; first call: all uncached
    want = 0.3 + 3000 / 6000 + 400 * (21 + 5.2 * 3200 / 100000) / 1000
    assert c["uncached_tokens"] == 3000 and abs(c["model_s"] - want) < 1e-9, (c, want)
    agent.prev_prompt = 3000  # cached = 2800, the previous prompt rounded down to the 400-token block
    c = agent.vclock_charge(3500, 400)
    assert c["uncached_tokens"] == 700
    agent.prev_prompt = 5000
    assert agent.vclock_charge(4000, 10)["uncached_tokens"] == 0  # never negative: the cache covers the prompt


def test_flag_off_is_the_original_clock():
    script = Script([reply(1000, 200)] * 3)
    agent, events, _ = run_agent(gated, script, time_budget_s=1800, max_steps=3)
    assert not agent.vclock
    for left in (123.5, -5.0):
        agent.left = lambda left=left: left
        assert agent.call_timeout() == max(left, 0.01)
    assert all(not ({"real_s", "llm_wall_s", "llm_model_s", "uncached_tokens"} & e.keys()) for e in events)
    assert "vclock" not in kinds(events, "start")[0] and not kinds(events, "llm_deadline_virtual")
    end = kinds(events, "end")[0]
    assert end["reason"] == "step_limit" and end["elapsed_s"] == 0, end  # no model time charged


def simulate(charges, deadline, tool_s=0.1):
    """(calls that complete, whether the next one is dropped at the deadline) by the agent's rules: a call starts
    only while more than 5 s are left, and ends past the deadline = dropped."""
    total, n = 0.0, 0
    for c in charges:
        left = deadline - total - n * tool_s
        if left <= 5:
            return n, False
        if c > left:
            return n, True
        total += c
        n += 1
    raise AssertionError("script too short")


def test_budget_binds_at_the_same_step_whatever_the_real_latency():
    prompts = [3000 + 500 * k for k in range(40)]
    charges = expected_charges(prompts, 400)
    margin = 60
    for budget, want_drop in ((184, True), (200, False)):  # left 5-10 s when the 12th call starts / under 5 s
        n_ok, dropped = simulate(charges, budget - margin)
        assert dropped == want_drop and 10 <= n_ok <= 13, (budget, n_ok, dropped)
        for latency in (0.0, 0.25):
            script = Script([reply(p, 400) for p in prompts], latency=latency)
            t0 = time.monotonic()
            agent, events, _ = run_agent(gated, script, time_budget_s=budget, finalize_margin_s=margin, **CONSTS)
            real = time.monotonic() - t0
            llm = kinds(events, "llm_call")
            end = kinds(events, "end")[0]
            where = (budget, latency, len(llm), n_ok, end["reason"])
            assert len(llm) == n_ok and end["reason"] == "time_budget", where
            assert len(kinds(events, "llm_deadline")) == int(dropped) == len(kinds(events, "llm_deadline_virtual")), where
            # never beyond the deadline; a dropped call leaves the clock exactly on it
            if dropped:  # the dropped call leaves the clock exactly on the deadline (real time moves it after that)
                assert abs(kinds(events, "llm_deadline_virtual")[0]["left_s"]) < 0.01
            else:
                assert llm[-1]["elapsed_s"] >= budget - margin - 5.5
            assert abs(sum(e["llm_model_s"] for e in llm) - sum(charges[:n_ok])) < 0.02 * n_ok
            if latency:  # real LLM time is not part of the clock: 0.25 s x 11 calls would show as ~3 s otherwise
                assert real > 0.25 * n_ok and all(0.2 < e["llm_wall_s"] < 0.6 for e in llm), [e["llm_wall_s"] for e in llm]
            assert llm[-1]["elapsed_s"] <= budget - margin


def test_tool_time_counts_as_real_time():
    script = Script([reply(2000, 100, command="sleep 0.6")] * 3)
    agent, events, messages = run_agent(gated, script, max_steps=3, time_budget_s=1800, **CONSTS)
    llm = kinds(events, "llm_call")
    model_total = sum(e["llm_model_s"] for e in llm)
    end = kinds(events, "end")[0]
    # 3 calls x ~2.8 s modelled + 3 x 0.6 s of real sleeping (+ bash startup)
    assert 1.8 <= agent.elapsed() - model_total < 3.0, (agent.elapsed(), model_total)
    assert end["llm_model_total_s"] == round(model_total) and end["real_s"] < 6
    note = [m["content"] for m in messages if m["role"] == "tool"][0]
    assert f"[time: {llm[0]['elapsed_s'] + 0:.0f}" in note or "[time: " in note  # notes show the virtual clock
    used = [float(n.split("[time: ")[1].split(" s")[0]) for n in (m["content"] for m in messages if m["role"] == "tool")]
    assert used[0] >= 3 and used[-1] >= 8, used  # real time alone would show 0-2 s


def test_clock_is_frozen_while_a_call_hangs():
    script = Script([reply(2000, 100)], hang_at=1)
    with tempfile.TemporaryDirectory() as t:
        agent, env, logs = make_agent(gated, pathlib.Path(t), script, time_budget_s=100, **CONSTS)

        async def go():
            await agent.setup(env)
            task = asyncio.ensure_future(agent.run("fix it", env, AgentContext()))
            await asyncio.sleep(1.5)  # call 1 done, call 2 hangs
            first, later = agent.elapsed(), None
            await asyncio.sleep(1.0)
            later = agent.elapsed()
            assert agent.left() > 0 and abs(later - first) < 0.01, (first, later)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            assert agent.call_began is None  # accounted for on cancellation
            return agent.llm_wall

        wall = asyncio.run(go())
        assert wall >= 2.0  # the hung call's real time went to llm_wall, not into the clock
        end = [json.loads(line) for line in (logs / "events.jsonl").read_text().splitlines()][-1]
        assert end["event"] == "end" and end["reason"] == "timeout"


def test_real_timeout_with_budget_left_is_its_own_exit_reason():
    """A call that outlives vclock_real_timeout_s of real time while the virtual budget has time left is the rig's
    fault: exit reason llm_real_timeout (not time_budget, which the loop grades as the agent's), still finalized."""
    script = Script([reply(2000, 100)], hang_at=1)  # call 1 answers, call 2 never does
    t0 = time.monotonic()
    agent, events, _ = run_agent(gated, script, time_budget_s=1800, vclock_real_timeout_s=0.7, **CONSTS)
    assert time.monotonic() - t0 < 10
    end = kinds(events, "end")[0]
    assert end["reason"] == "llm_real_timeout", end
    assert len(kinds(events, "llm_call")) == 1 and script.calls == 2
    ev = kinds(events, "llm_real_timeout")
    assert len(ev) == 1 and ev[0]["step"] == 2 and ev[0]["timeout_s"] == 0.7 and ev[0]["left_s"] > 1000, ev
    assert not kinds(events, "llm_deadline") and not kinds(events, "llm_deadline_virtual")
    assert end["llm_wall_total_s"] >= 1  # the hung call's real time went to llm_wall, not into the clock
    assert agent.elapsed() < 10 and agent.call_began is None
    assert agent.finalized  # the harness finalized the tree as for any other exit
    # the virtual deadline stays time_budget even when the real timeout is tiny: model time past the deadline
    script = Script([reply(3000 + 500 * k, 400) for k in range(40)])
    _, events, _ = run_agent(gated, script, time_budget_s=184, finalize_margin_s=60, vclock_real_timeout_s=0.7,
                             **CONSTS)
    assert kinds(events, "end")[0]["reason"] == "time_budget" and not kinds(events, "llm_real_timeout")


def test_retries_are_charged_their_backoff():
    sleeps = []
    real_sleep = asyncio.sleep

    async def fast_sleep(d, *a):
        sleeps.append(d)
        await real_sleep(0)

    errors = [openai.APIConnectionError(request=httpx.Request("POST", "http://x")) for _ in range(2)]
    script = Script([reply(2000, 100)], errors=errors)
    asyncio.sleep = fast_sleep
    try:
        agent, events, _ = run_agent(gated, script, max_steps=1, time_budget_s=1800, **CONSTS)
    finally:
        asyncio.sleep = real_sleep
    assert sleeps[:2] == [5, 10], sleeps
    llm = kinds(events, "llm_call")[0]
    assert abs(llm["llm_model_s"] - (0.3 + 2000 / 6000 + 100 * 25 / 1000 + 15)) < 0.01, llm


class ErrorsAt(Script):
    """Raises a connection error at the given call indices (a failed call counts too)."""

    def __init__(self, replies, at):
        super().__init__(replies)
        self.at = set(at)

    async def create(self, **kw):
        if self.calls in self.at:
            self.calls += 1
            raise openai.APIConnectionError(request=httpx.Request("POST", "http://x"))
        return await super().create(**kw)


def test_end_event_sums_the_retries_of_all_calls():
    sleeps = []
    real_sleep = asyncio.sleep

    async def fast_sleep(d, *a):
        sleeps.append(d)
        await real_sleep(0)

    script = ErrorsAt([reply(2000, 100)], at=(0, 1, 3))  # step 1: two retries (5 + 10 s), step 2: one (5 s)
    asyncio.sleep = fast_sleep
    try:
        _, events, _ = run_agent(gated, script, max_steps=2, time_budget_s=1800, **CONSTS)
    finally:
        asyncio.sleep = real_sleep
    assert [s for s in sleeps if s >= 5] == [5, 10, 5], sleeps
    assert len(kinds(events, "llm_retry")) == 3
    end = kinds(events, "end")[0]
    assert end["retry_s"] == 20, end  # not the last call's 5 s


def test_flag_off_matches_the_original_module():
    orig = os.environ.get("SWEMERA_ORIG_GATED")
    if not orig:
        print("  (skipped: set SWEMERA_ORIG_GATED)")
        return
    spec = importlib.util.spec_from_file_location("gated_orig", orig)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cmds = ["echo a > f.txt", "sleep 0.2; ls", "git status --short", "echo b >> f.txt"]
    runs = []
    for mod in (module, gated):
        script = Script([reply(1000 + 300 * k, 50 + k, command=c) for k, c in enumerate(cmds)] + [reply(9000, 10, name="nope")])
        agent, events, messages = run_agent(mod, script, time_budget_s=300, finalize_margin_s=60, max_steps=6)
        norm = [{k: v for k, v in e.items() if k not in ("t", "latency_s", "duration_s")} for e in events]
        traj = agent.trajectory
        for s in traj["steps"]:
            s.pop("timestamp", None)
        traj.pop("session_id", None)
        runs.append((norm, messages, traj))
    assert runs[0][0] == runs[1][0], "events differ"
    assert runs[0][1] == runs[1][1], "messages differ"
    assert runs[0][2] == runs[1][2], "trajectory differs"
    print(f"  (flag off identical to the original: {len(runs[0][0])} events, {len(runs[0][1])} messages)")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(t.__name__)
        t()
    print(f"{len(tests)} tests passed")
