"""Oversized bash commands become one logged tool error, not a failed trial.

Run in the runner image: remote/runner-python.sh harness/tests/test_command_e2big.py
"""
import asyncio
import errno
import json
import pathlib
import tempfile
from types import SimpleNamespace

from test_gated_vclock import AgentContext, Script, gated, make_agent, reply


class ExecBoundary:
    def __init__(self, error=None, delegate=None):
        self.error = error
        self.delegate = delegate
        self.calls = []

    async def exec(self, command, **kwargs):
        self.calls.append((command, kwargs))
        if self.delegate and len(command) < 100000:
            return await self.delegate.exec(command, **kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(stdout="ok\n", stderr="", return_code=0)


def test_one_turn_and_normal_command():
    with tempfile.TemporaryDirectory() as t:
        script = Script([reply(100, 10, command="x" * 200000)])
        agent, real_env, logs = make_agent(gated, pathlib.Path(t), script, max_steps=1)
        env = ExecBoundary(OSError(errno.E2BIG, "Argument list too long"), real_env)

        async def go():
            await agent.setup(env)
            await agent.run("fix it", env, AgentContext())

        asyncio.run(go())
        messages = json.loads((logs / "messages.json").read_text(encoding="utf-8"))
        tools = [m for m in messages if m["role"] == "tool"]
        assert script.calls == 1 and sum(len(c[0]) >= 100000 for c in env.calls) == 1 and len(tools) == 1
        assert "too large" in tools[0]["content"] and "split" in tools[0]["content"]
        events = [json.loads(line) for line in (logs / "events.jsonl").read_text().splitlines()]
        execs = [e for e in events if e["event"] == "exec"]
        assert len(execs) == 1 and execs[0]["rc"] is None
        assert "too large" in (logs / "outputs" / execs[0]["output_file"]).read_text()

        normal = ExecBoundary()
        output, rc = asyncio.run(agent.run_command(normal, "echo ok", 2, timeout=5))
        assert (output, rc) == ("exit code: 0\nok\n", 0)
        assert normal.calls[0][0].endswith("bash -lc 'echo ok'")
        assert normal.calls[0][1] == {"cwd": "/testbed", "timeout_sec": 35}

        other = ExecBoundary(OSError(errno.EACCES, "denied"))
        try:
            asyncio.run(agent.run_command(other, "echo ok", 3))
        except OSError as exc:
            assert exc.errno == errno.EACCES
        else:
            raise AssertionError("unrelated OSError was swallowed")


if __name__ == "__main__":
    test_one_turn_and_normal_command()
    print("ok")
