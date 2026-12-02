"""Every command keeps its full output file, also with several tool calls in one step (gated < 0.3.3 overwrote
outputs/step_NNN.txt). Needs harbor and openai: run in the runner image.

    remote/runner-python.sh harness/tests/test_gated_outputs.py
"""

import asyncio
import json
import pathlib
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_gated_vclock import AgentContext, Script, gated, kinds, make_agent  # noqa: E402


def parallel_reply(commands):
    calls = [SimpleNamespace(id=f"call_{i}", type="function",
                             function=SimpleNamespace(name="bash", arguments=json.dumps({"command": c})))
             for i, c in enumerate(commands)]
    message = SimpleNamespace(content="", tool_calls=calls, model_extra={"reasoning": "r"})
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
                           usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=100))


def test_parallel_calls_get_their_own_files():
    commands = ["echo short", "python3 -c 'print(\"x\" * 50000)'", "printf 'a\\r\\nb\\rc'"]
    want = ["short\n", "x" * 50000 + "\n", "a\r\nb\rc"]
    with tempfile.TemporaryDirectory() as t:
        agent, env, logs = make_agent(gated, pathlib.Path(t), Script([parallel_reply(commands)] * 2), max_steps=2)

        async def go():
            await agent.setup(env)
            await asyncio.wait_for(agent.run("fix it", env, AgentContext()), 60)

        asyncio.run(go())
        events = [json.loads(line) for line in (logs / "events.jsonl").read_text().splitlines()]
        execs = kinds(events, "exec")
        assert [(e["step"], e["output_file"]) for e in execs] == [
            (1, "step_001.txt"), (1, "step_001_2.txt"), (1, "step_001_3.txt"),
            (2, "step_002.txt"), (2, "step_002_2.txt"), (2, "step_002_3.txt")], execs
        for e, text in zip(execs, want * 2):
            got = (logs / "outputs" / e["output_file"]).read_bytes().decode("utf-8")
            assert got == text and e["output_chars"] == len(text), (e, got[:40])
        assert execs[1]["truncated"] and not execs[0]["truncated"]
        assert sorted(p.name for p in (logs / "outputs").iterdir()) == sorted(e["output_file"] for e in execs)
        # the model saw the truncated copy, the file keeps the whole output
        messages = json.loads((logs / "messages.json").read_text())
        long_result = [m for m in messages if m["role"] == "tool"][1]["content"]
        assert "characters truncated" in long_result and len(long_result) < 50000


if __name__ == "__main__":
    test_parallel_calls_get_their_own_files()
    print("ok")
