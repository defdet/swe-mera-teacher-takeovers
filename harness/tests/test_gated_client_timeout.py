"""gated 0.3.5: with the virtual clock, a slow LLM call must not be resampled behind the harness's back.

Before 0.3.5 the OpenAI client kept basic.py's 1800 s timeout while the vclock real cap was 5400 s: a call slower
than 1800 s real (a long generation on a thrashing rig) timed out inside the SDK, the SDK retried it silently, and
the retry's fresh sample was charged as if it were the only one (ruby-00052, heldout-v1-sft-e1, 2026-11-12).

Here basic.py's fixed timeout is scaled down to 1 s (patched AsyncOpenAI) and the server answers after 2 s; the real
cap is 4 s. The call must reach the server exactly once. Needs harbor + openai (runner image):

    remote/runner-python.sh harness/tests/test_gated_client_timeout.py
"""

import asyncio
import json
import pathlib
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import openai  # noqa: E402

from swemera_agents import basic, gated  # noqa: E402

BASE_TIMEOUT = 1.0  # stands for basic.py's 1800 s
REPLY = {"id": "x", "object": "chat.completion", "created": 0, "model": "local",
         "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 1000, "completion_tokens": 40, "total_tokens": 1040}}


class SlowServer:
    """Minimal HTTP/1.1 server: every POST is counted and answered with REPLY after `delay` seconds."""

    def __init__(self, delay):
        self.delay, self.requests = delay, 0

    async def handle(self, reader, writer):
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            length = next((int(line.split(b":", 1)[1]) for line in head.split(b"\r\n")
                           if line.lower().startswith(b"content-length:")), 0)
            await reader.readexactly(length)
            self.requests += 1
            await asyncio.sleep(self.delay)
            body = json.dumps(REPLY).encode()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n"
                         b"Connection: close\r\n\r\n%s" % (len(body), body))
            await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    async def __aenter__(self):
        self.server = await asyncio.start_server(self.handle, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc):
        self.server.close()


def make_agent(tmp: pathlib.Path, port: int, **kwargs):
    logs = tmp / "job" / "trial" / "agent"
    logs.mkdir(parents=True)
    orig = basic.AsyncOpenAI
    basic.AsyncOpenAI = lambda **kw: orig(**{**kw, "timeout": BASE_TIMEOUT})
    try:
        agent = gated.GatedAgent(logs_dir=logs, model_name="openai/local", api_base=f"http://127.0.0.1:{port}/v1",
                                 **kwargs)
    finally:
        basic.AsyncOpenAI = orig
    agent.started = time.monotonic()
    agent.reset_vclock()
    return agent


def call_once(delay, **kwargs):
    async def go():
        async with SlowServer(delay) as server:
            with tempfile.TemporaryDirectory() as t:
                agent = make_agent(pathlib.Path(t), server.port, **kwargs)
                t0 = time.monotonic()
                try:
                    response = await agent.call_llm([{"role": "user", "content": "hi"}], step=1)
                    error = None
                except Exception as e:  # noqa: BLE001
                    response, error = None, e
                return agent, server.requests, response, error, time.monotonic() - t0
    return asyncio.run(go())


def test_slow_call_is_not_resampled():
    agent, requests, response, error, wall = call_once(2.0, vclock=True, vclock_real_timeout_s=4)
    assert error is None, repr(error)
    assert requests == 1, f"the call reached the server {requests} times"
    assert response.usage.completion_tokens == 40
    assert agent.client.timeout == 64, agent.client.timeout
    assert agent.client.max_retries == openai.DEFAULT_MAX_RETRIES  # connection errors still retried by the SDK
    print(f"  (one request, answered after {wall:.1f} s, charged {agent.last_charge})")


def test_real_cap_still_fires_first():
    agent, requests, response, error, wall = call_once(10.0, vclock=True, vclock_real_timeout_s=2)
    assert isinstance(error, gated.LLMRealTimeout), repr(error)
    assert requests == 1 and 1.5 < wall < 4, (requests, wall)


def test_flag_off_keeps_the_client_timeout():
    with tempfile.TemporaryDirectory() as t:
        agent = make_agent(pathlib.Path(t), 1)
    assert agent.client.timeout == BASE_TIMEOUT, agent.client.timeout


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(t.__name__)
        t()
    print(f"{len(tests)} tests passed")
