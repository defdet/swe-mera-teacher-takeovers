"""Tests for tools/llm_proxy.py (recorder, response surgery, routing, migration) against tools/mock_llm.py.

    remote/runner-python.sh tools/tests/test_llm_proxy.py      (needs aiohttp: the runner image has it)

Two kinds of mock upstreams run in-process on ephemeral ports; the proxy is the real aiohttp app.
"""

import asyncio
import contextlib
import gzip
import json
import pathlib
import random
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "grpo"))
import mock_llm  # noqa: E402
import llm_proxy  # noqa: E402
from aiohttp import ClientSession, web  # noqa: E402

TAG = "job1/trialA__x1"


@contextlib.asynccontextmanager
async def serve(app: web.Application):
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        await runner.cleanup()


@contextlib.asynccontextmanager
async def stack(tmp: pathlib.Path, upstreams: list[dict], specs: list[str] | None = None, record=True, gen_cfg=None,
                safety=0.85, idle_s=400):
    """Mock upstreams (kwargs for make_app) behind a proxy. Yields (proxy url, proxy, [mock apps], [urls])."""
    async with contextlib.AsyncExitStack() as stk:
        apps = [mock_llm.make_app(mock_llm.ECHO_SCRIPT, vllm_like=True, deterministic=True, **kw) for kw in upstreams]
        urls = [await stk.enter_async_context(serve(a)) for a in apps]
        recorder = llm_proxy.Recorder(tmp / "records", gen_cfg or {}, "processed_logprobs") if record else None
        specs = [u + suffix for u, suffix in zip(urls, specs or [""] * len(urls))]
        proxy = llm_proxy.Proxy(specs, tmp / "logs", idle_s=idle_s, recorder=recorder, migrate_safety=safety)
        base = await stk.enter_async_context(serve(llm_proxy.make_app(proxy)))
        yield base, proxy, apps, urls


async def post(session, url, body, tag=TAG, path="/v1/chat/completions"):
    async with session.post(url + path, json=body, headers={"X-Swemera-Tag": tag} if tag else {}) as r:
        return r.status, await r.read(), dict(r.headers)


def read_records(path: pathlib.Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def conversation(n_tool_chars: int, turns: int):
    msgs = [{"role": "system", "content": "sys " * 10}, {"role": "user", "content": "fix the bug"}]
    for k in range(turns):
        msgs.append({"role": "assistant", "content": f"ok {k}", "reasoning": f"mock solver turn {k}",
                     "reasoning_content": f"mock solver turn {k}"})
        msgs.append({"role": "tool", "tool_call_id": "c", "content": "x" * n_tool_chars})
    return msgs


# --- surgery ---------------------------------------------------------------------------------------------

def sample_response(rng: random.Random, style: str) -> tuple[dict, dict]:
    ids = [rng.randrange(10 ** 6) for _ in range(rng.randrange(1, 40))]
    lp = {"content": [{"token": rng.choice(["a", "\"q\"", "é", "\\", "[{", " "]), "logprob": -(10.0 ** -rng.randrange(1, 12)),
                       "bytes": [1, 2], "top_logprobs": []} for _ in ids]}
    full = {"id": "x", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "h]}\"é {", "tool_calls": []},
                         "logprobs": lp, "finish_reason": "stop", "stop_reason": None, "token_ids": ids},
                        {"index": 1, "message": {"role": "assistant", "content": ""}, "logprobs": lp,
                         "finish_reason": "stop", "token_ids": ids}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": 3}, "prompt_token_ids": ids}
    stripped = json.loads(json.dumps(full))
    stripped["prompt_token_ids"] = None
    for c in stripped["choices"]:
        c["token_ids"], c["logprobs"] = None, None
    return full, stripped


def test_surgery_is_byte_exact_in_every_style():
    rng = random.Random(1)
    for style in ("compact", "spaced", "pydantic"):
        for _ in range(60):
            full, stripped = sample_response(rng, style)
            raw = mock_llm.serialise(full, style).encode()
            out, n = llm_proxy.strip_added_fields(raw, want_ids=False, want_logprobs=False)
            assert out == mock_llm.serialise(stripped, style).encode(), style
            assert n == 5
            # wanted fields stay
            out, n = llm_proxy.strip_added_fields(raw, want_ids=True, want_logprobs=True)
            assert out == raw and n == 0
            out, n = llm_proxy.strip_added_fields(raw, want_ids=False, want_logprobs=True)
            only_ids = json.loads(raw)
            only_ids["prompt_token_ids"] = None
            for c in only_ids["choices"]:
                c["token_ids"] = None
            assert json.loads(out) == only_ids and n == 3
    # nulls already there, odd whitespace, non-dict bodies
    raw = b' {"a": 1 , "prompt_token_ids" :null,\n "choices":[ {"token_ids":null,"logprobs" : null} , 3 ] } '
    assert llm_proxy.strip_added_fields(raw, False, False) == (raw, 0)
    assert llm_proxy.strip_added_fields(b"[1,2]", False, False) == (b"[1,2]", 0)
    assert llm_proxy.strip_added_fields(b'{"choices": null}', False, False) == (b'{"choices": null}', 0)


def test_effective_sampling():
    cfg = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
    eff = llm_proxy.effective_sampling({}, cfg)
    assert (eff["temperature"], eff["top_p"], eff["top_k"], eff["min_p"]) == (1.0, 0.95, 20, 0.0)
    assert eff["source"]["top_p"] == "generation_config" and eff["source"]["min_p"] == "vllm_default"
    assert llm_proxy.sampling_flags(eff, cfg) == []
    eff = llm_proxy.effective_sampling({"temperature": 0.2, "top_k": -1, "max_tokens": 5}, cfg)
    assert eff["source"]["temperature"] == "request" and eff["top_k"] == 0 and eff["max_tokens"] == 5
    assert llm_proxy.sampling_flags(eff, cfg) == ["temperature", "top_k"]
    assert llm_proxy.effective_sampling({}, {})["top_p"] == 1.0


# --- recorder through the proxy ----------------------------------------------------------------------------

def test_recorder_is_transparent_and_records():
    async def go(tmp):
        for style in ("compact", "spaced", "pydantic"):
            async with stack(tmp / style, [dict(json_style=style)], gen_cfg={"temperature": 1.0, "top_p": 0.95, "top_k": 20}) \
                    as (base, proxy, apps, urls), ClientSession() as s:
                body = {"model": "policy", "messages": conversation(200, 2), "tools": [{"type": "function"}]}
                status, direct, hdr_direct = await post(s, urls[0], body, tag=None)
                status_p, via, hdr_via = await post(s, base, body, tag=f"{TAG}/step-3")
                assert (status, direct) == (status_p, via), f"{style}: the proxied response differs"
                assert hdr_direct["Content-Type"] == hdr_via["Content-Type"]
                direct_seen, proxied_seen = apps[0]["seen"][0]["body"], apps[0]["seen"][1]["body"]
                assert "return_token_ids" not in direct_seen and "logprobs" not in direct_seen
                assert proxied_seen["return_token_ids"] is True and proxied_seen["logprobs"] is True
                assert proxied_seen["top_logprobs"] == 0 and proxied_seen["messages"] == body["messages"]
                assert "X-Swemera-Tag" not in apps[0]["seen"][1]["headers"]
                (path,) = list((tmp / style / "records" / "job1").glob("*.jsonl.gz"))
                assert path.name == "trialA__x1.jsonl.gz"
                (rec,) = read_records(path)
                assert rec["step"] == 3 and rec["trial"] == TAG and rec["model"] == "policy" and rec["http_status"] == 200
                assert rec["prompt_ids"] == mock_llm.render_prompt(body["messages"])
                assert len(rec["completion_ids"]) == rec["usage"]["completion_tokens"] == len(rec["completion_logprobs"])
                assert rec["completion_ids"][-1] == 151645 and all(rec["checks"].values()), rec["checks"]
                assert rec["sampling_flags"] == [] and rec["sampling"]["source"]["top_p"] == "generation_config"
                assert rec["finish_reason"] == "stop" and rec["upstream"] == urls[0]
                assert rec["logprobs_mode"] == "processed_logprobs" and rec["call_idx"] == 0
                # the llm-logs record holds what the client saw (no ids)
                logged = [json.loads(line) for f in (tmp / style / "logs").glob("*.jsonl")
                          for line in f.read_text().splitlines()]
                assert logged[-1]["response"]["prompt_token_ids"] is None and logged[-1]["request"] == body

    with tempfile.TemporaryDirectory() as t:
        asyncio.run(go(pathlib.Path(t)))


def test_clients_own_values_win():
    async def go(tmp):
        async with stack(tmp, [dict()]) as (base, proxy, apps, urls), ClientSession() as s:
            body = {"model": "m", "messages": conversation(10, 1), "logprobs": True, "top_logprobs": 2,
                    "return_token_ids": True, "temperature": 0.3}
            _, direct, _ = await post(s, urls[0], body, tag=None)
            _, via, _ = await post(s, base, body)
            assert direct == via and b'"prompt_token_ids":[' in via and b'"logprobs":{' in via
            assert apps[0]["seen"][1]["body"]["top_logprobs"] == 2
            # only logprobs asked for: ids are stripped, logprobs stay
            body2 = {"model": "m", "messages": conversation(10, 1), "logprobs": True}
            _, via2, _ = await post(s, base, body2)
            assert b'"prompt_token_ids":null' in via2 and b'"token_ids":null' in via2 and b'"logprobs":{' in via2
            recs = read_records(next((tmp / "records").rglob("*.jsonl.gz")))
            assert recs[0]["sampling_flags"] == ["temperature"] and recs[0]["sampling"]["source"]["temperature"] == "request"
            assert [r["call_idx"] for r in recs] == [0, 1]

    with tempfile.TemporaryDirectory() as t:
        asyncio.run(go(pathlib.Path(t)))


def test_streaming_errors_and_untagged():
    async def go(tmp):
        async with stack(tmp, [dict(max_ctx=300)]) as (base, proxy, apps, urls), ClientSession() as s:
            long = {"model": "m", "messages": conversation(400, 1)}
            st_d, direct, _ = await post(s, urls[0], long, tag=None)
            st_v, via, _ = await post(s, base, long, tag=f"{TAG}/solver/step-1")
            assert st_d == st_v == 400 and direct == via
            await post(s, base, {"model": "m", "messages": conversation(5, 1), "stream": True}, tag=f"{TAG}/step-2")
            await post(s, base, {"model": "m", "messages": conversation(5, 1)}, tag=None)
            await post(s, base, {"model": "m", "messages": conversation(5, 1)}, tag=None, path="/v1/other")
            recs = read_records(tmp / "records" / "job1" / "trialA__x1.jsonl.gz")
            assert len(recs) == 1 and recs[0]["http_status"] == 400 and "maximum context length" in recs[0]["error"]
            assert recs[0]["role"] == "solver" and recs[0]["conversation"] == f"{TAG}/solver"
            assert "prompt_ids" not in recs[0]
            assert len(read_records(tmp / "records" / "_untagged.jsonl.gz")) == 1
            st = proxy.stats()["recorder"]
            assert st["stream_unrecorded"] == 1 and st["recorded"] == 2 and st["errors"] == 1, st

    with tempfile.TemporaryDirectory() as t:
        asyncio.run(go(pathlib.Path(t)))


def test_recorder_off_forwards_the_body_untouched():
    async def go(tmp):
        async with stack(tmp, [dict()], record=False) as (base, proxy, apps, urls), ClientSession() as s:
            body = {"model": "m", "messages": conversation(10, 1)}
            _, direct, _ = await post(s, urls[0], body, tag=None)
            _, via, _ = await post(s, base, body)
            assert direct == via and apps[0]["seen"][1]["body"] == body
            assert not (tmp / "records").exists()

    with tempfile.TemporaryDirectory() as t:
        asyncio.run(go(pathlib.Path(t)))


def test_hosted_api_auth_and_body_extra():
    async def go(tmp):
        async with contextlib.AsyncExitStack() as stk:
            app = mock_llm.make_app(mock_llm.ECHO_SCRIPT, vllm_like=True, deterministic=True)
            url = await stk.enter_async_context(serve(app))
            proxy = llm_proxy.Proxy([url], tmp / "logs", idle_s=400, auth="sk-test",
                                    body_extra={"provider": {"order": ["x/fp8"]}, "temperature": 1.0})
            base = await stk.enter_async_context(serve(llm_proxy.make_app(proxy)))
            s = await stk.enter_async_context(ClientSession())
            body = {"model": "m", "messages": conversation(10, 1), "temperature": 0.2}
            async with s.post(base + "/v1/chat/completions", json=body,
                              headers={"X-Swemera-Tag": TAG, "Authorization": "Bearer dummy"}) as r:
                assert r.status == 200
            seen = app["seen"][-1]
            assert seen["headers"]["Authorization"] == "Bearer sk-test"
            assert seen["body"] == {**body, "provider": {"order": ["x/fp8"]}, "temperature": 1.0}
            logged = read_log(tmp)[-1]
            assert logged["request"]["provider"] == {"order": ["x/fp8"]} and "sk-test" not in json.dumps(logged)

    with tempfile.TemporaryDirectory() as t:
        asyncio.run(go(pathlib.Path(t)))


def test_upstream_429_is_retried_then_passed_on():
    async def go(tmp):
        calls = {"n": 0}

        async def flaky(request):  # 429 twice, then 200
            await request.read()
            calls["n"] += 1
            if calls["n"] <= 2:
                return web.json_response({"error": {"code": 429}}, status=429)
            return web.json_response({"choices": [{"message": {"content": "ok"}}], "usage": {}})

        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", flaky)
        async with contextlib.AsyncExitStack() as stk:
            url = await stk.enter_async_context(serve(app))
            proxy = llm_proxy.Proxy([url], tmp / "logs", idle_s=400, retry_429_s=60)
            base = await stk.enter_async_context(serve(llm_proxy.make_app(proxy)))
            s = await stk.enter_async_context(ClientSession())
            status, _, _ = await post(s, base, {"model": "m", "messages": []})
            assert status == 200 and calls["n"] == 3
            rec = read_log(tmp)[-1]
            assert rec["retries_429"] == 2 and rec["wait_429_s"] >= 6
            proxy.retry_429_s = 0  # off: the 429 goes straight to the client
            calls["n"] = 0
            status, _, _ = await post(s, base, {"model": "m", "messages": []})
            assert status == 429 and calls["n"] == 1

    with tempfile.TemporaryDirectory() as t:
        asyncio.run(go(pathlib.Path(t)))


# --- routing and migration ---------------------------------------------------------------------------------

def test_sticky_balancing_is_unchanged():
    async def go(tmp):
        async with stack(tmp, [dict(), dict()], record=False) as (base, proxy, apps, urls), ClientSession() as s:
            for k in range(3):
                await post(s, base, {"model": "m", "messages": conversation(5, 1)}, tag=f"job/t{k}/step-1")
            await post(s, base, {"model": "m", "messages": conversation(5, 2)}, tag="job/t0/step-2")
            assert [proxy.route[f"job/t{k}"] for k in range(3)] == [urls[0], urls[1], urls[0]]
            assert [len(a["seen"]) for a in apps] == [3, 1]

    with tempfile.TemporaryDirectory() as t:
        asyncio.run(go(pathlib.Path(t)))


def test_migration_off_a_small_upstream_and_staying():
    async def go(tmp):
        # A holds 3000 ids (migrate past 85%), B 100000; A has the bigger weight so a new trial goes there
        async with stack(tmp, [dict(max_ctx=3000), dict(max_ctx=100000)], specs=["=3@3000", "=1@100000"]) \
                as (base, proxy, apps, urls), ClientSession() as s:
            routes, sizes = [], []
            for turns in range(1, 11):
                msgs = conversation(400, turns)
                status, data, _ = await post(s, base, {"model": "m", "messages": msgs}, tag=f"{TAG}/step-{turns}")
                assert status == 200, data[:200]
                routes.append(proxy.route[TAG])
                sizes.append(len(mock_llm.render_prompt(msgs)))
            first_b = routes.index(urls[1])
            assert routes[:first_b] == [urls[0]] * first_b and routes[first_b:] == [urls[1]] * (len(routes) - first_b)
            assert 0 < first_b < len(routes) and len(proxy.migrations) == 1
            m = proxy.migrations[0]
            assert (m["from"], m["to"], m["trial"]) == (urls[0], urls[1], TAG) and m["est_prompt"] > 0.85 * 3000
            # the last call that ran on A was under A's limit; the move happened on the estimate, before a 400
            assert sizes[first_b - 1] <= 3000
            lines = (tmp / "logs" / "migrations.jsonl").read_text().splitlines()
            assert len(lines) == 1 and json.loads(lines[0])["to"] == urls[1]
            err = proxy.stats()["estimate_error_tokens"]
            assert err["n"] == 9 and err["mean_abs"] < 0.05 * max(sizes), err
            recs = read_records(tmp / "records" / "job1" / "trialA__x1.jsonl.gz")
            assert [r["upstream"] for r in recs] == routes
            assert recs[first_b]["routing"]["migrated_from"] == urls[0] and recs[first_b + 1]["routing"]["migrated_from"] is None
            assert all("err" in r["routing"] for r in recs[1:]) and "err" not in recs[0]["routing"]
            # a second trial starts on A again (small prompt), and a reviewer conversation does not undo the move
            await post(s, base, {"model": "m", "messages": conversation(5, 1)}, tag="job1/other/step-1")
            assert proxy.route["job1/other"] == urls[0]
            await post(s, base, {"model": "m", "messages": conversation(5, 1)}, tag=f"{TAG}/review-1/step-1")
            assert proxy.route[TAG] == urls[1] and len(proxy.migrations) == 1

    with tempfile.TemporaryDirectory() as t:
        asyncio.run(go(pathlib.Path(t)))


def test_no_upstream_holds_it():
    async def go(tmp):
        async with stack(tmp, [dict(max_ctx=2000), dict(max_ctx=2500)], specs=["=2@2000", "=1@2500"], record=False) \
                as (base, proxy, apps, urls), ClientSession() as s:
            for turns in range(1, 8):
                await post(s, base, {"model": "m", "messages": conversation(300, turns)}, tag=f"{TAG}/step-{turns}")
            assert proxy.route[TAG] == urls[1] and len(proxy.migrations) == 1  # the biggest, and it stays

    with tempfile.TemporaryDirectory() as t:
        asyncio.run(go(pathlib.Path(t)))


def test_parse_upstream():
    assert llm_proxy.parse_upstream("http://h:1/") == llm_proxy.Upstream("http://h:1", 1.0, None)
    assert llm_proxy.parse_upstream("http://h:1=333421@262144") == llm_proxy.Upstream("http://h:1", 333421.0, 262144)
    assert llm_proxy.parse_upstream("http://h:1@150000") == llm_proxy.Upstream("http://h:1", 1.0, 150000)
    assert llm_proxy.parse_upstream("http://h:1=333421@262144#3") == \
        llm_proxy.Upstream("http://h:1", 333421.0, 262144, 3)
    assert llm_proxy.parse_upstream("http://h:1=122779@116000#1") == llm_proxy.Upstream("http://h:1", 122779.0, 116000, 1)
    assert llm_proxy.parse_upstream("http://h:1#2") == llm_proxy.Upstream("http://h:1", 1.0, None, 2)
    assert llm_proxy.trial_key("j/t/review-1/step-4") == "j/t"
    assert llm_proxy.split_tag("j/t/review-1/step-4") == ("j/t", "j/t/review-1", "review-1", 4)
    assert llm_proxy.split_tag("j/t/step-4") == ("j/t", "j/t", None, 4)
    assert llm_proxy.split_tag(None) == (None, None, None, None)

# --- slots, finished trials, queueing ------------------------------------------------------------------------

def chat_body(turns=1):
    return {"model": "m", "messages": conversation(5, turns)}


def read_log(tmp: pathlib.Path) -> list[dict]:
    out = []
    for path in sorted((tmp / "logs").glob("2*.jsonl")):
        out += [json.loads(line) for line in path.read_text().splitlines()]
    return out


def test_slots_cap_active_trials_and_queue_the_rest():
    async def go(tmp):
        async with stack(tmp, [dict(), dict()], specs=["#1", "#1"], record=False) as (base, proxy, apps, urls), \
                ClientSession() as s:
            for k in range(2):
                assert (await post(s, base, chat_body(), tag=f"job/t{k}/step-1"))[0] == 200
            assert [proxy.route[f"job/t{k}"] for k in range(2)] == urls
            # the same trial goes on without queueing; the third trial has no place
            assert (await post(s, base, chat_body(2), tag="job/t0/step-2"))[0] == 200
            assert proxy.stats()["waiting"] == 0
            third = asyncio.ensure_future(post(s, base, chat_body(), tag="job/t2/step-1"))
            await asyncio.sleep(0.7)
            assert not third.done() and proxy.stats()["waiting"] == 1 and "job/t2" not in proxy.route
            assert [u["active_trials"] for u in proxy.stats()["upstreams"]] == [1, 1]
            # the finished trial frees its slot at once (header form)
            async with s.post(base + "/proxy/done", headers={"X-Swemera-Tag": "job/t0"}) as r:
                assert r.status == 200 and (await r.json())["was_active"] is True
            status, _, _ = await asyncio.wait_for(third, 5)
            assert status == 200 and proxy.route["job/t2"] == urls[0] and proxy.stats()["waiting"] == 0
            rec = next(r for r in read_log(tmp) if r["tag"] == "job/t2/step-1")
            assert rec["queued_s"] >= 0.5 and rec["upstream"] == urls[0], rec
            q = proxy.stats()["queue_wait"]
            assert q["n"] == 1 and q["max_s"] >= 0.5, q
            # a finished trial that calls again is active again and needs a place: both are full, it waits ...
            back = asyncio.ensure_future(post(s, base, chat_body(3), tag="job/t0/step-3"))
            await asyncio.sleep(0.6)
            assert not back.done() and proxy.stats()["waiting"] == 1
            # ... and the other upstream's slot (freed by the JSON form) is used, not its old one
            async with s.post(base + "/proxy/done", json={"trial": "job/t1"}) as r:
                assert r.status == 200
            assert (await asyncio.wait_for(back, 5))[0] == 200
            assert proxy.route["job/t0"] == urls[1] and proxy.migrations[-1]["reason"] == "slot"
            assert [u["active_trials"] for u in proxy.stats()["upstreams"]] == [1, 1]
            async with s.post(base + "/proxy/done") as r:  # no trial named
                assert r.status == 400

    with tempfile.TemporaryDirectory() as t:
        asyncio.run(go(pathlib.Path(t)))


def test_a_trial_without_done_frees_its_slot_after_idle_s():
    async def go(tmp):
        async with stack(tmp, [dict()], specs=["#1"], record=False, idle_s=1.0) as (base, proxy, apps, urls), \
                ClientSession() as s:
            assert (await post(s, base, chat_body(), tag="job/a/step-1"))[0] == 200
            t0 = asyncio.get_running_loop().time()
            assert (await asyncio.wait_for(post(s, base, chat_body(), tag="job/b/step-1"), 10))[0] == 200
            waited = asyncio.get_running_loop().time() - t0
            assert 0.6 < waited < 4, waited  # the idle time, not the 400 s default

    with tempfile.TemporaryDirectory() as t:
        asyncio.run(go(pathlib.Path(t)))


def test_capacity_migration_is_not_blocked_by_a_full_upstream():
    async def go(tmp):
        async with stack(tmp, [dict(max_ctx=3000), dict(max_ctx=100000)], specs=["=3@3000#5", "=1@100000#1"],
                         record=False) as (base, proxy, apps, urls), ClientSession() as s:
            proxy.route["job1/occupant"] = urls[1]  # B's only slot is taken by an active trial
            proxy.last_seen["job1/occupant"] = time.time()
            for turns in range(1, 11):
                assert (await post(s, base, {"model": "m", "messages": conversation(400, turns)},
                                   tag=f"{TAG}/step-{turns}"))[0] == 200
            assert proxy.route[TAG] == urls[1] and len(proxy.migrations) == 1
            assert proxy.migrations[0]["reason"] == "capacity"
            assert proxy.stats()["upstreams"][1]["active_trials"] == 2  # over the cap: it had nowhere else to go

    with tempfile.TemporaryDirectory() as t:
        asyncio.run(go(pathlib.Path(t)))


def test_a_returning_trial_that_outgrew_every_upstream_is_not_queued():
    proxy = llm_proxy.Proxy(["http://h:1=1@2000#1", "http://h:2=1@2500#1"], pathlib.Path(tempfile.mkdtemp()),
                            idle_s=400, migrate_safety=0.85)
    assert proxy.pick("j/a/step-1") == ("http://h:1", None)
    proxy.route["j/b"], proxy.last_seen["j/b"] = "http://h:2", time.time()  # both slots taken
    proxy.mark_done("j/a")
    # a is finished (inactive) and its next prompt fits nowhere: the biggest server takes it, slots or not
    assert proxy.pick("j/a/step-2", est=10000) == ("http://h:2", "http://h:1")
    assert proxy.migrations[-1]["reason"] == "capacity" and not proxy.waiting
    # a small prompt of a returning trial with every slot taken waits instead
    proxy.route["j/c"], proxy.last_seen["j/c"] = "http://h:1", time.time()
    proxy.mark_done("j/a")
    assert proxy.pick("j/a/step-3", est=100) is None


# --- dead upstreams ----------------------------------------------------------------------------------------

class Replica:
    """A mock upstream that can be killed (connections closed, port released) and revived on the same port."""

    def __init__(self):
        self.runner = None
        self.port = 0
        self.app = None

    async def start(self):
        self.app = mock_llm.make_app(mock_llm.ECHO_SCRIPT, vllm_like=True, deterministic=True)
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", self.port)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]

    async def kill(self):
        await self.runner.cleanup()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"


@contextlib.asynccontextmanager
async def dead_stack(tmp: pathlib.Path, n=2, specs_suffix=None, **proxy_kw):
    reps = [Replica() for _ in range(n)]
    for r in reps:
        await r.start()
    specs = [r.url + (specs_suffix[i] if specs_suffix else "") for i, r in enumerate(reps)]
    proxy = llm_proxy.Proxy(specs, tmp / "logs", idle_s=400, **proxy_kw)
    proxy.RETRY_S = 0.05
    async with serve(llm_proxy.make_app(proxy)) as base:
        try:
            yield base, proxy, reps
        finally:
            for r in reps:
                with contextlib.suppress(Exception):
                    await r.kill()


def test_consecutive_connection_errors_eject_and_a_response_resets_the_count():
    proxy = llm_proxy.Proxy(["http://h:1", "http://h:2"], pathlib.Path(tempfile.mkdtemp()), idle_s=400, eject_after=3)
    err = ConnectionResetError("x")
    assert not proxy.note_failure("http://h:1", err) and not proxy.note_failure("http://h:1", err)
    proxy.note_ok("http://h:1")  # any answer resets the count
    assert not proxy.note_failure("http://h:1", err) and not proxy.note_failure("http://h:1", err)
    assert proxy.note_failure("http://h:1", err) and proxy.health["http://h:1"]["ejections"] == 1
    assert proxy.pick("j/a/step-1") == ("http://h:2", None)  # the dead one is avoided although it is emptier
    assert proxy.pick("j/b/step-1") == ("http://h:2", None) and proxy.pick(None) == ("http://h:2", None)
    proxy.note_failure("http://h:2", err), proxy.note_failure("http://h:2", err), proxy.note_failure("http://h:2", err)
    assert proxy.pick("j/c/step-1") is None and proxy.pick(None) is None  # nothing alive: the call waits
    proxy.readmit("http://h:1")
    assert proxy.pick("j/c/step-1") == ("http://h:1", None)


def test_a_dead_upstream_is_ejected_trials_move_and_it_comes_back():
    async def go(tmp):
        async with dead_stack(tmp, 2, eject_after=3, health_interval_s=0.3) as (base, proxy, reps), ClientSession() as s:
            for k in range(2):
                assert (await post(s, base, chat_body(), tag=f"job/t{k}/step-1"))[0] == 200
            u0, u1 = reps[0].url, reps[1].url
            assert proxy.route["job/t0"] == u0 and proxy.route["job/t1"] == u1
            await reps[0].kill()
            # the next call of the trial pinned to the dead one succeeds, on the other upstream
            status, data, _ = await post(s, base, chat_body(2), tag="job/t0/step-2")
            assert status == 200, data[:200]
            h = proxy.health[u0]
            assert h["down"] and h["ejections"] == 1 and proxy.route["job/t0"] == u1
            assert proxy.migrations[-1]["reason"] == "upstream_down" and proxy.migrations[-1]["from"] == u0
            rec = next(r for r in read_log(tmp) if r["tag"] == "job/t0/step-2")
            assert rec["upstream"] == u1 and rec["retried_from"] == u0 and rec["status"] == 200, rec
            # new trials avoid it although it has no trials; the stats say so
            assert (await post(s, base, chat_body(), tag="job/t2/step-1"))[0] == 200
            assert proxy.route["job/t2"] == u1
            st = {u["url"]: u for u in proxy.stats()["upstreams"]}
            assert st[u0]["down"] and not st[u1]["down"] and st[u0]["ejections"] == 1
            events = [json.loads(line) for line in (tmp / "logs" / "upstream_events.jsonl").read_text().splitlines()]
            assert [e["event"] for e in events] == ["ejected"] and events[0]["upstream"] == u0
            # it is re-admitted when /v1/models answers again, and then takes new trials
            await reps[0].start()
            for _ in range(40):
                if not proxy.health[u0]["down"]:
                    break
                await asyncio.sleep(0.1)
            assert not proxy.health[u0]["down"] and proxy.health[u0]["fails"] == 0
            assert (await post(s, base, chat_body(), tag="job/t3/step-1"))[0] == 200
            assert proxy.route["job/t3"] == u0 and proxy.route["job/t0"] == u1  # nobody is moved back
            events = [json.loads(line) for line in (tmp / "logs" / "upstream_events.jsonl").read_text().splitlines()]
            assert [e["event"] for e in events] == ["ejected", "readmitted"]

    with tempfile.TemporaryDirectory() as t:
        asyncio.run(go(pathlib.Path(t)))


def test_calls_wait_while_every_upstream_is_down_instead_of_failing():
    async def go(tmp):
        async with dead_stack(tmp, 2, eject_after=2, health_interval_s=0.2) as (base, proxy, reps), ClientSession() as s:
            assert (await post(s, base, chat_body(), tag="job/t0/step-1"))[0] == 200
            for r in reps:
                await r.kill()
            call = asyncio.ensure_future(post(s, base, chat_body(2), tag="job/t0/step-2"))
            await asyncio.sleep(1.5)
            assert not call.done(), "must wait, not answer 502"
            assert all(u["down"] for u in proxy.stats()["upstreams"]) and proxy.stats()["waiting"] == 1
            await reps[1].start()
            status, data, _ = await asyncio.wait_for(call, 10)
            assert status == 200, data[:200]
            assert proxy.route["job/t0"] == reps[1].url and proxy.stats()["waiting"] == 0

    with tempfile.TemporaryDirectory() as t:
        asyncio.run(go(pathlib.Path(t)))


def test_dead_upstream_with_slots_trial_waits_for_a_slot_on_the_live_one():
    async def go(tmp):
        async with dead_stack(tmp, 2, specs_suffix=["#1", "#1"], eject_after=2, health_interval_s=5) \
                as (base, proxy, reps), ClientSession() as s:
            for k in range(2):
                assert (await post(s, base, chat_body(), tag=f"job/t{k}/step-1"))[0] == 200
            await reps[0].kill()
            call = asyncio.ensure_future(post(s, base, chat_body(2), tag="job/t0/step-2"))
            await asyncio.sleep(1.0)
            assert not call.done() and proxy.health[reps[0].url]["down"] and proxy.stats()["waiting"] == 1
            async with s.post(base + "/proxy/done", json={"trial": "job/t1"}) as r:  # the live one frees a slot
                assert r.status == 200
            assert (await asyncio.wait_for(call, 5))[0] == 200 and proxy.route["job/t0"] == reps[1].url

    with tempfile.TemporaryDirectory() as t:
        asyncio.run(go(pathlib.Path(t)))



def test_upstream_force_close_opens_fresh_connections():
    async def go(tmp):
        transports = []
        async def handle(request):
            transports.append(request.transport)
            return web.Response(text="ok")
        app = web.Application()
        app.router.add_get("/", handle)
        async with serve(app) as upstream:
            for enabled in (False, True):
                transports.clear()
                proxy = llm_proxy.Proxy([upstream], tmp, 400, force_close_upstream=enabled)
                await proxy.start(None)
                try:
                    for _ in range(2):
                        async with proxy.session.get(upstream) as response:
                            assert await response.text() == "ok"
                    assert len(transports) == 2
                    assert (transports[0] is not transports[1]) == enabled
                finally:
                    await proxy.stop(None)

    with tempfile.TemporaryDirectory() as t:
        asyncio.run(go(pathlib.Path(t)))


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(t.__name__)
        t()
    print(f"{len(tests)} tests passed")
