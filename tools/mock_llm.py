"""Scripted OpenAI-compatible chat server for plumbing tests of the agents (no model, no GPU).

    python tools/mock_llm.py --port 18099 [--scenario review|timeout|gated|gated-time|vclock|echo]
        [--vllm-like] [--json-style compact|spaced|pydantic] [--latency S] [--max-ctx N] [--deterministic]

Picks the reply from the X-Swemera-Tag role (<job>/<trial>/<role>/step-N) and the number of
assistant turns already in the request. The script exercises ReviewedAgent: the solver edits and
submits, review-1 scribbles into /testbed and requests changes, the solver edits and resubmits,
review-2 approves. Expected final patch: README_fix.txt with the lines "fix" and "more" only.

--vllm-like makes the server behave like vLLM for the recorder (tools/llm_proxy.py): one token id per
character of the rendered conversation, usage counted from the ids, and the response carries
prompt_token_ids / choices[].token_ids / choices[].logprobs as lists when the request has return_token_ids /
logprobs and as null otherwise (vLLM 0.31 sends the keys either way). --json-style picks how the response is
serialised, so the recorder can be checked against styles it cannot round-trip. --max-ctx answers a longer
prompt with the 400 "maximum context length" error. --deterministic fixes id and created.
"""

import argparse
import asyncio
import json
import re
import time
import uuid

from aiohttp import web

SCRIPT = {
    "solver": [("bash", {"command": "echo fix >> README_fix.txt && git status --short"}),
               ("submit", {}),
               ("bash", {"command": "echo more >> README_fix.txt"}),
               ("submit", {})],
    "review-1": [("bash", {"command": "echo junk >> README_fix.txt && echo tmp > reviewer_tmp.txt"}),
                 ("verdict", {"approve": False, "feedback": "Please add a line 'more'."})],
    "review-2": [("verdict", {"approve": True, "feedback": ""})],
}
# --scenario timeout: review-1 scribbles and then hangs, so Harbor's agent timeout (run with a small
# --agent-timeout-multiplier) cancels the agent mid-review. Expected patch: README_fix.txt with "fix".
TIMEOUT_SCRIPT = {**SCRIPT, "review-1": [("bash", {"command": "echo junk >> README_fix.txt && sleep 120"})]}
# --scenario gated (GatedAgent): editor edits (one needs the indentation-tolerant match), an edit to an
# existing tracked test file (README.md stands in), scratch and a template_* file that must survive, a git commit
# by the model, then submits: a source file declared as a test (rejected), a repro that passes on the
# original code (rejected), a proper one while a fix-side file names the new test file (advisory, not counted),
# and after that file is removed, the proper one again (accepted; its regression command needs the test edit).
# Expected final tree: lib_mock.txt ("func a() {", "\tx := 2", "}") and template_mock.txt; no mocktests/, no
# scratch, no build_mock.txt, and the test-like edit reverted (tests/edited_test.txt absent); 4 gates, 2 rejections.
GATED_SCRIPT = {"solver": [
    ("str_replace_editor", {"command": "create", "path": "lib_mock.txt", "file_text": "func a() {\n\tx := 1\n}\n"}),
    ("str_replace_editor", {"command": "str_replace", "path": "lib_mock.txt", "old_str": "    x := 1", "new_str": "    x := 2"}),
    ("str_replace_editor", {"command": "view", "path": "/testbed/lib_mock.txt"}),
    ("bash", {"command": "echo junk > reproduce_issue.py && echo d > change.diff && echo keep > template_mock.txt "
                         "&& mkdir -p tests && echo 'expects x := 2' > tests/edited_test.txt"}),
    ("str_replace_editor", {"command": "create", "path": "mocktests/test_mock.sh",
                            "file_text": "grep -q 'x := 2' /testbed/lib_mock.txt\n"}),
    ("bash", {"command": "git -c user.email=m@m -c user.name=m add -A && git -c user.email=m@m -c user.name=m commit -qm wip && git log --oneline | head -2"}),
    ("submit", {"test_files": ["lib_mock.txt"], "repro_command": "true", "regression_command": "true"}),
    ("submit", {"test_files": ["mocktests/test_mock.sh"], "repro_command": "true", "regression_command": "true"}),
    ("bash", {"command": "echo 'include mocktests/test_mock.sh' > build_mock.txt"}),
    ("submit", {"test_files": ["mocktests/test_mock.sh"], "repro_command": "sh mocktests/test_mock.sh",
                "regression_command": "grep -q 'x := 2' tests/edited_test.txt && test -e template_mock.txt"}),
    ("bash", {"command": "rm build_mock.txt"}),
    ("submit", {"test_files": ["mocktests/test_mock.sh"], "repro_command": "sh mocktests/test_mock.sh",
                "regression_command": "grep -q 'x := 2' tests/edited_test.txt && test -e template_mock.txt"}),
]}
# --scenario gated-time: a fix, a test file and scratch, then stalling; run with a small time_budget_s
# (deadline = budget - 60 s) or a small Harbor timeout multiplier. Expected: finalize reverts the test file
# and removes scratch; the final tree has only fix_mock.txt.
GATED_TIME_SCRIPT = {"solver": [
    ("bash", {"command": "echo fix > fix_mock.txt && mkdir -p tests && echo t > tests/test_mock.txt && echo s > scratch.txt"}),
    ("bash", {"command": "sleep 20"}),
]}
# --scenario vclock (GatedAgent with vclock=true): a fix, then 1 s tool calls forever, with fixed token counts
# per call (usage prompt 4000 + 1500 per assistant turn, completion 600) so the modelled call time does not depend
# on this server's speed (--latency adds real time per call). With the default constants a call is charged
# 13.4-13.7 s; run with --ak time_budget_s=200 --ak vclock=true: the budget binds (deadline 140 s) after 9 calls
# (virtual elapsed 130 s; the 10th would end at ~144 s) whatever --latency is, and the final tree has fix_mock.txt only
# (tests/ and scratch reverted).
VCLOCK_SCRIPT = {"solver": [
    ("bash", {"command": "echo fix > fix_mock.txt && mkdir -p tests && echo t > tests/test_mock.txt && echo s > scratch.txt"}),
    ("bash", {"command": "sleep 1"}),
]}
VCLOCK_USAGE = lambda turns, n_messages: (4000 + 1500 * turns, 600)  # noqa: E731
# --scenario echo: always a short plain-text reply (no tool call), for the proxy tests
ECHO_SCRIPT = {"solver": [("echo", {})]}


def render_prompt(messages: list) -> list[int]:
    """One id per character, a role marker id before each message."""
    ids: list[int] = []
    for m in messages:
        ids.append(1000 + sum(map(ord, m.get("role", ""))) % 7)
        content = m.get("content")
        if isinstance(content, list):
            content = " ".join(x.get("text", "") for x in content if isinstance(x, dict))
        text = (content or "") + (m.get("reasoning") or m.get("reasoning_content") or "")
        for tc in m.get("tool_calls") or []:
            text += json.dumps(tc.get("function", {}))
        ids.extend(2000 + ord(c) % 5000 for c in text)
        ids.append(1999)
    return ids


def serialise(obj, style: str) -> str:
    if style == "spaced":
        return json.dumps(obj)
    text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if style == "pydantic":  # serde/ryu write 1e-5 where Python writes 1e-05, so this does not round-trip
        text = re.sub(r"(\d)e([+-])0(\d)", r"\1e\2\3", text)
    return text


async def chat(request: web.Request) -> web.Response:
    app = request.app
    body = await request.json()
    tag = request.headers.get("X-Swemera-Tag", "")
    role = tag.split("/")[-2] if tag.count("/") >= 2 else "solver"
    turns = sum(1 for m in body["messages"] if m["role"] == "assistant")
    app["seen"].append({"tag": tag, "body": body, "headers": dict(request.headers)})
    del app["seen"][:-1000]
    if app["latency"]:
        await asyncio.sleep(app["latency"])
    prompt_ids = render_prompt(body["messages"]) if app["vllm_like"] else None
    if app["max_ctx"] and prompt_ids is not None and len(prompt_ids) > app["max_ctx"]:
        return web.json_response({"error": {"message": f"This model's maximum context length is {app['max_ctx']} "
                                                       f"tokens. However, you requested {len(prompt_ids)} input tokens.",
                                            "type": "BadRequestError", "code": 400}}, status=400)
    # the solver's turns continue across reviews in one conversation; agents without roles
    # (NativeToolAgent: <job>/<trial>/step-N) get the solver script
    script = app["script"].get(role, app["script"]["solver"])
    name, args = script[min(turns, len(script) - 1)]
    message = {"role": "assistant", "content": "", "reasoning_content": f"mock {role} turn {turns}"}
    finish = "tool_calls"
    if name == "echo":
        message["content"], finish = f"ok {turns}", "stop"
    else:
        message["tool_calls"] = [{"id": f"call_{uuid.uuid4().hex[:8]}", "type": "function",
                                  "function": {"name": name, "arguments": json.dumps(args)}}]
    usage = {"prompt_tokens": 10 * len(body["messages"]), "completion_tokens": 5, "total_tokens": 0}
    choice = {"index": 0, "message": message, "finish_reason": finish}
    out = {"id": "chatcmpl-fixed" if app["deterministic"] else f"chatcmpl-{uuid.uuid4().hex}",
           "object": "chat.completion", "created": 0 if app["deterministic"] else int(time.time()),
           "model": body.get("model", "mock"), "choices": [choice], "usage": usage}
    if app["usage_fn"]:
        usage["prompt_tokens"], usage["completion_tokens"] = app["usage_fn"](turns, len(body["messages"]))
    if app["vllm_like"]:
        completion_ids = [2000 + ord(c) % 5000 for c in (message["content"] + json.dumps(message.get("tool_calls", [])))]
        completion_ids.append(151645)  # the stop token is part of token_ids
        if not app["usage_fn"]:
            usage["prompt_tokens"], usage["completion_tokens"] = len(prompt_ids), len(completion_ids)
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        choice["logprobs"] = None
        choice["stop_reason"] = None
        choice["token_ids"] = None
        out["prompt_token_ids"] = None
        if body.get("logprobs"):
            choice["logprobs"] = {"content": [
                {"token": f"t{i}", "logprob": -(10.0 ** -((i % 9) + 1)) if i % 5 else -1.5, "bytes": [116, 48 + i % 10],
                 "top_logprobs": []} for i in range(len(completion_ids))]}
        if body.get("return_token_ids"):
            choice["token_ids"] = completion_ids
            out["prompt_token_ids"] = prompt_ids
    return web.Response(text=serialise(out, app["json_style"]), content_type="application/json")


async def models(request: web.Request) -> web.Response:
    return web.json_response({"object": "list", "data": [{"id": "local", "object": "model"}]})


def make_app(script: dict, vllm_like=False, json_style="compact", latency=0.0, max_ctx=None, deterministic=False,
             usage_fn=None) -> web.Application:
    app = web.Application()
    app["script"], app["vllm_like"], app["json_style"], app["latency"] = script, vllm_like, json_style, latency
    app["max_ctx"], app["deterministic"], app["usage_fn"], app["seen"] = max_ctx, deterministic, usage_fn, []
    app.add_routes([web.post("/v1/chat/completions", chat), web.get("/v1/models", models)])
    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18099)
    scripts = {"review": SCRIPT, "timeout": TIMEOUT_SCRIPT, "gated": GATED_SCRIPT, "gated-time": GATED_TIME_SCRIPT,
               "vclock": VCLOCK_SCRIPT, "echo": ECHO_SCRIPT}
    parser.add_argument("--scenario", choices=list(scripts), default="review")
    parser.add_argument("--vllm-like", action="store_true")
    parser.add_argument("--json-style", choices=["compact", "spaced", "pydantic"], default="compact")
    parser.add_argument("--latency", type=float, default=0.0)
    parser.add_argument("--max-ctx", type=int, default=None)
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    app = make_app(scripts[args.scenario], args.vllm_like, args.json_style, args.latency, args.max_ctx,
                   args.deterministic, VCLOCK_USAGE if args.scenario == "vclock" else None)
    web.run_app(app, port=args.port)


if __name__ == "__main__":
    main()
