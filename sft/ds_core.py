"""Conversion core: proxy-log calls of one agent trial -> prompt / completion token ids of the model that answered.

Used by ds_records.py (the converter) and ds_checks.py (the checks on real vLLM records). No I/O of its own besides
`read_trial_calls`. See sft/DATA.md for the format and the quirks.

Terminology: a *call* is one answered POST /v1/chat/completions of the logged agent (solver turn k). Its `request` holds
the whole conversation so far, its `response` the assistant answer. The agent sends every answer back verbatim in the next
request (datagen/distill_collect.trace_check verifies it), so the trial is one conversation that grows by whole turns.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import pathlib
import re
import sys

IM_END = "<|im_end|>"
IM_END_ID = 248046  # tokenizer: <|im_end|> (also generation_config eos_token_id[0]); asserted in ds_records.py


class Dropped(Exception):
    """A call or trial that cannot be turned into a faithful record; the message is the (countable) reason."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason, self.detail = reason, detail


def agent_assistant_message(message: dict) -> dict:
    """The assistant message our agent appends to its history after a response (harness/swemera_agents/gated.py and
    native.py, 'assistant_message = ...'): content (None -> ""), the thinking text in BOTH "reasoning" and
    "reasoning_content" only when non-empty (basic.reasoning_fields), tool_calls as {id, type, function{name, arguments}}.
    The logged message is the upstream's (DeepSeek via OpenRouter, or our own vLLM): its `reasoning_content` wins over
    `reasoning`, exactly as in the agent."""
    out = {"role": "assistant", "content": message.get("content") or ""}
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if reasoning:
        out["reasoning"] = reasoning
        out["reasoning_content"] = reasoning
    calls = message.get("tool_calls") or []
    if calls:
        out["tool_calls"] = [{"id": c["id"], "type": "function",
                              "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
                             for c in calls]
    return out


def read_trial_calls(exp_dir: pathlib.Path, job: str, trial: str, cache: dict | None = None) -> list[dict]:
    """Answered proxy-log records (in log order) of one trial: [{request, message, usage, tag}]. The call selection is
    datagen/distill_collect.py's (llm_calls + answered), imported from the data-collection checkout (read-only)."""
    dc = _distill_collect()
    if cache is not None and exp_dir in cache:
        by_trial = cache[exp_dir]
    else:
        by_trial, _ = dc.llm_calls(exp_dir)
        if cache is not None:
            cache.clear()  # one experiment at a time: they are big
            cache[exp_dir] = by_trial
    out = []
    for rec in by_trial.get((job, trial), []):
        msg = dc.answered(rec)
        if msg is not None:
            out.append({"tag": rec.get("tag"), "request": rec["request"], "message": msg,
                        "usage": (rec.get("response") or {}).get("usage") or {}})
    return out


_DC = None


def _distill_collect():
    global _DC
    if _DC is None:
        root = pathlib.Path(__file__).resolve().parent.parent
        sys.path[:0] = [str(root / "datagen"), str(root / "tools")]  # distill_collect imports tools/summarize_run
        import distill_collect  # noqa: E402  (read-only reuse of the collection's call selection)
        _DC = distill_collect
    return _DC


def check_chain(calls: list[dict]) -> list[str]:
    """Each call's messages = previous messages + the previous answer as the agent sends it back + new tool/user
    messages. Returns the problems (empty = the trial is one prefix-consistent conversation, solver only)."""
    problems = []
    for i, c in enumerate(calls[1:], 1):
        prev, cur = calls[i - 1], c["request"]["messages"]
        pm = prev["request"]["messages"]
        sent = agent_assistant_message(prev["message"])
        if cur[:len(pm)] != pm:
            problems.append(f"call {i}: request does not extend the previous one")
        elif len(cur) <= len(pm) or cur[len(pm)] != sent:
            problems.append(f"call {i}: previous answer not sent back as the agent builds it")
        elif any(m.get("role") not in ("tool", "user") for m in cur[len(pm) + 1:]):
            problems.append(f"call {i}: unexpected roles after the previous answer")
        if c["request"].get("tools") != prev["request"].get("tools"):
            problems.append(f"call {i}: tools changed")
    return problems


def request_for_render(request: dict, extra_messages: list[dict] | None = None, generation_prompt: bool = True) -> dict:
    """The logged request body as vLLM would have received it; optionally with the assistant answer appended and the
    generation prompt off (to render the answer as the template writes a past turn). Only keys vLLM's OpenAI server
    reads for the prompt are needed; sampling keys are irrelevant to the token ids."""
    req = {k: v for k, v in request.items() if k in ("messages", "tools", "tool_choice", "chat_template_kwargs")}
    if extra_messages:
        req["messages"] = list(req["messages"]) + extra_messages
    if not generation_prompt:
        req["add_generation_prompt"] = False
    return req


def completion_text(renderer, request: dict, prompt_text: str, assistant: dict) -> str:
    """The text the model emitted for this call, as the chat template writes that turn into a later prompt: everything
    after the generation prompt up to and including <|im_end|>. The "\\n" the template appends after <|im_end|> belongs
    to the next prompt and is cut."""
    _, full = renderer.render_chat(request_for_render(request, [assistant], generation_prompt=False))
    if not full.startswith(prompt_text):
        raise Dropped("render_not_prefix", "render(messages + answer) does not start with render(messages)")
    text = full[len(prompt_text):]
    if not text.endswith(IM_END + "\n"):
        raise Dropped("render_end", f"turn does not end with <|im_end|>\\n: {text[-40:]!r}")
    return text[:-1]


TOOL_CALL_RE = re.compile(r"<tool_call>")


def bad_arguments(messages: list[dict]) -> str | None:
    """vLLM 0.31 does not refuse a tool call whose `arguments` string is not a JSON object: chat_utils coerces it to {} (with a
    log warning), so the rendered prompt would silently lose the arguments. Such a call cannot be reproduced faithfully:
    -> a description of the first one, else None."""
    for i, m in enumerate(messages):
        for c in m.get("tool_calls") or []:
            a = c["function"]["arguments"]
            if a in (None, ""):
                continue  # vLLM: "arguments is None or empty string, set to {}" (documented behaviour, not a coercion of data)
            if isinstance(a, dict):
                continue
            try:
                ok = isinstance(json.loads(a), dict)
            except (ValueError, TypeError):
                ok = False
            if not ok:
                return f"message {i}, tool call {c['function']['name']!r}: arguments are not a JSON object ({str(a)[:80]!r})"
    return None


def refusal_types() -> tuple[type, ...]:
    """The exceptions that mean "the vLLM server would answer this request with an error" (HTTP 400/422), and nothing else:
    vllm.exceptions.VLLMClientError (VLLMValidationError: vLLM wraps EVERY exception of the chat template, incl. its own
    raise_exception, into it: renderers/hf.py safe_apply_chat_template), the ErrorResponse that render_chat returns
    (-> RenderError) and pydantic's ValidationError of the request body. Anything else is a bug of ours or of the environment
    and must stop the build."""
    from pydantic import ValidationError
    from vllm.exceptions import VLLMClientError
    from vllm_render import RenderError
    return (RenderError, VLLMClientError, ValidationError)


def convert_call(renderer, request: dict, message: dict) -> dict:
    """-> {prompt_ids, completion_ids, completion_text, prompt_text}. Raises Dropped for a call the vLLM server itself would
    refuse (see refusal_types) or whose arguments vLLM would silently rewrite; every other exception propagates (a bug)."""
    assistant = agent_assistant_message(message)
    bad = bad_arguments(list(request["messages"]) + [assistant])
    if bad:
        raise Dropped("unparsable_arguments", bad)
    try:
        prompt_ids, prompt_text = renderer.render_chat(request_for_render(request))
        text = completion_text(renderer, request, prompt_text, assistant)
    except refusal_types() as e:
        raise Dropped("vllm_refusal", f"{type(e).__name__}: {str(e)[:300]}") from e
    return {"prompt_ids": prompt_ids, "prompt_text": prompt_text, "completion_text": text,
            "completion_ids": renderer.encode(text)}


def write_records_gz(path: pathlib.Path, recs: list[dict]) -> None:
    """One JSON line per record, gzip level 3, header mtime 0 and no file name: the bytes depend on the records only, so the same
    trial converted twice gives the same file (gzip.open would stamp the current time into the header)."""
    tmp = path.with_name(path.name + ".tmp")
    nl = chr(10)
    with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=3, mtime=0, filename="") as gz:
        for r in recs:
            gz.write((json.dumps(r, separators=(",", ":")) + nl).encode("utf-8"))
    os.replace(tmp, path)
