"""Logging reverse proxy for an OpenAI-compatible LLM server (vLLM). Dev-only tooling.

Every POST is forwarded unchanged (streaming included) and logged as one JSON line in
<log-dir>/<YYYY-MM-DD>.jsonl: request body, response (JSON, or parsed SSE events plus the
assembled text), status, latency, client address and the optional X-Swemera-Tag header
(e.g. "<job>/<trial>"), which is not forwarded upstream.

With several upstreams (--upstream URL[=weight][@max_ctx][#slots], repeated) it balances trials, not requests:
each <job>/<trial> (the first two parts of the tag) sticks to one upstream, so its prompt prefix stays in that
server's cache; a new trial goes to the upstream with the fewest active trials per unit of weight (use the
server's KV cache size). A trial is active while it has a call in flight or made one in the last
--idle-s seconds, unless it was reported finished (below). Untagged requests go to the first live upstream.
Each log record names its upstream.
Slots: an upstream with #slots holds at most that many active trials (KV for that many long trials). A trial that
needs a place (a new one, one coming back after it went idle, one whose upstream is down) and finds every live
upstream full waits in a FIFO queue inside the proxy until a slot frees; the call is not forwarded meanwhile
(queued_s in the log record, "waiting" in /proxy/stats). Without #slots there is no cap. The cap counts
trials, not calls; a trial that stays on its upstream is never queued, and a capacity migration (below) prefers
an upstream with a free slot but is never blocked by the cap.
Finished trials: POST /proxy/done (header X-Swemera-Tag: <job>/<trial>[/...], or JSON {"trial": "<job>/<trial>"})
frees the trial's slot at once; a later call of that trial counts it as active again. The vclock gated agent
sends it when it ends. Without it a trial keeps its slot for --idle-s after its last call.
Health: --eject-after N consecutive connection errors (refused, reset, disconnected; any HTTP response resets the
count) eject an upstream: new trials avoid it, the call that failed and every later call of a trial pinned to it
is re-pinned to a live upstream (logged to migrations.jsonl with reason upstream_down; the prefix is
re-prefilled there) and, if the call never started, retried transparently (nothing reached the client). A
background probe GETs <url>/v1/models every --health-interval-s on ejected upstreams and re-admits one that
answers 200. While no live upstream is available calls wait like queued ones. Events go to
<log-dir>/upstream_events.jsonl.
Capacity-aware migration: an upstream with @max_ctx (its --max-model-len) only keeps a trial while the trial's
next prompt, estimated from its previous call (prompt + completion tokens, plus the characters added since,
at the trial's own tokens-per-character ratio), stays under --migrate-safety * max_ctx. Past that the trial is
re-pinned (logged to <log-dir>/migrations.jsonl) to the least loaded upstream that still holds it, or the
one with the largest max_ctx, and stays there. The estimate error is tracked (GET /proxy/stats).

Recorder (--record-dir DIR, off by default), for RL rollouts: non-streaming POST /v1/chat/completions with n=1
get logprobs=true, top_logprobs=0 and return_token_ids=true added (the client's own values win), and the
fields they add to the response (prompt_token_ids, choices[].token_ids, choices[].logprobs) are cut out of it
again unless the client asked for them. The cut is made on the response bytes (the values become null, as
vLLM sends them when not requested), so the client's response is byte-identical to an unrecorded one whatever
the server's JSON style. One gzip-JSONL member per call is appended to DIR/<job>/<trial>.jsonl.gz (read with
grpo/records.py): tag, step, times, prompt ids, completion ids and their logprobs, usage (with cached
tokens), the effective sampling (request, else the model's generation_config, else vLLM's default; calls that
differ from the generation_config are flagged), finish reason, upstream, http status, model name (the LoRA
adapter name), checks. Streaming requests pass through unrecorded (counted in /proxy/stats).

Hosted APIs (e.g. --upstream https://openrouter.ai/api): --upstream-auth-file FILE sends "Authorization: Bearer
<file contents>" upstream in place of the client's header (the key stays out of the agent, its env and the logs);
--body-extra-file FILE (a JSON object) is merged into every POST .../chat/completions body, its keys winning (provider
pinning, sampling). The log record holds the body as sent upstream. --retry-429-s S retries a call the upstream
answered with 429 (rate limit; nothing reached the client yet) with backoff 2, 4, ... 30 s for up to S seconds
before passing the 429 on; the record gets "retries_429" and "wait_429_s" (the wait is part of the call's latency).

    python llm_proxy.py --listen 18001 --upstream http://localhost:18000 --log-dir .../llm-logs
Launched in a container by remote/llm-proxy.sh.
"""

import argparse
import asyncio
import datetime
import gzip
import ipaddress
import json
import pathlib
import re
import time
import uuid
from dataclasses import dataclass

from aiohttp import ClientConnectionError, ClientSession, ClientTimeout, TCPConnector, web

HOP_HEADERS = {"host", "content-length", "transfer-encoding", "connection", "keep-alive", "content-encoding"}
TAG_HEADER = "x-swemera-tag"
STEP_RE = re.compile(r"step-(\d+)$")
SAFE_RE = re.compile(r"[^A-Za-z0-9._-]")


def normalize_client_ip(value: str) -> str:
    """Canonicalize one literal IP; mapped IPv6 and IPv4 identify the same peer."""
    if not isinstance(value, str) or value != value.strip() or '%' in value:
        raise ValueError(f'invalid literal client IP: {value!r}')
    try:
        ip = ipaddress.ip_address(value)
    except ValueError as exc:
        raise ValueError(f'invalid literal client IP: {value!r}') from exc
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return str(ip)


def parse_body(raw: bytes, content_type: str):
    text = raw.decode("utf-8", errors="replace")
    if "text/event-stream" in content_type:
        events, content, reasoning = [], [], []
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                continue
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                events.append(data)
                continue
            events.append(event)
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                content.append(delta.get("content") or "")
                reasoning.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
        return {"sse_events": events, "content": "".join(content), "reasoning": "".join(reasoning)}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


@dataclass
class Upstream:
    url: str
    weight: float = 1.0
    max_ctx: int | None = None  # the server's --max-model-len, if the proxy should keep long trials off it
    slots: int | None = None  # most active trials the server's KV cache holds; None = no cap


def parse_upstream(spec: str) -> Upstream:
    """URL[=weight][@max_ctx][#slots]"""
    rest, _, slots = spec.partition("#")
    rest, _, ctx = rest.partition("@")
    url, _, weight = rest.partition("=")
    return Upstream(url.rstrip("/"), float(weight or 1), int(ctx) if ctx else None, int(slots) if slots else None)


def trial_key(tag: str) -> str:
    return "/".join(tag.split("/")[:2])


# --- response surgery: cut the fields the recorder added out of the response bytes -------------------------

_STR = re.compile(rb'"(?:[^"\\]|\\.)*"')
_TOKEN = re.compile(rb'"(?:[^"\\]|\\.)*"|[\[\]{}]')
_SCALAR = re.compile(rb"[^,\]}\s]+")
_WS = re.compile(rb"\s*")


def _ws(raw: bytes, i: int) -> int:
    return _WS.match(raw, i).end()


def _skip_value(raw: bytes, i: int) -> int:
    """Index just past the JSON value that starts at raw[i] (no leading whitespace)."""
    c = raw[i:i + 1]
    if c == b'"':
        return _STR.match(raw, i).end()
    if c in (b"[", b"{"):
        depth = 0
        for m in _TOKEN.finditer(raw, i):
            t = m.group()
            if t in (b"[", b"{"):
                depth += 1
            elif t in (b"]", b"}"):
                depth -= 1
                if depth == 0:
                    return m.end()
        raise ValueError("unterminated JSON value")
    return _SCALAR.match(raw, i).end()


def _members(raw: bytes, i: int):
    """(key, value start, value end) of the object at raw[i] == '{'."""
    i += 1
    while True:
        i = _ws(raw, i)
        c = raw[i:i + 1]
        if c == b"}":
            return
        if c == b",":
            i += 1
            continue
        key_end = _STR.match(raw, i).end()
        key = json.loads(raw[i:key_end])
        i = _ws(raw, key_end)
        if raw[i:i + 1] != b":":
            raise ValueError("expected ':'")
        i = _ws(raw, i + 1)
        end = _skip_value(raw, i)
        yield key, i, end
        i = end


def strip_added_fields(raw: bytes, want_ids: bool, want_logprobs: bool) -> tuple[bytes, int]:
    """Replace prompt_token_ids, choices[].token_ids and choices[].logprobs by null (the ones the client did
    not ask for), touching no other byte. Returns (bytes, number of values replaced)."""
    cuts: list[tuple[int, int]] = []

    def cut(s: int, e: int) -> None:
        if raw[s:e] != b"null":
            cuts.append((s, e))

    start = _ws(raw, 0)
    if raw[start:start + 1] != b"{":
        return raw, 0
    for key, s, e in _members(raw, start):
        if key == "prompt_token_ids" and not want_ids:
            cut(s, e)
        elif key == "choices" and raw[s:s + 1] == b"[":
            j = s + 1
            while True:
                j = _ws(raw, j)
                c = raw[j:j + 1]
                if c == b"]":
                    break
                if c == b",":
                    j += 1
                    continue
                end = _skip_value(raw, j)
                if c == b"{":
                    for ck, cs, ce in _members(raw, j):
                        if (ck == "token_ids" and not want_ids) or (ck == "logprobs" and not want_logprobs):
                            cut(cs, ce)
                j = end
    if not cuts:
        return raw, 0
    out, pos = [], 0
    for s, e in cuts:
        out.append(raw[pos:s])
        out.append(b"null")
        pos = e
    out.append(raw[pos:])
    return b"".join(out), len(cuts)


# --- effective sampling ------------------------------------------------------------------------------------

# vLLM's request-default resolution (ChatCompletionRequest.to_sampling_params): the request's value, else the
# model's generation_config.json value (default --generation-config auto), else vLLM's own default.
VLLM_DEFAULTS = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0,
                 "presence_penalty": 0.0, "frequency_penalty": 0.0}


def _norm(key: str, value):
    if key == "top_k" and value in (None, -1):
        return 0
    return value


def effective_sampling(body: dict, gen_cfg: dict) -> dict:
    eff, source = {}, {}
    for key, default in VLLM_DEFAULTS.items():
        if body.get(key) is not None:
            eff[key], source[key] = body[key], "request"
        elif key in gen_cfg:
            eff[key], source[key] = gen_cfg[key], "generation_config"
        else:
            eff[key], source[key] = default, "vllm_default"
        eff[key] = _norm(key, eff[key])
    eff["max_tokens"] = body.get("max_completion_tokens") or body.get("max_tokens")
    eff["seed"] = body.get("seed")
    eff["source"] = source
    return eff


def sampling_flags(eff: dict, gen_cfg: dict) -> list[str]:
    """Sampling fields on which this call differs from what the server applies to a request that sets none."""
    expected = effective_sampling({}, gen_cfg)
    return [k for k in VLLM_DEFAULTS if abs(float(eff[k]) - float(expected[k])) > 1e-9]


def chars_of(messages: list) -> int:
    """Characters of a conversation that reach the prompt (reasoning counted once: agents send it twice)."""
    n = 0
    for m in messages:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, str):
            n += len(c)
        elif isinstance(c, list):
            n += sum(len(x.get("text") or "") for x in c if isinstance(x, dict))
        r = m.get("reasoning") or m.get("reasoning_content")
        if isinstance(r, str):
            n += len(r)
        for tc in m.get("tool_calls") or []:
            f = (tc or {}).get("function") or {}
            n += len(str(f.get("name") or "")) + len(str(f.get("arguments") or ""))
    return n


def split_tag(tag: str | None) -> tuple[str | None, str | None, str | None, int | None]:
    """(trial key '<job>/<trial>', conversation key, role, step) of '<job>/<trial>[/<role>]/step-N'."""
    if tag is None or tag.count("/") < 1:
        return None, None, None, None
    parts = tag.split("/")
    m = STEP_RE.match(parts[-1])
    step = int(m.group(1)) if m else None
    body = parts[:-1] if m else parts
    role = body[2] if len(body) > 2 else None
    return "/".join(parts[:2]), "/".join(body), role, step


# --- recorder ----------------------------------------------------------------------------------------------

class Recorder:
    def __init__(self, directory: pathlib.Path, gen_cfg: dict, logprobs_mode: str):
        self.dir = directory
        self.gen_cfg = gen_cfg
        self.logprobs_mode = logprobs_mode
        self.proxy_id = uuid.uuid4().hex[:8]
        self.counts: dict[str, int] = {}
        self.stats = {"recorded": 0, "stream_unrecorded": 0, "flagged_sampling": 0, "check_failures": 0,
                      "errors": 0}

    @staticmethod
    def rewrite(chat: dict) -> tuple[bytes, bool, bool]:
        """The upstream request body and whether the client asked for ids / logprobs itself."""
        want_ids, want_lp = bool(chat.get("return_token_ids")), bool(chat.get("logprobs"))
        up = dict(chat)
        up["return_token_ids"] = True
        if not want_lp:
            up["logprobs"] = True
            up["top_logprobs"] = 0
        return json.dumps(up).encode(), want_ids, want_lp

    def path(self, tag: str | None) -> pathlib.Path:
        trial, _, _, _ = split_tag(tag)
        if trial is None:
            return self.dir / "_untagged.jsonl.gz"
        job, name = (SAFE_RE.sub("_", p) for p in trial.split("/"))
        return self.dir / job / f"{name}.jsonl.gz"

    def build(self, tag, chat, started, ended, upstream, status, data: bytes | None, error=None, routing=None) -> dict:
        trial, conv, role, step = split_tag(tag)
        eff = effective_sampling(chat, self.gen_cfg)
        flags = sampling_flags(eff, self.gen_cfg)
        rec = {"v": 1, "tag": tag, "trial": trial, "conversation": conv, "role": role, "step": step,
               "proxy_id": self.proxy_id, "t_start": round(started, 3), "t_end": round(ended, 3),
               "latency_s": round(ended - started, 3), "http_status": status, "upstream": upstream,
               "model": chat.get("model"), "sampling": eff, "sampling_flags": flags,
               "request_keys": sorted(set(chat) - {"messages", "tools"}), "logprobs_mode": self.logprobs_mode,
               "routing": routing or {}}
        if flags:
            self.stats["flagged_sampling"] += 1
        if error or status != 200 or data is None:
            self.stats["errors"] += 1
            rec["error"] = error or (data or b"")[:2000].decode("utf-8", "replace")
            return rec
        resp = json.loads(data)
        choice = (resp.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        prompt_ids, ids = resp.get("prompt_token_ids"), choice.get("token_ids")
        lps = [x.get("logprob") for x in ((choice.get("logprobs") or {}).get("content") or [])]
        usage = resp.get("usage") or {}
        checks = {"ids_present": prompt_ids is not None and ids is not None,
                  "n_completion_ids_eq_usage": ids is not None and len(ids) == usage.get("completion_tokens"),
                  "n_logprobs_eq_ids": ids is not None and len(lps) == len(ids),
                  "n_prompt_ids_eq_usage": prompt_ids is not None and len(prompt_ids) == usage.get("prompt_tokens")}
        if not all(checks.values()):
            self.stats["check_failures"] += 1
        rec.update(served_model=resp.get("model"), response_id=resp.get("id"),
                   finish_reason=choice.get("finish_reason"), stop_reason=choice.get("stop_reason"), usage=usage,
                   prompt_ids=prompt_ids, completion_ids=ids, completion_logprobs=lps, checks=checks,
                   tool_calls=[(c.get("function") or {}).get("name") for c in message.get("tool_calls") or []],
                   content_chars=len(message.get("content") or ""),
                   reasoning_chars=len(message.get("reasoning") or message.get("reasoning_content") or ""))
        return rec

    def write(self, tag: str | None, rec: dict) -> None:
        path = self.path(tag)
        key = str(path)
        rec["call_idx"] = self.counts.get(key, 0)
        self.counts[key] = rec["call_idx"] + 1
        path.parent.mkdir(parents=True, exist_ok=True)
        member = gzip.compress((json.dumps(rec, separators=(",", ":")) + "\n").encode(), compresslevel=3)
        with path.open("ab") as f:  # one gzip member per record: appendable, a torn tail loses one record
            f.write(member)
        self.stats["recorded"] += 1


# --- proxy -------------------------------------------------------------------------------------------------

class Proxy:
    RETRY_S = 0.5  # pause before retrying a call whose connection failed, while the upstream is not yet ejected
    POLL_S = 0.25  # how often a waiting call looks for a free slot or a live upstream

    def __init__(self, upstreams: list[str], log_dir: pathlib.Path, idle_s: float, recorder: Recorder | None = None,
                 migrate_safety: float = 0.85, eject_after: int = 3, health_interval_s: float = 10.0,
                 auth: str | None = None, body_extra: dict | None = None, retry_429_s: float = 0.0,
                 dagger_strict: bool = False, allow_client_ip: list[str] | None = None,
                 no_ambiguous_retries: bool = False, force_close_upstream: bool = False):
        self.allowed_client_ips = None if allow_client_ip is None else frozenset(normalize_client_ip(ip) for ip in allow_client_ip)
        if self.allowed_client_ips is not None and not self.allowed_client_ips:
            raise ValueError("client IP allowlist must not be empty")
        self.upstreams = [parse_upstream(u) for u in upstreams]
        self.retry_429_s = retry_429_s
        self.dagger_strict = dagger_strict
        self.no_ambiguous_retries = no_ambiguous_retries
        self.force_close_upstream = force_close_upstream
        if no_ambiguous_retries and retry_429_s:
            raise ValueError("no ambiguous retries mode requires no 429 retries")
        if dagger_strict and (len(upstreams) != 1 or retry_429_s):
            raise ValueError('DAgger strict mode requires one upstream and no 429 retries')
        self.auth = auth  # upstream API key; replaces the client's Authorization header
        self.body_extra = body_extra or {}  # merged into chat-completion bodies, its keys winning
        self.log_dir = log_dir
        self.idle_s = idle_s
        self.recorder = recorder
        self.migrate_safety = migrate_safety
        self.eject_after = eject_after
        self.health_interval_s = health_interval_s
        self.session: ClientSession | None = None
        self.route: dict[str, str] = {}  # trial key -> upstream url
        self.in_flight: dict[str, int] = {}  # trial key -> calls in flight
        self.last_seen: dict[str, float] = {}  # trial key -> time of the last call's start or end
        self.done: set[str] = set()  # trials reported finished (POST /proxy/done): no longer active
        self.waiting: list[str] = []  # trial keys waiting for a slot or a live upstream, FIFO
        self.queue_waits: list[float] = []  # seconds each queued call waited
        self.health = {u.url: {"down": False, "fails": 0, "ejections": 0, "since": None, "last_error": None}
                       for u in self.upstreams}
        self.probe_task: asyncio.Task | None = None
        self.conv: dict[str, dict] = {}  # conversation key -> state for the prompt-size estimate
        self.migrations: list[dict] = []
        self.estimate_errors: list[int] = []  # estimated - actual prompt tokens
        self.needs_estimate = any(u.max_ctx for u in self.upstreams) and len(self.upstreams) > 1

    # -- routing --

    def is_active(self, key: str, now: float) -> bool:
        return self.in_flight.get(key, 0) > 0 or (key not in self.done and now - self.last_seen.get(key, 0) < self.idle_s)

    def loads(self, now: float) -> tuple[dict[str, int], dict[str, int]]:
        load = {u.url: 0 for u in self.upstreams}
        calls = {u.url: 0 for u in self.upstreams}
        for k, url in self.route.items():
            if self.is_active(k, now):
                load[url] += 1
            calls[url] += self.in_flight.get(k, 0)
        return load, calls

    def holds(self, u: Upstream, est: int | None) -> bool:
        return est is None or u.max_ctx is None or est <= self.migrate_safety * u.max_ctx

    def alive(self, u: Upstream) -> bool:
        return not self.health[u.url]["down"]

    @staticmethod
    def free(u: Upstream, load: dict[str, int]) -> bool:
        return u.slots is None or load[u.url] < u.slots

    @staticmethod
    def least_loaded(candidates: list[Upstream], load: dict[str, int], calls: dict[str, int]) -> Upstream:
        # least loaded per unit of weight; ties go to the server with fewer calls in flight (a trial
        # that just finished still counts as active for idle_s, and Harbor starts its successor at
        # once, so without this every such tie went to the first upstream), then the bigger server
        return min(candidates, key=lambda u: (load[u.url] / u.weight, calls[u.url] / u.weight, -u.weight))

    def log_migration(self, event: dict) -> None:
        self.migrations.append(event)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with (self.log_dir / "migrations.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    def pick(self, tag: str | None, est: int | None = None) -> tuple[str, str | None] | None:
        """(upstream url, url the trial was moved from or None), or None when the call has to wait: every live
        upstream that could take the trial is full (#slots), or none is alive."""
        if tag is None or tag.count("/") < 1:
            live = [u for u in self.upstreams if self.alive(u)]
            return (live[0].url, None) if live else None
        key = trial_key(tag)
        by_url = {u.url: u for u in self.upstreams}
        now = time.time()
        load, calls = self.loads(now)
        current = by_url.get(self.route.get(key))
        if current is not None and self.alive(current) and self.is_active(key, now):
            if self.holds(current, est):
                return current.url, None
            # capacity migration: prefer an upstream with a free slot, but the cap never blocks it
            live = [u for u in self.upstreams if self.alive(u)]
            eligible = [u for u in live if self.holds(u, est)]
            if eligible:
                target = self.least_loaded([u for u in eligible if self.free(u, load)] or eligible, load, calls)
            else:  # nothing holds it: the server with the most context (the call may still fit or fail there)
                target = max(live, key=lambda u: float("inf") if u.max_ctx is None else u.max_ctx)
            if target.url == current.url:
                return current.url, None
            self.route[key] = target.url
            self.log_migration({"time": datetime.datetime.now().isoformat(timespec="seconds"), "trial": key,
                                "from": current.url, "to": target.url, "est_prompt": est,
                                "from_max_ctx": current.max_ctx, "to_max_ctx": target.max_ctx,
                                "safety": self.migrate_safety, "tag": tag, "reason": "capacity"})
            return target.url, current.url
        # the trial needs a place: it is new, came back after going idle or finished, or its upstream is down
        live = [u for u in self.upstreams if self.alive(u)]
        if not live:
            return None
        holders = [u for u in live if self.holds(u, est)]
        reason = "upstream_down" if current is not None and not self.alive(current) else "slot"
        if not holders:  # nothing holds it: the server with the most context, cap or not (as for an active trial)
            target = max(live, key=lambda u: float("inf") if u.max_ctx is None else u.max_ctx)
            reason = "capacity"
        else:
            if self.waiting and self.waiting[0] != key:
                return None  # FIFO: whoever has waited longest goes first
            candidates = [u for u in holders if self.free(u, load)]
            if not candidates:
                return None
            if current is not None and current in candidates:  # stays on its server (prefix cache) if there is room
                target = current
            else:
                target = self.least_loaded(candidates, load, calls)
        if key in self.waiting:
            self.waiting.remove(key)
        self.route[key] = target.url
        if current is None or target.url == current.url:
            return target.url, None
        self.log_migration({"time": datetime.datetime.now().isoformat(timespec="seconds"), "trial": key,
                            "from": current.url, "to": target.url, "est_prompt": est,
                            "from_max_ctx": current.max_ctx, "to_max_ctx": target.max_ctx,
                            "safety": self.migrate_safety, "tag": tag, "reason": reason})
        return target.url, current.url

    async def admit(self, tag: str | None, est: int | None = None) -> tuple[str, str | None]:
        """pick(), waiting (FIFO, polling) while the trial has no place. Cancelled with the client's call."""
        result = self.pick(tag, est)
        if result is not None:
            return result
        key = trial_key(tag) if tag and tag.count("/") >= 1 else None
        t0 = time.time()
        try:
            while True:
                if key is not None and key not in self.waiting:
                    self.waiting.append(key)
                await asyncio.sleep(self.POLL_S)
                result = self.pick(tag, est)
                if result is not None:
                    self.queue_waits.append(round(time.time() - t0, 3))
                    del self.queue_waits[:-5000]
                    return result
        finally:
            if key is not None and key in self.waiting:
                self.waiting.remove(key)

    def track(self, tag: str | None, delta: int) -> None:
        if tag is None or tag.count("/") < 1:
            return
        key = trial_key(tag)
        self.in_flight[key] = self.in_flight.get(key, 0) + delta
        self.last_seen[key] = time.time()
        if delta > 0:
            self.done.discard(key)

    def mark_done(self, tag: str) -> dict:
        key = trial_key(tag)
        was_active = self.is_active(key, time.time())
        self.done.add(key)
        return {"ok": True, "trial": key, "was_active": was_active, "routed_to": self.route.get(key)}

    # -- health --

    def upstream_event(self, kind: str, url: str, **extra) -> None:
        event = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "event": kind, "upstream": url, **extra}
        print(json.dumps(event), flush=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with (self.log_dir / "upstream_events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    def note_ok(self, url: str) -> None:
        self.health[url]["fails"] = 0

    def note_failure(self, url: str, error: BaseException) -> bool:
        """Count a connection error; True when the upstream is (now) ejected."""
        h = self.health[url]
        h["fails"] += 1
        h["last_error"] = repr(error)[:300]
        if not h["down"] and h["fails"] >= self.eject_after:
            h.update(down=True, since=time.time())
            h["ejections"] += 1
            self.upstream_event("ejected", url, consecutive_errors=h["fails"], last_error=h["last_error"])
        return h["down"]

    def readmit(self, url: str) -> None:
        h = self.health[url]
        if h["down"]:
            self.upstream_event("readmitted", url, down_s=round(time.time() - (h["since"] or time.time()), 1))
        h.update(down=False, fails=0, since=None)

    async def probe_once(self) -> None:
        for u in self.upstreams:
            if not self.health[u.url]["down"]:
                continue
            try:
                async with self.session.get(u.url + "/v1/models", timeout=ClientTimeout(total=5)) as r:
                    await r.read()
                    ok = r.status == 200
            except Exception:  # still down
                ok = False
            if ok:
                self.readmit(u.url)

    async def probe_loop(self) -> None:
        while True:
            await asyncio.sleep(self.health_interval_s)
            try:
                await self.probe_once()
            except Exception as e:  # the probe must outlive any surprise
                print(f"health probe failed: {e!r}", flush=True)

    async def connect(self, method: str, path_qs: str, data: bytes, headers: dict, tag: str | None,
                      est: int | None, url: str, record: dict | None = None):
        """Open the upstream response (headers received). A connection error counts against the upstream; the
        call is retried there until it is ejected (--eject-after errors), then re-pinned to a live upstream
        (waiting for one if needed): nothing has reached the client yet. A 429 is retried for --retry-429-s
        (counted in record). Returns (response, upstream url)."""
        t0, n429 = time.time(), 0
        while True:
            try:
                resp = await self.session.request(method, url + path_qs, data=data, headers=headers)
            except ClientConnectionError as e:
                if self.dagger_strict or self.no_ambiguous_retries:
                    raise
                if not self.note_failure(url, e):
                    await asyncio.sleep(self.RETRY_S)
                    continue
                url, _ = await self.admit(tag, est)
                continue
            self.note_ok(url)
            if resp.status == 429 and time.time() - t0 < self.retry_429_s:
                resp.release()
                n429 += 1
                await asyncio.sleep(min(30.0, 2.0 ** n429))
                continue
            if n429 and record is not None:
                record["retries_429"], record["wait_429_s"] = n429, round(time.time() - t0, 1)
            return resp, url

    # -- prompt-size estimate --

    def estimate(self, conv_key: str | None, chat: dict | None) -> int | None:
        """Prompt tokens of the coming call of this conversation, from its previous call; None for the first."""
        if conv_key is None or not chat:
            return None
        st = self.conv.get(conv_key)
        messages = chat.get("messages") or []
        if st is None:
            return None
        now_chars = chars_of(messages)
        n_prev = st["n_messages"]
        if len(messages) <= n_prev:  # history changed: fall back to the conversation's own ratio
            return int(now_chars * st["ratio"])
        reply = chars_of(next(([m] for m in messages[n_prev:] if m.get("role") == "assistant"), []))
        added = max(0, now_chars - st["chars"] - reply)
        return st["total"] + int(added * st["ratio"])

    def observe(self, conv_key: str | None, chat: dict | None, est: int | None, response) -> None:
        if conv_key is None or not chat or not isinstance(response, dict):
            return
        usage = response.get("usage") or {}
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if not isinstance(prompt, int) or not isinstance(completion, int):
            return
        chars = chars_of(chat.get("messages") or [])
        tools = len(json.dumps(chat["tools"])) if chat.get("tools") else 0
        if est is not None:
            self.estimate_errors.append(est - prompt)
            del self.estimate_errors[:-20000]
        self.conv[conv_key] = {"n_messages": len(chat.get("messages") or []), "chars": chars, "total": prompt + completion,
                               "ratio": prompt / max(1, chars + tools)}

    def stats(self) -> dict:
        now = time.time()
        load, calls = self.loads(now)
        err = sorted(self.estimate_errors)
        n = len(err)
        errors = {"n": n} if not n else {
            "n": n, "mean": round(sum(err) / n, 1), "mean_abs": round(sum(abs(e) for e in err) / n, 1),
            "p5": err[int(0.05 * (n - 1))], "p50": err[n // 2], "p95": err[int(0.95 * (n - 1))],
            "min": err[0], "max": err[-1]}
        waits = sorted(self.queue_waits)
        queue = {"n": len(waits)} if not waits else {
            "n": len(waits), "mean_s": round(sum(waits) / len(waits), 2), "max_s": waits[-1]}
        return {"dagger_strict": self.dagger_strict, "upstreams": [{"url": u.url, "weight": u.weight, "max_ctx": u.max_ctx, "slots": u.slots,
                               "active_trials": load[u.url], "calls_in_flight": calls[u.url],
                               "down": self.health[u.url]["down"], "consecutive_errors": self.health[u.url]["fails"],
                               "ejections": self.health[u.url]["ejections"]} for u in self.upstreams],
                "waiting": len(self.waiting), "queue_wait": queue, "trials_done": len(self.done),
                "trials_routed": len(self.route), "migrations": len(self.migrations),
                "last_migrations": self.migrations[-20:], "estimate_error_tokens": errors,
                "recorder": self.recorder.stats if self.recorder else None}

    # -- plumbing --

    async def start(self, app):
        connector = TCPConnector(force_close=True) if self.force_close_upstream else None
        self.session = ClientSession(timeout=ClientTimeout(total=None, sock_read=7200), auto_decompress=True,
                                     connector=connector)
        self.probe_task = asyncio.ensure_future(self.probe_loop())

    async def stop(self, app):
        if self.probe_task:
            self.probe_task.cancel()
        await self.session.close()

    def log(self, record: dict) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / f"{datetime.date.today().isoformat()}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def repinned(self, record: dict, routing: dict, upstream_url: str, moved_from: str | None) -> None:
        """connect() may have moved the call to another upstream: say so in the log record and in the routing dict
        the recorder stores (same keys as before)."""
        if upstream_url != record["upstream"]:
            record["retried_from"] = record["upstream"]
            routing["migrated_from"] = moved_from or record["upstream"]
            record["upstream"] = upstream_url

    async def handle_done(self, request: web.Request) -> web.Response:
        """POST /proxy/done: the trial (X-Swemera-Tag header, or JSON {"trial": ...}) is finished, free its slot."""
        tag = request.headers.get(TAG_HEADER)
        if not tag:
            try:
                body = await request.json()
                tag = (body.get("trial") or body.get("tag")) if isinstance(body, dict) else None
            except ValueError:
                tag = None
        if not tag or tag.count("/") < 1:
            return web.json_response({"ok": False, "error": "need X-Swemera-Tag or JSON {\"trial\": \"<job>/<trial>\"}"},
                                     status=400)
        return web.json_response(self.mark_done(tag))

    async def handle(self, request: web.Request) -> web.StreamResponse:
        if request.method == "GET" and request.rel_url.path == "/proxy/stats":
            return web.json_response(self.stats())
        if request.method == "POST" and request.rel_url.path == "/proxy/done":
            return await self.handle_done(request)
        body = await request.read()
        headers = {k: v for k, v in request.headers.items()
                   if k.lower() not in HOP_HEADERS and k.lower() != TAG_HEADER
                   and not (self.auth and k.lower() == "authorization")}
        if self.auth:
            headers["Authorization"] = f"Bearer {self.auth}"
        started = time.time()
        tag = request.headers.get(TAG_HEADER)
        _, conv_key, _, _ = split_tag(tag)
        chat = None
        is_chat = request.method == "POST" and request.rel_url.path.rstrip("/").endswith("/chat/completions")
        if is_chat and self.body_extra:
            try:
                parsed = json.loads(body)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                body = json.dumps({**parsed, **self.body_extra}).encode()
        if is_chat and (self.recorder or self.needs_estimate or self.body_extra):
            try:
                chat = json.loads(body)
            except ValueError:
                chat = None
            if not isinstance(chat, dict):
                chat = None
        est = self.estimate(conv_key, chat) if self.needs_estimate else None
        arrived = time.time()
        upstream_url, moved_from = await self.admit(tag, est)  # waits while every upstream is full or down
        queued_s = time.time() - arrived
        if queued_s >= self.POLL_S:  # the clock of the call starts when it leaves the queue
            started = time.time()
        recording = bool(self.recorder and chat is not None and not chat.get("stream") and (chat.get("n") or 1) == 1)
        if self.recorder and chat is not None and not recording:
            self.recorder.stats["stream_unrecorded"] += 1
        record = {
            "id": uuid.uuid4().hex[:16],
            "tag": tag,
            "upstream": upstream_url,
            "client": request.remote,
            "method": request.method,
            "path": request.rel_url.path_qs,
            "started": datetime.datetime.fromtimestamp(started).isoformat(timespec="milliseconds"),
        }
        if moved_from:
            record["migrated_from"] = moved_from
        if queued_s >= self.POLL_S:
            record["queued_s"] = round(queued_s, 3)
        routing = {"est_prompt": est, "migrated_from": moved_from}
        chunks: list[bytes] = []
        response = None
        content_type = ""
        recorded = False
        want_ids = want_lp = False
        self.track(tag, +1)
        try:
            if recording:
                up_body, want_ids, want_lp = self.recorder.rewrite(chat)
                resp, upstream_url = await self.connect(request.method, request.rel_url.path_qs, up_body, headers,
                                                        tag, est, upstream_url, record)
                self.repinned(record, routing, upstream_url, moved_from)
                async with resp as upstream:
                    data = await upstream.read()
                    record["status"] = upstream.status
                    content_type = upstream.headers.get("content-type", "")
                    out_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in HOP_HEADERS}
                out, rec = data, None
                try:
                    if record["status"] == 200:
                        out, _ = strip_added_fields(data, want_ids, want_lp)
                    rec = self.recorder.build(tag, chat, started, time.time(), upstream_url, record["status"], data,
                                              routing=routing)
                except Exception as e:  # never lose the client's response over a recording problem
                    record["recorder_error"] = repr(e)
                    self.recorder.stats["errors"] += 1
                if rec is not None:
                    prompt = (rec.get("usage") or {}).get("prompt_tokens")
                    if est is not None and prompt:
                        routing["err"] = est - prompt
                    await asyncio.shield(asyncio.to_thread(self.recorder.write, tag, rec))
                    recorded = True
                chunks.append(out)
                return web.Response(body=out, status=record["status"], headers=out_headers)
            resp, upstream_url = await self.connect(request.method, request.rel_url.path_qs, body, headers,
                                                    tag, est, upstream_url, record)
            self.repinned(record, routing, upstream_url, moved_from)
            async with resp as upstream:
                record["status"] = upstream.status
                response = web.StreamResponse(
                    status=upstream.status,
                    headers={k: v for k, v in upstream.headers.items() if k.lower() not in HOP_HEADERS})
                await response.prepare(request)
                content_type = upstream.headers.get("content-type", "")
                async for chunk in upstream.content.iter_any():
                    chunks.append(chunk)
                    await response.write(chunk)
                await response.write_eof()
            return response
        except asyncio.CancelledError:  # client disconnected: leaving the block closes the upstream connection, so vLLM aborts the request
            record["error"] = "client disconnected"
            raise
        except Exception as e:  # upstream down or client went away: still log what we have
            record["error"] = repr(e)
            if isinstance(e, ClientConnectionError):  # the connection broke after it was made
                self.note_failure(upstream_url, e)
            if response is None:
                record.setdefault("status", 502)
                return web.json_response({"error": f"llm_proxy: {e!r}"}, status=502)
            return response
        finally:
            self.track(tag, -1)
            if recording and not recorded and self.recorder:  # a stub, so the trainer sees calls that left no ids
                try:
                    self.recorder.write(tag, self.recorder.build(tag, chat, started, time.time(), upstream_url,
                                                                 record.get("status", 0), None,
                                                                 error=record.get("error") or "no response",
                                                                 routing=routing))
                except Exception as e:
                    record["recorder_error"] = repr(e)
            if request.method == "POST":
                record["latency_s"] = round(time.time() - started, 3)
                record["request"] = chat if chat is not None else parse_body(body, "application/json")
                record["response"] = parse_body(b"".join(chunks), content_type)
                self.observe(conv_key, chat, est, record["response"])
                self.log(record)


def make_app(proxy: Proxy) -> web.Application:
    @web.middleware
    async def restrict_peer(request, handler):
        if proxy.allowed_client_ips is not None:
            transport = request.transport
            peer = transport.get_extra_info('peername') if transport is not None else None
            try:
                address = normalize_client_ip(peer[0]) if isinstance(peer, tuple) and peer else None
            except ValueError:
                address = None
            if address not in proxy.allowed_client_ips:
                return web.json_response({'error': 'forbidden'}, status=403)
        return await handler(request)

    app = web.Application(client_max_size=256 * 1024 * 1024, middlewares=[restrict_peer])
    app.on_startup.append(proxy.start)
    app.on_cleanup.append(proxy.stop)
    app.router.add_route("*", "/{tail:.*}", proxy.handle)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--listen", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--upstream", action="append", required=True,
                        help="URL[=weight][@max_ctx][#slots], repeatable")
    parser.add_argument("--log-dir", type=pathlib.Path, required=True)
    parser.add_argument("--idle-s", type=float, default=400,
                        help="a trial with no call for this long no longer counts as active: just over the agents' "
                             "300 s bash timeout, so a trial that moved on to verification frees its slot soon")
    parser.add_argument("--eject-after", type=int, default=3,
                        help="consecutive connection errors that eject an upstream (one reset connection must not)")
    parser.add_argument("--health-interval-s", type=float, default=10.0,
                        help="how often an ejected upstream is probed with GET /v1/models for re-admission")
    parser.add_argument("--migrate-safety", type=float, default=0.85,
                        help="move a trial off an upstream whose @max_ctx it would pass this fraction of "
                             "(invented margin for the estimate error and the completion to come)")
    parser.add_argument("--record-dir", type=pathlib.Path, default=None,
                        help="record every non-streaming chat call (token ids, logprobs) here; off by default")
    parser.add_argument("--generation-config", type=pathlib.Path, default=None,
                        help="the served model's generation_config.json: defaults for effective sampling")
    parser.add_argument("--logprobs-mode", default="processed_logprobs",
                        help="the replicas' --logprobs-mode, stored in each record")
    parser.add_argument("--upstream-auth-file", type=pathlib.Path, default=None,
                        help="file holding an API key, sent upstream as 'Authorization: Bearer <key>'")
    parser.add_argument("--body-extra-file", type=pathlib.Path, default=None,
                        help="JSON object merged into every chat-completion body (its keys win)")
    parser.add_argument("--retry-429-s", type=float, default=0.0,
                        help="retry upstream 429s with backoff for this many seconds per call (0 = pass them on)")
    parser.add_argument("--no-ambiguous-retries", action="store_true",
                        help="do not retry a failed upstream connection; use with agent strict evaluation mode")
    parser.add_argument("--force-close-upstream", action="store_true",
                        help="open a fresh upstream connection for each request")
    parser.add_argument("--dagger-strict", action="store_true", help="single upstream; never retry ambiguous requests")
    def literal_ip(value):
        try:
            return normalize_client_ip(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc
    parser.add_argument("--allow-client-ip", action="append", type=literal_ip, default=None,
                        help="repeatable literal socket peer IP allowlist; X-Forwarded-For is ignored")
    args = parser.parse_args()
    auth = args.upstream_auth_file.read_text().strip() if args.upstream_auth_file else None
    body_extra = json.loads(args.body_extra_file.read_text()) if args.body_extra_file else None
    if body_extra is not None and not isinstance(body_extra, dict):
        parser.error("--body-extra-file must hold a JSON object")
    if body_extra:
        print(f"merging into chat bodies: {json.dumps(body_extra)}", flush=True)

    recorder = None
    if args.record_dir:
        gen_cfg = {}
        if args.generation_config:
            raw = json.loads(args.generation_config.read_text())
            gen_cfg = {k: raw[k] for k in VLLM_DEFAULTS if raw.get(k) is not None}
        recorder = Recorder(args.record_dir, gen_cfg, args.logprobs_mode)
        print(f"recording to {args.record_dir}; generation_config defaults {gen_cfg}", flush=True)
    app = make_app(Proxy(args.upstream, args.log_dir, args.idle_s, recorder, args.migrate_safety, args.eject_after,
                         args.health_interval_s, auth, body_extra, args.retry_429_s, args.dagger_strict, args.allow_client_ip, args.no_ambiguous_retries, args.force_close_upstream))
    # handler_cancellation: aiohttp >= 3.9 otherwise keeps a handler running after its client has gone,
    # so a call the agent timed out on would keep generating in vLLM next to the agent's retry.
    web.run_app(app, host=args.host, port=args.listen, access_log=None, handler_cancellation=True)


if __name__ == "__main__":
    main()
