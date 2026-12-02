#!/usr/bin/env python3
"""Stage 7 of the SWE-MERA replica: LLM-judge scoring of emitted tasks (paper arXiv 2507.11059, Appendix D).

    judge.py score    --endpoint http://host:port/v1 --model NAME [--workers 4] [--limit N]   score every unjudged task
    judge.py decide   [--apply] [--freeze]                                                   quartile filter + difficulty
    judge.py report   [--freeze]                                                             per-language quartile report

``score`` allows at most 4 workers unless env JUDGE_MAX_WORKERS says otherwise (then pass --workers too).
``--freeze``: do not recompute the quantile thresholds over all judged tasks; use the ``judge.thresholds`` dict stored in the
latest registry rows of the already decided tasks (all must agree, else exit 1), so adding newly scored tasks cannot flip
decisions of old ones.  ``decide --freeze`` refuses (exit 1, nothing applied) if any already decided task would change.

The prompt is the paper's verbatim (Appendix D); the response is the paper's JSON (score 1-10, confidence 0-1,
reasoning for task_correctness / test_correctness / complexity / test_completeness).  The endpoint is any
OpenAI-compatible chat server (Qwen3.8-27B on vLLM here, Qwen3-32B in the paper) and is passed on the command line.

Scores go to datagen/judge/scores.jsonl (append-only, one row per scoring call).  ``decide`` drops tasks in the bottom
quartile of task_correctness, test_correctness or test_completeness, computed globally over all judged tasks (and
reported per language), and sets difficulty_score = complexity / 10 (easy < 0.3, medium < 0.7, else hard) in
tasks/<id>/task.toml.  Registry rows are append-only: ``decide --apply`` appends a new row per changed task; the latest
row per task_id wins (see README-build.md).

Deviations from the paper: sampling settings are not given there, we use temperature 0 and thinking off; "bottom
quartile" with integer scores is the nearest-rank 25th percentile value t and a task is dropped when score < t
(ties at t are kept, so slightly fewer than 25% are dropped per criterion); the same task is scored once.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jsonl  # noqa: E402

ROOT = Path(os.environ.get("DG_ROOT", str(Path(__file__).resolve().parent.parent)))
DG = ROOT / "datagen"
TASKS = DG / "tasks"
REGISTRY = TASKS / "REGISTRY.jsonl"
SCORES = DG / "judge" / "scores.jsonl"
CRITERIA = ("task_correctness", "test_correctness", "complexity", "test_completeness")
FILTERED = ("task_correctness", "test_correctness", "test_completeness")

PROMPT = """Conduct a comprehensive evaluation of the programming task solution
based on four criteria.
TASK:
{problem_statement}
SOLUTION:
{patch}
TESTS:
{test_patch}
Evaluate based on the following criteria:
1. TASK CORRECTNESS: Does the solution (patch) correctly solve the described problem?
2. TEST CORRECTNESS: Do the tests cover the problem from the task description?
3. COMPLEXITY: What is the complexity of solving this task?
4. TEST COMPLETENESS: Do the tests cover corner cases from the problem description?
Respond in JSON format:
{{
    "task_correctness": {{
        "score": <a score from 1 to 10>,
        "confidence": <a confidence score from 0.0 to 1.0>,
        "reasoning": "<explanation>"
    }},
    "test_correctness": {{
        "score": <a score from 1 to 10>,
        "confidence": <a confidence score from 0.0 to 1.0>,
        "reasoning": "<explanation>"
    }},
    "complexity": {{
        "score": <a score from 1 to 10>,
        "confidence": <a confidence score from 0.0 to 1.0>,
        "reasoning": "<explanation>"
    }},
    "test_completeness": {{
        "score": <a score from 1 to 10>,
        "confidence": <a confidence score from 0.0 to 1.0>,
        "reasoning": "<explanation>"
    }}
}}"""

MAX_CHARS = 60000  # per section; keeps requests inside a 32k-token window


def problem_statement(task_dir: Path) -> str:
    s = (task_dir / "instruction.md").read_text(encoding="utf-8")
    a = s.index("<issue_description>\n") + len("<issue_description>\n")
    return s[a:s.index("</issue_description>")].strip()


def build_prompt(task_dir: Path) -> str:
    cut = lambda t: t if len(t) <= MAX_CHARS else t[:MAX_CHARS] + "\n[... truncated ...]\n"
    return PROMPT.format(problem_statement=cut(problem_statement(task_dir)),
                         patch=cut((task_dir / "solution" / "fix.patch").read_text(encoding="utf-8", errors="replace")),
                         test_patch=cut((task_dir / "tests" / "test.patch").read_text(encoding="utf-8", errors="replace")))


def parse_response(text: str, info: dict | None = None) -> dict:
    """-> {criterion: {"score": int, "confidence": float, "reasoning": str}}; raises ValueError.  `info` gets repaired_json=True
    when missing closing braces had to be appended."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    if m:
        text = m.group(1)
    else:
        a, b = text.find("{"), text.rfind("}")
        if a < 0 or b < a:
            raise ValueError("no JSON object")
        text = text[a:b + 1]
    try:
        d = json.loads(text)
    except ValueError:
        # the model sometimes forgets the closing brace of the outer object (php-00009, typescript-00002: the same answer at
        # temperature 0 on every attempt, so the task was never scored).  Append the missing closers; all four criteria must
        # still be present and valid below.
        d = None
        for tail in ("}", "}}"):
            try:
                d = json.loads(text + tail)
                break
            except ValueError:
                pass
        if d is None:
            raise
        if info is not None:
            info["repaired_json"] = True
    out = {}
    for c in CRITERIA:
        e = d[c]
        sc = int(round(float(e["score"])))
        if not 1 <= sc <= 10:
            raise ValueError(f"{c} score {sc} out of range")
        conf = float(e.get("confidence", 0.0))
        out[c] = {"score": sc, "confidence": min(max(conf, 0.0), 1.0), "reasoning": str(e.get("reasoning", ""))[:2000]}
    return out


SETTINGS = {"temperature": 0, "max_tokens": 4096, "chat_template_kwargs": {"enable_thinking": False}}
def max_workers() -> int:
    """Default 4 (coordinator instruction 2026-10-31: the judge shared the rollout agent's the host server); env JUDGE_MAX_WORKERS
    raises it for a dedicated judge server."""
    raw = os.environ.get("JUDGE_MAX_WORKERS", "4")
    try:
        n = int(raw)
    except ValueError:
        sys.exit(f"JUDGE_MAX_WORKERS={raw!r} is not an integer")
    if n < 1:
        sys.exit(f"JUDGE_MAX_WORKERS={raw!r} must be at least 1")
    return n


def __getattr__(name):    # judge.MAX_WORKERS: read (and validated) when asked for, not when the module is imported
    if name == "MAX_WORKERS":
        return max_workers()
    raise AttributeError(name)


def chat(endpoint: str, model: str, prompt: str, api_key: str = "EMPTY", timeout: int = 900) -> tuple[str, dict]:
    """Returns (content, meta); meta holds the model id the server reports and token usage."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], **SETTINGS}
    req = urllib.request.Request(endpoint.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        j = json.loads(r.read())
    msg = j["choices"][0]["message"]
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    return (msg["content"] or ""), {"served_model": j.get("model"), "usage": j.get("usage"), "reasoning_chars": len(reasoning)}


def append(path: Path, obj: dict):
    jsonl.append(path, obj)


def latest_registry() -> dict:
    return {r["task_id"]: r for r in jsonl.read(REGISTRY)}


def read_scores() -> dict:
    return {r["task_id"]: r for r in jsonl.read(SCORES) if r.get("scores")}


DOWN_MARK = DG / "judge" / "ENDPOINT_DOWN"
POLL_S = int(os.environ.get("JUDGE_POLL_S", "60"))
_down_lock = threading.Lock()
_waiting = [0]


def endpoint_ok(endpoint: str, model: str, api_key: str = "EMPTY", timeout: int = 15) -> bool:
    """True when GET /models answers and lists `model`."""
    try:
        req = urllib.request.Request(endpoint.rstrip("/") + "/models", headers={"Authorization": "Bearer " + api_key})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return model in [m.get("id") for m in json.loads(r.read()).get("data", [])]
    except Exception:  # noqa: BLE001
        return False


def wait_for_endpoint(endpoint: str, model: str, api_key: str = "EMPTY", poll: float | None = None):
    """Blocks until `model` is listed again (the GRPO loop takes the servers down for training and brings them back with a new
    adapter, 1.5-2.5 h).  datagen/judge/ENDPOINT_DOWN is a status marker while any thread waits; the last waiter removes it."""
    with _down_lock:
        _waiting[0] += 1
        if not DOWN_MARK.exists():
            DOWN_MARK.parent.mkdir(parents=True, exist_ok=True)
            DOWN_MARK.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    try:
        while not endpoint_ok(endpoint, model, api_key):
            time.sleep(poll or POLL_S)
    finally:
        with _down_lock:
            _waiting[0] -= 1
            if _waiting[0] == 0:
                DOWN_MARK.unlink(missing_ok=True)


def score_one(tid: str, endpoint: str, model: str, api_key: str, retries: int = 2):
    """A call that fails while the endpoint is down (connection error, timeout, 5xx, `model` not listed) is retried after the
    endpoint is back and is not counted as an attempt; only failures with the endpoint up (unparseable answer, 4xx) are."""
    d = TASKS / tid
    prompt = build_prompt(d)
    err = None
    base = {"task_id": tid, "model": model, "endpoint": endpoint, "settings": SETTINGS}
    attempts = 0
    while attempts <= retries:
        try:
            text, meta = chat(endpoint, model, prompt, api_key)
            info = {}
            sc = parse_response(text, info)
            append(SCORES, {**base, "scores": sc, **meta, **info, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            return tid, True
        except Exception as e:  # noqa: BLE001
            if not endpoint_ok(endpoint, model, api_key):
                print(time.strftime("%FT%TZ", time.gmtime()), f"endpoint down while scoring {tid} ({repr(e)[:100]}): waiting", flush=True)
                wait_for_endpoint(endpoint, model, api_key)
                print(time.strftime("%FT%TZ", time.gmtime()), f"endpoint back, retrying {tid}", flush=True)
                continue
            err = repr(e)[:200]
            attempts += 1
    append(SCORES, {**base, "scores": None, "error": err, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    return tid, False


def nearest_rank_q25(vals: list[int]) -> int:
    s = sorted(vals)
    return s[int(0.25 * len(s))] if s else 0


def difficulty(complexity: int) -> tuple[str, float]:
    score = round(complexity / 10, 4)
    return ("easy" if score < 0.3 else "medium" if score < 0.7 else "hard"), score


JUDGEABLE = ("validated", "judge_failed")


def frozen_thresholds(rows: dict) -> dict:
    """The one ``judge.thresholds`` dict stored in the latest rows of JUDGEABLE tasks; SystemExit(1) if none or they disagree."""
    found = {}
    for r in rows.values():
        thr = (r.get("judge") or {}).get("thresholds")
        if r.get("status") in JUDGEABLE and thr:
            e = found.setdefault(json.dumps(thr, sort_keys=True), [thr, 0])
            e[1] += 1
    if not found:
        sys.exit("--freeze: no latest registry row of a validated/judge_failed task carries judge.thresholds")
    if len(found) > 1:
        for thr, n in found.values():
            print(f"stored thresholds {thr}: {n} rows", file=sys.stderr)
        sys.exit("--freeze: stored thresholds disagree")
    return next(iter(found.values()))[0]


def decide(rows: dict, scores: dict, thr: dict | None = None) -> dict:
    """-> {"thresholds": {...}, "tasks": {task_id: {"drop": [criteria], "difficulty": (label, score)}}} for judged tasks.
    `thr` (frozen thresholds) replaces the global quantiles."""
    # only rows whose latest status is validated / judge_failed: a task that failed (or has not passed) the gate must never be
    # brought back by a stale score, and its scores do not belong in the thresholds
    judged = {t: scores[t] for t in scores if t in rows and rows[t].get("status") in JUDGEABLE}
    if thr is None:
        thr = {c: nearest_rank_q25([s["scores"][c]["score"] for s in judged.values()]) for c in FILTERED}
    missing = [c for c in FILTERED if c not in thr]
    if missing:    # frozen thresholds stored before a criterion was added to FILTERED
        sys.exit(f"--freeze: the stored thresholds {thr} have no value for {', '.join(missing)}: they were frozen before that criterion existed; "
                 "rerun without --freeze to recompute them (this changes decisions, check with report first)")
    out = {}
    for t, s in judged.items():
        drop = [c for c in FILTERED if s["scores"][c]["score"] < thr[c]]
        out[t] = {"drop": drop, "difficulty": difficulty(s["scores"]["complexity"]["score"])}
    return {"thresholds": thr, "tasks": out}


def set_difficulty(task_dir: Path, label: str, score: float):
    p = task_dir / "task.toml"
    s = p.read_text(encoding="utf-8")
    s = re.sub(r'^difficulty = ".*"$', f'difficulty = "{label}"', s, count=1, flags=re.M)
    s = re.sub(r"^difficulty_score = .*$", f"difficulty_score = {score}", s, count=1, flags=re.M)
    s = re.sub(r'^(description = "SWE Mera Challenge task \S+ \(\w+), \w+\)', rf"\1, {label})", s, count=1, flags=re.M)
    s = re.sub(r'^(keywords = \["\w+", "issue-resolving", "swe-mera"), "\w+"\]', rf'\1, "{label}"]', s, count=1, flags=re.M)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)


def cmd_score(a):
    rows, done = latest_registry(), read_scores()
    todo = [t for t, r in rows.items() if r.get("status") in ("validated", "emitted") and t not in done]
    if a.limit:
        todo = todo[:a.limit]
    key = os.environ.get("JUDGE_API_KEY", "EMPTY")
    limit = max_workers()
    if a.workers > limit:
        sys.exit(f"--workers {a.workers} exceeds the allowed {limit} (JUDGE_MAX_WORKERS)")
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda t: score_one(t, a.endpoint, a.model, key), todo))
    print(f"scored {sum(ok for _, ok in res)}/{len(res)}")


def _latest(recs: list, tid: str):
    return next((x for x in reversed(recs) if x.get("task_id") == tid), None)


def cmd_decide(a):
    rows, scores = latest_registry(), read_scores()
    freeze = getattr(a, "freeze", False)
    d = decide(rows, scores, frozen_thresholds(rows) if freeze else None)
    if freeze:
        # old tasks (already carry a judge field) must keep their decision under the frozen thresholds; a mismatch is a bug
        moved = [t for t, v in d["tasks"].items() if rows[t].get("judge") and
                 (rows[t]["judge"].get("passed") != (not v["drop"]) or rows[t]["judge"].get("dropped_on") != v["drop"])]
        if moved:
            for t in moved:
                print(f"--freeze: {t} would change: stored dropped_on={rows[t]['judge'].get('dropped_on')} "
                      f"passed={rows[t]['judge'].get('passed')}, now dropped_on={d['tasks'][t]['drop']}", file=sys.stderr)
            sys.exit(f"--freeze: {len(moved)} already decided task(s) would change; nothing applied")
    print("thresholds (drop if score < t):", d["thresholds"], *(["(frozen)"] if freeze else []), "judged:", len(d["tasks"]))
    changed = stale = 0
    for t, v in d["tasks"].items():
        r = rows[t]
        label, sc = v["difficulty"]
        new_status = "judge_failed" if v["drop"] else "validated"
        new_judge = {"scores": {c: scores[t]["scores"][c]["score"] for c in CRITERIA},
                     "confidence": {c: scores[t]["scores"][c]["confidence"] for c in CRITERIA}, "model": scores[t]["model"],
                     "dropped_on": v["drop"], "thresholds": d["thresholds"], "passed": not v["drop"], "n_judged": len(d["tasks"])}
        if freeze:
            new_judge["thresholds_frozen"] = True
        # n_judged only says how many tasks were judged when the row was written (thresholds_frozen only how they were
        # obtained); a row that differs in nothing else is not re-appended (otherwise every newly judged task rewrites every row)
        skip = ("n_judged", "thresholds_frozen")
        same = {k: v for k, v in (r.get("judge") or {}).items() if k not in skip} == {k: v for k, v in new_judge.items() if k not in skip}
        if same and r["status"] == new_status:
            continue
        changed += 1
        if a.apply:
            new_row = {**r, "judge": new_judge, "status": new_status, "difficulty": {"label": label, "score": sc},
                       "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            # the decision was made on a snapshot: append only when the task's latest row is still the one it was made on
            # (a regate or retry may have appended a newer row since); otherwise the next cycle decides again
            if not jsonl.append_if(REGISTRY, new_row, lambda recs, t=t, r=r: _latest(recs, t) == r,
                                   before=lambda t=t, label=label, sc=sc: set_difficulty(TASKS / t, label, sc)):
                stale += 1
    print("changed rows:", changed, "(applied)" if a.apply else "(dry run)", f"skipped, row changed meanwhile: {stale}" if stale else "")


def cmd_report(a):
    rows, scores = latest_registry(), read_scores()
    freeze = getattr(a, "freeze", False)
    d = decide(rows, scores, frozen_thresholds(rows) if freeze else None)
    by = {}
    for t, v in d["tasks"].items():
        lang = rows[t]["language"]
        e = by.setdefault(lang, {"n": 0, "kept": 0, **{c: 0 for c in FILTERED}, "easy": 0, "medium": 0, "hard": 0})
        e["n"] += 1
        e["kept"] += not v["drop"]
        for c in v["drop"]:
            e[c] += 1
        e[v["difficulty"][0]] += 1
    print("thresholds:", d["thresholds"], *(["(frozen)"] if freeze else []))
    for lang, e in sorted(by.items()):
        print(lang, e)
    n = len(d["tasks"])
    print("total", n, "kept", sum(not v["drop"] for v in d["tasks"].values()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--endpoint", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--limit", type=int, default=0)
    d = sub.add_parser("decide")
    d.add_argument("--apply", action="store_true")
    d.add_argument("--freeze", action="store_true", help="use the thresholds stored in the registry instead of recomputing")
    r = sub.add_parser("report")
    r.add_argument("--freeze", action="store_true", help="use the thresholds stored in the registry instead of recomputing")
    a = ap.parse_args()
    {"score": cmd_score, "decide": cmd_decide, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
