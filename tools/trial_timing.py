#!/usr/bin/env python3
"""One row per trial for the heldout comparison: where the clock went and what the run looked like.

    remote/runner-python.sh tools/trial_timing.py <out.jsonl> <set>=<experiment dir or index.json:section:key> ...

A set is either experiment dirs (comma-separated) or failure-index.json:heldout:ds, which lists trial dirs per task.
Reads agent/events.jsonl, agent/trajectory.json, verifier/{reward.txt,report.json} and result.json of each trial; a
trial without an "end" event is reported as running. Nothing is written next to the trials.

Clock: elapsed_s is the agent's own clock (vclock trials: modelled LLM + real tools; real-time trials: real). tool_s is
elapsed minus LLM time. clock_w<k> replays the vclock with another w_ms from the logged per-call tokens, tools unchanged.
"""
import glob
import hashlib
import json
import os
import re
import sys

W_MS = (21.0, 15.0)
KV_MS, PREFILL_TPS, C0_S, BLOCK = 5.2, 6000.0, 0.3, 400
BUDGET_1800_DEADLINE = 1740  # time_budget_s - finalize_margin_s


def charge(prompt, completion, prev, w_ms):
    cached = 0 if prev is None else min(prompt, BLOCK * (prev // BLOCK))
    mean_ctx = prompt + completion / 2
    return C0_S + (prompt - cached) / PREFILL_TPS + completion * (w_ms + KV_MS * mean_ctx / 100_000) / 1000


def replay(calls, tool_events):
    """Clock after each step for every w_ms: {w: {step: clock}}. tool_events = [(step, seconds)]."""
    out = {}
    for w in W_MS:
        clock, prev, by_step = 0.0, None, {}
        tools = {}
        for s, d in tool_events:
            tools[s] = tools.get(s, 0.0) + d
        for c in calls:
            clock += charge(c["prompt_tokens"], c["completion_tokens"], prev, w)
            prev = c["prompt_tokens"]
            clock += tools.get(c["step"], 0.0)
            by_step[c["step"]] = clock
        out[w] = by_step
    return out


def load_events(path):
    events = []
    with open(path, errors="replace") as f:
        for line in f:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return events


def norm_cmd(cmd):
    return re.sub(r"\s+", " ", cmd).strip()


def trajectory_stats(path):
    """Thrash signals from the commands the model issued."""
    try:
        steps = json.load(open(path)).get("steps", [])
    except Exception:
        return {}
    cmds, edits = [], {}
    for s in steps:
        for c in s.get("tool_calls") or []:
            a = c.get("arguments") or {}
            if c.get("function_name") == "bash" and isinstance(a.get("command"), str):
                cmds.append(norm_cmd(a["command"]))
            elif c.get("function_name") == "str_replace_editor" and a.get("command") != "view":
                p = str(a.get("path"))
                edits[p] = edits.get(p, 0) + 1
    n = len(cmds)
    return {"bash_cmds": n, "bash_dup_share": round(1 - len(set(cmds)) / n, 3) if n else 0.0,
            "edit_calls": sum(edits.values()), "edit_files": len(edits),
            "edit_max_one_file": max(edits.values(), default=0)}


def trial_row(side, d, task=None):
    d = d.rstrip("/")
    name = os.path.basename(d)
    task = task or name.split("__")[0]
    ev_path = f"{d}/agent/events.jsonl"
    row = {"side": side, "task": task, "trial": name, "dir": d, "exp": d.split("experiments/")[-1].split("/")[0]}
    if not os.path.exists(ev_path):
        row["state"] = "no_events"
        return row
    ev = load_events(ev_path)
    start = next((e for e in ev if e.get("event") == "start"), {})
    end = next((e for e in reversed(ev) if e.get("event") == "end"), None)
    calls = [e for e in ev if e.get("event") == "llm_call"]
    execs = [e for e in ev if e.get("event") == "exec"]
    gates = [e for e in ev if e.get("event") == "gate"]
    vclock = bool(start.get("vclock"))
    last = calls[-1] if calls else {}
    row.update(state="done" if end else "running", vclock=vclock, budget=start.get("time_budget_s"),
               exit=(end or {}).get("reason"), n_calls=len(calls), gates=len(gates),
               rejections=(end or {}).get("rejections", sum(1 for g in gates if not g.get("accepted"))),
               accepted=any(g.get("accepted") for g in gates))
    row["completion_tokens"] = sum(c["completion_tokens"] for c in calls)
    row["prompt_tokens"] = sum(c["prompt_tokens"] for c in calls)
    row["max_ctx"] = max((c["prompt_tokens"] for c in calls), default=0)
    row["uncached_tokens"] = sum(c.get("uncached_tokens", 0) for c in calls)
    if end:
        row["elapsed_s"] = end.get("elapsed_s")
        row["real_s"] = end.get("real_s", end.get("elapsed_s"))
    else:
        row["elapsed_s"] = last.get("elapsed_s")
        row["real_s"] = last.get("real_s", last.get("elapsed_s"))
    llm_wall = sum(c.get("llm_wall_s", c.get("latency_s", 0)) for c in calls)
    llm_model = sum(c.get("llm_model_s", 0) for c in calls) if vclock else llm_wall
    row["llm_wall_s"], row["llm_model_s"] = round(llm_wall), round(llm_model)
    row["tool_s"] = round((row["elapsed_s"] or 0) - llm_model)
    row["exec_s"] = round(sum(e.get("duration_s", 0) for e in execs))
    row["exec_max_s"] = round(max((e.get("duration_s", 0) for e in execs), default=0))
    row["exec_timeouts"] = sum(1 for e in execs if e.get("timed_out") or e.get("rc") in (124, 137))
    gate_s = sum(sum(c[2] for c in g.get("checks", []) if len(c) > 2) for g in gates)
    row["gate_s"] = round(gate_s)
    row["tps_real"] = round(row["completion_tokens"] / llm_wall, 1) if llm_wall else None
    # calls that hardly prefill: their rate is decode as our cluster delivered it
    pure = [c for c in calls if c.get("uncached_tokens", 0) < 2000 and c.get("llm_wall_s", 0) > 0
            and c["completion_tokens"] >= 100]
    rates = sorted(c["completion_tokens"] / c["llm_wall_s"] for c in pure)
    row["tps_decode_med"] = round(rates[len(rates) // 2], 1) if rates else None
    row["llm_wall_max_s"] = round(max((c.get("llm_wall_s", c.get("latency_s", 0)) for c in calls), default=0))
    row["reasoning_chars"] = sum(c.get("reasoning_chars", 0) for c in calls)
    for k in ("llm_retry", "llm_real_timeout", "llm_error", "no_tool_call", "bad_tool_call", "finalize_failed",
              "llm_deadline", "llm_deadline_virtual"):
        row[k] = sum(1 for e in ev if e.get("event") == k)

    tools = [(e.get("step"), e.get("duration_s", 0)) for e in execs]
    for g in gates:  # a gate runs inside the step of its submit call: pin it to the step before it in the log
        prior = [c for c in calls if c["t"] <= g["t"]]
        if prior:
            tools.append((prior[-1]["step"], sum(c[2] for c in g.get("checks", []) if len(c) > 2)))
    clocks = replay(calls, tools)
    for w in W_MS:
        by_step = clocks[w]
        row[f"clock_w{w:.0f}"] = round(max(by_step.values(), default=0))
        acc = None
        for g in gates:
            prior = [c for c in calls if c["t"] <= g["t"]]
            if g.get("accepted") and prior:
                acc = by_step.get(prior[-1]["step"])
        row[f"accepted_w{w:.0f}"] = round(acc) if acc else None
    first_submit = next((c for c in calls if "submit" in (c.get("tool_calls") or [])), None)
    row["first_submit_clock"] = first_submit.get("elapsed_s") if first_submit else None
    # last accepted edit of anything the agent could change: everything after it is verification and decision time
    edits = [e for e in ev if e.get("event") == "edit" and e.get("ok")]
    last_edit_step = max((e.get("step", 0) for e in edits), default=None)
    row["last_edit_clock"] = next((c.get("elapsed_s") for c in calls if c["step"] == last_edit_step), None)
    # context at 1800 modelled seconds: what the agent had done when a competition clock would have run out
    at = [c for c in calls if (c.get("elapsed_s") or 0) <= BUDGET_1800_DEADLINE]
    row["steps_by_1740"] = at[-1]["step"] if at else 0
    row["completion_by_1740"] = sum(c["completion_tokens"] for c in at)

    row.update(trajectory_stats(f"{d}/agent/trajectory.json"))
    try:
        row["reward"] = float(open(f"{d}/verifier/reward.txt").read().strip())
    except Exception:
        row["reward"] = None
    try:
        row["report"] = json.load(open(f"{d}/verifier/report.json"))
    except Exception:
        row["report"] = None
    try:
        r = json.load(open(f"{d}/result.json"))
        row["exception"] = (r.get("exception_info") or {}).get("exception_type")
        ae = r.get("agent_execution") or {}
        row["agent_started"], row["agent_finished"] = ae.get("started_at"), ae.get("finished_at")
        row["trial_started"], row["trial_finished"] = r.get("started_at"), r.get("finished_at")
    except Exception:
        row["exception"] = None
    patch = f"{d}/artifacts/logs/artifacts/model_patch.diff"
    if os.path.exists(patch):
        body = open(patch, "rb").read()
        row["patch_bytes"], row["patch_sha"] = len(body), hashlib.sha256(body).hexdigest()[:12]
    return row


def trial_dirs(spec):
    """(dir, task-or-None) pairs of one set."""
    if ".json:" in spec:
        path, section, key = spec.split(":")
        index = json.load(open(path))[section]
        return [(v[key][1], task) for task, v in sorted(index.items()) if v.get(key)]
    dirs = []
    for exp in spec.split(","):
        dirs += [(d, None) for d in sorted(glob.glob(f"{exp.rstrip('/')}/jobs/*/*__*/"))]
    return dirs


def main():
    out, sets = sys.argv[1], sys.argv[2:]
    with open(out, "w") as f:
        for s in sets:
            side, spec = s.split("=", 1)
            pairs = trial_dirs(spec)
            for d, task in pairs:
                f.write(json.dumps(trial_row(side, d, task)) + "\n")
            print(side, len(pairs), "trials", flush=True)


if __name__ == "__main__":
    main()
