#!/usr/bin/env python3
"""Compact step-by-step digest of one trial, for reading a run without the raw JSON.

    remote/runner-python.sh tools/trial_digest.py <trial dir> [--reasoning N] [--output N] [--from S] [--to S]

One block per LLM step: clock, tokens, the head of the model's reasoning, the tool call, and the head of the tool's
result. Gate events are printed where they happened. N = characters kept (default reasoning 400, output 300).
"""
import argparse
import json


def clip(text, n):
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n] + f" ...[{len(text)} chars]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trial")
    ap.add_argument("--reasoning", type=int, default=400)
    ap.add_argument("--output", type=int, default=300)
    ap.add_argument("--from", dest="first", type=int, default=0)
    ap.add_argument("--to", dest="last", type=int, default=10**9)
    a = ap.parse_args()
    d = a.trial.rstrip("/")
    events = [json.loads(l) for l in open(f"{d}/agent/events.jsonl", errors="replace") if l.strip().startswith("{")]
    calls = {e["step"]: e for e in events if e.get("event") == "llm_call"}
    gates = [e for e in events if e.get("event") == "gate"]
    steps = [s for s in json.load(open(f"{d}/agent/trajectory.json")).get("steps", []) if s.get("source") == "agent"]
    for n, s in enumerate(steps, 1):
        if not a.first <= n <= a.last:
            continue
        c = calls.get(n, {})
        print(f"\n#{n} clock={c.get('elapsed_s')} ptok={c.get('prompt_tokens')} ctok={c.get('completion_tokens')}")
        if s.get("reasoning_content"):
            print("  think:", clip(s["reasoning_content"], a.reasoning))
        if s.get("message"):
            print("  say:", clip(s["message"], a.reasoning))
        results = {r.get("source_call_id"): r.get("content") for r in (s.get("observation") or {}).get("results") or []}
        for t in s.get("tool_calls") or []:
            args = t.get("arguments") or {}
            if t.get("function_name") == "bash":
                print("  bash:", clip(args.get("command"), 400))
            elif t.get("function_name") == "str_replace_editor":
                print(f"  edit {args.get('command')} {args.get('path')}:", clip(args.get("new_str") or args.get("file_text"), 200))
            else:
                print(f"  {t.get('function_name')}:", clip(json.dumps(args), 500))
            print("   ->", clip(results.get(t.get("tool_call_id")), a.output))
    for g in gates:
        print("\nGATE", g.get("n"), "accepted" if g.get("accepted") else "rejected", g.get("checks"))
    end = next((e for e in reversed(events) if e.get("event") == "end"), None)
    print("\nEND", {k: v for k, v in (end or {"state": "running"}).items() if k != "t"})


if __name__ == "__main__":
    main()
