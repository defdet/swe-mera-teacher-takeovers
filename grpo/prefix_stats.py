"""Id-level prefix / drift report of recorder records (ported from the sibling project's prefix_stats.py).

Per trial and conversation (solver, each reviewer), for consecutive calls k, k+1:
  exact     prompt[k+1] starts with prompt[k] + completion[k]   (token level: the agent's re-render of the history
            reproduced the sampled tokens exactly, so one packed sequence trains on exactly what was sampled)
  d         first differing position, as an offset into completion[k]
  realign   smallest (skip_completion, skip_prompt) <= 4 after which the rest of completion[k] matches prompt[k+1]
            (the re-render is a local edit, e.g. one dropped/added newline token)
  tail      len(completion[k]) - d: sampled tokens that are NOT in prompt[k+1] at the same position
Token budgets per trial:
  per_call  sum over calls of len(prompt) + len(completion)     (one training sample per call)
  tree      per conversation: last prompt + last completion + sum of tails
  packed    per conversation: last prompt + last completion     (one sequence; exact only if every pair is exact)
Also: sampling flags (calls whose effective sampling differs from generation_config), recorder checks, routing
(migrations), prompt-size estimate error, finish reasons, and the logprob of the sampled tokens.

    remote/runner-python.sh grpo/prefix_stats.py <records dir> [--tokenizer <hf dir with tokenizer.json>] [--json out]
"""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from records import conversations, iter_trials


def realign(c, g):
    """smallest (i, j) with i, j <= 4 such that c[i:] is a prefix of g[j:] (c = completion tail from d,
    g = prompt[k+1] from the same position)."""
    for s in range(9):
        for i in range(min(s, 4) + 1):
            j = s - i
            if j <= 4 and c[i:] == g[j: j + len(c) - i]:
                return i, j
    return None


def trial_stats(recs, tok=None) -> dict:
    ep = {"calls": len(recs), "ok_calls": 0, "pairs": 0, "exact": 0, "local": 0, "per_call": 0, "tree": 0, "packed": 0,
          "conversations": {}, "offsets": [], "tails": [], "edits": Counter()}
    for name, c in conversations(recs).items():
        ep["ok_calls"] += len(c)
        ep["conversations"][name] = len(c)
        last = c[-1]
        ep["packed"] += len(last["prompt_ids"]) + len(last["completion_ids"])
        ep["tree"] += len(last["prompt_ids"]) + len(last["completion_ids"])
        for p, r in zip(c, c[1:]):
            P, C, G = p["prompt_ids"], p["completion_ids"], r["prompt_ids"]
            ep["pairs"] += 1
            want = P + C
            d = next((i for i in range(min(len(want), len(G))) if want[i] != G[i]), len(want))
            if d == len(want):
                ep["exact"] += 1
                continue
            off = d - len(P)  # < 0: history before completion k was rewritten
            ep["offsets"].append(off)
            ep["tails"].append(len(C) - max(off, 0))
            ep["tree"] += len(C) - max(off, 0)
            ra = realign(C[off:], G[d:]) if off >= 0 else None
            if ra is not None:
                ep["local"] += 1
                key = f"skip {ra[0]} sampled / {ra[1]} rendered"
                if tok:
                    key += f": {tok.decode(C[off: off + ra[0]])!r} -> {tok.decode(G[d: d + ra[1]])!r}"
                ep["edits"][key] += 1
            else:
                ep["edits"]["not local (history rewritten or re-serialized tool-call arguments)"] += 1
        ep["per_call"] += sum(len(r["prompt_ids"]) + len(r["completion_ids"]) for r in c)
    ok = [r for r in recs if r.get("http_status") == 200]
    ep["sampling_flagged"] = sum(1 for r in ok if r.get("sampling_flags"))
    ep["sampling_flag_kinds"] = Counter(f for r in ok for f in (r.get("sampling_flags") or []))
    ep["check_failed"] = sum(1 for r in ok if not all((r.get("checks") or {}).values()))
    ep["errors"] = sum(1 for r in recs if r.get("http_status") != 200)
    ep["finish"] = Counter(r.get("finish_reason") for r in ok)
    ep["migrations"] = [(r.get("step"), (r.get("routing") or {}).get("migrated_from"), r.get("upstream"))
                        for r in recs if (r.get("routing") or {}).get("migrated_from")]
    ep["est_err"] = [(r["routing"]["err"]) for r in ok if (r.get("routing") or {}).get("err") is not None]
    lp = [x for r in ok for x in (r.get("completion_logprobs") or []) if x is not None]
    ep["n_sampled"] = len(lp)
    ep["mean_lp"] = sum(lp) / len(lp) if lp else None
    ep["max_prompt"] = max((len(r["prompt_ids"]) for r in ok if r.get("prompt_ids")), default=0)
    ep["latency_s"] = sum(r.get("latency_s") or 0 for r in recs)
    return ep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("--tokenizer", default=None, help="HF dir/name with a tokenizer (optional, decodes the edits)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    tok = None
    if a.tokenizer:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(a.tokenizer)
        except Exception as e:  # noqa: BLE001
            print("no tokenizer:", e)
    tot = Counter()
    out = {}
    for key, recs in iter_trials(a.records):
        ep = trial_stats(recs, tok)
        out[key] = {k: v for k, v in ep.items() if k not in ("offsets", "tails")} | {
            "edits": dict(ep["edits"]), "finish": dict(ep["finish"]), "sampling_flag_kinds": dict(ep["sampling_flag_kinds"])}
        for k in ("calls", "ok_calls", "pairs", "exact", "local", "per_call", "tree", "packed", "sampling_flagged",
                  "check_failed", "errors", "n_sampled"):
            tot[k] += ep[k]
        tot["migrations"] += len(ep["migrations"])
        ds, tails = ep["offsets"], ep["tails"]
        print(f"{key}: {ep['calls']} calls ({ep['errors']} errors), conversations {ep['conversations']}, "
              f"max prompt {ep['max_prompt']:,}, latency sum {ep['latency_s']:.0f} s, finish {dict(ep['finish'])}")
        print(f"  exact pairs {ep['exact']}/{ep['pairs']}; local re-render edit {ep['local']}/{ep['pairs']}; first-difference "
              f"offset into completion k: min {min(ds) if ds else '-'} median {sorted(ds)[len(ds) // 2] if ds else '-'} "
              f"max {max(ds) if ds else '-'}; sampled tail not in prompt k+1: sum {sum(tails)} max {max(tails) if tails else 0}")
        for k, v in ep["edits"].most_common(8):
            print(f"    {v:3d} x {k}")
        print(f"  tokens: per-call {ep['per_call']:,}  tree {ep['tree']:,}  packed {ep['packed']:,}; sampled "
              f"{ep['n_sampled']:,} tokens, mean logprob {ep['mean_lp'] if ep['mean_lp'] is None else round(ep['mean_lp'], 4)}")
        print(f"  sampling flagged {ep['sampling_flagged']}/{ep['ok_calls']} {dict(ep['sampling_flag_kinds'])}; recorder "
              f"checks failed {ep['check_failed']}; migrations {ep['migrations']}")
        if ep["est_err"]:
            print(f"  prompt-size estimate error (est - actual tokens): median {statistics.median(ep['est_err'])}, "
                  f"min {min(ep['est_err'])}, max {max(ep['est_err'])} over {len(ep['est_err'])} calls")
    print(f"ALL: {tot['calls']} calls, exact {tot['exact']}/{tot['pairs']}, local {tot['local']}/{tot['pairs']}; tokens per-call "
          f"{tot['per_call']:,}, tree {tot['tree']:,}, packed {tot['packed']:,}; sampling flagged {tot['sampling_flagged']}, "
          f"checks failed {tot['check_failed']}, errors {tot['errors']}, migrations {tot['migrations']}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
