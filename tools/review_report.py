"""Per-trial report of ReviewedAgent (v0.2) runs: reviews, verdicts, and whether the solver changed its patch.

    python tools/review_report.py <jobs dir> [...]

Per trial: reward, exit reason, LLM time and calls per role (solver / review-N), and per review its verdict,
duration and feedback. "changed after" compares the candidate patch the review saw (review_N.patch) with
the next candidate (or the final model_patch.diff): did the solver act on the review?
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def norm(patch: str) -> str:
    return "\n".join(line for line in patch.splitlines() if not line.startswith("index "))


def trial_report(t: Path) -> dict:
    events = [json.loads(line) for line in (t / "agent/events.jsonl").read_text().splitlines() if line.strip()]
    reward = (t / "verifier/reward.txt").read_text().strip() if (t / "verifier/reward.txt").exists() else "-"
    secs, calls = defaultdict(float), defaultdict(int)
    for e in events:
        if e["event"] == "llm_call":
            secs[e.get("role", "solver")] += e.get("latency_s", 0)
            calls[e.get("role", "solver")] += 1
    end = next((e for e in events if e["event"] == "end"), {})
    final = t / "artifacts/logs/artifacts/model_patch.diff"
    reviews = []
    for e in events:
        if e["event"] != "review_end":
            continue
        n = e["review"]
        seen = t / f"agent/review_{n}.patch"
        nxt = t / f"agent/review_{n + 1}.patch"
        after = nxt if nxt.exists() else final
        changed = None
        if seen.exists() and after.exists():
            changed = norm(seen.read_text(errors="replace")) != norm(after.read_text(errors="replace"))
        reviews.append({"n": n, "approve": e.get("approve"), "reason": e.get("reason"),
                        "llm_s": round(secs.get(f"review-{n}", 0)), "calls": calls.get(f"review-{n}", 0),
                        "changed_after": changed, "feedback": (e.get("feedback") or "")[:600]})
    started = [e for e in events if e["event"] == "review_start"]
    return {"trial": t.name, "reward": reward, "exit": end.get("reason", "(running)"),
            "solver_calls": calls.get("solver", 0), "solver_llm_s": round(secs.get("solver", 0)),
            "reviews_started": len(started), "reviews": reviews}


def main() -> None:
    for d in sys.argv[1:]:
        for t in sorted(p for p in Path(d).glob("*/*") if (p / "agent/events.jsonl").exists()):
            r = trial_report(t)
            print(f"## {r['trial']}: reward {r['reward']}, exit {r['exit']}, solver {r['solver_calls']} calls / "
                  f"{r['solver_llm_s']} s LLM, reviews started {r['reviews_started']}")
            for v in r["reviews"]:
                verdict = "approve" if v["approve"] else "request changes" if v["approve"] is False else v["reason"]
                print(f"  review {v['n']}: {verdict} ({v['reason']}), {v['calls']} calls / {v['llm_s']} s LLM, "
                      f"patch changed after: {v['changed_after']}")
                if v["feedback"]:
                    print("    feedback: " + v["feedback"].replace("\n", " ")[:600])


if __name__ == "__main__":
    main()
