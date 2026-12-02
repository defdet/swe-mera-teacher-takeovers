"""Select submitted, trace-complete mixed-outcome tasks for DPO regrading.

Run on the final collection manifest: python sft/dpo_select.py --workdir "$W"
--run distill/full1-20261107 --out <new-directory>.  The output is a candidate
list, not verified training data; regrading and review must follow.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib

import ds_identity
import ds_records
import ds_split

REJECT_OUTCOMES = {"target_tests_fail", "regressions", "target_tests_fail+regressions", "build_failed"}


def counts(rows):
    grouped = collections.defaultdict(collections.Counter)
    for row in rows:
        grouped[row["task"]][row["reward"]] += 1
    mixed = [c for c in grouped.values() if c[0] and c[1]]
    return {"tasks": len(grouped), "mixed_tasks": len(mixed),
            "chosen": sum(c[1] for c in mixed), "rejected": sum(c[0] for c in mixed),
            "pairs": sum(c[1] * c[0] for c in mixed)}


def select(rows, reg, roles, index):
    seen, eligible, excluded = set(), [], []
    valid = []
    for row in rows:
        key = tuple(row[k] for k in ("experiment", "job", "trial"))
        if key in seen:
            raise ValueError(f"duplicate manifest row {key}")
        seen.add(key)
        if row.get("class") == "valid" and row.get("reward") in (0, 1):
            valid.append(row)
        reason = None
        if row.get("class") != "valid":
            reason = "class_not_valid"
        elif row.get("reward") not in (0, 1):
            reason = "reward_not_binary"
        elif row.get("exit") != "submitted":
            reason = "not_submitted"
        elif row.get("trace_problems") != []:
            reason = "trace_problems"
        elif row["reward"] == 0 and row.get("outcome") not in REJECT_OUTCOMES:
            reason = "rejected_outcome"
        if reason:
            excluded.append({**row, "selection_reason": reason})
            continue
        eligible.append(row)
    rule_counts = counts(eligible)
    kept = []
    for row in eligible:
        info = reg.get(row["task"])
        reasons, hits = [], []
        if info is None:
            reasons.append("task_not_in_registry")
        else:
            iid = (info["instance_id"] or "").lower()
            pr = ds_identity.pr_of(iid)
            if pr is None:
                raise ValueError(f"task {row['task']}: instance id {iid!r} has no PR number")
            hits = index.match(info["repo"], pr)
            if hits:
                h = ds_records.strongest(hits)
                reasons.append(f"{h['section']}: {h['kind']}")
            if row["task"] in roles["heldout_tasks"]:
                reasons.append("heldout-v1 task")
            role = roles["roles"].get(row["task"], "unknown")
            if role != "train":
                reasons.append(f"grpo split role {role}")
        if reasons:
            excluded.append({**row, "selection_reason": "exclusion", "reasons": reasons, "hits": hits})
        else:
            kept.append({**row, "repo": info["repo"], "instance_id": iid})
    groups = collections.defaultdict(list)
    for row in kept:
        groups[row["task"]].append(row)
    mixed = {task for task, group in groups.items() if {r["reward"] for r in group} == {0, 1}}
    candidates = sorted((r for r in kept if r["task"] in mixed), key=lambda r: (r["task"], r["experiment"], r["job"], r["trial"]))
    excluded.extend({**r, "selection_reason": "no_opposite_outcome"} for r in kept if r["task"] not in mixed)
    table = []
    for task in sorted(mixed):
        group = groups[task]
        chosen = [r["trial"] for r in group if r["reward"] == 1]
        rejected = [r["trial"] for r in group if r["reward"] == 0]
        table.append({"task": task, "lang": group[0]["lang"], "repo": group[0]["repo"],
                      "chosen": sorted(chosen), "rejected": sorted(rejected), "pairs": len(chosen) * len(rejected)})
    return candidates, excluded, table, {"manifest_rows": len(rows), "valid_binary": counts(valid),
                                          "rules": rule_counts, "after_exclusions": counts(kept),
                                          "candidates": counts(candidates),
                                          "excluded_reasons": dict(collections.Counter(r["selection_reason"] for r in excluded))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workdir", default=".")
    ap.add_argument("--run", default="distill/full1-20261107")
    ap.add_argument("--out", required=True)
    ap.add_argument("--identity", default=ds_identity.IDENTITY_FILE)
    a = ap.parse_args()
    w = pathlib.Path(a.workdir)
    manifest = w / a.run / "manifest.jsonl"
    identity_path = w / a.identity
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    ident = ds_identity.IdentityMap.load(identity_path)
    candidates, excluded, table, funnel = select(rows, ds_split.load_repo_map(w), ds_records.grpo_roles(w),
                                                   ds_identity.ExclusionIndex(w, ident))
    out = w / a.out
    out.mkdir(parents=True, exist_ok=False)
    for name, data in (("candidates", candidates), ("excluded", excluded), ("tasks", table)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data), encoding="utf-8")
    funnel["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    funnel["identity_sha256"] = hashlib.sha256(identity_path.read_bytes()).hexdigest()
    (out / "funnel.json").write_text(json.dumps(funnel, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(funnel, indent=2))


if __name__ == "__main__":
    main()
