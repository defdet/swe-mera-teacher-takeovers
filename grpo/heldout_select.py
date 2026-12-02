"""Freeze a held-out measurement set: N tasks per language, at most one per repo, picked with a fixed seed.

    python grpo/heldout_select.py REGISTRY.jsonl --name heldout-v1 --out configs/heldout-v1.json \
        [--per-language 5] [--seed heldout-v1] [--exclude-tasks cpp-00010,...]

The pool is split.usable rows (the split config's rules, without its existing heldout_sets) minus the GRPO eval
split, every eval-repo task, the public 49 (configs/swemera-exclusion.json: task ids and repos) and the tasks/repos
in --exclude-tasks (tasks GRPO has rolled out). Per language the repos are shuffled with random.Random(seed + lang),
the first N give one random task each; the next repos give ranked alternates (used, in order, only when a chosen
task's image can't be built or validated). A language with fewer repos than N contributes all it has.
Listing the output file in the split config's heldout_sets makes split.role return "heldout" for its tasks and
"reserve" for the rest of their repos, so they are never trained on.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import split

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("registry")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=split.DEFAULT_CONFIG)
    ap.add_argument("--exclusion", default=ROOT / "configs" / "swemera-exclusion.json")
    ap.add_argument("--per-language", type=int, default=5)
    ap.add_argument("--alternates", type=int, default=3)
    ap.add_argument("--seed", default=None, help="default: --name")
    ap.add_argument("--exclude-tasks", default="", help="comma-separated task ids; their repos are excluded too")
    a = ap.parse_args()
    seed = a.seed or a.name
    cfg = split.load_config(a.config)
    cfg["_heldout_tasks"], cfg["_heldout_repos"] = [], []  # select from the pool as it was before any held-out set
    rows = split.latest_rows(a.registry)
    ex = json.loads(Path(a.exclusion).read_text())
    pub_ids = {t["instance_id"].lower() for t in ex.get("public49", [])}
    pub_repos = {t["repo"].lower() for t in ex.get("public49", [])} | {r.lower() for r in ex.get("public49_repos", [])}
    ex_tasks = {t for t in a.exclude_tasks.split(",") if t}
    ex_repos = {r["repo"].lower() for r in rows if r["task_id"] in ex_tasks}
    ev = set(split.eval_set(rows, cfg))
    by_lang: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        repo = r["repo"].lower()
        if (not split.usable(r, cfg) or r["task_id"] in ev or split.is_eval_repo(repo, cfg)
                or (r.get("instance_id") or "").lower() in pub_ids or repo in pub_repos or repo in ex_repos):
            continue
        by_lang[r["language"].lower()][repo].append(r)
    tasks, alternates, pool = [], {}, {}
    for lang in sorted(by_lang):
        rng = random.Random(f"{seed}:{lang}")
        repos = sorted(by_lang[lang])
        rng.shuffle(repos)
        pool[lang] = {"tasks": sum(len(v) for v in by_lang[lang].values()), "repos": len(repos)}
        picks = []
        for repo in repos[:a.per_language + a.alternates]:
            r = rng.choice(sorted(by_lang[lang][repo], key=lambda x: x["task_id"]))
            picks.append({"task_id": r["task_id"], "language": lang, "repo": r["repo"],
                          "instance_id": r.get("instance_id"), "validation_mode": (r.get("validation") or {}).get("mode")})
        tasks += picks[:a.per_language]
        alternates[lang] = picks[a.per_language:]
    out = {"name": a.name, "seed": seed, "per_language": a.per_language, "split_config_version": cfg["version"],
           "registry_rows": len(rows), "excluded_tasks": sorted(ex_tasks), "pool": pool,
           "rule": __doc__.split("\n\n")[1].replace("\n", " "), "tasks": tasks, "alternates": alternates}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    for lang, p in pool.items():
        n = sum(t["language"] == lang for t in tasks)
        print(f"{lang:12s} pool {p['tasks']:4d} tasks / {p['repos']:3d} repos -> {n} chosen, {len(alternates[lang])} alternates")
    print(f"{len(tasks)} tasks -> {a.out}")


if __name__ == "__main__":
    main()
