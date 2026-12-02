"""Train/eval split of the GRPO task pool, decided per repo (rule and quotas: configs/grpo-split.json).

    python grpo/split.py REGISTRY.jsonl [--config configs/grpo-split.json] [--write-eval eval_tasks.json]

The loop driver imports `load_config`, `eval_set`, `heldout_repos` and `role`. role(row, cfg, eval_ids, held) is
"eval", "heldout", "reserve" or "train"; only "train" rows may ever be selected for training. Deterministic given
registry order. "heldout" = a task of a frozen held-out set listed in the config's heldout_sets (files written by
grpo/heldout_select.py); every other task of those sets' repos (alternates' repos included) is "reserve".
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "grpo-split.json"


def load_config(path=DEFAULT_CONFIG) -> dict:
    """The config, plus `_heldout_tasks` / `_heldout_repos` read from its heldout_sets (paths relative to the repo root,
    the config dir's parent)."""
    cfg = json.loads(Path(path).read_text())
    root = Path(path).resolve().parent.parent
    cfg["_heldout_tasks"], cfg["_heldout_repos"] = [], []
    for f in cfg.get("heldout_sets", []):
        hs = json.loads((root / f).read_text())
        cfg["_heldout_tasks"] += [t["task_id"] for t in hs["tasks"]]
        alts = [t for ts in hs.get("alternates", {}).values() for t in ts]  # a run may swap one in
        cfg["_heldout_repos"] += [t["repo"].lower() for t in hs["tasks"] + alts]
    return cfg


def latest_rows(registry) -> list[dict]:
    """Latest row per task_id of the append-only registry; NUL runs and torn lines are skipped."""
    latest: dict = {}
    for x in Path(registry).read_bytes().replace(b"\x00", b"").splitlines():
        try:
            r = json.loads(x)
        except ValueError:
            continue
        if isinstance(r, dict) and r.get("task_id") and r.get("language") and r.get("repo"):
            latest[r["task_id"]] = r
    return list(latest.values())


def is_eval_repo(repo: str, cfg: dict) -> bool:
    h = int(hashlib.sha256((cfg["salt"] + repo.lower()).encode()).hexdigest()[:8], 16)
    return h % 1000 < cfg["eval_repo_permille"]


def f2p_mode_ok(row: dict, cfg: dict) -> bool:
    """A row without the tag predates the relaxed mode, so it is strict."""
    return ((row.get("validation") or {}).get("e2e") or {}).get("f2p_mode", "strict") in cfg.get("f2p_modes", ["strict"])


def usable(row: dict, cfg: dict) -> bool:
    """Eligible status, Harbor gate passed (oracle 1, nop 0), kept by the LLM judge (judge.passed; null = not judged yet
    = not usable), an allowed f2p mode and an allowed validation mode (full suite, not scoped)."""
    v = row.get("validation") or {}
    gate = v.get("gate") or {}
    judged = not cfg.get("require_judge_pass", True) or ((row.get("judge") or {}).get("passed") is True)
    mode = v.get("mode") or (v.get("e2e") or {}).get("mode")
    return (row.get("status") in cfg["eligible_status"] and gate.get("oracle") == 1 and gate.get("nop") == 0
            and judged and f2p_mode_ok(row, cfg) and mode in cfg.get("validation_modes", ["full"]))


def eval_set(rows: list[dict], cfg: dict) -> list[str]:
    """Task ids of the eval set: one task per eval repo, in registry order, up to each language's quota."""
    quota, per_repo = cfg["eval_quota"], cfg["eval_tasks_per_repo"]
    taken, per_lang, chosen = Counter(), Counter(), []
    for r in rows:
        if not usable(r, cfg):
            continue
        lang, repo = r["language"].lower(), r["repo"].lower()
        if lang not in cfg["heldout_languages"] and not is_eval_repo(repo, cfg):
            continue
        if taken[repo] >= per_repo or per_lang[lang] >= quota.get(lang, quota["default"]):
            continue
        taken[repo] += 1
        per_lang[lang] += 1
        chosen.append(r["task_id"])
    return chosen


def heldout_repos(rows: list[dict], cfg: dict) -> set[str]:
    """Repos with any held-out-language task, plus the repos of the frozen held-out sets; all their tasks stay out of
    training."""
    return ({r["repo"].lower() for r in rows if r["language"].lower() in cfg["heldout_languages"]}
            | set(cfg.get("_heldout_repos", [])))


def role(row: dict, cfg: dict, eval_ids: set[str], held: set[str]) -> str:
    if row["task_id"] in eval_ids:
        return "eval"
    if row["task_id"] in cfg.get("_heldout_tasks", []):
        return "heldout"
    repo = row["repo"].lower()
    if row["language"].lower() in cfg["heldout_languages"] or repo in held or is_eval_repo(repo, cfg):
        return "reserve"
    return "train"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("registry")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--write-eval")
    a = ap.parse_args()
    cfg = load_config(a.config)
    rows = latest_rows(a.registry)
    ev = eval_set(rows, cfg)
    ids, held = set(ev), heldout_repos(rows, cfg)
    counts = Counter((r["language"].lower(), role(r, cfg, ids, held)) for r in rows if usable(r, cfg))
    for (lang, rl), n in sorted(counts.items()):
        print(f"{lang:12s} {rl:8s} {n}")
    if a.write_eval:
        Path(a.write_eval).write_text(json.dumps({"config_version": cfg["version"], "eval_tasks": ev}, indent=1))


if __name__ == "__main__":
    main()
