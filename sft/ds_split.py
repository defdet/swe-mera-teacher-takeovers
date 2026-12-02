"""Repo-level train / val / val_mini split of the converted episodes, and the repo lookup it needs.

Rule (deterministic, independent of the order trials arrive in, so a rerun on more data keeps every old decision unless
a language's quota forces a new one):
* unit = fork-network root of the repo (ds_identity.IdentityMap.split_key: the lower-cased current owner/name of the root
  repository GitHub reports, so a renamed repo and every fork of it are one unit; a repo that is not a fork and not renamed is
  its own root and its key is its own lower-cased "owner/name"; a repo GitHub cannot resolve keeps its own name): all tasks
  and all trials of a unit go to the same side;
* a unit is a val unit iff int(sha256(SALT + unit)[:8], 16) % 1000 < VAL_PERMILLE (50 = ~5%);
* every language with >= MIN_REPOS_FOR_VAL units in the data must have a val unit: if the hash picked none, the unit of
  that language with the smallest hash goes to val (reported in split.json as "forced");
* val_mini: at most 48 episodes, at most 4 per language, drawn from val ranked by sha256(MINI_SEED + group id), tasks not
  yet drawn first (so it spreads over tasks/repos), fixed seed.
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib

SALT = "swemera-sft-split-v1:"
VAL_PERMILLE = 50
MIN_REPOS_FOR_VAL = 5
MINI_SEED = "swemera-sft-valmini-v1:"
MINI_MAX, MINI_PER_LANG = 48, 4
RULE = (f"unit = fork-network root of the repo (lower-cased current owner/name of the root repository from the GitHub identity map; own name when unforked/unresolved). val unit iff int(sha256('{SALT}' + repo)[:8], 16) % 1000 < {VAL_PERMILLE}; every language "
        f"with >= {MIN_REPOS_FOR_VAL} units gets its smallest-hash unit as val if the hash picked none ('forced'); val_mini = at most "
        f"{MINI_MAX} val episodes, at most {MINI_PER_LANG} per language, ranked by sha256('{MINI_SEED}' + trial id), one per task first.")


def h32(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def is_val_repo_by_hash(repo: str) -> bool:
    return h32(SALT + repo.lower()) % 1000 < VAL_PERMILLE


def split_repos(repo_lang: dict[str, str]) -> tuple[set[str], dict]:
    """repo_lang: split unit (see above; the parameter keeps its old name) -> language. -> (val units, info incl. the forced ones)."""
    val = {r for r in repo_lang if is_val_repo_by_hash(r)}
    by_lang = collections.defaultdict(list)
    for r, lang in repo_lang.items():
        by_lang[lang].append(r)
    forced = {}
    for lang, repos in sorted(by_lang.items()):
        if len(repos) >= MIN_REPOS_FOR_VAL and not (val & set(repos)):
            pick = min(repos, key=lambda r: (h32(SALT + r), r))
            val.add(pick)
            forced[lang] = pick
    return val, {"forced": forced, "hash_val_repos": sorted(r for r in repo_lang if is_val_repo_by_hash(r)),
                 "repos_per_lang": {k: len(v) for k, v in sorted(by_lang.items())}}


def pick_val_mini(val_eps: list[dict]) -> list[dict]:
    out = []
    for lang in sorted({e["lang"] for e in val_eps}):
        ranked = sorted((e for e in val_eps if e["lang"] == lang), key=lambda e: (h32(MINI_SEED + e["group"]), e["group"]))
        seen_tasks, chosen = set(), []
        for e in ranked:  # first pass: one episode per task; second: fill up
            if e["task"] not in seen_tasks and len(chosen) < MINI_PER_LANG:
                chosen.append(e)
                seen_tasks.add(e["task"])
        for e in ranked:
            if e not in chosen and len(chosen) < MINI_PER_LANG:
                chosen.append(e)
        out += chosen
    out.sort(key=lambda e: (h32(MINI_SEED + e["group"]), e["group"]))
    return out[:MINI_MAX]


def load_repo_map(workdir: pathlib.Path) -> dict[str, dict]:
    """task id (e.g. "go-00005") -> {repo, instance_id, language, row}: the datagen registry (latest row per task; it
    carries the repo the pool was mined from). Tasks missing there fall back to datagen/candidates/*.jsonl by instance_id
    (repo_name)."""
    import sys
    sys.path.insert(0, str(workdir / "grpo"))
    import split as gsplit  # grpo/split.py: latest_rows (NUL/torn-line tolerant), roles
    rows = gsplit.latest_rows(workdir / "datagen/tasks/REGISTRY.jsonl")
    return {r["task_id"]: {"repo": r["repo"].lower(), "instance_id": r.get("instance_id"),
                           "language": r["language"].lower(), "row": r} for r in rows}


def candidate_repos(workdir: pathlib.Path) -> dict[str, str]:
    """instance_id (lower) -> repo (lower), from datagen/candidates/*.jsonl."""
    out = {}
    for f in sorted((workdir / "datagen/candidates").glob("*.jsonl")):
        with f.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get("instance_id") and d.get("repo_name"):
                    out[d["instance_id"].lower()] = d["repo_name"].lower()
    return out
