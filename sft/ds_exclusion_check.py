"""Independent check of the SFT data's exclusion and split, written without ds_identity's matcher.

    python3 sft/ds_exclusion_check.py --data sft/data/<version> --out <json> [--workdir W] [--identity sft/data/repo-identity-<date>.json]

What it shares with the converter: the files (configs/swemera-exclusion.json, configs/heldout-v1.json, the identity map, the
registry, grpo/split.py's roles). What it does not share: the parsing of the exclusion file, the keys, the matching. Where the
converter matches with dict-of-lists tables per kind, this module turns every (repo, PR) into a set of fingerprints and
intersects sets; HF instance ids are mapped to repos through the hf_repos lists (and cross-checked against a plain split).

verify(...) is also called by ds_records.finalize: it returns the list of problems (empty = clean):
  * an episode whose task is not in the registry, has a role other than `train`, is a heldout-v1 task, or whose
    (repo, PR) / repo matches any excluded instance / repo by name, GitHub repo id, fork-network root, or name-only + PR;
  * a fork network (root id, else name) that holds episodes on both sides of the split;
  * a fork network that holds episodes and is also the network of a public-49 repo or of a heldout-v1 task / alternate.
The CLI also recomputes the registry-wide hit list and compares its task set with the converter's exclusion_registry.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "grpo"))


def _json(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))


def _registry(W):
    latest = {}
    for line in (W / "datagen/tasks/REGISTRY.jsonl").read_bytes().replace(b"\x00", b"").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and r.get("task_id") and r.get("language") and r.get("repo"):
            latest[r["task_id"]] = r
    return latest


class World:
    def __init__(self, W: pathlib.Path, identity_file: pathlib.Path):
        self.W = W
        doc = _json(identity_file)  # re-read from disk, not the converter's in-memory object
        self.idmap = {k.lower(): dict(v) for k, v in doc["repos"].items() if v.get("status") == "ok"}
        # network = fork root, merged with every root that shares a root commit (detached forks): relabel root_id by that class
        cls = {}  # root id -> class representative (own implementation: iterate to a fixed point)
        for v in self.idmap.values():
            cls[v["root_id"]] = v["root_id"]
        shas = collections.defaultdict(set)
        for v in self.idmap.values():
            s = v.get("root_commit")
            if s and s != "none" and not str(s).startswith("error"):
                shas[s].add(v["root_id"])
        changed = True
        while changed:
            changed = False
            for ids in shas.values():
                m = min(cls[i] for i in ids)
                for i in ids:
                    if cls[i] != m:
                        cls[i] = m
                        changed = True
            for i in list(cls):  # propagate through classes
                if cls[cls[i]] < cls[i]:
                    cls[i] = cls[cls[i]]
                    changed = True
        for v in self.idmap.values():
            v["root_id"] = cls[v["root_id"]]
        self.excl = _json(W / "configs/swemera-exclusion.json")
        self.held = _json(W / "configs/heldout-v1.json")
        self._excluded()

    # --- fingerprints --------------------------------------------------------------------------------------------------
    def repo_fp(self, repo: str) -> set:
        low = repo.lower()
        fp = {("rstr", low)}
        v = self.idmap.get(low)
        if v:
            fp |= {("rid", v["id"]), ("rroot", v["root_id"])}
        else:
            fp.add(("rroot", low))  # unresolved: its own name stands for its network
        return fp

    def inst_fp(self, repo: str, pr: int) -> set:
        low = repo.lower()
        fp = {("istr", low, pr), ("iname", low.split("/", 1)[1], pr), ("islug", low.replace("/", "-"), pr)}
        v = self.idmap.get(low)
        if v:
            fp |= {("iid", v["id"], pr), ("iroot", v["root_id"], pr)}
        return fp

    def _excluded(self):
        ex = self.excl
        self.inst = []  # (label, repo, pr)
        self.repos = []  # (label, repo)
        for t in ex["public49"]:
            self.inst.append((f"public49 {t['task']}", t["repo"], int(t["pr"])))
            self.repos.append((f"public49 {t['task']}", t["repo"]))
        for r in ex["public49_repos"]:
            self.repos.append(("public49_repos", r))
        for old, new in ex["public49_repo_aliases"].items():
            self.repos += [("public49_repo_aliases", old), ("public49_repo_aliases", new)]
        by_key = {}
        for pool, lst in ex["hf_repos"].items():
            for r in lst:
                self.repos.append((f"hf_repos.{pool}", r))
                by_key[r.lower().replace("/", "__")] = r
        for pool, ids in ex["hf"].items():
            for iid in ids:
                m = re.fullmatch(r"(.+)-(\d+)", iid)
                pr = int(m[2])
                # map through the hf_repos names ('owner__name'); fall back to splitting at the first '__' and require both to agree
                repo = by_key.get(m[1].lower())
                owner, _, rest = m[1].partition("__")
                plain = f"{owner}/{rest}"
                if repo is not None and repo.lower() != plain.lower():
                    raise AssertionError(f"HF id {iid}: {repo} vs {plain}")
                self.inst.append((f"hf.{pool} {iid}", repo or plain, pr))
        self.slug_pr = [(t["owner_repo_slug"].lower(), int(t["pr"]), t["hub_tag"]) for t in ex["dockerhub_extra_tags"]]
        held_entries = list(self.held["tasks"]) + [t for ts in self.held["alternates"].values() for t in ts]
        self.held_ids = {t["task_id"] for t in held_entries}
        self.held_repos = [(f"heldout-v1 {t['task_id']}", t["repo"]) for t in held_entries]
        for t in held_entries:
            m = re.search(r"-(\d+)$", t["instance_id"])
            self.inst.append((f"heldout-v1 {t['task_id']}", t["repo"], int(m[1])))
        self.public_roots = set()
        for _, r in self.repos:
            if _.startswith("public49"):
                self.public_roots |= {x for x in self.repo_fp(r) if x[0] == "rroot"}
        self.held_roots = set()
        for _, r in self.held_repos:
            self.held_roots |= {x for x in self.repo_fp(r) if x[0] == "rroot"}
        # excluded fingerprint -> labels
        self.inst_index = collections.defaultdict(set)
        for label, repo, pr in self.inst:
            for fp in self.inst_fp(repo, pr):
                self.inst_index[fp].add(label)
            # dockerhub slugs may mean any hyphen split that GitHub knows: handled below via slug
        self.repo_index = collections.defaultdict(set)
        for label, repo in self.repos + self.held_repos:
            for fp in self.repo_fp(repo):
                self.repo_index[fp].add(label)
        self.slug_index = collections.defaultdict(set)
        for slug, pr, tag in self.slug_pr:
            self.slug_index[(slug, pr)].add(f"dockerhub_extra_tags {tag}")
            parts = slug.split("-")
            for i in range(1, len(parts)):
                cand = f"{'-'.join(parts[:i])}/{'-'.join(parts[i:])}"
                if cand in self.idmap:  # a split GitHub knows: its identity stands for the slug
                    for fp in self.inst_fp(cand, pr):
                        self.inst_index[fp].add(f"dockerhub_extra_tags {tag}")

    def hits(self, repo: str, pr: int | None) -> set:
        """-> {(label, how)}: every excluded instance / repo this (repo, PR) coincides with, by fingerprint."""
        out = set()
        if pr is not None:
            for fp in self.inst_fp(repo, pr):
                for label in self.inst_index.get(fp, ()):
                    out.add((label, fp[0]))
            for label in self.slug_index.get((repo.lower().replace("/", "-"), pr), ()):
                out.add((label, "islug"))
        for fp in self.repo_fp(repo):
            for label in self.repo_index.get(fp, ()):
                out.add((label, fp[0]))
        return out

    def network(self, repo: str):
        low = repo.lower()
        v = self.idmap.get(low)
        return ("root", v["root_id"]) if v else ("name", low)


def verify(W: pathlib.Path, identity_file: pathlib.Path, eps: list[dict], sides: dict[str, list[dict]]) -> list[dict]:
    import split as gsplit
    world = World(W, identity_file)
    reg = _registry(W)
    cfg = gsplit.load_config(W / "configs/grpo-split.json")
    rows = list(reg.values())
    eval_ids = set(gsplit.eval_set(rows, cfg))
    held = gsplit.heldout_repos(rows, cfg)
    problems = []
    for e in eps:
        r = reg.get(e["task"])
        if r is None:
            problems.append({"episode": e["group"], "problem": "task not in registry"})
            continue
        if gsplit.role(r, cfg, eval_ids, held) != "train" or e["task"] in world.held_ids:
            problems.append({"episode": e["group"], "task": e["task"], "problem": "role is not train / heldout-v1 task"})
        m = re.search(r"-(\d+)$", r.get("instance_id") or "")
        if m is None:
            problems.append({"episode": e["group"], "problem": "no PR in instance id"})
            continue
        got = world.hits(r["repo"], int(m[1]))
        if got:
            problems.append({"episode": e["group"], "task": e["task"], "repo": r["repo"], "problem": "matches an excluded instance or repo",
                             "hits": sorted(got)[:6]})
    nets = collections.defaultdict(set)
    for side, rows_ in sides.items():
        for e in rows_:
            nets[world.network(reg[e["task"]]["repo"])].add(side)
    for net, s in nets.items():
        if len(s) > 1:
            problems.append({"problem": "fork network on both sides of the split", "network": net, "sides": sorted(s)})
    for e in eps:
        net = world.network(reg[e["task"]]["repo"])
        if ("rroot", net[1]) in world.public_roots | world.held_roots:
            problems.append({"episode": e["group"], "problem": "fork network is a public-49 or heldout-v1 network", "network": net})
    return problems


def registry_report(W, identity_file):
    world = World(W, identity_file)
    reg = _registry(W)
    out = {}
    for t, r in reg.items():
        m = re.search(r"-(\d+)$", r.get("instance_id") or "")
        h = world.hits(r["repo"], int(m[1]) if m else None)
        if h:
            out[t] = sorted(h)
    return out, world


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default=".")
    ap.add_argument("--identity", default="")
    a = ap.parse_args()
    W = pathlib.Path(a.workdir)
    data = W / a.data
    ident = W / (a.identity or _json(data / "report.json")["identity"]["file"])
    ld = lambda n: [json.loads(x) for x in (data / f"{n}.jsonl").read_text().splitlines()]  # noqa: E731
    eps, train, val = ld("all"), ld("train"), ld("val")
    problems = verify(W, ident, eps, {"train": train, "val": val})
    hits, world = registry_report(W, ident)
    conv = _json(data / "exclusion_registry.json")
    conv_tasks = {h["task"] for h in conv["hits"]}
    both = {"only_in_converter_report": sorted(conv_tasks - set(hits)), "only_in_checker": sorted(set(hits) - conv_tasks)}
    # every hit of the registry that is not a heldout-v1 task matching itself: by how it matched
    kinds = collections.Counter()
    for t, hs in hits.items():
        for label, how in hs:
            kinds[(label.split(" ")[0].split(".")[0], how)] += 1
    reg = _registry(W)
    nonheld = {t: [(l, how) for l, how in hs if not l.startswith("heldout-v1")] for t, hs in hits.items()}
    nonheld = {t: v for t, v in nonheld.items() if v}
    heldout_leaks = {t: v for t, v in nonheld.items() if t in world.held_ids}
    ep_tasks = {e["task"] for e in eps}
    rep = {"data": a.data, "identity": ident.name, "episodes": len(eps), "problems": problems,
           "registry_tasks": len(reg), "registry_tasks_with_any_hit": len(hits), "registry_tasks_with_non_heldout_hit": len(nonheld),
           "converter_vs_checker": both, "hit_kinds_by_section_and_fingerprint": {f"{k[0]}/{k[1]}": v for k, v in sorted(kinds.items())},
           "heldout_v1_tasks_or_alternates_matching_public_hf_dockerhub": heldout_leaks,
           "registry_tasks_with_non_heldout_hit_in_this_version": sorted(t for t in nonheld if t in ep_tasks)}
    pathlib.Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: (v if not isinstance(v, (dict, list)) or len(json.dumps(v)) < 400 else f"<{len(v)} entries>") for k, v in rep.items()}, indent=1))
    if problems or both["only_in_converter_report"] or both["only_in_checker"]:
        sys.exit("exclusion / split check FAILED")


if __name__ == "__main__":
    main()
