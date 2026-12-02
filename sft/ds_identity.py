"""Canonical repository identity and the exclusion matcher of the SFT data converter.

Why: `configs/swemera-exclusion.json` (public 49, Docker Hub extra tags, the HF SWE-MERA splits) names repositories and
instances by their owner/name AT THE TIME, and GitHub repositories get renamed, transferred and forked. A literal string match
let python-00197 (`coderamp-labs/gitingest` PR 94) through: it is `cyclotruc/gitingest-94` of HF `full` under the old name.
This module resolves every repository name that matters to GitHub's stable repository id (REST redirects follow renames and
transfers) and to its fork-network root, and matches on that.

Two commands (run `build` in the datagen image: it needs the network and `requests`; everything else is stdlib):

    sft/ds_identity.py build --out sft/data/repo-identity-<date>.json --token-file /run/secrets/github_token [--workdir W]

        Resolves every repo name in the task registry, the exclusion file (all sections) and configs/heldout-v1.json. The token
        file is read by datagen/ghapi.py (the token only goes into the Authorization header). The output never contains it.
        Resumable: a name already resolved (status ok / not_found) is kept, errors are retried.

    Stage 2 (history): GitHub's fork flag misses DETACHED forks (nhairs/python-json-logger is a copy of madzak/python-json-logger
    with the same history and fork == false). Repos of different ids that share a repository NAME (owner ignored) are the
    candidates; for each the oldest commit of the default branch (`root_commit`) is fetched, and repos with the same root commit
    are one network. This only looks at same-named repos: a detached fork that was also renamed is not found (listed as a limit
    in sft/DATA.md).

    The map (JSON): {"built": ..., "repos": {<lower-cased name>: {"status": "ok"|"not_found"|"error:...", "id", "full_name",
    "fork", "root_id", "root_full_name", ["root_commit"]}}, "origins": {<name>: [<section>, ...]}}.

The matcher (`ExclusionIndex`) is used by ds_records.py; `sft/ds_exclusion_check.py` re-derives every verdict independently.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import pathlib
import re
import sys

W_DEFAULT = "."
IDENTITY_FILE = "sft/data/repo-identity-20261110.json"


# ---------------------------------------------------------------------------------------------------------------------
# names that matter
# ---------------------------------------------------------------------------------------------------------------------

def pr_of(instance_id: str) -> int | None:
    m = re.search(r"-(\d+)$", instance_id or "")
    return int(m.group(1)) if m else None


def hf_instance_repo(iid: str) -> tuple[str, int] | None:
    """HF instance id '<owner>__<repo>-<PR>' -> ("owner/repo", PR). GitHub owner names have no '__', so the first '__'
    separates them; the PR is the digits after the last '-'."""
    if "__" not in iid:
        return None
    owner, rest = iid.split("__", 1)
    m = re.fullmatch(r"(.+)-(\d+)", rest)
    if not owner or not m:
        return None
    return f"{owner}/{m[1]}", int(m[2])


def load_json(p: pathlib.Path):
    return json.loads(p.read_text(encoding="utf-8"))


def heldout_entries(held: dict) -> list[dict]:
    alts = [t for ts in (held.get("alternates") or {}).values() for t in ts]
    return list(held["tasks"]) + alts


def registry_rows(W: pathlib.Path) -> list[dict]:
    """Latest row per task of the append-only datagen registry (same reading as grpo/split.latest_rows)."""
    latest: dict = {}
    for x in (W / "datagen/tasks/REGISTRY.jsonl").read_bytes().replace(b"\x00", b"").splitlines():
        try:
            r = json.loads(x)
        except ValueError:
            continue
        if isinstance(r, dict) and r.get("task_id") and r.get("language") and r.get("repo"):
            latest[r["task_id"]] = r
    return list(latest.values())


def dockerhub_slug_candidates(slug: str) -> list[str]:
    """'facelessuser-pymdown-extensions' -> every owner/name split at a hyphen (the slug is lossy)."""
    parts = slug.split("-")
    return [f"{'-'.join(parts[:i])}/{'-'.join(parts[i:])}" for i in range(1, len(parts))]


def needed_names(W: pathlib.Path) -> dict[str, set[str]]:
    """lower-cased 'owner/name' -> the sections that mention it."""
    out: dict[str, set[str]] = collections.defaultdict(set)
    ex = load_json(W / "configs/swemera-exclusion.json")
    for r in registry_rows(W):
        out[r["repo"].lower()].add("registry")
    for t in ex.get("public49", []):
        out[t["repo"].lower()].add("public49")
    for r in ex.get("public49_repos", []):
        out[r.lower()].add("public49_repos")
    for old, new in (ex.get("public49_repo_aliases") or {}).items():
        out[old.lower()].add("public49_repo_aliases")
        out[new.lower()].add("public49_repo_aliases")
    for pool, repos in (ex.get("hf_repos") or {}).items():
        for r in repos:
            out[r.lower()].add(f"hf_repos.{pool}")
    for pool, ids in (ex.get("hf") or {}).items():
        for i in ids:
            parsed = hf_instance_repo(i)
            if parsed:
                out[parsed[0].lower()].add(f"hf.{pool}")
    for t in ex.get("dockerhub_extra_tags", []):
        for c in dockerhub_slug_candidates(t["owner_repo_slug"]):
            out[c.lower()].add("dockerhub_slug_candidate")
    held = load_json(W / "configs/heldout-v1.json")
    for t in heldout_entries(held):
        out[t["repo"].lower()].add("heldout-v1")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# build (online)
# ---------------------------------------------------------------------------------------------------------------------

def _lookup(gh, name: str) -> dict:
    r = gh.rest_get("/repos/" + name)  # requests follows the rename / transfer redirect
    if r.status_code == 200:
        j = r.json()
        src = j.get("source") or {}
        root = src if (j.get("fork") and src.get("id")) else j
        return {"status": "ok", "id": j["id"], "full_name": j["full_name"], "fork": bool(j.get("fork")),
                "root_id": root["id"], "root_full_name": root["full_name"]}
    if r.status_code in (404, 410, 451):
        return {"status": "not_found", "http": r.status_code}
    return {"status": f"error:http{r.status_code}"}


def _root_commit(gh, full_name: str) -> str:
    """Oldest commit of the default branch: the last page of ?per_page=1 (Link header), else the only commit."""
    r = gh.rest_get(f"/repos/{full_name}/commits", params={"per_page": 1})
    if r.status_code in (404, 409):  # no such repo / empty repository
        return "none"
    if r.status_code != 200:
        return f"error:http{r.status_code}"
    last = r.links.get("last", {}).get("url")
    if last:
        r = gh.rest_get(f"/repos/{full_name}/commits", params={"per_page": 1, "page": int(re.search(r"[?&]page=(\d+)", last)[1])})
        if r.status_code != 200:
            return f"error:http{r.status_code}"
    return r.json()[0]["sha"]


def cmd_build(a):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "datagen"))
    import ghapi  # noqa: E402  (read-only reuse; reads the token file, never logs it)
    from concurrent.futures import ThreadPoolExecutor
    W = pathlib.Path(a.workdir)
    out = pathlib.Path(a.out)
    names = needed_names(W)
    cache = load_json(out)["repos"] if out.exists() else {}
    todo = sorted(n for n in names if cache.get(n, {}).get("status") not in ("ok", "not_found"))
    gh = ghapi.GitHub(a.token_file)
    print(f"{len(names)} names, {len(names) - len(todo)} cached, {len(todo)} to resolve", flush=True)

    def work(n):
        try:
            return n, _lookup(gh, n)
        except Exception as e:  # noqa: BLE001 - recorded, retried on the next run
            return n, {"status": f"error:{type(e).__name__}"}

    def save():
        doc = {"built": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "method": "GitHub REST /repos/{name} (redirects followed): stable id, fork-network root = source (fork) else itself",
               "repos": dict(sorted(cache.items())), "origins": {n: sorted(s) for n, s in sorted(names.items())}}
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(json.dumps(doc, indent=0, ensure_ascii=False))
        tmp.replace(out)

    with ThreadPoolExecutor(a.threads) as ex:
        for i, (n, res) in enumerate(ex.map(work, todo), 1):
            cache[n] = res
            if i % 200 == 0:
                save()
                print(f"{i}/{len(todo)}", flush=True)
    save()
    # stage 2: root commit of every repo whose name (owner ignored) is shared by repos of different ids
    by_name = collections.defaultdict(set)
    for n, v in cache.items():
        if v["status"] == "ok":
            by_name[n.split("/", 1)[1]].add(v["id"])
    cands = sorted(n for n, v in cache.items() if v["status"] == "ok" and len(by_name[n.split("/", 1)[1]]) > 1 and "root_commit" not in v)
    print(f"history stage: {len(cands)} repos share a name with a repo of another id", flush=True)

    def hist(n):
        try:
            return n, _root_commit(gh, cache[n]["full_name"])
        except Exception as e:  # noqa: BLE001
            return n, f"error:{type(e).__name__}"

    with ThreadPoolExecutor(a.threads) as ex:
        for n, sha in ex.map(hist, cands):
            cache[n]["root_commit"] = sha
    save()
    st = collections.Counter(v["status"] for v in cache.values())
    print(dict(st))
    bad = [n for n, v in cache.items() if v["status"].startswith("error") or str(v.get("root_commit", "")).startswith("error")]
    if bad:
        sys.exit(f"{len(bad)} lookups failed (rerun to retry): {bad[:5]}")


# ---------------------------------------------------------------------------------------------------------------------
# the identity map and the matcher (offline)
# ---------------------------------------------------------------------------------------------------------------------

class IdentityMap:
    """root(name) / split_key(name) use the NETWORK of a repo: its fork-network root (GitHub's `source`), merged with every other
    root that shares a `root_commit` with it (detached forks, stage 2 of build)."""

    def __init__(self, doc: dict, path: str = ""):
        self.path, self.built, self.repos = path, doc.get("built"), doc["repos"]
        parent: dict[int, int] = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        by_sha = collections.defaultdict(set)
        self._root_name: dict[int, str] = {}
        for v in self.repos.values():
            if v["status"] != "ok":
                continue
            find(v["root_id"])
            self._root_name.setdefault(v["root_id"], v["root_full_name"])
            sha = v.get("root_commit")
            if sha and sha != "none" and not sha.startswith("error"):
                by_sha[sha].add(v["root_id"])
        for ids in by_sha.values():
            ids = sorted(ids)
            for i in ids[1:]:
                parent[find(i)] = find(ids[0])
        self._net = {i: min(j for j in parent if find(j) == find(i)) for i in list(parent)}

    @classmethod
    def load(cls, path: pathlib.Path) -> "IdentityMap":
        return cls(load_json(path), str(path))

    def get(self, name: str) -> dict | None:
        v = self.repos.get(name.lower())
        return v if v and v["status"] == "ok" else None

    def canon(self, name: str) -> str:
        """Key of the repository itself: 'id:<repo id>', or the lower-cased name when GitHub cannot resolve it."""
        v = self.get(name)
        return f"id:{v['id']}" if v else name.lower()

    def root(self, name: str) -> str:
        """Key of the fork network: 'id:<root id>', or the lower-cased name."""
        v = self.get(name)
        return f"id:{self._net[v['root_id']]}" if v else name.lower()

    def split_key(self, name: str) -> str:
        """Unit of the train/val split: the fork-network root's current lower-cased owner/name (an unforked, unrenamed
        repo is its own root, so its key is its own name); unresolvable repos: their own name."""
        v = self.get(name)
        return self._root_name[self._net[v["root_id"]]].lower() if v else name.lower()

    def unresolved(self, names) -> list[str]:
        return sorted({n.lower() for n in names if self.get(n) is None})


class ExclusionIndex:
    """What must not be trained on, from configs/swemera-exclusion.json (all sections) and configs/heldout-v1.json, matched
    by repository identity.

    Instance-level entries (repo, PR): public49, hf.dev/lite/full/multilang, dockerhub_extra_tags (slug; the repos it can mean
    are every hyphen split that GitHub knows). Repo-level entries: public49 repos and aliases, hf_repos (as datagen's mining
    prefilter treats them), the repos of heldout-v1 tasks and alternates.

    match(repo, pr) -> list of hits {"kind", "section", "excluded"}. Kinds, strongest first:
      instance_id        same lower-cased owner/name and PR (what the old converter did)
      instance_canonical same GitHub repo id and PR (rename / transfer)
      instance_forkroot  same fork-network root and PR
      instance_name_only same repo name (owner ignored) and PR: the fallback for repos GitHub cannot resolve (can be a false
                         positive for a short, common name; every such hit is listed in the exclusion report)
      repo_*             the task's repo (exact / canonical id / fork root) is an excluded or held-out repo
    """

    def __init__(self, W: pathlib.Path, ident: IdentityMap):
        self.ident = ident
        ex = load_json(W / "configs/swemera-exclusion.json")
        held = load_json(W / "configs/heldout-v1.json")
        self.inst: list[tuple[str, int, str]] = []   # (repo, pr, "section: label")
        self.repo_level: list[tuple[str, str]] = []  # (repo, "section: label")
        for t in ex.get("public49", []):
            self.inst.append((t["repo"], int(t["pr"]), f"public49: {t['task']} {t['repo']}#{t['pr']}"))
            self.repo_level.append((t["repo"], f"public49_repo: {t['repo']}"))
        for r in ex.get("public49_repos", []):
            self.repo_level.append((r, f"public49_repos: {r}"))
        for old, new in (ex.get("public49_repo_aliases") or {}).items():
            self.repo_level += [(old, f"public49_repo_aliases: {old}"), (new, f"public49_repo_aliases: {new}")]
        hf_repo_by_key = {}
        for pool, repos in (ex.get("hf_repos") or {}).items():
            for r in repos:
                self.repo_level.append((r, f"hf_repos.{pool}: {r}"))
                hf_repo_by_key.setdefault(r.lower().replace("/", "__"), r)
        for pool, ids in (ex.get("hf") or {}).items():
            for i in ids:
                p = hf_instance_repo(i)
                if p is None:
                    raise ValueError(f"unparsable HF instance id {i!r}")
                self.inst.append((p[0], p[1], f"hf.{pool}: {i}"))
        self.dockerhub: list[tuple[str, int, str]] = []  # (slug, pr, label)
        for t in ex.get("dockerhub_extra_tags", []):
            slug, pr = t["owner_repo_slug"].lower(), int(t["pr"])
            self.dockerhub.append((slug, pr, f"dockerhub_extra_tags: {t['hub_tag']}"))
            for c in dockerhub_slug_candidates(slug):
                if ident.get(c):
                    self.inst.append((c, pr, f"dockerhub_extra_tags: {t['hub_tag']} (as {c})"))
        for t in heldout_entries(held):
            label = f"heldout-v1: {t['task_id']} {t['repo']}"
            pr = pr_of(t.get("instance_id", ""))
            if pr is not None:
                self.inst.append((t["repo"], pr, label))
            self.repo_level.append((t["repo"], label))
        # lookup tables
        self.by_exact, self.by_canon, self.by_root, self.by_name = (collections.defaultdict(list) for _ in range(4))
        for repo, pr, label in self.inst:
            self.by_exact[(repo.lower(), pr)].append(label)
            self.by_canon[(ident.canon(repo), pr)].append(label)
            self.by_root[(ident.root(repo), pr)].append(label)
            self.by_name[(repo.split("/", 1)[1].lower(), pr)].append(label)
        self.rl_exact, self.rl_canon, self.rl_root = (collections.defaultdict(list) for _ in range(3))
        for repo, label in self.repo_level:
            self.rl_exact[repo.lower()].append(label)
            self.rl_canon[ident.canon(repo)].append(label)
            self.rl_root[ident.root(repo)].append(label)
        self.by_slug = collections.defaultdict(list)
        for slug, pr, label in self.dockerhub:
            self.by_slug[(slug, pr)].append(label)

    def match(self, repo: str, pr: int | None) -> list[dict]:
        hits = []

        def add(kind, table, key):
            for label in table.get(key, ()):
                section = label.split(":", 1)[0].split(".", 1)[0]
                hits.append({"kind": kind, "section": section, "excluded": label})

        low = repo.lower()
        if pr is not None:
            add("instance_id", self.by_exact, (low, pr))
            add("instance_canonical", self.by_canon, (self.ident.canon(repo), pr))
            add("instance_forkroot", self.by_root, (self.ident.root(repo), pr))
            add("instance_name_only", self.by_name, (low.split("/", 1)[1], pr))
            add("instance_dockerhub_slug", self.by_slug, (low.replace("/", "-"), pr))
        add("repo_id", self.rl_exact, low)
        add("repo_canonical", self.rl_canon, self.ident.canon(repo))
        add("repo_forkroot", self.rl_root, self.ident.root(repo))
        seen, out = set(), []
        for h in hits:  # one entry per (kind, excluded)
            k = (h["kind"], h["excluded"])
            if k not in seen:
                seen.add(k)
                out.append(h)
        return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--workdir", default=W_DEFAULT)
    b.add_argument("--token-file", default="/run/secrets/github_token")
    b.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    {"build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
