#!/usr/bin/env python3
"""SWE-MERA task collection, stages 1-4 (repo search, issue<->PR mapping, metadata filter, patch extraction).

Replica of MERA-Evaluation/repotest `collect/step1..4` (see README.md for the exact list of deviations).
Read-only against GitHub. Everything is append-only JSONL under --data-dir and resumable.

  mine.py run     --languages all --targets 300,1000,2000     streaming pipeline (search + stages 2-4)
  mine.py search  --languages python                           stage 1 only
  mine.py funnel  [--write-readme]                             per-language funnel table
  mine.py status                                               compact progress
  mine.py spotcheck --language go --n 5 [--git]                re-verify random candidates against the API
  mine.py regexps                                              print the per-language test-file regexps
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import heapq
import json
import logging
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, deque
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import ghapi  # noqa: E402
import rules  # noqa: E402
from ghapi import GitHub, GitHubError, NotFound  # noqa: E402

log = logging.getLogger("mine")

_GQL_CACHE: Dict[str, str] = {}


def gql_text(name: str) -> str:
    if name not in _GQL_CACHE:
        with open(os.path.join(HERE, "gql", name + ".gql"), encoding="utf-8") as f:
            _GQL_CACHE[name] = "\n".join(l for l in f.read().splitlines() if not l.lstrip().startswith("#"))
    return _GQL_CACHE[name]


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# =============================================================================================
# JSONL helpers
# =============================================================================================
class JsonlFile:
    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._checked = False

    def _ensure_newline(self) -> None:
        # a crash can leave a partial last line; terminate it so the next record starts on its own line
        if self._checked:
            return
        self._checked = True
        try:
            with open(self.path, "rb") as f:
                f.seek(0, os.SEEK_END)
                if f.tell() > 0:
                    f.seek(-1, os.SEEK_END)
                    if f.read(1) != b"\n":
                        with open(self.path, "ab") as g:
                            g.write(b"\n")
        except FileNotFoundError:
            pass

    def append(self, rows: List[dict]) -> None:
        if not rows:
            return
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        with self.lock:
            self._ensure_newline()
            with open(self.path, "a", encoding="utf-8", errors="replace") as f:
                f.write(data)

    def read(self):
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    log.warning("skipping unparsable line in %s", self.path)


# =============================================================================================
# Stage 1: search windows
# =============================================================================================
STAR_BREAKS = [10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120, 10240, 20480, 40960]
SEARCH_CAP = 1000  # GitHub search returns at most 1000 results per query (hard API limit)

Window = Tuple[dt.date, dt.date, int, Optional[int]]


def wkey(w: Window) -> str:
    return f"{w[0]}..{w[1]}|{w[2]}..{w[3] if w[3] is not None else '*'}"


def split_window(w: Window) -> List[Window]:
    """Date bisection; a single day is split by stars."""
    lo, hi, a, b = w
    if lo < hi:
        mid = lo + dt.timedelta(days=(hi - lo).days // 2)
        return [(lo, mid, a, b), (mid + dt.timedelta(days=1), hi, a, b)]
    cand = [x for x in STAR_BREAKS if x > a and (b is None or x <= b)]
    if cand:
        m = cand[len(cand) // 2]
    elif b is None:
        m = a * 2
    elif b > a:
        m = (a + b + 1) // 2
    else:
        return []
    return [(lo, hi, a, m - 1), (lo, hi, m, b)]


class SearchPlan:
    """Window tree over (created date x stars) for one language. State = append-only event log, so a
    restart replays probes/fetches instead of repeating them."""

    def __init__(self, lang: "Lang"):
        self.lang = lang
        cfg = lang.ctx.cfg
        self.root: Window = (dt.date.fromisoformat(cfg.created_from), dt.date.fromisoformat(cfg.created_to),
                             cfg.min_stars, None)
        self.f = lang.search_f
        self.probe: Dict[str, int] = {}
        self.done: Dict[str, int] = {}
        self.root_counts: Dict[str, int] = {}
        self.truncated: List[str] = []
        for ev in self.f.read():
            op = ev.get("op")
            if op == "probe":
                self.probe[ev["k"]] = ev["n"]
            elif op == "done":
                self.done[ev["k"]] = ev["n"]
            elif op == "root":
                self.root_counts = {"all": ev["all"], "active": ev["active"]}
            elif op == "trunc":
                self.truncated.append(ev["k"])

    def query(self, w: Window, pushed: bool = True) -> str:
        cfg = self.lang.ctx.cfg
        lo, hi, a, b = w
        parts = [f"language:{self.lang.name}", f"stars:{a}..{b}" if b is not None else f"stars:>={a}",
                 f"forks:>={cfg.min_forks}", f"created:{lo}..{hi}"]
        if pushed and cfg.pushed_since:
            parts.append(f"pushed:>={cfg.pushed_since}")
        return " ".join(parts)

    def walk(self):
        """-> (ready leaves [(window, count)], windows still to probe)."""
        ready, open_ = [], []
        stack = [self.root]
        while stack:
            w = stack.pop()
            k = wkey(w)
            if k in self.done:
                continue
            n = self.probe.get(k)
            if n is None:
                open_.append(w)
            elif n == 0:
                continue
            elif n <= SEARCH_CAP:
                ready.append((w, n))
            else:
                ch = split_window(w)
                if ch:
                    stack.extend(ch)
                else:
                    ready.append((w, n))  # unavoidable truncation (>1000 repos on one day and star value)
        # depth-first: probe the narrowest window first (the freshest split), so a fetchable leaf appears after
        # ~log2(n/1000) probes instead of after probing the whole tree level by level
        open_.sort(key=lambda w: ((w[1] - w[0]).days, -w[0].toordinal(), w[2]))
        return ready, open_

    def complete(self) -> bool:
        ready, open_ = self.walk()
        return not ready and not open_ and bool(self.root_counts)


# =============================================================================================
# Boost: repos with a validated task in the build registry
# =============================================================================================
def read_registry(path: str) -> List[dict]:
    """Latest row per task_id of the append-only build registry; NUL runs and torn lines are skipped (like grpo/split.py)."""
    latest: Dict[str, dict] = {}
    with open(path, "rb") as f:
        for x in f.read().replace(b"\x00", b"").splitlines():
            try:
                r = json.loads(x)
            except ValueError:
                continue
            if isinstance(r, dict) and r.get("task_id") and r.get("language") and r.get("repo"):
                latest[r["task_id"]] = r
    return list(latest.values())


def load_split_module() -> Any:
    import importlib.util
    spec = importlib.util.spec_from_file_location("grpo_split", os.path.join(HERE, "..", "grpo", "split.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def boosted_repos(rows: List[dict], sp: Any, scfg: dict) -> Tuple[Dict[str, Tuple[str, str]], Counter]:
    """{repo.lower(): (language, repo)} for repos with a row of status "validated" that can be trained on, and a Counter of the
    repos skipped because they could never be (eval repo, held-out language, repo with a held-out-language task)."""
    held = sp.heldout_repos(rows, scfg)
    out: Dict[str, Tuple[str, str]] = {}
    skipped: Counter = Counter()
    seen_skip: set = set()
    for r in rows:
        if r.get("status") != "validated":
            continue
        repo, lang = r["repo"], r["language"].lower()
        why = ("skip_heldout_language" if lang in scfg["heldout_languages"] else
               "skip_heldout_repo" if repo.lower() in held else
               "skip_eval_repo" if sp.is_eval_repo(repo, scfg) else None)
        if why:
            if repo.lower() not in seen_skip:
                seen_skip.add(repo.lower())
                skipped[why] += 1
            continue
        out[repo.lower()] = (lang, repo)
    return out, skipped


# =============================================================================================
# Per-language state
# =============================================================================================
class Lang:
    def __init__(self, key: str, ctx: "Ctx"):
        self.key = key
        self.ctx = ctx
        self.name, self.max_target = rules.LANGS[key]
        self.max_target = ctx.language_targets.get(key, self.max_target)
        d = ctx.cfg.data_dir
        self.repos_f = JsonlFile(f"{d}/repos/{key}.jsonl")
        self.pairs_f = JsonlFile(f"{d}/pairs/{key}.jsonl")
        self.cands_f = JsonlFile(f"{d}/candidates/{key}.jsonl")
        self.done_f = JsonlFile(f"{d}/state/repos_{key}.jsonl")
        self.search_f = JsonlFile(f"{d}/state/search_{key}.jsonl")
        self.lock = threading.Lock()
        self.queue: list = []  # heap of (-activity, random, seq, repo)
        self.queued: set = set()
        self._seq = 0
        self.page_size = 50  # search page size; halved on RESOURCE_LIMITS_EXCEEDED (100 is too heavy with languages)
        self.inflight = 0
        self.done: Dict[str, str] = {}
        self.fails: Counter = Counter()
        self.pair_ids: set = set()
        self.cand_ids: set = set()
        self.seen: set = set()
        self.skip: Counter = Counter()
        self.plan = SearchPlan(self)
        self._load()

    def _load(self) -> None:
        for r in self.done_f.read():
            if r.get("mode", "timeline") == self.ctx.cfg.scan_mode:  # a repo done in the other mode is re-examined
                self.done[r["repo"]] = r.get("status", "ok")
        for r in self.pairs_f.read():
            self.pair_ids.add(r["task_id"])
        for r in self.cands_f.read():
            self.cand_ids.add(r["instance_id"])
        pending = []
        for r in self.repos_f.read():
            self.seen.add(r["nameWithOwner"])
            if self.eligible(r) and (r["nameWithOwner"] not in self.done or
                                     (self.ctx.cfg.retry_errors and self.done[r["nameWithOwner"]] == "error")):
                pending.append(r)
        random.Random(self.ctx.cfg.seed).shuffle(pending)
        for r in pending:
            self._enqueue(r)
        log.info("%s: %d repos on disk, %d queued, %d processed, %d pairs, %d candidates", self.key, len(self.seen),
                 len(self.queue), len(self.done), len(self.pair_ids), len(self.cand_ids))

    def eligible(self, repo: dict) -> bool:
        return rules.repo_skip_reason(repo, self.name, self.ctx.excl, self.ctx.cfg.keep_noassertion) is None

    def repo_node(self, name: str) -> Optional[dict]:
        """The stored stage-1 row of a repo (case-insensitive), or None."""
        low = name.lower()
        for r in self.repos_f.read():
            if r["nameWithOwner"].lower() == low:
                return r
        return None

    @staticmethod
    def activity(repo: dict) -> int:
        """min(closed issues, merged PRs): a repo needs both to yield (issue, PR) pairs."""
        return min((repo.get("closedIssues") or {}).get("totalCount") or 0, (repo.get("mergedPRs") or {}).get("totalCount") or 0)

    def _enqueue(self, repo: dict) -> None:
        n = repo["nameWithOwner"]
        if n not in self.queued:
            self.queued.add(n)
            self._seq += 1
            heapq.heappush(self.queue, (-self.activity(repo), random.random(), self._seq, repo))

    # -- stage 1 output -------------------------------------------------------------------------
    def add_search_nodes(self, nodes: List[dict], period: str) -> int:
        rows, fresh = [], []
        for node in nodes:
            if not node or "nameWithOwner" not in node:
                continue
            n = node["nameWithOwner"]
            if n in self.seen:
                continue
            self.seen.add(n)
            langs = node.pop("languages", None) or {}
            node["lang_dict"] = {e["node"]["name"]: e["size"] for e in langs.get("edges", [])}
            node["lang_total_bytes"] = langs.get("totalSize")
            node["_period"] = period
            node["_search_params"] = {"language": self.name, "stars_min": self.ctx.cfg.min_stars,
                                      "forks_min": self.ctx.cfg.min_forks, "pushed_since": self.ctx.cfg.pushed_since,
                                      "date_range": period}
            rows.append(node)
            if self.eligible(node):
                fresh.append(node)
        self.repos_f.append(rows)
        random.Random(f"{self.ctx.cfg.seed}:{period}").shuffle(fresh)
        with self.lock:
            for r in fresh:
                if r["nameWithOwner"] not in self.done:
                    self._enqueue(r)
        return len(rows)

    def search_step(self, force_fetch: bool = False) -> bool:
        """One search action (probe or fetch a window). Returns False when there is nothing to do now."""
        cfg = self.ctx.cfg
        gh = self.ctx.gh
        plan = self.plan
        if not plan.root_counts:
            w = plan.root
            self.ctx.throttle()
            n_all = gh.graphql(gql_text("search_count"), {"searchQuery": plan.query(w, pushed=False)})["data"]["search"]["repositoryCount"]
            self.ctx.throttle()
            n_act = gh.graphql(gql_text("search_count"), {"searchQuery": plan.query(w)})["data"]["search"]["repositoryCount"]
            plan.root_counts = {"all": n_all, "active": n_act}
            self.search_f.append([{"op": "root", "all": n_all, "active": n_act, "t": utcnow()}])
            log.info("%s: GitHub has %d repos with >=%d stars/forks (created %s..%s), %d pushed since %s",
                     self.key, n_all, cfg.min_stars, cfg.created_from, cfg.created_to, n_act, cfg.pushed_since)
            return True
        ready, open_ = plan.walk()
        with self.lock:
            qlen = len(self.queue)
        need = force_fetch or qlen < cfg.queue_low  # idle while enough repos are queued: every search call costs 1 point
        if ready and need:
            w, n = random.choice(ready)
            self._fetch_window(w, n)
            return True
        if open_ and need:
            w = open_[0]
            self.ctx.throttle()
            n = gh.graphql(gql_text("search_count"), {"searchQuery": plan.query(w)})["data"]["search"]["repositoryCount"]
            plan.probe[wkey(w)] = n
            self.search_f.append([{"op": "probe", "k": wkey(w), "n": n}])
            return True
        return False

    def _fetch_window(self, w: Window, count: int) -> None:
        gh = self.ctx.gh
        plan = self.plan
        key = wkey(w)
        cursor, fetched, pages, fetched_total = None, 0, 0, 0
        total = 0
        while True:
            self.ctx.throttle()
            try:
                d = gh.graphql(gql_text("search_repos"), {"searchQuery": plan.query(w), "maxResults": self.page_size,
                                                          "cursor": cursor})
            except GitHubError as e:
                if e.transient and self.page_size > 10:
                    self.page_size = max(10, self.page_size // 2)
                    log.warning("%s: search page too heavy (%s); page size -> %d", self.key, str(e)[:80], self.page_size)
                    continue
                raise
            s = d["data"]["search"]
            total = s["repositoryCount"]
            nodes = [e["node"] for e in s["edges"]]
            fetched += self.add_search_nodes(nodes, key)
            fetched_total += len(nodes)
            pages += 1
            if not s["pageInfo"]["hasNextPage"] or fetched_total >= SEARCH_CAP:
                break
            cursor = s["pageInfo"]["endCursor"]
        if total > SEARCH_CAP:
            plan.truncated.append(key)
            self.search_f.append([{"op": "trunc", "k": key, "count": total}])
            log.warning("%s: window %s has %d repos (> %d): truncated", self.key, key, total, SEARCH_CAP)
        plan.done[key] = fetched
        self.search_f.append([{"op": "done", "k": key, "n": fetched, "count": total, "t": utcnow()}])
        log.info("%s: window %s: %d new repos (%d results, %d pages); queue=%d", self.key, key, fetched, total, pages,
                 len(self.queue))

    # -- state ----------------------------------------------------------------------------------
    def cand_count(self) -> int:
        return len(self.cand_ids)

    def exhausted(self) -> bool:
        with self.lock:
            return not self.queue and self.inflight == 0 and (self.ctx.no_search or self.plan.complete())


# =============================================================================================
# Context
# =============================================================================================
class Ctx:
    def __init__(self, cfg: argparse.Namespace, need_api: bool = True):
        self.cfg = cfg
        self.stop = threading.Event()
        self.no_search = getattr(cfg, "no_search", False)
        if not hasattr(cfg, "scan_until_pairs"):
            cfg.scan_until_pairs = 0
        for k, v in (("scan_mode", "timeline"), ("linked_pages", 3)):
            if not hasattr(cfg, k):
                setattr(cfg, k, v)
        self.merged_after_iso = f"{cfg.merged_after}T00:00:00Z"
        self.merged_before_iso = f"{cfg.merged_before}T23:59:59Z"
        self.excl = rules.Exclusions.load(cfg.exclusion_file)
        self.gh = GitHub(cfg.token_file, graphql_concurrency=getattr(cfg, "graphql_concurrency", 3)) if need_api else None
        keys = list(rules.LANGS) if cfg.languages == "all" else [k.strip() for k in cfg.languages.split(",")]
        for k in keys:
            if k not in rules.LANGS:
                raise SystemExit(f"unknown language {k!r}; choose from {', '.join(rules.LANGS)}")
        self.language_targets = {}
        overrides = getattr(cfg, "language_targets", "") or ""
        for item in overrides.split(",") if overrides else []:
            key, sep, value = item.partition("=")
            key, value = key.strip(), value.strip()
            if not sep or key not in keys or key in self.language_targets or not value.isascii() or not value.isdigit() or int(value) <= 0:
                raise SystemExit(f"invalid --language-targets entry {item!r}: use unique selected languages with positive integer targets")
            self.language_targets[key] = int(value)
        self.langs: Dict[str, Lang] = {k: Lang(k, self) for k in keys}
        self.rung = 0
        self.targets = [int(x) for x in getattr(cfg, "targets", "300").split(",")]
        self.sched_lock = threading.Lock()
        prio = [k.strip() for k in (getattr(cfg, "priority", "") or "").split(",") if k.strip()]
        self.weight = {k: (getattr(cfg, "priority_weight", 3.0) if k in prio else 1.0) for k in self.langs}
        for item in (getattr(cfg, "lang_weights", "") or "").split(","):  # explicit weights win over --priority
            if item.strip():
                k, _, w = item.partition("=")
                if k.strip() in self.weight:
                    self.weight[k.strip()] = float(w)
        self._search_lock = threading.Lock()
        self._next_search = 0.0
        # boost: repos with a validated task in the build registry get --boost-cap candidates instead of --cap
        self.boost_q: deque = deque()  # (Lang, repo node) waiting for a boost pass
        self.boost_seen: set = set()  # lower-case names of repos queued, running or done (state/boost.jsonl)
        self.boost_running = 0
        self.boost_fails: Counter = Counter()
        self.active: set = set()  # (lang key, repo) in a worker right now
        self.boost_f: Optional[JsonlFile] = None
        self.split: Any = None
        self.split_cfg: Optional[dict] = None
        if getattr(cfg, "boost_cap", 0) > 0:
            self.boost_f = JsonlFile(f"{cfg.data_dir}/state/boost.jsonl")
            for r in self.boost_f.read():
                if r.get("status") == "ok" and r.get("cap", 0) >= cfg.boost_cap:
                    self.boost_seen.add(r["repo"].lower())

    def lang_for(self, registry_language: str) -> Optional["Lang"]:
        low = registry_language.lower()
        if low in self.langs:
            return self.langs[low]
        for k, L in self.langs.items():
            if L.name.lower() == low:
                return L
        return None

    def release(self, L: "Lang", full: str) -> None:
        with self.sched_lock:
            self.active.discard((L.key, full))

    def refresh_boost(self) -> dict:
        """Read the build registry and queue boost passes for repos with a validated task (strict or relaxed, judged or not)
        that can be trained on: not an eval repo, not a held-out language or a repo with a held-out-language task
        (grpo/split.py decides). Fails closed: without the split module nothing is boosted."""
        cfg = self.cfg
        if self.split is None:
            self.split = load_split_module()
            self.split_cfg = self.split.load_config(cfg.split_config)
        path = cfg.boost_registry or f"{cfg.data_dir}/tasks/REGISTRY.jsonl"
        if not os.path.exists(path):
            return {"registry": "missing"}
        rows = read_registry(path)
        want, skipped = boosted_repos(rows, self.split, self.split_cfg)
        st: Counter = Counter(skipped)
        st["registry_tasks"] = len(rows)
        st["boostable_repos"] = len(want)
        for low, (lang, repo) in sorted(want.items()):
            if low in self.boost_seen:
                st["already_queued_or_done"] += 1
                continue
            L = self.lang_for(lang)
            if L is None:
                st["language_not_mined"] += 1
                continue
            node = L.repo_node(repo)
            if node is None:
                st["not_in_repos_file"] += 1
                log.warning("[boost] %s %s is not in repos/%s.jsonl", lang, repo, L.key)
                continue
            self.boost_seen.add(low)
            if not L.eligible(node):
                st["not_eligible"] += 1
                continue
            with self.sched_lock:
                self.boost_q.append((L, node))
            st["queued_now"] += 1
            log.info("[boost] queued %s %s", L.key, node["nameWithOwner"])
        return dict(st)

    def throttle(self) -> None:
        """Global pacing of search requests (all languages share it): one every --search-interval seconds."""
        with self._search_lock:
            now = time.time()
            wait = self._next_search - now
            self._next_search = max(now, self._next_search) + self.cfg.search_interval
        if wait > 0:
            time.sleep(wait)

    def target(self, L: Lang) -> int:
        return min(self.targets[self.rung], L.max_target)

    # scheduler: pick the language furthest below its target that still has queued repos
    def next_task(self) -> Optional[Tuple[Lang, dict, bool]]:
        """(language, repo, is_boost). Boost passes go first, on at most --boost-workers workers."""
        with self.sched_lock:
            if self.boost_q and self.boost_running < getattr(self.cfg, "boost_workers", 0):
                for i, (L, repo) in enumerate(self.boost_q):
                    if (L.key, repo["nameWithOwner"]) not in self.active:  # not in a normal pass right now
                        del self.boost_q[i]
                        self.boost_running += 1
                        self.active.add((L.key, repo["nameWithOwner"]))
                        with L.lock:
                            L.inflight += 1
                        return L, repo, True
            if (self.boost_q or self.boost_running) and self.gh is not None and getattr(self.cfg, "boost_reserve", 0):
                left = self.gh.gate.remaining_min("graphql")
                if left is not None and left < self.cfg.boost_reserve:
                    return None  # the last GraphQL points of this window belong to the boost passes
            best, best_score = None, None
            for L in self.langs.values():
                if L.cand_count() >= self.target(L):
                    continue
                with L.lock:
                    if not L.queue:
                        continue
                    score = (L.cand_count() + 0.5 * L.inflight) / max(1.0, self.target(L) * self.weight[L.key])
                if best_score is None or score < best_score:
                    best, best_score = L, score
            if best is None:
                return None
            with best.lock:
                repo = heapq.heappop(best.queue)[3]
                best.queued.discard(repo["nameWithOwner"])
                best.inflight += 1
            self.active.add((best.key, repo["nameWithOwner"]))
            return best, repo, False

    def rung_finished(self) -> bool:
        for L in self.langs.values():
            if L.cand_count() >= self.target(L):
                continue
            if not L.exhausted():
                return False
        return True


# =============================================================================================
# Stage 2: issue timelines -> mappings
# =============================================================================================
def scan_issues(ctx: Ctx, owner: str, name: str, until_pairs: Optional[int] = None,
                pages: Optional[int] = None) -> Tuple[List[dict], Counter]:
    """repotest `fetch_repo_pr_issue_map`: closed issues, UPDATED_AT desc, stop at the first issue updated
    before `closed_after` (= start of the merge window). `until_pairs` overrides --scan-until-pairs, `pages` --max-issue-pages."""
    gh = ctx.gh
    if until_pairs is None:
        until_pairs = ctx.cfg.scan_until_pairs
    max_pages = pages if pages is not None else ctx.cfg.max_issue_pages
    c: Counter = Counter()
    mappings: List[dict] = []
    cursor, size = None, 100
    while True:
        try:
            d = gh.graphql(gql_text("issue_pr_map"), {"owner": owner, "name": name, "cursor": cursor,
                                                      "timelineAfter": None, "first": size}, retries=2)
        except GitHubError as e:
            if e.transient and size > 10 and not isinstance(e, NotFound):
                size //= 2
                c["page_size_halved"] += 1
                continue
            raise
        repo = d["data"]["repository"]
        if repo is None:
            raise NotFound("repository is null")
        conn = repo["issues"]
        c["scan_pages"] += 1
        stop = False
        for edge in conn["edges"]:
            node = edge["node"]
            if node["updatedAt"] and node["updatedAt"] < ctx.merged_after_iso:
                stop = True
                break
            c["issues_scanned"] += 1
            if node["timelineItems"]["pageInfo"]["hasNextPage"]:
                c["timeline_truncated_issues"] += 1  # repotest reads only the first 10 events too
            for m in rules.extract_pr_issue_mappings(node, owner, name):
                m["issue_created_at"] = node["createdAt"]
                m["issue_closed_at"] = node["closedAt"]
                m["issue_updated_at"] = node["updatedAt"]
                m["issue_title"] = node["title"]
                mappings.append(m)
        if stop or not conn["pageInfo"]["hasNextPage"]:
            break
        if until_pairs:
            acc, _ = rules.analyse_pairs(mappings, ctx.merged_after_iso, ctx.merged_before_iso)
            if len(acc) >= until_pairs:
                c["scan_early_stop"] += 1  # DEVIATION (cost): the cap keeps 3 candidates per repo anyway
                break
        if max_pages and c["scan_pages"] >= max_pages:
            c["scan_page_cap_hit"] += 1
            break
        cursor = conn["pageInfo"]["endCursor"]
    return mappings, c


def _day(iso_date: str, delta: int) -> str:
    return (dt.date.fromisoformat(iso_date) + dt.timedelta(days=delta)).isoformat()


def scan_linked(ctx: Ctx, owner: str, name: str, until_pairs: Optional[int] = None,
                pages: Optional[int] = None) -> Tuple[List[dict], Counter]:
    """Fast stage 2 (`--scan-mode search`): closed issues with a closing PR (`linked:pr`) from the search index,
    newest update first, at most `--linked-pages` pages of 100, stopping early once `--scan-until-pairs` pairs pass the
    1:1 / primary rules. Same timeline fields as `scan_issues`. DEVIATION: pairs that are only "referenced" are not
    found, and rows only cover the issues returned (PR-side checks are completed with closingIssuesReferences).
    `until_pairs` / `pages` override --scan-until-pairs / --linked-pages (the boost pass scans deeper)."""
    gh = ctx.gh
    if until_pairs is None:
        until_pairs = ctx.cfg.scan_until_pairs
    max_pages = pages if pages is not None else ctx.cfg.linked_pages
    c: Counter = Counter()
    mappings: List[dict] = []
    q = (f"repo:{owner}/{name} is:issue is:closed linked:pr "
         f"closed:{_day(ctx.cfg.merged_after, -1)}..{_day(ctx.cfg.merged_before, 1)} sort:updated-desc")
    cursor, size = None, 100
    while True:
        try:
            d = gh.graphql(gql_text("search_linked"), {"searchQuery": q, "first": size, "cursor": cursor}, retries=2)
        except GitHubError as e:
            if e.transient and size > 10 and not isinstance(e, NotFound):
                size //= 2
                c["page_size_halved"] += 1
                continue
            raise
        conn = d["data"]["search"]
        c["scan_pages"] += 1
        c["linked_issue_count"] = conn.get("issueCount") or 0
        for node in conn["nodes"]:
            if not node or "number" not in node:
                continue
            c["issues_scanned"] += 1
            if node["timelineItems"]["pageInfo"]["hasNextPage"]:
                c["timeline_truncated_issues"] += 1
            for m in rules.extract_pr_issue_mappings(node, owner, name):
                m["issue_created_at"] = node["createdAt"]
                m["issue_closed_at"] = node["closedAt"]
                m["issue_updated_at"] = node["updatedAt"]
                m["issue_title"] = node["title"]
                mappings.append(m)
        if not conn["pageInfo"]["hasNextPage"]:
            break
        acc, _ = rules.analyse_pairs(mappings, ctx.merged_after_iso, ctx.merged_before_iso)
        if until_pairs and len(acc) >= until_pairs:
            c["scan_early_stop"] += 1
            break
        if c["scan_pages"] >= max_pages:
            c["scan_early_stop"] += 1
            c["scan_page_cap_hit"] += 1
            break
        cursor = conn["pageInfo"]["endCursor"]
    return mappings, c


# =============================================================================================
# Stage 3: details (title / body / comments of issue and PR)
# =============================================================================================
_ISSUE_FIELDS = ("number title body state createdAt closedAt updatedAt author{login} labels(first:30){nodes{name}} "
                 "comments(first:100){totalCount nodes{author{login} body createdAt}}")
_PR_FIELDS = ("number title body state merged mergedAt createdAt author{login} baseRefName baseRefOid headRefOid "
              "changedFiles additions deletions commits{totalCount} mergeCommit{oid parents(first:3){nodes{oid}}} "
              "closingIssuesReferences(first:10){totalCount nodes{number}} "
              "labels(first:30){nodes{name}} files(first:100){totalCount nodes{path additions deletions changeType}} "
              "comments(first:100){totalCount nodes{author{login} body createdAt}}")


def details_query(items: List[Tuple[int, int]]) -> str:
    parts = []
    for i, (inum, pnum) in enumerate(items):
        parts.append(f"i{i}: issue(number: {int(inum)}) {{ {_ISSUE_FIELDS} }}")
        parts.append(f"p{i}: pullRequest(number: {int(pnum)}) {{ {_PR_FIELDS} }}")
    return ("query($owner: String!, $name: String!) { rateLimit { cost remaining resetAt } "
            "repository(owner: $owner, name: $name) { " + " ".join(parts) + " } }")


def _comments(node: dict) -> List[dict]:
    return [{"author": (c.get("author") or {}).get("login"), "body": c["body"], "createdAt": c["createdAt"]}
            for c in (node.get("comments") or {}).get("nodes", []) if c]


def _details_chunk(ctx: Ctx, owner: str, name: str, chunk: List[dict]) -> List[Tuple[Optional[dict], Optional[dict]]]:
    """One aliased query for `chunk`; on RESOURCE_LIMITS_EXCEEDED / transient failure split it in halves.
    A single pair that still fails comes back as (None, None) and is counted as `drop_details_missing`."""
    q = details_query([(p["issue_number"], p["pr_number"]) for p in chunk])
    try:
        d = ctx.gh.graphql(q, {"owner": owner, "name": name}, allow_partial=True)
    except GitHubError as e:
        if not e.transient or isinstance(e, NotFound):
            raise
        if len(chunk) == 1:
            log.warning("%s/%s: details for issue %s / PR %s failed: %s", owner, name, chunk[0]["issue_number"],
                        chunk[0]["pr_number"], str(e)[:100])
            return [(None, None)]
        h = len(chunk) // 2
        return _details_chunk(ctx, owner, name, chunk[:h]) + _details_chunk(ctx, owner, name, chunk[h:])
    repo = (d.get("data") or {}).get("repository") or {}
    return [(repo.get(f"i{i}"), repo.get(f"p{i}")) for i in range(len(chunk))]


def fetch_details(ctx: Ctx, owner: str, name: str, pairs: List[dict]) -> Dict[int, Tuple[Optional[dict], Optional[dict]]]:
    out: Dict[int, Tuple[Optional[dict], Optional[dict]]] = {}
    B = ctx.cfg.details_batch
    for s in range(0, len(pairs), B):
        for j, res in enumerate(_details_chunk(ctx, owner, name, pairs[s:s + B])):
            out[s + j] = res
    return out


# =============================================================================================
# Stage 4: diff via the compare API
# =============================================================================================
def fetch_diff(gh: GitHub, repo: str, base: str, head: str) -> Tuple[str, Optional[str]]:
    r = gh.rest_get(f"/repos/{repo}/compare/{base}...{head}", accept=ghapi.DIFF_ACCEPT)
    if r.status_code == 200:
        return "ok", r.content.decode("utf-8", "replace")
    if r.status_code == 404:
        return "fetch_failed", None
    if r.status_code in (406, 413, 422) or (r.status_code == 403 and "too large" in r.text.lower()):
        return "diff_too_large", None
    return f"diff_failed_http_{r.status_code}", None


def base_is_ancestor(gh: GitHub, repo: str, base: str, head: str) -> bool:
    """3-dot compare (what the API diff shows) equals `git diff base head` iff merge_base == base."""
    r = gh.rest_get(f"/repos/{repo}/compare/{base}...{head}", params={"per_page": 1})
    if r.status_code != 200:
        return False
    j = r.json()
    return (j.get("merge_base_commit") or {}).get("sha") == base and j.get("behind_by") == 0


def extract_patch(ctx: Ctx, L: Lang, pair: dict) -> dict:
    """Stage 4 for one pair. Returns the patch fields; `patch_extraction_status` = success | fetch_failed |
    diff_failed* | diff_too_large | empty_diff | polluted_diff | base_not_ancestor.

    `--polluted rescue` (default) asks for the diff against the merge commit's first parent FIRST and accepts it when files
    and additions/deletions equal the PR's own totals: one REST call for the common case, and no stale-`baseRefOid`
    pollution. Otherwise the repotest diff base..merge is evaluated (scope check, ancestry check)."""
    gh = ctx.gh
    repo = pair["pr_repo"]
    base, merge = pair["base_commit"], pair["merge_commit"]
    parents = pair.get("merge_commit_parents") or []
    pr_files = pair["pr_changed_files"]
    pr_totals = (pair.get("pr_additions"), pair.get("pr_deletions"))
    out: Dict[str, Any] = {"base_commit_source": "baseRefOid"}
    cache: Dict[str, Tuple[str, Optional[str]]] = {}

    def get(b: str) -> Tuple[str, Optional[str]]:
        if b not in cache:
            cache[b] = fetch_diff(gh, repo, b, merge)
        return cache[b]

    diff, full_stats, polluted = None, None, False
    if ctx.cfg.polluted == "rescue" and parents:
        st1, d1 = get(parents[0])
        if st1 == "ok" and d1.strip():
            s1 = rules.patch_stats(d1)
            if s1["files"] == pr_files and (s1["add"], s1["del"]) == pr_totals:
                diff, full_stats = d1, s1
                out["scope_check"] = {"diff_files": s1["files"], "pr_changed_files": pr_files, "polluted": False,
                                      "totals_match": True, "first_parent_diff": True}
                if parents[0] != base:
                    out.update(base_commit_source="first_parent", base_ref_oid=base, base_commit=parents[0])
                    out["scope_check"]["base_differs_from_baseRefOid"] = True
                base = parents[0]
    if diff is None:
        st, diff = get(base)
        if st != "ok":
            out["patch_extraction_status"] = st
            return out
        if not diff.strip():
            out["patch_extraction_status"] = "empty_diff"
            return out
        full_stats = rules.patch_stats(diff)
        polluted = full_stats["files"] > pr_files
        out["scope_check"] = {"diff_files": full_stats["files"], "pr_changed_files": pr_files, "polluted": polluted,
                              "totals_match": (full_stats["add"], full_stats["del"]) == pr_totals}
        if polluted and ctx.cfg.polluted != "keep":
            out["patch_extraction_status"] = "polluted_diff"
            return out
    test_patch, patch = rules.split_test_patch(diff, L.key)
    ok, why = rules.patch_valid(patch, test_patch)
    out["patch_rule"] = why
    if not ok:
        out["patch_extraction_status"] = "success"  # repotest status; the rule verdict is `patch_rule`
        out["valid"] = False
        return out
    if out["base_commit_source"] == "baseRefOid" and base not in parents and not base_is_ancestor(gh, repo, base, merge):
        out["patch_extraction_status"] = "base_not_ancestor"
        return out
    out.update(
        patch_extraction_status="success", valid=True, full_patch=diff, test_patch=test_patch, patch=patch,
        full_patch_stats=full_stats, test_patch_stats=rules.patch_stats(test_patch), patch_stats=rules.patch_stats(patch),
        has_test_patch=True, patch_has_binary=rules.has_binary_marker(diff), split_regexp=rules.TEST_REGEXPS[L.key])
    return out


# =============================================================================================
# One repository through stages 2-4
# =============================================================================================
def pair_row(L: Lang, repo: dict, p: dict, issue: dict, pr: dict) -> dict:
    full = repo["nameWithOwner"]
    iid = rules.instance_id(full, p["pr_number"])
    li = repo.get("licenseInfo") or {}
    parents = [n["oid"] for n in ((pr.get("mergeCommit") or {}).get("parents") or {}).get("nodes", [])]
    files = (pr.get("files") or {})
    return {
        "instance_id": iid, "task_id": f"{iid}-{p['issue_number']}",
        "repo_name": full, "repo_url": f"https://github.com/{full}", "language": L.name, "lang": L.key,
        "lang_dict": repo.get("lang_dict") or {},
        "repo_meta": {
            "stars": repo.get("stargazerCount"), "forks": repo.get("forkCount"), "license": li.get("spdxId"),
            "license_name": li.get("name"), "size_kb": repo.get("diskUsage"), "created_at": repo.get("createdAt"),
            "pushed_at": repo.get("pushedAt"), "is_archived": repo.get("isArchived"), "description": repo.get("description"),
            "closed_issues": (repo.get("closedIssues") or {}).get("totalCount"),
            "merged_prs": (repo.get("mergedPRs") or {}).get("totalCount"),
            "lang_total_bytes": repo.get("lang_total_bytes")},
        "type": p["type"], "issue_number": p["issue_number"], "pr_number": p["pr_number"],
        "issue_repo": p["issue_repo"], "pr_repo": p["pr_repo"], "mergedAt": p["mergedAt"],
        "base_commit": p["base_commit"], "merge_commit": p["merge_commit"], "committed_date": p["committed_date"],
        "merge_commit_parents": parents,
        "issue_created_at": p["issue_created_at"], "issue_closed_at": p["issue_closed_at"],
        "issue_updated_at": p["issue_updated_at"], "issue_title": issue["title"], "issue_body": issue["body"],
        "issue_comments": _comments(issue), "issue_comments_total": (issue.get("comments") or {}).get("totalCount"),
        "issue_labels": [n["name"] for n in (issue.get("labels") or {}).get("nodes", [])],
        "issue_author": (issue.get("author") or {}).get("login"),
        "pr_title": pr["title"], "pr_body": pr["body"], "pr_comments": _comments(pr),
        "pr_comments_total": (pr.get("comments") or {}).get("totalCount"),
        "pr_labels": [n["name"] for n in (pr.get("labels") or {}).get("nodes", [])],
        "pr_author": (pr.get("author") or {}).get("login"), "pr_base_ref": pr.get("baseRefName"),
        "pr_changed_files": pr["changedFiles"], "pr_additions": pr["additions"], "pr_deletions": pr["deletions"],
        "pr_commits": (pr.get("commits") or {}).get("totalCount"),
        "pr_files": [{"path": f["path"], "add": f["additions"], "del": f["deletions"], "change": f["changeType"]}
                     for f in files.get("nodes", [])],
        "pr_files_total": files.get("totalCount"),
        "map_issue_ok": p["map_issue_ok"], "map_pr_ok": p["map_pr_ok"], "map_issue_pr_ok": p["map_issue_pr_ok"],
        "map_primary_ok": p["map_primary_ok"], "date_ok": True, "mined_at": utcnow(),
    }


def boost_retry_known(ctx: Ctx, L: Lang, full: str, have: int, cap: int) -> Tuple[int, Counter]:
    """Boost pass, step 1 (REST only): pairs of this repo already in pairs/ that passed the prescreen but never became
    candidates (not fetched because of the cap of 3, or dropped by an older extraction). Returns (new candidates, counters)."""
    c: Counter = Counter()
    rows = [r for r in L.pairs_f.read()
            if r["repo_name"].lower() == full.lower() and r["instance_id"] not in L.cand_ids and r.get("prescreen") == "ok"]
    rows.sort(key=lambda r: rules.order_key(r["instance_id"]))
    new: List[dict] = []
    for r in rows:
        if have + len(new) >= cap or ctx.stop.is_set():
            c["boost_known_unfetched"] += 1
            continue
        files = [f["path"] for f in r.get("pr_files", [])]
        if rules.prescreen_files(files, L.key, complete=(r.get("pr_files_total") or 0) <= len(files)) != "ok":
            continue  # the current prescreen rules (e.g. the Android filter) are stricter than the ones that wrote the row
        res = extract_patch(ctx, L, r)
        c["known_status:" + res["patch_extraction_status"]] += 1
        if res.get("valid"):
            new.append({**r, **{k: v for k, v in res.items() if k != "valid"}, "reextracted": True, "cap_boost": True})
    L.cands_f.append(new)
    with L.lock:
        L.cand_ids.update(r["instance_id"] for r in new)
    return len(new), c


def process_repo(ctx: Ctx, L: Lang, repo: dict, boost: bool = False) -> Tuple[str, Counter]:
    """Stages 2-4 for one repo. Pairs are examined in a stable pseudo-random order, `details_batch` at a time
    (details -> metadata filter -> prescreen -> diff), and examination stops once `--cap` candidates exist, so a
    repo with many pairs costs a few queries, not one per pair. Candidates are appended as soon as they pass.

    `boost=True` (repos with a validated task in the build registry): the cap is `--boost-cap` counting the candidates
    the repo already has; known unfetched pairs of pairs/ are retried first (REST only); then the issues are scanned
    deeper (`--boost-scan-until-pairs`, `--boost-linked-pages`) and only pairs not yet in pairs/ are examined.
    New candidate rows carry `cap_boost: true`."""
    full = repo["nameWithOwner"]
    owner, name = full.split("/", 1)
    c: Counter = Counter()
    cap = ctx.cfg.boost_cap if boost else ctx.cfg.cap
    have0 = ncand = 0
    if boost:
        have0 = ncand = sum(1 for r in L.cands_f.read() if r["repo_name"].lower() == full.lower())
        c["boost_candidates_before"] = have0
        if ncand < cap:
            n1, c1 = boost_retry_known(ctx, L, full, ncand, cap)
            c.update(c1)
            c["boost_from_known_pairs"] = n1
            ncand += n1
        if ncand >= cap:
            c["candidates"] = ncand - have0
            return "ok", c
    try:
        scan = scan_linked if ctx.cfg.scan_mode == "search" else scan_issues
        if boost:
            mappings, sc = scan(ctx, owner, name, until_pairs=ctx.cfg.boost_scan_until_pairs, pages=ctx.cfg.boost_linked_pages)
        else:
            mappings, sc = scan(ctx, owner, name)
    except NotFound:
        return "not_found", c
    c.update(sc)
    scan_complete = not sc.get("scan_early_stop")
    accepted, ac = rules.analyse_pairs(mappings, ctx.merged_after_iso, ctx.merged_before_iso)
    c.update(ac)
    keep = []
    for p in accepted:  # hard gate: instance-level exclusion, before spending more API calls
        why = ctx.excl.instance(full, p["pr_number"])
        if why:
            c["drop_excluded_instance:" + why] += 1
        else:
            keep.append(p)
    if boost:  # pairs of pairs/ were handled above (or examined and rejected before)
        fresh = []
        for p in keep:
            iid = rules.instance_id(full, p["pr_number"])
            if f"{iid}-{p['issue_number']}" in L.pair_ids or iid in L.cand_ids:
                c["boost_known_pairs"] += 1
            else:
                fresh.append(p)
        keep = fresh
    keep.sort(key=lambda p: rules.order_key(rules.instance_id(full, p["pr_number"])))
    B = ctx.cfg.details_batch
    for s0 in range(0, len(keep), B):
        if ncand >= cap:
            c["capped_unexamined"] += len(keep) - s0
            break
        chunk = keep[s0:s0 + B]
        rows = []
        for p, (issue, pr) in zip(chunk, _details_chunk(ctx, owner, name, chunk)):
            if not issue or not pr:
                c["drop_details_missing"] += 1
                continue
            if not pr.get("merged") or pr.get("mergedAt") != p["mergedAt"] or (pr.get("mergeCommit") or {}).get("oid") != p["merge_commit"]:
                c["drop_details_mismatch"] += 1
                continue
            if not rules.issue_text_ok(issue.get("title"), issue.get("body")):
                c["drop_short_issue"] += 1  # paper step 3: title + body < 25 characters
                continue
            cir = pr.get("closingIssuesReferences")
            if ctx.cfg.scan_mode == "search" and "linked" in p["type"] and cir is not None:
                # the search view only covers the issues it returned: confirm on the PR side that it closes exactly this issue
                if cir.get("totalCount") != 1 or [n["number"] for n in cir.get("nodes", [])] != [p["issue_number"]]:
                    c["drop_pr_closing_refs"] += 1
                    continue
            c["pairs_meta_ok"] += 1
            row = pair_row(L, repo, p, issue, pr)
            row["scan_complete"] = scan_complete
            row["scan_mode"] = ctx.cfg.scan_mode
            files = [f["path"] for f in row["pr_files"]]
            row["prescreen"] = rules.prescreen_files(files, L.key, complete=(row["pr_files_total"] or 0) <= len(files))
            c["prescreen:" + row["prescreen"]] += 1
            rows.append(row)
        new_pairs = [r for r in rows if r["task_id"] not in L.pair_ids]
        L.pairs_f.append(new_pairs)
        with L.lock:
            L.pair_ids.update(r["task_id"] for r in new_pairs)
        cands: List[dict] = []
        for r in rows:
            if r["prescreen"] != "ok":
                continue
            if ncand + len(cands) >= cap:
                c["capped_unprocessed"] += 1  # valid-looking but not fetched: the repo already has `cap` candidates
                continue
            res = extract_patch(ctx, L, r)
            c["patch_status:" + res["patch_extraction_status"]] += 1
            if res.get("scope_check", {}).get("polluted"):
                c["scope_polluted"] += 1
            if "patch_rule" in res:
                c["patch_rule:" + res["patch_rule"]] += 1
            if res.get("valid"):
                c["patch_valid"] += 1
                cands.append({**r, **{k: v for k, v in res.items() if k != "valid"}, **({"cap_boost": True} if boost else {})})
        new = [r for r in cands if r["instance_id"] not in L.cand_ids]
        L.cands_f.append(new)
        with L.lock:
            L.cand_ids.update(r["instance_id"] for r in new)
        ncand += len(cands)
    c["candidates"] = ncand - have0
    return "ok", c


def worker(ctx: Ctx) -> None:
    while not ctx.stop.is_set():
        task = ctx.next_task()
        if task is None:
            time.sleep(2)
            continue
        L, repo, boost = task
        full = repo["nameWithOwner"]
        if boost:
            run_boost(ctx, L, repo)
            continue
        t0 = time.time()
        try:
            status, c = process_repo(ctx, L, repo)
        except Exception as e:  # noqa: BLE001
            ctx.release(L, full)
            with L.lock:
                L.inflight -= 1
                L.fails[full] += 1
                n = L.fails[full]
            log.error("%s: %s failed (%d): %s: %s", L.key, full, n, type(e).__name__, str(e)[:300])
            if n < 3:
                with L.lock:
                    L._enqueue(repo)
            else:
                L.done_f.append([{"repo": full, "status": "error", "error": str(e)[:300], "mode": ctx.cfg.scan_mode, "t": utcnow()}])
                L.done[full] = "error"
            continue
        L.done_f.append([{"repo": full, "status": status, "c": dict(c), "secs": round(time.time() - t0, 1),
                          "mode": ctx.cfg.scan_mode, "t": utcnow()}])
        ctx.release(L, full)
        with L.lock:
            L.done[full] = status
            L.inflight -= 1
        if c.get("candidates") or c.get("pairs_meta_ok"):
            log.info("%s: %s -> %d pairs, %d candidates (%d issues, %.0fs)", L.key, full, c.get("pairs_meta_ok", 0),
                     c.get("candidates", 0), c.get("issues_scanned", 0), time.time() - t0)


def run_boost(ctx: Ctx, L: Lang, repo: dict) -> None:
    """One boost pass (see process_repo). Recorded in state/boost.jsonl; a pass that failed three times is not retried before a restart."""
    full = repo["nameWithOwner"]
    t0 = time.time()
    try:
        status, c = process_repo(ctx, L, repo, boost=True)
        ctx.boost_f.append([{"repo": full, "lang": L.key, "status": status, "cap": ctx.cfg.boost_cap, "c": dict(c),
                             "secs": round(time.time() - t0, 1), "t": utcnow()}])
        log.info("[boost] %s %s: %d new candidates (had %d, cap %d) in %.0fs; %s", L.key, full, c.get("candidates", 0),
                 c.get("boost_candidates_before", 0), ctx.cfg.boost_cap, time.time() - t0,
                 {k: v for k, v in c.items() if k.startswith(("boost_", "capped", "scan_", "issues_scanned", "patch_status"))})
    except Exception as e:  # noqa: BLE001
        ctx.boost_fails[full] += 1
        n = ctx.boost_fails[full]
        log.error("[boost] %s %s failed (%d): %s: %s", L.key, full, n, type(e).__name__, str(e)[:300])
        if n < 3:
            with ctx.sched_lock:
                ctx.boost_q.append((L, repo))
        else:
            ctx.boost_f.append([{"repo": full, "lang": L.key, "status": "error", "error": str(e)[:300],
                                 "cap": ctx.cfg.boost_cap, "t": utcnow()}])
    finally:
        with ctx.sched_lock:
            ctx.boost_running -= 1
            ctx.active.discard((L.key, full))
        with L.lock:
            L.inflight -= 1


def boost_refresher(ctx: Ctx) -> None:
    """Every --boost-refresh seconds: look for newly validated repos in the build registry and queue their boost passes."""
    while not ctx.stop.is_set():
        try:
            log.info("[boost] registry check: %s", ctx.refresh_boost())
        except Exception as e:  # noqa: BLE001
            log.error("[boost] registry check failed (nothing is boosted without it): %s: %s", type(e).__name__, str(e)[:300])
        end = time.time() + ctx.cfg.boost_refresh
        while time.time() < end and not ctx.stop.is_set():
            time.sleep(5)


def lang_searcher(ctx: Ctx, L: Lang, only_search: bool) -> None:
    """One thread per language; all share the global search throttle."""
    while not ctx.stop.is_set():
        if not only_search and L.cand_count() >= ctx.target(L):
            time.sleep(5)
            continue
        try:
            did = L.search_step(force_fetch=only_search)
        except Exception as e:  # noqa: BLE001
            log.error("%s: search failed: %s: %s", L.key, type(e).__name__, str(e)[:300])
            time.sleep(10)
            continue
        if not did:
            if only_search and L.plan.complete():
                log.info("%s: search complete", L.key)
                return
            time.sleep(5)


def progress(ctx: Ctx) -> None:
    last = 0.0
    while not ctx.stop.is_set():
        if time.time() - last > ctx.cfg.progress_every:
            last = time.time()
            for L in ctx.langs.values():
                log.info("[%s] repos=%d queue=%d inflight=%d done=%d pairs=%d cand=%d/%d", L.key, len(L.seen), len(L.queue),
                         L.inflight, len(L.done), len(L.pair_ids), L.cand_count(), ctx.target(L))
            if ctx.boost_f is not None:
                log.info("[boost] queued=%d running=%d seen=%d", len(ctx.boost_q), ctx.boost_running, len(ctx.boost_seen))
            log.info("[rate] %s slept=%.0fs limit=%d", json.dumps(ctx.gh.gate.snapshot()), ctx.gh.gate.slept, ctx.gh._gql_sem.limit)
            log.info("[timing] %s", json.dumps(ctx.gh.timing_snapshot()))
        time.sleep(5)


# =============================================================================================
# Commands
# =============================================================================================
def setup_logging(cfg: argparse.Namespace, name: str) -> None:
    os.makedirs(f"{cfg.data_dir}/logs", exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in (logging.StreamHandler(sys.stdout),
              logging.FileHandler(f"{cfg.data_dir}/logs/{name}-{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%S}.log")):
        h.setFormatter(fmt)
        root.addHandler(h)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def reextract(ctx: Ctx) -> None:
    """REST-only second chance for pairs already in pairs/ that passed the prescreen but never became candidates (diffs that were
    dropped as polluted before `--polluted rescue` became the default, ancestry failures, ...). Needs no GraphQL budget.
    Repos that already hold `--cap` candidates are skipped; rows are marked `reextracted`."""
    from concurrent.futures import ThreadPoolExecutor
    jobs: List[Tuple[Lang, str, List[dict]]] = []
    have_all: Dict[str, Counter] = {}
    for L in ctx.langs.values():
        have = have_all[L.key] = Counter()
        for r in L.cands_f.read():
            have[r["repo_name"]] += 1
        by_repo: Dict[str, List[dict]] = collections.defaultdict(list)
        for r in L.pairs_f.read():
            if r["instance_id"] in L.cand_ids or r.get("prescreen") != "ok":
                continue
            files = [f["path"] for f in r.get("pr_files", [])]
            if rules.prescreen_files(files, L.key, complete=(r.get("pr_files_total") or 0) <= len(files)) != "ok":
                continue  # current prescreen rules (e.g. the Android filter) are stricter than the ones that wrote the row
            if L.key == "kotlin" and rules.looks_like_android_app({"nameWithOwner": r["repo_name"],
                                                                    "description": (r.get("repo_meta") or {}).get("description")}):
                continue
            by_repo[r["repo_name"]].append(r)
        for repo, rows in by_repo.items():
            if have[repo] < ctx.cfg.cap:
                rows.sort(key=lambda r: rules.order_key(r["instance_id"]))
                jobs.append((L, repo, rows))
    log.info("reextract: %d repos, %d pairs to retry", len(jobs), sum(len(j[2]) for j in jobs))
    stats: Counter = Counter()

    def one(job):
        L, repo, rows = job
        for r in rows:
            with L.lock:
                if have_all[L.key][repo] >= ctx.cfg.cap:
                    return
            if ctx.stop.is_set():
                return
            res = extract_patch(ctx, L, r)
            stats["tried"] += 1
            stats["status:" + res["patch_extraction_status"]] += 1
            if res.get("valid"):
                row = {**r, **{k: v for k, v in res.items() if k != "valid"}, "reextracted": True}
                L.cands_f.append([row])
                with L.lock:
                    L.cand_ids.add(row["instance_id"])
                    have_all[L.key][repo] += 1
                stats["added"] += 1

    with ThreadPoolExecutor(max(1, ctx.cfg.workers // 2)) as ex:
        list(ex.map(one, jobs))
    log.info("reextract done: %s", dict(stats))


def cmd_run(cfg: argparse.Namespace) -> None:
    setup_logging(cfg, "run")
    ctx = Ctx(cfg)
    signal.signal(signal.SIGTERM, lambda *_: ctx.stop.set())
    signal.signal(signal.SIGINT, lambda *_: ctx.stop.set())
    log.info("config: merged %s..%s, pushed>=%s, stars>=%d, forks>=%d, cap=%d/repo, targets=%s, workers=%d, polluted=%s",
             cfg.merged_after, cfg.merged_before, cfg.pushed_since, cfg.min_stars, cfg.min_forks, cfg.cap, ctx.targets,
             cfg.workers, cfg.polluted)
    threads = []
    if not cfg.no_search:
        threads += [threading.Thread(target=lang_searcher, args=(ctx, L, False), daemon=True, name=f"search-{k}")
                    for k, L in ctx.langs.items()]
    threads += [threading.Thread(target=worker, args=(ctx,), daemon=True, name=f"w{i}") for i in range(cfg.workers)]
    threads.append(threading.Thread(target=progress, args=(ctx,), daemon=True, name="progress"))
    if cfg.reextract:
        threads.append(threading.Thread(target=reextract, args=(ctx,), daemon=True, name="reextract"))
    if cfg.boost_cap > 0:
        threads.append(threading.Thread(target=boost_refresher, args=(ctx,), daemon=True, name="boost"))
    for t in threads:
        t.start()
    staying = False
    while not ctx.stop.is_set():
        time.sleep(5)
        if staying:
            continue
        if ctx.rung_finished():
            log.info("rung %d (target %d) finished: %s", ctx.rung, ctx.targets[ctx.rung],
                     {k: L.cand_count() for k, L in ctx.langs.items()})
            if ctx.rung + 1 >= len(ctx.targets):
                if not (cfg.stay and cfg.boost_cap > 0):
                    break
                # --stay: the searches are done, but repos validated from now on still get their boost pass (the
                # refresher re-reads the registry every --boost-refresh s; workers keep serving the boost queue)
                staying = True
                log.info("last rung finished; --stay: serving boost passes until SIGTERM")
                continue
            ctx.rung += 1
    ctx.stop.set()
    log.info("stopping; waiting for in-flight repos")
    for t in threads:
        t.join(timeout=300)
    log.info("done")


def cmd_search(cfg: argparse.Namespace) -> None:
    setup_logging(cfg, "search")
    ctx = Ctx(cfg)
    signal.signal(signal.SIGTERM, lambda *_: ctx.stop.set())
    ts = [threading.Thread(target=lang_searcher, args=(ctx, L, True), daemon=True) for L in ctx.langs.values()]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def cmd_regexps(cfg: argparse.Namespace) -> None:
    for k, v in rules.TEST_REGEXPS.items():
        print(f"{k:11s} {v}")


def read_counters(L_key: str, data_dir: str) -> Tuple[Counter, Counter]:
    """Sum the per-repo counters of every processed repo. Also derives `repos_with_pairs`/`repos_with_cands`."""
    c: Counter = Counter()
    st: Counter = Counter()
    for r in JsonlFile(f"{data_dir}/state/repos_{L_key}.jsonl").read():
        st[r.get("status", "ok")] += 1
        rc = r.get("c", {})
        c.update(rc)
        if rc.get("pairs_meta_ok"):
            c["repos_with_pairs"] += 1
        if rc.get("candidates"):
            c["repos_with_cands"] += 1
    return c, st


def funnel_rows(cfg: argparse.Namespace) -> List[dict]:
    excl = rules.Exclusions.load(cfg.exclusion_file)
    rows = []
    for key, (name, tgt) in rules.LANGS.items():
        repos = list(JsonlFile(f"{cfg.data_dir}/repos/{key}.jsonl").read())
        root = {}
        for ev in JsonlFile(f"{cfg.data_dir}/state/search_{key}.jsonl").read():
            if ev.get("op") == "root":
                root = ev
        skip: Counter = Counter()
        lic = 0
        for r in repos:
            if rules.license_ok(r, cfg.keep_noassertion):
                lic += 1
            skip[rules.repo_skip_reason(r, name, excl, cfg.keep_noassertion) or "eligible"] += 1
        c, st = read_counters(key, cfg.data_dir)
        ncand = sum(1 for _ in JsonlFile(f"{cfg.data_dir}/candidates/{key}.jsonl").read())
        rows.append({"lang": key, "target": tgt, "gh_10_10": root.get("all"), "gh_active": root.get("active"),
                     "found": len(repos), "license_ok": lic, "skip": dict(skip), "eligible": skip.get("eligible", 0),
                     "processed": st.get("ok", 0), "errors": st.get("error", 0), "not_found": st.get("not_found", 0),
                     "c": dict(c), "candidates": ncand})
    return rows


def render_funnel(rows: List[dict]) -> str:
    g = lambda r, k: r["c"].get(k, 0)  # noqa: E731
    out = []
    out.append("Repo funnel (full enumeration where available; `found` grows while the search runs)\n")
    out.append("| lang | GitHub 10+/10+ | active (pushed>=2024) | found so far | license ok | eligible (not excluded) | processed | with pairs | with candidates |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        out.append(f"| {r['lang']} | {r['gh_10_10'] if r['gh_10_10'] is not None else '-'} | "
                   f"{r['gh_active'] if r['gh_active'] is not None else '-'} | {r['found']} | {r['license_ok']} | "
                   f"{r['eligible']} | {r['processed']} | {g(r, 'repos_with_pairs')} | {g(r, 'repos_with_cands')} |")
    out.append("")
    out.append("Pair funnel (sums over *processed* repos only; a sample, not the whole language)\n")
    out.append("| lang | issues scanned | pairs (issue,PR) | merged+closed+window | 1:1 (repotest flags) | 1:1 + primary PR | after exclusion + metadata (>=25 chars) | prescreen ok | patch valid (fetched) | final candidates | capped (unprocessed) | polluted diffs |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        out.append(f"| {r['lang']} | {g(r, 'issues_scanned')} | {g(r, 'pairs_total')} | {g(r, 'pairs_stage2')} | "
                   f"{g(r, 'pairs_one_to_one')} | {g(r, 'pairs_primary')} | {g(r, 'pairs_meta_ok')} | {g(r, 'prescreen:ok')} | "
                   f"{g(r, 'patch_valid')} | {r['candidates']} | {g(r, 'capped_unprocessed') + g(r, 'capped_unexamined')} | "
                   f"{g(r, 'scope_polluted')} |")
    out.append("")
    out.append("Drops by reason (sums over processed repos)\n")
    keys = sorted({k for r in rows for k in r["c"] if k.startswith(("drop_", "patch_status:", "patch_rule:", "prescreen:"))})
    out.append("| reason | " + " | ".join(r["lang"] for r in rows) + " |")
    out.append("|---|" + "---|" * len(rows))
    for k in keys:
        out.append(f"| {k} | " + " | ".join(str(r["c"].get(k, 0)) for r in rows) + " |")
    out.append("")
    out.append("Repo-level skips among found repos\n")
    skeys = sorted({k for r in rows for k in r["skip"]})
    out.append("| reason | " + " | ".join(r["lang"] for r in rows) + " |")
    out.append("|---|" + "---|" * len(rows))
    for k in skeys:
        out.append(f"| {k} | " + " | ".join(str(r["skip"].get(k, 0)) for r in rows) + " |")
    return "\n".join(out)


def cmd_funnel(cfg: argparse.Namespace) -> None:
    rows = funnel_rows(cfg)
    text = render_funnel(rows)
    stamp = f"_Generated {utcnow()} by `mine.py funnel`._\n\n"
    print(stamp + text)
    if cfg.write_readme:
        path = os.path.join(cfg.data_dir, "README.md")
        with open(path, encoding="utf-8") as f:
            doc = f.read()
        b, e = "<!-- FUNNEL:BEGIN -->", "<!-- FUNNEL:END -->"
        if b not in doc or e not in doc:
            raise SystemExit("README.md has no FUNNEL markers")
        new = doc.split(b)[0] + b + "\n" + stamp + text + "\n" + e + doc.split(e, 1)[1]
        with open(path, "w", encoding="utf-8") as f:
            f.write(new)
        print(f"updated {path}")


def cmd_status(cfg: argparse.Namespace) -> None:
    for key in rules.LANGS:
        c, st = read_counters(key, cfg.data_dir)
        n = lambda sub: sum(1 for _ in JsonlFile(f"{cfg.data_dir}/{sub}/{key}.jsonl").read())  # noqa: E731
        print(f"{key:11s} repos={n('repos'):6d} processed={st.get('ok', 0):6d} err={st.get('error', 0):3d} "
              f"pairs={n('pairs'):6d} candidates={n('candidates'):6d}")


# -- spot check -------------------------------------------------------------------------------
def _norm_index(patch: str) -> str:
    """Drop `index` lines and the function-context text after a hunk header: GitHub renders it with language-aware
    rules (e.g. the enclosing Java method), `git diff` without gitattributes uses its generic heuristic."""
    out = []
    for l in patch.split("\n"):
        if l.startswith("index "):
            continue
        if l.startswith("@@ "):
            m = re.match(r"(@@ [^@]+@@)", l)
            l = m.group(1) if m else l
        out.append(l)
    return "\n".join(out)


def spot_one(ctx: Ctx, cand: dict, use_git: bool) -> dict:
    gh = ctx.gh
    repo, issue_n, pr_n = cand["repo_name"], cand["issue_number"], cand["pr_number"]
    res: Dict[str, Any] = {"instance_id": cand["instance_id"], "checks": {}}
    chk = res["checks"]
    r = gh.rest_get(f"/repos/{repo}")
    meta = r.json() if r.status_code == 200 else {}
    chk["repo_stars_forks_ge_10"] = meta.get("stargazers_count", 0) >= ctx.cfg.min_stars and meta.get("forks_count", 0) >= ctx.cfg.min_forks
    chk["repo_pushed_since"] = (meta.get("pushed_at") or "") >= ctx.cfg.pushed_since
    chk["repo_language"] = meta.get("language") == cand["language"]
    chk["repo_license"] = bool(meta.get("license"))
    chk["repo_not_excluded"] = ctx.excl.repo(repo) is None and ctx.excl.instance(repo, pr_n) is None
    i = gh.rest_get(f"/repos/{repo}/issues/{issue_n}").json()
    chk["issue_closed"] = i.get("state") == "closed" and "pull_request" not in i
    chk["issue_title_matches"] = i.get("title") == cand["issue_title"]
    chk["issue_body_matches"] = (i.get("body") or "") == (cand["issue_body"] or "")
    p = gh.rest_get(f"/repos/{repo}/pulls/{pr_n}").json()
    chk["pr_merged"] = bool(p.get("merged"))
    chk["pr_merged_at_matches"] = p.get("merged_at") == cand["mergedAt"]
    chk["pr_merge_commit_matches"] = p.get("merge_commit_sha") == cand["merge_commit"]
    chk["pr_in_window"] = ctx.merged_after_iso <= (p.get("merged_at") or "") <= ctx.merged_before_iso
    ev = gh.rest_get(f"/repos/{repo}/issues/{issue_n}/timeline", params={"per_page": 100}).json()
    # evidence that the PR resolved the issue: a cross-reference from the PR, or the merge commit shows up as the
    # closing commit / as a commit that mentions the issue (a `connected` event, from the sidebar link, has no PR number)
    linked = any(e.get("event") == "cross-referenced" and (e.get("source") or {}).get("issue", {}).get("number") == pr_n for e in ev) \
        or any(e.get("event") in ("closed", "referenced") and e.get("commit_id") == cand["merge_commit"] for e in ev)
    if not linked and "linked" in cand["type"]:
        # a `connected` event (sidebar link) carries no PR number in the REST timeline: ask the PR for its closing issues
        o_, n_ = cand["pr_repo"].split("/", 1)
        try:
            d = gh.graphql("query($o: String!, $n: String!, $p: Int!) { repository(owner: $o, name: $n) { pullRequest(number: $p) "
                           "{ closingIssuesReferences(first: 10) { nodes { number } } } } }", {"o": o_, "n": n_, "p": pr_n}, retries=2)
            nodes = d["data"]["repository"]["pullRequest"]["closingIssuesReferences"]["nodes"]
            linked = issue_n in [x["number"] for x in nodes]
        except (GitHubError, KeyError, TypeError):
            pass
    chk["timeline_links_pr_to_issue"] = linked
    st, diff = fetch_diff(gh, cand["pr_repo"], cand["base_commit"], cand["merge_commit"])
    chk["diff_refetch_identical"] = st == "ok" and diff == cand["full_patch"]
    tp, sp = rules.split_test_patch(cand["full_patch"], cand["lang"])
    chk["split_reproduces"] = tp == cand["test_patch"] and sp == cand["patch"]
    chk["stats_reproduce"] = rules.patch_stats(cand["patch"]) == cand["patch_stats"] and rules.patch_stats(cand["test_patch"]) == cand["test_patch_stats"]
    chk["source_files_lt_15"] = cand["patch_stats"]["files"] < rules.MAX_SOURCE_FILES and cand["test_patch_stats"]["files"] >= 1
    chk["issue_text_ge_25"] = rules.issue_text_ok(cand["issue_title"], cand["issue_body"])
    if use_git and cand.get("base_commit_source") == "baseRefOid":
        tmp = tempfile.mkdtemp(prefix="spot-", dir="/tmp")
        try:
            def git(*a):
                return subprocess.run(["git", "-C", tmp, *a], capture_output=True, text=True, timeout=600)
            git("init", "-q")
            git("remote", "add", "origin", f"https://github.com/{cand['pr_repo']}.git")
            f = git("fetch", "-q", "--filter=blob:none", "--depth=1", "origin", cand["base_commit"], cand["merge_commit"])
            d = git("diff", cand["base_commit"], cand["merge_commit"])
            # informational only: `git diff` of a blob:none partial clone skips inexact rename detection, so renames
            # with edits come out as delete + add there and as `rename from/to` in the API diff
            res["git_diff_text_equal"] = f.returncode == 0 and d.returncode == 0 and _norm_index(d.stdout) == _norm_index(cand["full_patch"])
            # the real equivalence: applying the API diff to the base tree reproduces the merge commit's tree exactly
            ok = f.returncode == 0 and git("read-tree", cand["base_commit"]).returncode == 0
            if ok:
                ap = subprocess.run(["git", "-C", tmp, "apply", "--cached", "--whitespace=nowarn", "-"], input=cand["full_patch"],
                                    capture_output=True, text=True, timeout=600)
                wt = git("write-tree")
                mt = git("rev-parse", cand["merge_commit"] + "^{tree}")
                ok = ap.returncode == 0 and wt.returncode == 0 and wt.stdout.strip() == mt.stdout.strip() != ""
                if not ok:
                    res["git_note"] = (ap.stderr or wt.stderr or mt.stderr)[-300:]
            else:
                res["git_note"] = (f.stderr or "")[-300:]
            # binary files come as "GIT binary patch" without full index lines in the API diff and cannot be applied:
            # such candidates (flagged `patch_has_binary`) must at least match `git diff` as text
            chk["api_diff_reproduces_merge_tree"] = ok or (bool(cand.get("patch_has_binary")) and res["git_diff_text_equal"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    res["pass"] = all(chk.values())
    res["failed"] = [k for k, v in chk.items() if not v]
    return res


def cmd_spotcheck(cfg: argparse.Namespace) -> None:
    setup_logging(cfg, "spotcheck")
    cfg.languages = cfg.language
    ctx = Ctx(cfg)
    out = []
    for key, L in ctx.langs.items():
        cands = [c for c in L.cands_f.read() if (c.get("mined_at") or "") >= (cfg.since or "")]
        random.Random(cfg.seed).shuffle(cands)
        for cand in cands[:cfg.n]:
            res = spot_one(ctx, cand, cfg.git)
            out.append(res)
            print(f"{key} {cand['instance_id']}: {'PASS' if res['pass'] else 'FAIL ' + ','.join(res['failed'])}")
    path = f"{cfg.data_dir}/logs/spotcheck-{cfg.language}.jsonl"
    JsonlFile(path).append(out)
    print(f"{sum(r['pass'] for r in out)}/{len(out)} candidates passed all checks; details in {path}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data-dir", default=HERE)
        p.add_argument("--token-file", default="/run/secrets/github_token")
        p.add_argument("--exclusion-file", default=os.path.normpath(os.path.join(HERE, "..", "configs", "swemera-exclusion.json")))
        p.add_argument("--languages", default="all", help="comma list of %s or 'all'" % ",".join(rules.LANGS))
        p.add_argument("--merged-after", default="2023-01-01", help="PR merged on/after (first window start)")
        p.add_argument("--merged-before", default="2025-05-31", help="PR merged on/before (hard time guard)")
        p.add_argument("--pushed-since", default="2024-01-01")
        p.add_argument("--created-from", default="2008-01-01")
        p.add_argument("--created-to", default=None, help="default: --merged-before")
        p.add_argument("--min-stars", type=int, default=10)
        p.add_argument("--min-forks", type=int, default=10)
        p.add_argument("--drop-noassertion", dest="keep_noassertion", action="store_false",
                       help="drop repos whose license is NOASSERTION (default: keep, like repotest/the public set)")
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--search-interval", type=float, default=2.0, help="seconds between search queries (30/min)")
        p.add_argument("--queue-low", type=int, default=300)
        p.add_argument("--progress-every", type=int, default=60)
        p.add_argument("--retry-errors", action="store_true")

    r = sub.add_parser("run", help="search + stages 2-4, resumable")
    common(r)
    r.add_argument("--targets", default="100,300,1000,2000", help="rungs of final candidates per language (capped per language)")
    r.add_argument("--language-targets", default="", help="override per-language caps, e.g. python=4000,c=2000; --targets must reach the desired cap")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--cap", type=int, default=3, help="max final candidates per repo")
    r.add_argument("--polluted", choices=["drop", "keep", "rescue"], default="rescue",
                   help="diff base..merge touches more files than the PR: rescue (default: re-diff against the merge commit's first "
                        "parent, accepted only if files and +/- totals equal the PR's), drop, keep (repotest-exact)")
    r.add_argument("--priority", default="", help="comma list of languages served --priority-weight times faster")
    r.add_argument("--priority-weight", type=float, default=3.0)
    r.add_argument("--lang-weights", default="", help="explicit per-language shares, e.g. python=3,ruby=2,scala=1.5 (default 1)")
    r.add_argument("--boost-cap", type=int, default=20,
                   help="max final candidates for repos with a validated task in the build registry (0 = off). User-approved 2026-10-31")
    r.add_argument("--boost-registry", default=None, help="default: <data-dir>/tasks/REGISTRY.jsonl")
    r.add_argument("--split-config", default=os.path.normpath(os.path.join(HERE, "..", "configs", "grpo-split.json")),
                   help="grpo/split.py config: eval repos and held-out languages are never boosted")
    r.add_argument("--boost-refresh", type=int, default=1500, help="seconds between registry checks")
    r.add_argument("--stay", action="store_true",
                   help="do not exit when the last rung is finished: keep serving boost passes for newly validated repos until SIGTERM")
    r.add_argument("--boost-workers", type=int, default=5, help="max workers (of --workers) on boost passes at once; they go first")
    r.add_argument("--boost-reserve", type=int, default=700,
                   help="while boost passes are pending, normal repos are not started once the GraphQL budget left is below this")
    r.add_argument("--boost-linked-pages", type=int, default=10, help="boost pass, search mode: max pages of 100 issues (GitHub caps a search at 1000)")
    r.add_argument("--boost-scan-until-pairs", type=int, default=0, help="boost pass: early stop of the issue scan (0 = none)")
    r.add_argument("--reextract", action="store_true",
                   help="also retry (REST only) prescreen-ok pairs of pairs/ that never became candidates, in a background thread")
    r.add_argument("--no-search", action="store_true", help="only process repos already in repos/*.jsonl")
    r.add_argument("--details-batch", type=int, default=10,
                   help="(issue, PR) pairs per details query; GraphQL cost counts connections per parent node, so 10 pairs still cost "
                        "about 1 point (halved automatically on RESOURCE_LIMITS_EXCEEDED)")
    r.add_argument("--graphql-concurrency", type=int, default=3,
                   help="max GraphQL requests in flight (secondary CPU-time limit: 403 Retry-After 60)")
    r.add_argument("--scan-mode", choices=["search", "timeline"], default="search",
                   help="stage 2: 'search' = closed issues with a closing PR from the search index (fast, finds linked pairs "
                        "only); 'timeline' = repotest's scan of all closed issues (exact, ~5-10x more GraphQL CPU per repo)")
    r.add_argument("--linked-pages", type=int, default=3, help="search mode: max pages of 100 issues per repo")
    r.add_argument("--scan-until-pairs", type=int, default=12,
                   help="stop paging a repo's closed issues once this many (issue, PR) pairs pass the 1:1/primary rules "
                        "(0 = scan every issue updated in the window, as repotest does)")
    r.add_argument("--max-issue-pages", type=int, default=None, help="safety cap per repo (default: none)")
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("search", help="stage 1 only: enumerate every window")
    common(s)
    s.set_defaults(fn=cmd_search)

    f = sub.add_parser("funnel")
    common(f)
    f.add_argument("--write-readme", action="store_true")
    f.set_defaults(fn=cmd_funnel)

    st = sub.add_parser("status")
    common(st)
    st.set_defaults(fn=cmd_status)

    sp = sub.add_parser("spotcheck")
    common(sp)
    sp.add_argument("--language", required=True)
    sp.add_argument("--n", type=int, default=5)
    sp.add_argument("--since", default="", help="only candidates with mined_at >= this ISO timestamp (e.g. rows written by the current code)")
    sp.add_argument("--git", action="store_true", help="also compare with `git diff` from a partial fetch (needs git)")
    sp.set_defaults(fn=cmd_spotcheck, polluted="drop")

    rx = sub.add_parser("regexps")
    rx.set_defaults(fn=cmd_regexps)
    return ap


def main(argv: Optional[List[str]] = None) -> None:
    cfg = build_parser().parse_args(argv)
    if getattr(cfg, "created_to", "x") is None:
        cfg.created_to = cfg.merged_before
    cfg.data_dir = os.path.abspath(getattr(cfg, "data_dir", HERE))
    cfg.fn(cfg)


if __name__ == "__main__":
    main()
