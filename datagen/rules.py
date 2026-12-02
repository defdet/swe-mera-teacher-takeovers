"""Pure logic of stages 1-4 (no network). Mirrors MERA-Evaluation/repotest `collect/step1..4`
(re-implemented, not vendored). Every deliberate difference is marked `DEVIATION` and listed in README.md.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

# key -> (GitHub primary language name used in `language:`, final-candidate target)
LANGS: "OrderedDict[str, Tuple[str, int]]" = OrderedDict([
    ("python", ("Python", 2000)), ("go", ("Go", 2000)), ("php", ("PHP", 2000)),
    ("typescript", ("TypeScript", 2000)), ("javascript", ("JavaScript", 2000)),
    ("java", ("Java", 2000)), ("rust", ("Rust", 2000)), ("cpp", ("C++", 2000)),
    ("c", ("C", 1000)), ("csharp", ("C#", 1000)), ("kotlin", ("Kotlin", 1000)),
    ("ruby", ("Ruby", 1000)), ("scala", ("Scala", 1000)),
])


# =============================================================================================
# Stage 2: timeline items -> PR/issue mappings  (repotest step2: get_path, extract_pr_issue_mappings)
# =============================================================================================
def get_path(dct: Any, path: str) -> Any:
    ptr = dct
    for key in path.split("/"):
        if isinstance(ptr, dict) and key in ptr:
            ptr = ptr[key]
        else:
            return None
    return ptr


def _mapping(kind: str, issue_number: int, pr: dict, owner: str, name: str) -> dict:
    return {
        "type": kind,
        "issue_number": issue_number,
        "pr_number": pr["number"],
        "issue_repo": f"{owner}/{name}",
        "pr_repo": f"{pr['repository']['owner']['login']}/{pr['repository']['name']}",
        "mergedAt": pr["mergedAt"],
        "base_commit": pr["baseRefOid"],
        "merge_commit": get_path(pr, "mergeCommit/oid"),
        "committed_date": get_path(pr, "mergeCommit/committedDate"),
    }


def extract_pr_issue_mappings(issue_data: dict, owner: str, name: str) -> List[dict]:
    """CLOSED_EVENT.closer -> 'linked', CROSS_REFERENCED_EVENT.source -> 'referenced'.

    A closer that is a Commit (or a source that is an Issue) comes back as `{}` (no matching inline
    fragment) and is skipped, exactly as in repotest (`if item.get('closer')`)."""
    out = []
    issue_number = issue_data["number"]
    for item in (issue_data.get("timelineItems") or {}).get("nodes", []):
        if item.get("closer"):
            out.append(_mapping("linked", issue_number, item["closer"], owner, name))
        if item.get("source"):
            out.append(_mapping("referenced", issue_number, item["source"], owner, name))
    return out


# =============================================================================================
# Stage 3: 1:1 rule (repotest step3: validate_mappings, check_issue_ok, check_pr_ok)
# =============================================================================================
def pr_key(m: dict) -> Tuple[str, int]:
    # DEVIATION (tiny): repotest keys PR sets by number only; we also include the PR's repo so two
    # different repos' PR #N can never be conflated. Identical results unless numbers collide across repos.
    return (m["pr_repo"].lower(), m["pr_number"])


def build_maps(mappings: Iterable[dict]):
    i2p: Dict[int, Dict[str, set]] = defaultdict(lambda: {"linked": set(), "referenced": set()})
    p2i: Dict[tuple, Dict[str, set]] = defaultdict(lambda: {"linked": set(), "referenced": set()})
    for m in mappings:
        if m["type"] in ("linked", "referenced"):
            i2p[m["issue_number"]][m["type"]].add(pr_key(m))
            p2i[pr_key(m)][m["type"]].add(m["issue_number"])
    return dict(i2p), dict(p2i)


def check_issue_ok(entry: dict) -> bool:
    """Exactly one linked PR (any number of referenced), or no linked and exactly one referenced."""
    linked, referenced = entry["linked"], entry["referenced"]
    return len(linked) == 1 or (len(linked) == 0 and len(referenced) == 1)


def check_pr_ok(entry: dict) -> bool:
    """Same rule from the PR side: exactly one linked issue, or no linked and exactly one referenced."""
    linked, referenced = entry["linked"], entry["referenced"]
    return len(linked) == 1 or (len(linked) == 0 and len(referenced) == 1)


def collapse_pairs(mappings: Iterable[dict]) -> List[dict]:
    """One row per (issue, PR); `type` = linked | referenced | linked&referenced (organizers' task.json naming)."""
    pairs: "OrderedDict[tuple, dict]" = OrderedDict()
    for m in mappings:
        k = (m["issue_number"], pr_key(m))
        p = pairs.get(k)
        if p is None:
            p = dict(m)
            p["_types"] = set()
            pairs[k] = p
        p["_types"].add(m["type"])
    out = []
    for p in pairs.values():
        t = p.pop("_types")
        p["type"] = "linked&referenced" if len(t) == 2 else next(iter(t))
        out.append(p)
    return out


def analyse_pairs(mappings: List[dict], merged_after: str, merged_before: str):
    """Flags + gates for all (issue, PR) pairs of one repo.

    `merged_after` / `merged_before` are ISO strings ('2023-01-01T00:00:00Z', '2025-05-31T23:59:59Z').
    Returns (accepted_pairs, counters). Gate order (first failing gate is counted):
      unmerged -> cross_repo -> issue_not_closed -> date_before/date_after   => `pairs_stage2`
      repotest 1:1 flags (computed over ALL rows of the repo, merged or not, as in step3) => `pairs_one_to_one`
      DEVIATION: primary-PR rule => `pairs_primary` (accepted).
    The primary rule drops (I, P) when P is only mentioned by I while I is closed by another PR (or when
    P closes another issue and merely mentions I): repotest's per-row flags keep those junk pairs.
    """
    from collections import Counter
    c: Counter = Counter()
    i2p, p2i = build_maps(mappings)
    pairs = collapse_pairs(mappings)
    c["mapping_rows"] = len(mappings)
    c["mapping_rows_linked"] = sum(1 for m in mappings if m["type"] == "linked")
    c["mapping_rows_referenced"] = sum(1 for m in mappings if m["type"] == "referenced")
    c["pairs_total"] = len(pairs)
    accepted = []
    for p in pairs:
        ik, pk = p["issue_number"], pr_key(p)
        p["map_issue_ok"] = check_issue_ok(i2p[ik])
        p["map_pr_ok"] = check_pr_ok(p2i[pk])
        p["map_issue_pr_ok"] = p["map_issue_ok"] and p["map_pr_ok"]
        resolving_prs = i2p[ik]["linked"] or i2p[ik]["referenced"]
        resolving_issues = p2i[pk]["linked"] or p2i[pk]["referenced"]
        p["map_primary_ok"] = pk in resolving_prs and ik in resolving_issues
        if p["map_issue_pr_ok"]:
            c["pairs_one_to_one_all_states"] += 1
        # --- gates (paper step 2 conditions + time guard) ---
        if not (p.get("mergedAt") and p.get("merge_commit") and p.get("base_commit")):
            c["drop_unmerged"] += 1
            continue
        if p["pr_repo"].lower() != p["issue_repo"].lower():
            c["drop_cross_repo"] += 1  # DEVIATION: repotest would fail at clone/diff time for these
            continue
        if not p.get("issue_closed_at"):
            c["drop_issue_not_closed"] += 1
            continue
        p["date_ok"] = merged_after <= p["mergedAt"] <= merged_before
        if not p["date_ok"]:
            c["drop_date_before" if p["mergedAt"] < merged_after else "drop_date_after"] += 1
            continue
        c["pairs_stage2"] += 1
        if not p["map_issue_pr_ok"]:
            c["drop_not_one_to_one"] += 1
            continue
        c["pairs_one_to_one"] += 1
        if not p["map_primary_ok"]:
            c["drop_not_primary"] += 1
            continue
        c["pairs_primary"] += 1
        accepted.append(p)
    return accepted, c


# =============================================================================================
# Stage 3b: metadata filter (paper: drop if issue title + body shorter than 25 characters)
# =============================================================================================
MIN_ISSUE_TEXT = 25


def issue_text_ok(title: Optional[str], body: Optional[str]) -> bool:
    return len((title or "") + (body or "")) >= MIN_ISSUE_TEXT


# =============================================================================================
# Stage 4: patch split
# =============================================================================================
# Generalisation of repotest's Python-only regexp `(tests?/|test_.*\.py$|.*_test\.py$)`.
# All regexps are applied with re.search() to the repo-relative path (the `a/` path of the diff header).
#
# Common building block: a test/fixture *directory component* (anchored on `/`, unlike repotest's
# `tests?/` which also matches `latest/`, `contest/`). Case-insensitive so `Tests/` (PHP, C#) matches.
_DIR = (r"(?i:(?:^|/)(?:tests?|testing|__tests?__|specs?|e2e|testdata|test[-_]data|fixtures?|__fixtures__|"
        r"__mocks__|__snapshots__|unit[-_]?tests?|integration[-_]?tests?)/)")
# Gradle/KMP source sets: src/commonTest/, jvmTest/, integrationTest/ ...
_SRCSET = r"(?:^|/)[a-z][A-Za-z0-9]*Test/"

_FILES: Dict[str, str] = {
    # exact repotest default; the only language for which the upstream code defines a regexp
    "python": None,  # type: ignore[dict-item]
    "go": r"_test\.go$",
    "php": r"(?:Test|Tests|TestCase)\.php$|\.phpt$",
    "typescript": r"\.(?:test|spec|e2e|e2e-spec|test-d|cy)\.[cm]?[jt]sx?$",
    "javascript": r"\.(?:test|spec|e2e|e2e-spec|cy)\.[cm]?[jt]sx?$",
    "java": r"(?:Test|Tests|TestCase|IT|ITCase)\.java$|(?:^|/)Test[A-Z0-9_][A-Za-z0-9_]*\.java$",
    "kotlin": r"(?:Test|Tests|Spec|IT)\.kts?$|(?:^|/)Test[A-Z0-9_][A-Za-z0-9_]*\.kt$",
    "scala": r"(?:Spec|Test|Tests|Suite|IT)\.scala$|(?:^|/)Test[A-Z0-9_][A-Za-z0-9_]*\.scala$",
    "rust": r"_tests?\.rs$|(?:^|/)tests\.rs$|(?:^|/)test_[^/]*\.rs$",
    # `[_.-]tests?.<ext>` (foo_test.cc, foo.test.cpp), `test_*.<ext>` / `tests?.<ext>` as a whole file name,
    # CamelCase `FooTest.cpp` (capital T only, so `latest.cpp` / `contest.c` are NOT tests), BDE `.t.cpp`.
    "cpp": (r"[_.-]tests?\.(?:c|cc|cpp|cxx|h|hh|hpp|hxx)$|(?:^|/)tests?[_.-][^/]*\.(?:c|cc|cpp|cxx|h|hh|hpp|hxx)$|"
            r"(?:^|/)tests?\.(?:cc|cpp|cxx)$|[A-Za-z0-9]Tests?\.(?:cc|cpp|cxx|hpp)$|\.t\.cpp$"),
    "c": (r"[_.-]tests?\.(?:c|h)$|(?:^|/)tests?[_.-][^/]*\.(?:c|h)$|(?:^|/)tests?\.c$|[A-Za-z0-9]Tests?\.c$"),
    "csharp": r"(?:Tests?|Spec|Specs)\.cs$|(?:^|/)[^/]*Tests?/",
    "ruby": r"_spec\.rb$|_test\.rb$|(?:^|/)test_[^/]*\.rb$|(?:^|/)features/",
}

PYTHON_REPOTEST_REGEXP = r"(tests?/|test_.*\.py$|.*_test\.py$)"


def _build_regexps() -> Dict[str, str]:
    out = {}
    for lang, files in _FILES.items():
        if lang == "python":
            out[lang] = PYTHON_REPOTEST_REGEXP
            continue
        parts = [_DIR, files]
        if lang in ("java", "kotlin", "scala"):
            parts.append(_SRCSET)
        out[lang] = "(?:" + "|".join(parts) + ")"
    return out


TEST_REGEXPS: Dict[str, str] = _build_regexps()
_COMPILED = {k: re.compile(v) for k, v in TEST_REGEXPS.items()}


def is_test_path(path: str, lang: str) -> bool:
    return _COMPILED[lang].search(path) is not None


def _unquote_c(s: str) -> str:
    """Undo git's C-style path quoting ("a/caf\\303\\251.py")."""
    out = bytearray()
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s):
            nxt = s[i + 1]
            if nxt in "01234567":
                j = i + 1
                while j < len(s) and j < i + 4 and s[j] in "01234567":
                    j += 1
                out.append(int(s[i + 1:j], 8) & 0xFF)
                i = j
                continue
            out.extend({"n": b"\n", "t": b"\t", '"': b'"', "\\": b"\\"}.get(nxt, nxt.encode()))
            i += 2
            continue
        out.extend(ch.encode("utf-8"))
        i += 1
    return out.decode("utf-8", "replace")


_QUOTED_HDR = re.compile(r'^(?:"a/((?:[^"\\]|\\.)*)"|a/(\S+)) (?:"b/((?:[^"\\]|\\.)*)"|b/(.*))$')


def header_paths(line: str) -> Optional[Tuple[str, str]]:
    """(a_path, b_path) of a `diff --git a/X b/Y` line. Handles spaces in paths and git quoting."""
    rest = line[len("diff --git "):]
    if '"' in rest:
        m = _QUOTED_HDR.match(rest)
        if m:
            a = _unquote_c(m.group(1)) if m.group(1) is not None else m.group(2)
            b = _unquote_c(m.group(3)) if m.group(3) is not None else m.group(4)
            return a, b
    if not rest.startswith("a/"):
        return None
    cands = [m.start() for m in re.finditer(r" b/", rest)]
    for pos in cands:
        a, b = rest[2:pos], rest[pos + 3:]
        if a == b:
            return a, b
    if cands:
        pos = cands[0]
        return rest[2:pos], rest[pos + 3:]
    return None


def parse_diff_by_file(full_diff: str) -> "OrderedDict[str, str]":
    """Per-file diff chunks keyed by the `a/` path (repotest `parse_diff_by_file`).

    DEVIATION: repotest uses `parts[2].lstrip('a/')`, which strips every leading 'a' and '/' character
    (`a/api/x.py` -> `pi/x.py`) and breaks on paths with spaces; we strip exactly the `a/` prefix."""
    chunks: "OrderedDict[str, List[str]]" = OrderedDict()
    cur: Optional[str] = None
    for line in full_diff.split("\n"):
        if line.startswith("diff --git "):
            hp = header_paths(line)
            if hp is None:
                cur = None
                continue
            cur = hp[0]
            if cur in chunks:  # same path twice (cannot happen in one git diff); keep the first
                cur = None
                continue
            chunks[cur] = [line]
        elif cur is not None:
            chunks[cur].append(line)
    return OrderedDict((k, "\n".join(v).rstrip("\n")) for k, v in chunks.items())


def split_test_patch(full_diff: str, lang: str, regexp: Optional[str] = None) -> Tuple[str, str]:
    """-> (test_patch, source_patch). DEVIATION: both end with a newline so `git apply` accepts them
    (repotest's `'\\n'.join` leaves the last file of a sub-patch without one)."""
    pat = re.compile(regexp) if regexp else _COMPILED[lang]
    tests, src = [], []
    for path, chunk in parse_diff_by_file(full_diff).items():
        (tests if pat.search(path) else src).append(chunk)
    return ("\n".join(tests) + "\n" if tests else ""), ("\n".join(src) + "\n" if src else "")


_HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")


def patch_stats(patch: str) -> Dict[str, int]:
    """{len, files, add, del}: `files` = number of `diff --git` blocks, add/del = +/- hunk lines."""
    files = add = dele = 0
    old_rem = new_rem = 0
    for line in patch.split("\n"):
        if old_rem <= 0 and new_rem <= 0:
            if line.startswith("diff --git "):
                files += 1
                continue
            m = _HUNK.match(line)
            if m:
                old_rem = int(m.group(1)) if m.group(1) is not None else 1
                new_rem = int(m.group(2)) if m.group(2) is not None else 1
            continue
        if line.startswith("+"):
            add += 1
            new_rem -= 1
        elif line.startswith("-"):
            dele += 1
            old_rem -= 1
        elif line.startswith("\\"):
            pass
        else:
            old_rem -= 1
            new_rem -= 1
    return {"len": len(patch), "files": files, "add": add, "del": dele}


MAX_SOURCE_FILES = 15  # paper: "only pull requests that modify fewer than 15 source files"


def patch_valid(patch: str, test_patch: str) -> Tuple[bool, str]:
    """Paper step 4: keep PRs that change both source and test files and fewer than 15 source files."""
    if not test_patch.strip():
        return False, "no_test_files"
    if not patch.strip():
        return False, "no_source_files"
    if patch_stats(patch)["files"] >= MAX_SOURCE_FILES:
        return False, "too_many_source_files"
    return True, "ok"


# Android applications cannot be built by the generic Docker environment (the build stage rejects them), so Kotlin
# repos that look like Android apps are skipped at mining time: by repo name/description, and by Android-only paths.
ANDROID_REPO = re.compile(r"android", re.I)
ANDROID_PATH = re.compile(r"(?:^|/)AndroidManifest\.xml$|/src/androidTest/|(?:^|/)res/(?:layout|values|drawable|mipmap|menu|xml)[^/]*/")


def looks_like_android_app(repo: dict) -> bool:
    return bool(ANDROID_REPO.search((repo.get("nameWithOwner") or "") + " " + (repo.get("description") or "")))


def prescreen_files(paths: List[str], lang: str, complete: bool) -> str:
    """Cheap pre-check on the PR's own file list (GraphQL) before a diff request.

    Returns 'ok' or a drop reason. With an incomplete list (>100 files) only 'too_many_source_files' is
    decidable. The exact rule is re-applied on the real base..merge diff afterwards."""
    if lang == "kotlin" and any(ANDROID_PATH.search(p) for p in paths):
        return "android_app"
    tests = [p for p in paths if is_test_path(p, lang)]
    src = [p for p in paths if not is_test_path(p, lang)]
    if len(src) >= MAX_SOURCE_FILES:
        return "too_many_source_files"
    if not complete:
        return "ok"
    if not tests:
        return "no_test_files"
    if not src:
        return "no_source_files"
    return "ok"


def has_binary_marker(patch: str) -> bool:
    return bool(re.search(r"^(?:Binary files .* differ|GIT binary patch)$", patch, re.M))


def order_key(instance_id: str) -> str:
    """Deterministic pseudo-random order used for the per-repo cap (stable across restarts)."""
    return hashlib.sha1(instance_id.encode()).hexdigest()


# =============================================================================================
# Exclusions (configs/swemera-exclusion.json)
# =============================================================================================
class Exclusions:
    def __init__(self, data: dict):
        self.repo_reason: Dict[str, str] = {}
        self.inst_reason: Dict[str, str] = {}
        self.extra_slugs: Dict[str, int] = {}
        for t in data.get("public49", []):
            self.repo_reason.setdefault(t["repo"].lower(), "public49_repo")
            self.inst_reason.setdefault(t["instance_id"].lower(), "public49_instance")
        for r in data.get("public49_repos", []):
            self.repo_reason.setdefault(r.lower(), "public49_repo")
        # repositories renamed / transferred since the public tasks were made (datagen/exclusion_aliases.py, one lookup per repo)
        for old_name, new_name in (data.get("public49_repo_aliases") or {}).items():
            self.repo_reason.setdefault(old_name.lower(), "public49_repo")
            self.repo_reason.setdefault(new_name.lower(), "public49_repo")
        self.extra = [(t["owner_repo_slug"].lower(), int(t["pr"])) for t in data.get("dockerhub_extra_tags", [])]
        for slug, _ in self.extra:
            self.extra_slugs[slug] = 1
        # hf_repos / hf: dev < lite < full; first matching pool is recorded (dev is a subset of lite ...)
        for pool in ("dev", "lite", "full", "multilang"):
            for r in data.get("hf_repos", {}).get(pool, []):
                self.repo_reason.setdefault(r.lower(), f"hf_repo:{pool}")
            for i in data.get("hf", {}).get(pool, []):
                self.inst_reason.setdefault(i.lower(), f"hf_instance:{pool}")

    @classmethod
    def load(cls, path: str) -> "Exclusions":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    @staticmethod
    def slug(repo: str) -> str:
        return repo.lower().replace("/", "-")

    def repo(self, full_name: str) -> Optional[str]:
        r = self.repo_reason.get(full_name.lower())
        if r:
            return r
        if self.slug(full_name) in self.extra_slugs:
            return "dockerhub_extra_repo"
        return None

    def instance(self, repo: str, pr: int) -> Optional[str]:
        iid = instance_id(repo, pr).lower()
        r = self.inst_reason.get(iid)
        if r:
            return r
        if (self.slug(repo), pr) in self.extra:
            return "dockerhub_extra_instance"
        return None


def instance_id(repo: str, pr: int) -> str:
    owner, name = repo.split("/", 1)
    return f"{owner}__{name}-{pr}"


# =============================================================================================
# Repo eligibility (stage 1 filters that GraphQL search cannot express)
# =============================================================================================
def license_ok(repo: dict, keep_noassertion: bool = True) -> bool:
    """Paper: 'the presence of an open-source license'. repotest has NO license list (its `license_list`
    CLI argument defaults to None = no filter) and GitHub's `license:a OR license:b` search form returns 0
    results on the GraphQL search (checked 2026-10-31), so the filter is applied to licenseInfo after the
    search. Any license GitHub recognises counts; NOASSERTION ('Other') is kept by default because 4 of the
    49 public tasks are NOASSERTION repos."""
    li = repo.get("licenseInfo")
    if not li:
        return False
    if li.get("spdxId") == "NOASSERTION":
        return keep_noassertion
    return True


def repo_skip_reason(repo: dict, lang_name: str, excl: Optional[Exclusions], keep_noassertion: bool = True) -> Optional[str]:
    pl = (repo.get("primaryLanguage") or {}).get("name")
    if pl != lang_name:
        return "lang_mismatch"
    if repo.get("isFork"):
        return "fork"
    if repo.get("isPrivate"):
        return "private"
    if not license_ok(repo, keep_noassertion):
        return "no_license" if not repo.get("licenseInfo") else "noassertion_license"
    if excl is not None:
        r = excl.repo(repo["nameWithOwner"])
        if r:
            return "excluded:" + r
    if lang_name == "Kotlin" and looks_like_android_app(repo):
        return "android_app"
    if repo.get("hasIssuesEnabled") is False:
        return "issues_disabled"
    ci = (repo.get("closedIssues") or {}).get("totalCount")
    if ci == 0:
        return "no_closed_issues"
    mp = (repo.get("mergedPRs") or {}).get("totalCount")
    if mp == 0:
        return "no_merged_prs"
    return None
