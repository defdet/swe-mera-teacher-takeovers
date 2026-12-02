"""Unit tests for datagen: split regexps, 1:1 rule, patch helpers, exclusions, read-only guard, search windows,
and a fake-GitHub run of stages 2-4. Run inside the datagen container:  python -m pytest -q datagen/tests
"""
import datetime as dt
import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ghapi  # noqa: E402
import mine  # noqa: E402
import rules  # noqa: E402

AFTER, BEFORE = "2023-01-01T00:00:00Z", "2025-05-31T23:59:59Z"


class Resp:
    def __init__(self, status=200, text="", js=None, headers=None):
        self.status_code, self.text, self._js, self.headers = status, text, js, headers or {}
        self.content = text.encode()

    def json(self):
        return self._js


# ---------------------------------------------------------------------------------------------
# test-file regexps
# ---------------------------------------------------------------------------------------------
TESTS = {
    "python": (["tests/test_a.py", "pkg/tests/helper.py", "pkg/test/x.py", "pkg/a_test.py", "pkg/test_a.py"],
               ["pkg/a.py", "pkg/testing_utils.py.bak", "docs/conf.py"]),
    "go": (["pkg/foo_test.go", "testdata/in.json", "internal/testing/x.go", "pkg/testdata/golden/a.txt"],
           ["pkg/foo.go", "pkg/latest.go", "cmd/contest/main.go"]),
    "php": (["tests/Unit/FooTest.php", "Tests/Foo.php", "src/FooTest.php", "tests/bootstrap.php", "x/a.phpt"],
            ["src/Foo.php", "src/Latest.php", "src/Contest/Foo.php"]),
    "typescript": (["src/foo.test.ts", "src/foo.spec.tsx", "src/__tests__/foo.ts", "e2e/login.ts", "test/a.ts",
                    "src/__mocks__/fs.ts", "src/foo.test.mts"],
                   ["src/foo.ts", "src/latest.ts", "src/contest/a.ts", "src/test-utils.ts"]),
    "javascript": (["lib/a.test.js", "lib/a.spec.jsx", "test/a.js", "spec/a.js", "lib/__tests__/a.js"],
                   ["lib/a.js", "lib/latest.js", "lib/attestation.js"]),
    "java": (["src/test/java/a/B.java", "src/main/java/a/BTest.java", "src/main/java/a/BIT.java",
              "src/main/java/a/TestUtils.java", "src/integrationTest/java/a/B.java", "src/main/java/a/BTests.java"],
             ["src/main/java/a/B.java", "src/main/java/a/Contest.java", "src/main/java/a/Testament.java",
              "src/main/java/a/Latest.java"]),
    "kotlin": (["src/test/kotlin/a/B.kt", "src/commonTest/kotlin/B.kt", "src/main/kotlin/BTest.kt",
                "src/jvmTest/kotlin/B.kt", "src/main/kotlin/BSpec.kt"],
               ["src/main/kotlin/B.kt", "src/commonMain/kotlin/B.kt", "src/main/kotlin/Contest.kt"]),
    "scala": (["src/test/scala/a/B.scala", "src/main/scala/BSpec.scala", "src/main/scala/BSuite.scala"],
              ["src/main/scala/B.scala", "src/main/scala/Latest.scala"]),
    "rust": (["tests/it.rs", "src/foo_test.rs", "src/foo_tests.rs", "src/tests.rs", "src/test_util.rs",
              "tests/fixtures/a.json"],
             ["src/lib.rs", "src/latest.rs", "src/contest.rs", "src/attest.rs"]),
    "cpp": (["test/a.cpp", "tests/b.cc", "src/foo_test.cc", "src/foo-test.cpp", "src/FooTest.cpp",
             "src/foo.test.cpp", "src/test_foo.cpp", "src/test.cpp", "include/foo_test.h", "src/foo.t.cpp"],
            ["src/foo.cpp", "src/latest.cpp", "src/contest.cc", "src/attest.cpp", "include/foo.h"]),
    "c": (["test/a.c", "tests/b.c", "src/foo_test.c", "src/test_foo.c", "src/FooTest.c", "src/test.c"],
          ["src/foo.c", "src/latest.c", "src/contest.c", "include/foo.h"]),
    "csharp": (["tests/A.cs", "Tests/A.cs", "src/FooTests.cs", "src/Foo.Tests/A.cs", "src/FooTest.cs", "src/Foo.Spec.cs"],
               ["src/Foo.cs", "src/Latest.cs", "src/Contest/A.cs"]),
    "ruby": (["spec/a_spec.rb", "test/a_test.rb", "lib/test_a.rb", "features/step.rb", "spec/spec_helper.rb"],
             ["lib/a.rb", "lib/latest.rb", "lib/contest.rb"]),
}


@pytest.mark.parametrize("lang", sorted(TESTS))
def test_split_regexps(lang):
    pos, neg = TESTS[lang]
    for p in pos:
        assert rules.is_test_path(p, lang), f"{lang}: {p} should be a test path"
    for p in neg:
        assert not rules.is_test_path(p, lang), f"{lang}: {p} should be a source path"


def test_all_languages_have_a_regexp():
    assert set(rules.LANGS) == set(rules.TEST_REGEXPS)
    for rx in rules.TEST_REGEXPS.values():
        re.compile(rx)


def test_python_regexp_is_exactly_repotest():
    assert rules.TEST_REGEXPS["python"] == r"(tests?/|test_.*\.py$|.*_test\.py$)"
    # known repotest quirk that we keep: the unanchored `tests?/` also matches `latest/`
    assert rules.is_test_path("src/latest/foo.py", "python")


# ---------------------------------------------------------------------------------------------
# diff parsing / splitting / stats
# ---------------------------------------------------------------------------------------------
def mk_diff(paths, hunk="@@ -1 +1 @@\n-old\n+new\n"):
    return "".join(f"diff --git a/{p} b/{p}\nindex 1111111..2222222 100644\n--- a/{p}\n+++ b/{p}\n{hunk}" for p in paths)


def test_header_paths():
    assert rules.header_paths("diff --git a/x/y.py b/x/y.py") == ("x/y.py", "x/y.py")
    assert rules.header_paths("diff --git a/dir with space/x.py b/dir with space/x.py") == ("dir with space/x.py",) * 2
    assert rules.header_paths("diff --git a/old.py b/new.py") == ("old.py", "new.py")
    assert rules.header_paths('diff --git "a/caf\\303\\251.py" "b/caf\\303\\251.py"') == ("café.py",) * 2
    assert rules.header_paths("diff --git a/api/x.py b/api/x.py") == ("api/x.py", "api/x.py")  # repotest lstrip('a/') bug


def test_split_test_patch_basic():
    full = mk_diff(["pkg/foo.go", "pkg/foo_test.go", "pkg/bar.go"])
    tp, sp = rules.split_test_patch(full, "go")
    assert [l for l in tp.splitlines() if l.startswith("diff --git")] == ["diff --git a/pkg/foo_test.go b/pkg/foo_test.go"]
    assert [l for l in sp.splitlines() if l.startswith("diff --git")] == [
        "diff --git a/pkg/foo.go b/pkg/foo.go", "diff --git a/pkg/bar.go b/pkg/bar.go"]
    assert tp.endswith("\n") and sp.endswith("\n") and not tp.endswith("\n\n")


def test_split_test_patch_preserves_every_line():
    full = mk_diff(["a/api/x.py", "tests/test_x.py", "b.py"])
    tp, sp = rules.split_test_patch(full, "python")
    assert sorted(full.splitlines()) == sorted(tp.splitlines() + sp.splitlines())


def test_split_empty_sides():
    tp, sp = rules.split_test_patch(mk_diff(["a.go"]), "go")
    assert tp == "" and sp.startswith("diff --git a/a.go")


def test_patch_stats_hunk_aware():
    # '--- ' / '+++ ' inside a hunk are content lines (SQL / markdown), not file headers
    patch = ("diff --git a/q.sql b/q.sql\nindex 1..2 100644\n--- a/q.sql\n+++ b/q.sql\n"
             "@@ -1,2 +1,2 @@\n--- old comment\n+++ new comment\n keep\n"
             "diff --git a/r.sql b/r.sql\n--- a/r.sql\n+++ b/r.sql\n@@ -3 +3,2 @@\n x\n+y\n\\ No newline at end of file\n")
    st = rules.patch_stats(patch)
    assert (st["files"], st["add"], st["del"]) == (2, 2, 1)


def test_patch_valid():
    src, tst = mk_diff(["a.go"]), mk_diff(["a_test.go"])
    assert rules.patch_valid(src, tst) == (True, "ok")
    assert rules.patch_valid(src, "") == (False, "no_test_files")
    assert rules.patch_valid("", tst) == (False, "no_source_files")
    many = mk_diff([f"f{i}.go" for i in range(15)])
    assert rules.patch_valid(many, tst) == (False, "too_many_source_files")
    assert rules.patch_valid(mk_diff([f"f{i}.go" for i in range(14)]), tst)[0]  # "fewer than 15"


def test_prescreen():
    assert rules.prescreen_files(["a.go", "a_test.go"], "go", True) == "ok"
    assert rules.prescreen_files(["a.go"], "go", True) == "no_test_files"
    assert rules.prescreen_files(["a_test.go"], "go", True) == "no_source_files"
    assert rules.prescreen_files(["a.go"] * 15, "go", False) == "too_many_source_files"
    assert rules.prescreen_files(["a.go"], "go", False) == "ok"  # incomplete list: decided on the real diff


def test_binary_marker_and_order_key():
    assert rules.has_binary_marker("diff --git a/x b/x\nBinary files a/x and b/x differ\n")
    assert not rules.has_binary_marker("+Binary files are skipped\n")
    assert rules.order_key("a__b-1") == rules.order_key("a__b-1") != rules.order_key("a__b-2")


# ---------------------------------------------------------------------------------------------
# stage 2/3: mappings, 1:1 rule, gates
# ---------------------------------------------------------------------------------------------
def pr_ref(num, merged="2024-05-01T00:00:00Z", base="B", merge="M", repo=("o", "r")):
    return {"number": num, "mergedAt": merged, "baseRefOid": base,
            "mergeCommit": {"oid": merge, "committedDate": merged} if merge else None,
            "repository": {"owner": {"login": repo[0]}, "name": repo[1]}}


def mp(kind, issue, pr, merged="2024-05-01T00:00:00Z", repo="o/r", closed="2024-05-02T00:00:00Z"):
    return {"type": kind, "issue_number": issue, "pr_number": pr, "issue_repo": "o/r", "pr_repo": repo,
            "mergedAt": merged, "base_commit": "B", "merge_commit": "M" if merged else None,
            "committed_date": merged, "issue_closed_at": closed}


def acc(mappings):
    a, c = rules.analyse_pairs(mappings, AFTER, BEFORE)
    return {(p["issue_number"], p["pr_number"]): p for p in a}, c


def test_extract_mappings():
    issue = {"number": 7, "timelineItems": {"nodes": [
        {"closer": pr_ref(10)}, {"source": pr_ref(11)}, {"closer": {}}, {"source": {}}, {}]}}
    ms = rules.extract_pr_issue_mappings(issue, "o", "r")
    assert [(m["type"], m["issue_number"], m["pr_number"]) for m in ms] == [("linked", 7, 10), ("referenced", 7, 11)]
    assert ms[0]["merge_commit"] == "M" and ms[0]["pr_repo"] == "o/r"
    # unmerged PR: mergeCommit null
    issue2 = {"number": 8, "timelineItems": {"nodes": [{"closer": pr_ref(12, merged=None, merge=None)}]}}
    assert rules.extract_pr_issue_mappings(issue2, "o", "r")[0]["merge_commit"] is None


def test_one_to_one_linked():
    a, c = acc([mp("linked", 1, 10)])
    assert list(a) == [(1, 10)] and a[(1, 10)]["type"] == "linked"
    assert c["pairs_primary"] == 1


def test_one_to_one_referenced_only():
    a, _ = acc([mp("referenced", 1, 10)])
    assert list(a) == [(1, 10)] and a[(1, 10)]["type"] == "referenced"


def test_linked_and_referenced_same_pair():
    a, _ = acc([mp("linked", 1, 10), mp("referenced", 1, 10)])
    assert a[(1, 10)]["type"] == "linked&referenced"


def test_issue_with_two_linked_prs_rejected():
    a, c = acc([mp("linked", 1, 10), mp("linked", 1, 11)])
    assert a == {} and c["drop_not_one_to_one"] == 2


def test_issue_with_two_referenced_and_no_linked_rejected():
    a, _ = acc([mp("referenced", 1, 10), mp("referenced", 1, 11)])
    assert a == {}


def test_pr_closing_two_issues_rejected():
    a, c = acc([mp("linked", 3, 30), mp("linked", 4, 30)])
    assert a == {} and c["drop_not_one_to_one"] == 2


def test_primary_rule_drops_mentions_of_other_issues_prs():
    # issue 2 is closed by PR 20; PR 21 merely mentions it. repotest's flags keep (2,21); we drop it.
    a, c = acc([mp("linked", 2, 20), mp("referenced", 2, 21)])
    assert list(a) == [(2, 20)]
    assert c["pairs_one_to_one"] == 2 and c["drop_not_primary"] == 1
    assert a[(2, 20)]["map_issue_pr_ok"] is True


def test_flags_are_computed_over_all_rows_including_unmerged():
    # an unmerged second linked PR still makes the issue ambiguous (repotest computes flags before filtering)
    a, _ = acc([mp("linked", 1, 10), mp("linked", 1, 11, merged=None)])
    assert a == {}


def test_gates():
    a, c = acc([mp("linked", 1, 10, merged=None)])
    assert a == {} and c["drop_unmerged"] == 1
    a, c = acc([mp("linked", 1, 10, repo="fork/r")])
    assert a == {} and c["drop_cross_repo"] == 1
    a, c = acc([mp("linked", 1, 10, closed=None)])
    assert a == {} and c["drop_issue_not_closed"] == 1
    a, c = acc([mp("linked", 1, 10, merged="2025-06-01T15:00:56Z")])
    assert a == {} and c["drop_date_after"] == 1  # time guard: the first public task merged 2025-06-01
    a, c = acc([mp("linked", 1, 10, merged="2022-12-31T23:59:59Z")])
    assert a == {} and c["drop_date_before"] == 1
    a, _ = acc([mp("linked", 1, 10, merged="2025-05-31T23:59:59Z")])
    assert (1, 10) in a  # boundary is inclusive


def test_issue_text_filter():
    assert not rules.issue_text_ok("short", "text")
    assert rules.issue_text_ok("Crash on empty input", "stack trace follows")
    assert not rules.issue_text_ok(None, None)
    assert rules.issue_text_ok("x" * 25, None)


# ---------------------------------------------------------------------------------------------
# exclusions / repo eligibility
# ---------------------------------------------------------------------------------------------
EXCL = {
    "public49": [{"repo": "spf13/cast", "pr": 273, "instance_id": "spf13__cast-273"}],
    "public49_repos": ["CUQI-DTU/CUQIpy"],
    "dockerhub_extra_tags": [{"hub_tag": "dundee-gdu-558", "pr": 558, "owner_repo_slug": "dundee-gdu"}],
    "hf": {"dev": ["DataDog__guarddog-523"], "full": ["O__R-15"]},
    "hf_repos": {"dev": ["DataDog/guarddog"], "lite": ["3YOURMIND/django-migration-linter"]},
}


def test_exclusions():
    ex = rules.Exclusions(EXCL)
    assert ex.repo("spf13/cast") == "public49_repo"
    assert ex.repo("SPF13/Cast") == "public49_repo"
    assert ex.repo("cuqi-dtu/cuqipy") == "public49_repo"
    assert ex.repo("dundee/gdu") == "dockerhub_extra_repo"
    assert ex.repo("datadog/guarddog") == "hf_repo:dev"
    assert ex.repo("3yourmind/django-migration-linter") == "hf_repo:lite"
    assert ex.repo("some/other") is None
    # a public repository that was renamed since: excluded under both names
    al = rules.Exclusions({**EXCL, "public49_repo_aliases": {"Old/Name": "New/Name"}})
    assert al.repo("old/name") == "public49_repo" and al.repo("NEW/name") == "public49_repo" and al.repo("some/other") is None
    assert ex.instance("o/r", 15) == "hf_instance:full"  # case-insensitive on owner__repo-PR
    assert ex.instance("spf13/cast", 273) == "public49_instance"
    assert ex.instance("dundee/gdu", 558) == "dockerhub_extra_instance"
    assert ex.instance("o/r", 16) is None


def test_real_exclusion_file_loads():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "configs", "swemera-exclusion.json")
    if not os.path.exists(path):
        pytest.skip("configs/swemera-exclusion.json not present in this checkout")
    ex = rules.Exclusions.load(path)
    assert ex.repo("spf13/cast") is not None
    assert len(ex.repo_reason) > 1000
    assert ex.repo("optiland/optiland") == "public49_repo" and ex.repo("kenn-io/msgvault") == "public49_repo"


def base_repo(**kw):
    r = {"nameWithOwner": "o/r", "primaryLanguage": {"name": "Go"}, "isFork": False, "isPrivate": False,
         "licenseInfo": {"spdxId": "MIT", "name": "MIT License"}, "hasIssuesEnabled": True,
         "closedIssues": {"totalCount": 5}, "mergedPRs": {"totalCount": 5}}
    r.update(kw)
    return r


def test_repo_skip_reason():
    ex = rules.Exclusions(EXCL)
    assert rules.repo_skip_reason(base_repo(), "Go", ex) is None
    assert rules.repo_skip_reason(base_repo(), "Python", ex) == "lang_mismatch"
    assert rules.repo_skip_reason(base_repo(isFork=True), "Go", ex) == "fork"
    assert rules.repo_skip_reason(base_repo(licenseInfo=None), "Go", ex) == "no_license"
    assert rules.repo_skip_reason(base_repo(licenseInfo={"spdxId": "NOASSERTION"}), "Go", ex) is None
    assert rules.repo_skip_reason(base_repo(licenseInfo={"spdxId": "NOASSERTION"}), "Go", ex, False) == "noassertion_license"
    assert rules.repo_skip_reason(base_repo(nameWithOwner="spf13/cast"), "Go", ex) == "excluded:public49_repo"
    assert rules.repo_skip_reason(base_repo(closedIssues={"totalCount": 0}), "Go", ex) == "no_closed_issues"
    assert rules.repo_skip_reason(base_repo(mergedPRs={"totalCount": 0}), "Go", ex) == "no_merged_prs"
    assert rules.repo_skip_reason(base_repo(hasIssuesEnabled=False), "Go", ex) == "issues_disabled"


# ---------------------------------------------------------------------------------------------
# read-only guard, rate gate
# ---------------------------------------------------------------------------------------------
def test_read_only_guard():
    ghapi.assert_read_only("query { viewer { login } }")
    ghapi.assert_read_only("{ viewer { login } }")
    ghapi.assert_read_only("# a mutation would be bad\nquery { viewer { login } }")
    for bad in ("mutation { addStar(input: {}) { clientMutationId } }",
                "query { a } mutation { b }", "subscription { x }", "fragment F on X { a }"):
        with pytest.raises(ValueError):
            ghapi.assert_read_only(bad)


def test_client_refuses_mutations_before_any_request(tmp_path, monkeypatch):
    tok = tmp_path / "tok"
    tok.write_text("ghp_FAKE\n")
    gh = ghapi.GitHub(str(tok))
    called = []
    monkeypatch.setattr(ghapi.requests.Session, "request", lambda *a, **k: called.append(a) or None)
    with pytest.raises(ValueError):
        gh.graphql("mutation { x }")
    assert called == []
    with pytest.raises(AssertionError):
        gh.rest_get("repos/o/r")  # must be an absolute API path
    with pytest.raises(AssertionError):
        gh._request("DELETE", ghapi.API + "/repos/o/r", "core")


def test_token_not_in_errors(tmp_path, monkeypatch):
    tok = tmp_path / "tok"
    tok.write_text("ghp_SECRETSECRET\n")
    gh = ghapi.GitHub(str(tok))
    monkeypatch.setattr(ghapi.requests.Session, "request", lambda self, *a, **k: Resp(401, "Bad credentials"))
    with pytest.raises(ghapi.GitHubError) as e:
        gh.graphql("query { viewer { login } }")
    assert "SECRET" not in str(e.value) and "SECRET" not in json.dumps(gh.gate.snapshot())


def test_rate_gate_waits_when_budget_is_low(monkeypatch):
    g = ghapi.RateGate()
    g.update("graphql", "10", str(int(ghapi.time.time()) + 30), "5000")
    slept = []

    def fake_sleep(s):
        slept.append(s)
        g.windows["graphql"].clear()  # the low window has ended (time does not advance here)
        g.update("graphql", "5000", str(int(ghapi.time.time()) + 3600), "5000")

    monkeypatch.setattr(ghapi.time, "sleep", fake_sleep)
    g.wait("graphql")
    assert slept and slept[0] > 20
    slept.clear()
    g.wait("core")  # untouched resource: no wait
    assert slept == []


def test_rate_gate_windows_are_independent(monkeypatch):
    """Two live windows of one resource (different reset epochs, as GitHub serves some GraphQL requests): one nearly empty
    window must gate the resource even when a response of the other window arrived later."""
    g = ghapi.RateGate()
    now = int(ghapi.time.time())
    g.update("graphql", "10", str(now + 30), "5000")
    g.update("graphql", "4800", str(now + 55), "5000")  # arrives later, other window
    snap = g.snapshot()["graphql"]
    assert snap["remaining"] == 10 and snap["windows"] == 2
    slept = []

    def fake_sleep(s):
        slept.append(s)
        g.update("graphql", "5000", str(now + 3600), "5000")
        g.windows["graphql"].pop(now + 30, None)  # the low window ends

    monkeypatch.setattr(ghapi.time, "sleep", fake_sleep)
    g.wait("graphql")
    assert slept and slept[0] > 20
    # out-of-order responses within one window keep the smaller remaining
    g.update("graphql", "4000", str(now + 3600), "5000")
    g.update("graphql", "4500", str(now + 3600), "5000")
    assert g.snapshot()["graphql"]["remaining"] == 4000


# ---------------------------------------------------------------------------------------------
# search windows
# ---------------------------------------------------------------------------------------------
def leaves(w, depth=0):
    ch = mine.split_window(w)
    if not ch or depth > 60:
        return [w]
    return [x for c in ch for x in leaves(c, depth + 1)]


def test_date_bisection_is_a_partition():
    w = (dt.date(2020, 1, 1), dt.date(2020, 1, 10), 10, None)
    ls = leaves((w[0], w[1], 10, 10))  # fixed stars -> only date splits, then star split impossible (a == b)
    days = sorted(x[0] for x in ls)
    assert days == [dt.date(2020, 1, d) for d in range(1, 11)]
    assert all(x[0] == x[1] for x in ls)


def test_star_split_is_a_partition():
    d = dt.date(2020, 1, 1)
    cells = sorted(leaves((d, d, 10, 200)), key=lambda x: x[2])
    assert cells[0][2] == 10 and cells[-1][3] == 200 and all(c[2] == c[3] for c in cells)
    assert len(cells) == 191
    for prev, nxt in zip(cells, cells[1:]):
        assert nxt[2] == prev[3] + 1  # contiguous, no gaps and no overlap


def test_star_split_unbounded_tail():
    d = dt.date(2020, 1, 1)
    lo, hi = mine.split_window((d, d, 10, None))
    assert lo[2:] == (10, 1279) and hi[2:] == (1280, None)
    lo, hi = mine.split_window((d, d, 40960, None))  # past the last breakpoint: doubling
    assert lo[2:] == (40960, 81919) and hi[2:] == (81920, None)
    assert mine.split_window((d, d, 7, 7)) == []  # a single day with a single star value cannot be split


def test_window_key_roundtrip_unique():
    ws = leaves((dt.date(2021, 1, 1), dt.date(2021, 3, 1), 10, 10))
    keys = [mine.wkey(w) for w in ws]
    assert len(keys) == len(set(keys))


def make_cfg(tmp_path, excl_data=None, *extra):
    ex = tmp_path / "excl.json"
    ex.write_text(json.dumps(excl_data or EXCL))
    cfg = mine.build_parser().parse_args(["run", "--data-dir", str(tmp_path / "data"), "--exclusion-file", str(ex),
                                          "--languages", "go", "--scan-mode", "timeline", "--polluted", "drop", *extra])
    cfg.created_to = cfg.merged_before
    return cfg


def test_search_plan_replay_and_walk(tmp_path):
    cfg = make_cfg(tmp_path)
    ctx = mine.Ctx(cfg, need_api=False)
    L = ctx.langs["go"]
    plan = L.plan
    ready, open_ = plan.walk()
    assert ready == [] and len(open_) == 1  # root needs a probe
    root = plan.root
    L.search_f.append([{"op": "probe", "k": mine.wkey(root), "n": 2500}])
    ctx2 = mine.Ctx(cfg, need_api=False)  # replay from disk
    ready, open_ = ctx2.langs["go"].plan.walk()
    assert ready == [] and len(open_) == 2 and all(w[0] >= root[0] and w[1] <= root[1] for w in open_)
    q = ctx2.langs["go"].plan.query(open_[0])
    assert q.startswith("language:Go stars:>=10 forks:>=10 created:") and q.endswith("pushed:>=2024-01-01")


def test_jsonl_partial_line_is_repaired(tmp_path):
    f = mine.JsonlFile(str(tmp_path / "x.jsonl"))
    f.append([{"a": 1}])
    with open(f.path, "a") as h:
        h.write('{"b": 2')  # crash mid-write
    g = mine.JsonlFile(f.path)
    g.append([{"c": 3}])
    assert [r for r in g.read()] == [{"a": 1}, {"c": 3}]


# ---------------------------------------------------------------------------------------------
# stages 2-4 against a fake GitHub
# ---------------------------------------------------------------------------------------------
class FakeGH:
    """Serves the scenario of `test_pipeline`. Repo o/r (Go).

    issue -> (PR, files, changedFiles, parents, issue text OK)"""

    def __init__(self):
        self.rest_calls, self.gql_calls = [], 0
        self.extra_closed = {}  # PR number -> number of additional issues it closes (search mode PR-side check)
        T = "2024-05-01T00:00:00Z"
        self.prs = {
            10: dict(files=["pkg/foo.go", "pkg/foo_test.go"], base="B10", merge="M10", parents=["B10"]),
            11: dict(files=["pkg/bar.go"], base="B11", merge="M11", parents=["B11"]),
            12: dict(files=["pkg/a.go", "pkg/a_test.go"], base="B12", merge="M12", parents=["P12"], anc="B12"),
            13: dict(files=["pkg/c.go", "pkg/c_test.go"], base="B13", merge="M13", parents=["P13"], anc="OTHER"),
            14: dict(files=["pkg/d.go", "pkg/d_test.go"], base="B14", merge="M14", parents=["B14"], diff_extra=["pkg/zzz.go"]),
            15: dict(files=["pkg/e.go", "pkg/e_test.go"], base="B15", merge="M15", parents=["B15"]),
            16: dict(files=["pkg/f.go", "pkg/f_test.go"], base="B16", merge="M16", parents=["B16"]),
        }
        self.merged = T
        # (issue number, PR, updatedAt, title, body)
        long_body = "Steps to reproduce the crash are listed below."
        self.issues = [(1, 10, "2024-06-01T00:00:00Z", "Crash on empty input", long_body),
                       (2, 11, "2024-06-02T00:00:00Z", "Missing validation", long_body),
                       (3, 16, "2024-06-03T00:00:00Z", "x", "y"),
                       (4, 12, "2024-06-04T00:00:00Z", "Wrong total", long_body),
                       (5, 13, "2024-06-05T00:00:00Z", "Wrong sum", long_body),
                       (6, 14, "2024-06-06T00:00:00Z", "Wrong avg", long_body),
                       (7, 15, "2024-06-07T00:00:00Z", "Wrong max", long_body),
                       (8, None, "2022-01-01T00:00:00Z", "Ancient issue", long_body)]

    # -- graphql
    def graphql(self, query, variables=None, retries=None, allow_partial=False):
        self.gql_calls += 1
        if "search(" in query:  # --scan-mode search: closed issues that have a closing PR, newest update first
            self.search_vars = variables
            nodes = []
            for n, pr, upd, title, body in sorted(self.issues, key=lambda x: x[2], reverse=True):
                if pr and upd >= "2023":
                    p = self.prs[pr]
                    nodes.append({"number": n, "createdAt": "2024-01-01T00:00:00Z", "closedAt": upd, "updatedAt": upd,
                                  "title": title, "state": "CLOSED",
                                  "timelineItems": {"pageInfo": {"endCursor": None, "hasNextPage": False},
                                                    "nodes": [{"closer": pr_ref(pr, self.merged, p["base"], p["merge"])}]}})
            return {"data": {"search": {"issueCount": len(nodes), "nodes": nodes,
                                        "pageInfo": {"endCursor": None, "hasNextPage": False}}}}
        if "timelineItems" in query:
            nodes = []
            for n, pr, upd, title, body in sorted(self.issues, key=lambda x: x[2], reverse=True):
                tl = []
                if pr:
                    p = self.prs[pr]
                    tl = [{"closer": pr_ref(pr, self.merged, p["base"], p["merge"])}]
                nodes.append({"node": {"number": n, "createdAt": "2024-01-01T00:00:00Z", "closedAt": upd, "updatedAt": upd,
                                       "title": title, "state": "CLOSED",
                                       "timelineItems": {"pageInfo": {"endCursor": None, "hasNextPage": False}, "nodes": tl}}})
            return {"data": {"repository": {"issues": {"totalCount": len(nodes), "edges": nodes,
                                                       "pageInfo": {"endCursor": None, "hasNextPage": False}}}}}
        repo = {}
        for i, inum in re.findall(r"i(\d+): issue\(number: (\d+)\)", query):
            _, _, upd, title, body = next(x for x in self.issues if x[0] == int(inum))
            repo[f"i{i}"] = {"number": int(inum), "title": title, "body": body, "state": "CLOSED", "createdAt": "x",
                             "closedAt": upd, "updatedAt": upd, "author": {"login": "u"}, "labels": {"nodes": [{"name": "bug"}]},
                             "comments": {"totalCount": 1, "nodes": [{"author": {"login": "v"}, "body": "me too", "createdAt": "y"}]}}
        for i, pnum in re.findall(r"p(\d+): pullRequest\(number: (\d+)\)", query):
            p = self.prs[int(pnum)]
            n_changed = len(p["files"])
            repo[f"p{i}"] = {"number": int(pnum), "title": f"fix {pnum}", "body": "body", "state": "MERGED", "merged": True,
                             "mergedAt": self.merged, "createdAt": "x", "author": {"login": "u"}, "baseRefName": "main",
                             "baseRefOid": p["base"], "headRefOid": "H", "changedFiles": n_changed, "additions": n_changed, "deletions": n_changed,
                             "commits": {"totalCount": 1},
                             "mergeCommit": {"oid": p["merge"], "parents": {"nodes": [{"oid": x} for x in p["parents"]]}},
                             "labels": {"nodes": []}, "comments": {"totalCount": 0, "nodes": []},
                             "closingIssuesReferences": {"totalCount": 1 + self.extra_closed.get(int(pnum), 0),
                                                         "nodes": [{"number": next(x[0] for x in self.issues if x[1] == int(pnum))}]},
                             "files": {"totalCount": n_changed, "nodes": [{"path": f, "additions": 1, "deletions": 1,
                                                                           "changeType": "MODIFIED"} for f in p["files"]]}}
        return {"data": {"repository": repo}}

    # -- rest
    def rest_get(self, path, accept=ghapi.JSON_ACCEPT, params=None, retries=None):
        self.rest_calls.append((path, accept))
        m = re.match(r"/repos/o/r/compare/(\w+)\.\.\.(\w+)$", path)
        assert m, path
        base, head = m.groups()
        pr = next(p for p in self.prs.values() if p["merge"] == head)
        if accept == ghapi.DIFF_ACCEPT:
            return Resp(200, mk_diff(pr["files"] + pr.get("diff_extra", [])))
        return Resp(200, js={"merge_base_commit": {"sha": pr.get("anc", base)}, "behind_by": 0, "status": "ahead"})


def run_pipeline(tmp_path, *extra, excl=None):
    cfg = make_cfg(tmp_path, excl, *extra)
    ctx = mine.Ctx(cfg, need_api=False)
    ctx.gh = FakeGH()
    L = ctx.langs["go"]
    repo = {"nameWithOwner": "o/r", "stargazerCount": 50, "forkCount": 12, "diskUsage": 100, "lang_dict": {"Go": 1000},
            "licenseInfo": {"spdxId": "MIT", "name": "MIT License"}, "primaryLanguage": {"name": "Go"},
            "closedIssues": {"totalCount": 8}, "mergedPRs": {"totalCount": 7}}
    status, c = mine.process_repo(ctx, L, repo)
    return ctx, L, status, c


def test_pipeline_stages_2_to_4(tmp_path):
    ctx, L, status, c = run_pipeline(tmp_path, excl={**EXCL, "hf": {"full": ["O__R-15"]}})
    assert status == "ok"
    cands = {r["instance_id"]: r for r in L.cands_f.read()}
    assert set(cands) == {"o__r-10", "o__r-12"}
    # counters per funnel step
    assert c["issues_scanned"] == 7  # the 2022 issue stops the scan
    assert c["pairs_total"] == 7 and c["pairs_stage2"] == 7 and c["pairs_primary"] == 7
    assert c["drop_excluded_instance:hf_instance:full"] == 1   # PR 15
    assert c["drop_short_issue"] == 1                           # issue 3
    assert c["pairs_meta_ok"] == 5
    assert c["prescreen:no_test_files"] == 1                    # PR 11 has no test file
    assert c["patch_status:polluted_diff"] == 1                 # PR 14: diff has more files than the PR
    assert c["patch_status:base_not_ancestor"] == 1             # PR 13
    assert c["candidates"] == 2 and c["scope_polluted"] == 1
    # candidate content
    r = cands["o__r-10"]
    assert r["task_id"] == "o__r-10-1" and r["type"] == "linked" and r["lang"] == "go"
    assert r["base_commit"] == "B10" and r["merge_commit"] == "M10" and r["base_commit_source"] == "baseRefOid"
    assert "pkg/foo_test.go" in r["test_patch"] and "pkg/foo_test.go" not in r["patch"] and "pkg/foo.go" in r["patch"]
    assert r["patch_stats"]["files"] == 1 and r["test_patch_stats"]["files"] == 1 and r["full_patch_stats"]["files"] == 2
    assert r["issue_title"] == "Crash on empty input" and r["issue_comments"][0]["body"] == "me too"
    assert r["repo_meta"]["stars"] == 50 and r["repo_meta"]["license"] == "MIT" and r["lang_dict"] == {"Go": 1000}
    assert sorted(r["full_patch"].splitlines()) == sorted((r["test_patch"] + r["patch"]).splitlines())
    # the ancestry check ran only for PRs whose base is not a parent of the merge commit (12, 13)
    json_calls = [p for p, a in ctx.gh.rest_calls if a == ghapi.JSON_ACCEPT]
    assert sorted(p.split("/")[-1] for p in json_calls) == ["B12...M12", "B13...M13"]
    # all pairs are kept in pairs/, including the ones that failed the patch stage
    pairs = {r["task_id"] for r in L.pairs_f.read()}
    assert "o__r-11-2" in pairs and "o__r-14-6" in pairs and "o__r-15-7" not in pairs and "o__r-16-3" not in pairs


def test_pipeline_per_repo_cap(tmp_path):
    ctx, L, status, c = run_pipeline(tmp_path, "--cap", "1")
    assert len(list(L.cands_f.read())) == 1
    assert c["candidates"] == 1
    assert c["capped_unprocessed"] + c["capped_unexamined"] >= 1


def test_pipeline_polluted_keep_is_repotest_exact(tmp_path):
    ctx, L, status, c = run_pipeline(tmp_path, "--polluted", "keep", "--cap", "10")
    ids = {r["instance_id"] for r in L.cands_f.read()}
    assert "o__r-14" in ids  # kept, but flagged
    r = next(r for r in L.cands_f.read() if r["instance_id"] == "o__r-14")
    assert r["scope_check"]["polluted"] is True


def test_pipeline_is_idempotent_on_restart(tmp_path):
    ctx, L, _, _ = run_pipeline(tmp_path)
    n_c, n_p = len(list(L.cands_f.read())), len(list(L.pairs_f.read()))
    cfg2 = ctx.cfg
    ctx2 = mine.Ctx(cfg2, need_api=False)
    ctx2.gh = FakeGH()
    mine.process_repo(ctx2, ctx2.langs["go"], {"nameWithOwner": "o/r", "lang_dict": {}, "licenseInfo": {"spdxId": "MIT"}})
    L2 = ctx2.langs["go"]
    assert len(list(L2.cands_f.read())) == n_c and len(list(L2.pairs_f.read())) == n_p


def test_funnel_renders(tmp_path):
    ctx, L, _, c = run_pipeline(tmp_path)
    L.done_f.append([{"repo": "o/r", "status": "ok", "c": dict(c)}])
    rows = mine.funnel_rows(ctx.cfg)
    text = mine.render_funnel(rows)
    assert "| go |" in text and "pairs_meta_ok" not in text
    go = next(r for r in rows if r["lang"] == "go")
    assert go["candidates"] == 2 and go["c"]["repos_with_cands"] == 1


# ---------------------------------------------------------------------------------------------
# regression: RESOURCE_LIMITS_EXCEEDED (found 2026-10-31 in the live smoke run: a 100-repo search page with
# languages(first:25) is too heavy; the client used to retry the identical query for ~2 minutes, silently)
# ---------------------------------------------------------------------------------------------
def test_resource_limits_fail_fast_without_retry(tmp_path, monkeypatch):
    tok = tmp_path / "tok"
    tok.write_text("ghp_FAKE\n")
    gh = ghapi.GitHub(str(tok))
    calls = []
    body = {"data": {"search": None}, "errors": [{"type": "RESOURCE_LIMITS_EXCEEDED", "message": "Resource limits for this query exceeded."}]}

    def fake(self, *a, **k):
        calls.append(1)
        return Resp(200, js=body)

    monkeypatch.setattr(ghapi.requests.Session, "request", fake)
    monkeypatch.setattr(ghapi.time, "sleep", lambda s: pytest.fail("must not back off"))
    with pytest.raises(ghapi.GitHubError) as e:
        gh.graphql("query { a }")
    assert e.value.transient and len(calls) == 1


class LimitGH(FakeGH):
    """Details queries with more than `max_batch` pairs fail with resource limits; pair 13 always fails."""

    def __init__(self, max_batch):
        super().__init__()
        self.max_batch, self.sizes = max_batch, []

    def graphql(self, query, variables=None, retries=None, allow_partial=False):
        if "i0: issue(number" in query:
            nums = re.findall(r"i\d+: issue\(number: (\d+)\)", query)
            self.sizes.append(len(nums))
            pnums = [int(x) for x in re.findall(r"p\d+: pullRequest\(number: (\d+)\)", query)]
            if len(nums) > self.max_batch or 13 in pnums:
                raise ghapi.GitHubError("GraphQL resource limits exceeded", transient=True)
        return super().graphql(query, variables, retries, allow_partial)


def test_details_batches_are_halved_and_bad_pair_is_isolated(tmp_path):
    ctx, L, status, c = run_pipeline(tmp_path, "--cap", "10")  # baseline run just to build a Ctx/Lang
    ctx.gh = LimitGH(max_batch=2)
    pairs = [{"issue_number": i, "pr_number": p} for i, p in [(1, 10), (2, 11), (4, 12), (5, 13), (6, 14)]]
    out = mine.fetch_details(ctx, "o", "r", pairs)
    assert len(out) == 5
    assert out[3] == (None, None)                       # issue 5 / PR 13 failed even alone
    assert all(out[i][0] and out[i][1] for i in (0, 1, 2, 4))
    assert max(ctx.gh.sizes) == min(len(pairs), ctx.cfg.details_batch) and 1 in ctx.gh.sizes  # whole batch, then halves, then singletons


def test_adaptive_limiter_backs_off_and_recovers():
    lim = ghapi.AdaptiveLimiter(initial=2, maximum=3)
    assert lim.limit == 2
    lim.penalize()
    assert lim.limit == 1
    lim.penalize()
    assert lim.limit == 1  # never below 1
    for _ in range(60):
        lim.success()
    assert lim.limit == 2
    for _ in range(120):
        lim.success()
    assert lim.limit == 3  # capped at maximum
    with lim:
        assert lim.active == 1
    assert lim.active == 0


def test_lazy_examination_stops_fetching_at_cap(tmp_path):
    ctx, L, status, c = run_pipeline(tmp_path, "--cap", "1", "--details-batch", "1")
    assert c["candidates"] == 1
    assert c["capped_unexamined"] >= 1  # later pairs were not even fetched


def test_search_mode_finds_linked_pairs_and_checks_pr_side(tmp_path):
    cfg = make_cfg(tmp_path, None, "--scan-mode", "search", "--cap", "10")
    ctx = mine.Ctx(cfg, need_api=False)
    ctx.gh = FakeGH()
    ctx.gh.extra_closed = {12: 1}  # PR 12 also closes another issue -> not 1:1 on the PR side
    L = ctx.langs["go"]
    repo = {"nameWithOwner": "o/r", "stargazerCount": 50, "forkCount": 12, "lang_dict": {"Go": 1}, "licenseInfo": {"spdxId": "MIT"}}
    status, c = mine.process_repo(ctx, L, repo)
    assert status == "ok"
    q = ctx.gh.search_vars["searchQuery"]
    assert q.startswith("repo:o/r is:issue is:closed linked:pr closed:2022-12-31..2025-06-01")
    ids = {r["instance_id"]: r for r in L.cands_f.read()}
    assert set(ids) == {"o__r-10"}  # 12 dropped by the PR-side check; 13 not ancestor; 14 polluted; 11 no tests; 15 excluded
    assert c["drop_pr_closing_refs"] == 1
    assert all(r["scan_mode"] == "search" for r in L.pairs_f.read())
    assert c["scan_pages"] == 1 and c["issues_scanned"] == 7  # issue 8 (2022, no PR) is not in the search result


def test_done_state_is_per_scan_mode(tmp_path):
    ctx, L, _, c = run_pipeline(tmp_path)  # timeline mode
    L.done_f.append([{"repo": "o/r", "status": "ok", "mode": "timeline"}])
    cfg2 = make_cfg(tmp_path, None, "--scan-mode", "search")
    cfg2.data_dir = ctx.cfg.data_dir
    L2 = mine.Ctx(cfg2, need_api=False).langs["go"]
    assert "o/r" not in L2.done  # searched in the other mode only: examined again


class RescueGH(FakeGH):
    """PR 14: base_commit (baseRefOid) is stale so base..merge has an extra file; against the first parent P14 the diff is clean
    (or, with partial=True, shows only one of the two files like the last commit of a rebase-merge)."""

    def __init__(self, partial=False):
        super().__init__()
        self.prs[14]["parents"] = ["P14"]
        self.partial = partial

    def rest_get(self, path, accept=ghapi.JSON_ACCEPT, params=None, retries=None):
        if accept == ghapi.DIFF_ACCEPT and "/compare/P14..." in path:
            self.rest_calls.append((path, accept))
            files = self.prs[14]["files"][:1] if self.partial else self.prs[14]["files"]
            return Resp(200, mk_diff(files))
        return super().rest_get(path, accept, params, retries)


def _run_rescue(tmp_path, partial):
    cfg = make_cfg(tmp_path, None, "--polluted", "rescue", "--cap", "10")
    ctx = mine.Ctx(cfg, need_api=False)
    ctx.gh = RescueGH(partial)
    L = ctx.langs["go"]
    repo = {"nameWithOwner": "o/r", "stargazerCount": 50, "forkCount": 12, "lang_dict": {"Go": 1}, "licenseInfo": {"spdxId": "MIT"}}
    return L, mine.process_repo(ctx, L, repo)[1]


def test_polluted_rescue_uses_first_parent_when_totals_match(tmp_path):
    L, c = _run_rescue(tmp_path, partial=False)
    r = next(r for r in L.cands_f.read() if r["instance_id"] == "o__r-14")
    assert r["base_commit"] == "P14" and r["base_commit_source"] == "first_parent" and r["base_ref_oid"] == "B14"
    assert r["scope_check"]["first_parent_diff"] is True and r["scope_check"]["base_differs_from_baseRefOid"] is True
    assert r["full_patch_stats"]["files"] == 2


def test_polluted_rescue_rejects_partial_diff(tmp_path):
    L, c = _run_rescue(tmp_path, partial=True)
    assert "o__r-14" not in {r["instance_id"] for r in L.cands_f.read()}
    assert c["patch_status:polluted_diff"] == 1


def test_norm_index_ignores_hunk_function_context():
    a = "index 1..2 100644" + chr(10) + "@@ -84,7 +84,7 @@ public final class Foo {" + chr(10) + " x"
    b = "@@ -84,7 +84,7 @@ public void bar() {" + chr(10) + " x"
    assert mine._norm_index(a) == mine._norm_index(b)


def test_rescue_mode_is_one_diff_call_for_a_clean_pr(tmp_path):
    cfg = make_cfg(tmp_path, None, "--polluted", "rescue", "--cap", "10")
    ctx = mine.Ctx(cfg, need_api=False)
    ctx.gh = FakeGH()
    L = ctx.langs["go"]
    repo = {"nameWithOwner": "o/r", "stargazerCount": 50, "forkCount": 12, "lang_dict": {"Go": 1}, "licenseInfo": {"spdxId": "MIT"}}
    mine.process_repo(ctx, L, repo)
    r = next(r for r in L.cands_f.read() if r["instance_id"] == "o__r-10")
    assert r["base_commit"] == "B10" and r["base_commit_source"] == "baseRefOid" and r["scope_check"]["first_parent_diff"] is True
    assert [p for p, a in ctx.gh.rest_calls if "B10...M10" in p] == ["/repos/o/r/compare/B10...M10"]  # base == first parent: one call
    ids = {r["instance_id"] for r in L.cands_f.read()}
    assert "o__r-13" in ids  # base not an ancestor, but the first-parent diff is exact so no ancestry check is needed


def test_android_filters_apply_to_kotlin_only():
    app = {"nameWithOwner": "x/My-Android", "description": "an app", "primaryLanguage": {"name": "Kotlin"},
           "licenseInfo": {"spdxId": "MIT"}}
    assert rules.repo_skip_reason(app, "Kotlin", None) == "android_app"
    assert rules.repo_skip_reason({**app, "primaryLanguage": {"name": "Java"}}, "Java", None) is None
    lib = {**app, "nameWithOwner": "x/mylib", "description": "a parser"}
    assert rules.repo_skip_reason(lib, "Kotlin", None) is None
    assert rules.prescreen_files(["app/src/main/AndroidManifest.xml", "a/B.kt", "a/BTest.kt"], "kotlin", True) == "android_app"
    assert rules.prescreen_files(["a/B.kt", "a/BTest.kt"], "kotlin", True) == "ok"
    assert rules.prescreen_files(["app/AndroidManifest.xml", "a/B.java", "a/BTest.java"], "java", True) == "ok"


def test_lang_weights(tmp_path):
    cfg = make_cfg(tmp_path, None, "--languages", "go,ruby,c", "--priority", "go", "--priority-weight", "3", "--lang-weights", "ruby=2,go=4")
    ctx = mine.Ctx(cfg, need_api=False)
    assert ctx.weight == {"go": 4.0, "ruby": 2.0, "c": 1.0}


def test_reextract_recovers_polluted_pairs_with_rescue(tmp_path):
    cfg = make_cfg(tmp_path, None, "--cap", "10")  # --polluted drop: PR 14 is polluted and dropped
    ctx = mine.Ctx(cfg, need_api=False)
    ctx.gh = RescueGH()
    L = ctx.langs["go"]
    repo = {"nameWithOwner": "o/r", "stargazerCount": 50, "forkCount": 12, "lang_dict": {"Go": 1}, "licenseInfo": {"spdxId": "MIT"}}
    mine.process_repo(ctx, L, repo)
    assert "o__r-14" not in {r["instance_id"] for r in L.cands_f.read()}
    ctx.cfg.polluted = "rescue"
    mine.reextract(ctx)
    rows = {r["instance_id"]: r for r in L.cands_f.read()}
    assert rows["o__r-14"]["reextracted"] is True and rows["o__r-14"]["base_commit"] == "P14"
    n = len(rows)
    mine.reextract(ctx)  # idempotent
    assert len(list(L.cands_f.read())) == n


def test_reextract_respects_cap(tmp_path):
    ctx, L, _, _ = run_pipeline(tmp_path, "--cap", "2")
    assert len(list(L.cands_f.read())) == 2
    ctx.cfg.polluted = "rescue"
    ctx.gh = RescueGH()
    mine.reextract(ctx)
    assert len(list(L.cands_f.read())) == 2


# ---------------------------------------------------------------------------------------------
# boost: repos with a validated task in the build registry
# ---------------------------------------------------------------------------------------------
def test_boost_selection_follows_the_split_rules(tmp_path):
    sp = mine.load_split_module()
    scfg = sp.load_config(os.path.join(mine.HERE, "..", "configs", "grpo-split.json"))
    names = [f"u{i}/lib{i}" for i in range(400)]
    eval_repo = next(n for n in names if sp.is_eval_repo(n, scfg))
    train = [n for n in names if not sp.is_eval_repo(n, scfg)][:4]

    def row(tid, repo, lang, status, **kw):
        return {"task_id": tid, "language": lang, "repo": repo, "status": status, **kw}

    lines = [row("go-1", train[0], "go", "validated"),
             row("go-2", train[1], "go", "validated"), row("go-2", train[1], "go", "judge_failed"),  # the latest row wins
             row("go-3", eval_repo, "go", "validated"),
             row("rb-1", "r/roo", "ruby", "validated"),
             row("go-4", "r/mixed", "go", "validated"), row("rb-2", "r/mixed", "ruby", "gate_failed"),  # a held-out-language repo
             row("php-1", train[2], "php", "validated", judge=None, validation={"e2e": {"f2p_mode": "relaxed"}}),
             row("cpp-1", train[3], "cpp", "gate_failed")]
    reg = tmp_path / "REGISTRY.jsonl"
    reg.write_bytes(b"\x00\x00".join(json.dumps(x).encode() + b"\n" for x in lines) + b'{"task_id": "torn", "lang')
    rows = mine.read_registry(str(reg))
    assert len(rows) == 8  # the torn line is skipped, NUL runs do not break the neighbours
    want, skipped = mine.boosted_repos(rows, sp, scfg)
    assert sorted(want) == sorted([train[0].lower(), train[2].lower()])
    assert want[train[2].lower()] == ("php", train[2])  # relaxed and not judged still counts
    assert dict(skipped) == {"skip_eval_repo": 1, "skip_heldout_language": 1, "skip_heldout_repo": 1}


def test_boost_pass_counts_existing_candidates_and_skips_known_pairs(tmp_path):
    excl = {**EXCL, "hf": {"full": ["O__R-15"]}}
    ctx, L, _, _ = run_pipeline(tmp_path, "--cap", "1", excl=excl)
    first = {r["instance_id"] for r in L.cands_f.read()}
    assert len(first) == 1  # the other valid pair is in pairs/ (capped_unprocessed) but not a candidate
    repo = {"nameWithOwner": "o/r", "stargazerCount": 50, "forkCount": 12, "diskUsage": 100, "lang_dict": {"Go": 1000},
            "licenseInfo": {"spdxId": "MIT", "name": "MIT License"}, "closedIssues": {"totalCount": 8}, "mergedPRs": {"totalCount": 7}}
    ctx.gh = FakeGH()
    status, c = mine.process_repo(ctx, L, repo, boost=True)
    cands = {r["instance_id"]: r for r in L.cands_f.read()}
    assert status == "ok" and set(cands) == {"o__r-10", "o__r-12"}
    new = (set(cands) - first).pop()
    assert cands[new]["cap_boost"] is True and cands[new]["reextracted"] is True
    assert "cap_boost" not in cands[next(iter(first))]
    assert c["boost_candidates_before"] == 1 and c["boost_from_known_pairs"] == 1 and c["candidates"] == 1
    assert c["boost_known_pairs"] == 5 and c["drop_short_issue"] == 1  # only issue 3 (never stored in pairs/) was fetched again
    assert not any("capped" in k for k in c)
    # a repo that already has the boost cap costs no API call at all
    ctx.cfg.boost_cap = 2
    ctx.gh = FakeGH()
    status, c = mine.process_repo(ctx, L, repo, boost=True)
    assert status == "ok" and c["candidates"] == 0 and ctx.gh.gql_calls == 0 and ctx.gh.rest_calls == []
