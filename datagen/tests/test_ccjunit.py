"""Tests for datagen/ccjunit.py.  Fixtures in tests/fixtures_cc are real outputs captured on 2026-11-09 in
rewive/swe-mera-c:v3 and rewive/swe-mera-cpp:v3 (see the module docstring); the formats marked D there are tested on
hand-written texts."""
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "verifier"))
import ccjunit as C  # noqa: E402
import parse as P  # noqa: E402

FX = HERE / "fixtures_cc"
PASSED, FAILED, SKIPPED = C.PASSED, C.FAILED, C.SKIPPED


def cases(text):
    out = []
    C.parse_text(text, lambda c, s: out.append((C.clean_name(c), s)))
    return out


def fx(name):
    return (FX / name).read_text(encoding="utf-8", errors="replace")


def run_cli(tmp_path, *args):
    out = tmp_path / "junit.xml"
    rc = C.main([str(out)] + [str(a) for a in args])
    return rc, out


def ids(out):
    return P.load_results(str(out))


# ------------------------------------------------------------------------------------------------ real fixtures

def test_test_env_line():
    src = (HERE.parent / "ccjunit.py").read_text(encoding="utf-8")
    m = re.search(r'^TEST_ENV = "(export [^"\n]+)"$', src, re.M)
    assert m and m.group(1) == C.TEST_ENV
    for var in ("CK_VERBOSITY=verbose", "CRITERION_VERBOSITY_LEVEL=1", "BOOST_TEST_LOG_LEVEL=test_suite",
                "BOOST_TEST_COLOR_OUTPUT=no", "GTEST_COLOR=no", "PYTEST_ADDOPTS=-rA", "QT_QPA_PLATFORM=offscreen"):
        assert var in C.TEST_ENV


def test_gtest_real_c_image():
    assert cases(fx("gtest_c.txt")) == [("Suite.Ok", PASSED), ("Suite.Bad", FAILED)]


def test_gtest_real_cpp_image_skip_disabled_param():
    got = cases(fx("gtest_cpp.txt"))
    assert got == [("Suite.Ok", PASSED), ("Suite.Bad", FAILED), ("Suite.Skp", SKIPPED),
                   ("Inst/P.Go/0", PASSED), ("Inst/P.Go/1", PASSED)]


def test_gtest_summary_block_ignored():
    # the summary repeats failures, and "[  FAILED  ] 1 test, listed below:" has no test name
    txt = fx("gtest_c.txt")
    assert "listed below" in txt
    names = [n for n, _ in cases(txt)]
    assert names.count("Suite.Bad") == 1 and "1" not in names


def test_cmocka_real():
    assert cases(fx("cmocka.txt")) == [("t_ok", PASSED), ("t_bad", FAILED)]


def test_check_real_verbose_and_default():
    assert cases(fx("check_verbose.txt")) == [("test_ok", PASSED), ("test_bad", FAILED)]
    assert cases(fx("check_default.txt")) == [("test_bad", FAILED)]       # CK_VERBOSITY unset: only failures


def test_cunit_real():
    assert cases(fx("cunit.txt")) == [("suiteA/test ok", PASSED), ("suiteA/test bad", FAILED)]


def test_criterion_real():
    assert cases(fx("criterion_v1.txt")) == [("suite1::bad", FAILED), ("suite1::ok", PASSED)]
    assert cases(fx("criterion_default.txt")) == [("suite1::bad", FAILED)]


def test_tap_real_and_directives():
    assert cases(fx("tap.txt")) == [("first thing", PASSED), ("second thing", FAILED), ("skipped one", SKIPPED)]
    got = cases("1..5\nok 1 - a\nnot ok 2 - b # TODO not done\nnot ok 3 # SKIP unsupported\nok 4\nok - c  (0.01s)\n"
                "not ok 5 - d # todo later\nok something else\n  ok 9 - nested\n")
    # descriptionless results get no id (positional ids shift), indented subtests are ignored
    assert got == [("a", PASSED), ("b", PASSED), ("c", PASSED), ("d", PASSED)]


def test_tap_needs_a_plan_and_numbers_in_range():
    assert cases("ok 200 bytes written\nok 1 - fine\n") == []                       # no plan line: not a TAP stream
    assert cases("ok 1 - a\nok 2 - b\n1..2\n") == [("a", PASSED), ("b", PASSED)]   # plan at the end
    assert cases("1..2\nok 1 - a\nok 3 - out of range\n") == [("a", PASSED)]
    assert cases("TAP version 13\nok 7 - a\nnot ok 8 - b\n") == [("a", PASSED), ("b", FAILED)]
    assert cases("1..1\nok 1\n") == []


def test_boost_real_nocolor_and_color_and_nesting():
    exp = [("outer/inner/ok_case", PASSED), ("outer/bad_case", FAILED), ("top_case", PASSED)]
    assert cases(fx("boost_nocolor.txt")) == exp
    assert "\x1b[" in fx("boost_color.txt")             # Boost colours even into a file: ANSI is stripped
    assert cases(fx("boost_color.txt")) == exp


def test_ansi_and_ctest_escape_text():
    assert C.clean_name("\x1b[0;32m[  OK  ] \x1b[mA.b (3 ms)") == "[ OK ] A.b"
    assert C.clean_name("[NON-XML-CHAR-0x1B][1;34;49mfoo  bar (0.01s) (12 ms)") == "foo bar"
    assert len(C.clean_name("x" * 1000)) == 300
    assert cases("\x1b[0;32m[       OK ] \x1b[mSuite.A (3 ms)\n") == [("Suite.A", PASSED)]


def test_ctest_junit_gtest_discover():
    rc, out = None, None
    res = C.Results()
    C.read_ctest(str(FX / "ctest_gtest_discover.xml"), res)
    d = res.d
    assert d[("ctest", "Suite.Ok")] == PASSED
    assert d[("ctest", "Suite.Bad")] == FAILED
    assert d[("ctest", "Suite.Off")] == SKIPPED        # disabled
    assert d[("ctest", "Suite.Skp")] == SKIPPED        # notrun
    assert d[("ctest", "whole")] == FAILED
    assert d[("whole", "Suite.Ok")] == PASSED          # the whole-program test gets per-case results
    assert d[("whole", "Suite.Bad")] == FAILED
    assert d[("whole", "Suite.Skp")] == SKIPPED
    assert d[("whole", "Inst/P.Go/1")] == PASSED
    assert d[("boost_prog", "outer/inner/ok_case")] == PASSED     # ESC came as [NON-XML-CHAR-0x1B]
    assert d[("boost_prog", "outer/bad_case")] == FAILED
    # a level-2 case equal to its own level-1 name is dropped
    assert ("Suite.Ok", "Suite.Ok") not in d and ("Suite.Bad", "Suite.Bad") not in d


def test_ids_never_extend_each_other():
    """The verifier matches ids at non-identifier boundaries: level 2 ids must not extend or be extended by level 1."""
    res = C.Results()
    C.read_ctest(str(FX / "ctest_programs.xml"), res)
    l1 = [f"{c}::{n}" for (c, n) in res.d if c == "ctest"]
    l2 = [f"{c}::{n}" for (c, n) in res.d if c != "ctest"]
    assert l1 and l2
    for a in l1:
        for b in l2:
            assert not P._matches(a, b), (a, b)


def test_pr_adds_a_case_in_existing_program(tmp_path):
    """The point of the module: same ctest program before/after, only the per-case ids differ."""
    before = tmp_path / "b.xml"
    rc, _ = 0, None
    rc1, out1 = run_cli(tmp_path, "--ctest", FX / "ctest_programs.xml")
    assert rc1 == 0
    b = ids(out1)
    assert b["ctest::whole"] == FAILED
    after = C.Results()
    C.read_ctest(str(FX / "ctest_programs.xml"), after)
    after.add("whole", "Suite.New", PASSED)
    out2 = tmp_path / "after.xml"
    C.write_junit(str(out2), after)
    a = ids(out2)
    assert "whole::Suite.New" not in b and a["whole::Suite.New"] == PASSED
    assert set(b) < set(a)


def test_cli_roundtrip_through_verifier_parse(tmp_path):
    rc, out = run_cli(tmp_path, "--ctest", FX / "ctest_gtest_discover.xml", "--log", FX / "check_verbose.txt")
    assert rc == 0
    r = ids(out)
    assert r["ctest::Suite.Ok"] == PASSED and r["whole::Suite.Bad"] == FAILED and r["make::test_ok"] == PASSED
    cases_ = P.load_cases(str(out))
    assert len({t for t, _ in cases_}) == len(cases_)       # merged duplicates


# ------------------------------------------------------------------------------------------------ hand-written (D)

def test_unity():
    got = cases("test/test_a.c:12:test_ok:PASS\ntest/test_a.c:20:test_bad:FAIL: Expected 1 Was 2\n"
                "test/test_a.c:30:test_skip:IGNORE\nC:/x/test_a.c:40:test_win:PASS\n")
    assert got == [("test_ok", PASSED), ("test_bad", FAILED), ("test_skip", SKIPPED), ("test_win", PASSED)]


def test_munit_acutest_bvdberg():
    got = cases("  /suite/test_a                 [ OK    ] [ 0.00001 / 0.00002 CPU ]\n"
                "  /suite/test_b                 [ FAIL  ]\n  /suite/test_c                 [ SKIP  ]\n"
                "Test list_basic...    [ OK ]\nTest list_bad...   [ FAILED ]\n"
                "TEST 1/3 suite:name [OK]\nTEST 2/3 suite:other [FAIL]\nTEST 3/3 suite:third [SKIPPED]\n")
    assert got == [("/suite/test_a", PASSED), ("/suite/test_b", FAILED), ("/suite/test_c", SKIPPED),
                   ("list_basic", PASSED), ("list_bad", FAILED),
                   ("suite:name", PASSED), ("suite:other", FAILED), ("suite:third", SKIPPED)]


def test_pytest_and_unittest():
    got = cases("PASSED tests/test_a.py::test_ok\nFAILED tests/test_a.py::test_bad - assert 1 == 2\n"
                "ERROR tests/test_b.py::test_err\nSKIPPED [1] tests/test_a.py:12: not on linux\n"
                "tests/test_c.py::test_x[a b] PASSED   [ 50%]\n[gw0] [ 10%] FAILED tests/test_d.py::test_y\n"
                "test_x (mod.Class) ... ok\ntest_y (mod.Class.test_y) ... FAIL\ntest_z (mod.Class) ... skipped 'no'\n"
                "test_w (mod.Class) ... ERROR\n")
    assert got == [("tests/test_a.py::test_ok", PASSED), ("tests/test_a.py::test_bad", FAILED),
                   ("tests/test_b.py::test_err", FAILED), ("tests/test_c.py::test_x[a b]", PASSED),
                   ("tests/test_d.py::test_y", FAILED),
                   ("mod.Class.test_x", PASSED), ("mod.Class.test_y", FAILED), ("mod.Class.test_z", SKIPPED),
                   ("mod.Class.test_w", FAILED)]


def test_criterion_other_statuses_and_boost_edge():
    assert cases("[SKIP] s::t: Skipped\n[CRASH] s::c: Caught\n") == [("s::t", SKIPPED), ("s::c", FAILED)]
    # program died inside a failed case: no "Leaving" line
    txt = ('Entering test case "a"\nerror: in "a": check x failed\nEntering test case "b"\n')
    assert cases(txt) == []                      # b never closed and did not fail; a was replaced by b
    txt = 'Entering test suite "s"\nEntering test case "a"\nerror: in "s/a": boom\n'
    assert cases(txt) == [("s/a", FAILED)]


# ------------------------------------------------------------------------------------------------ meson / automake

def test_meson(tmp_path):
    import json
    log = tmp_path / "testlog.json"
    rows = [{"name": "unit", "result": "OK", "stdout": "[       OK ] A.x (1 ms)\n[  FAILED  ] A.y (1 ms)\n"},
            {"name": "fail", "result": "FAIL", "stdout": "1..1\nok 1 - t\n"},
            {"name": "skip", "result": "SKIP"}, {"name": "xf", "result": "EXPECTEDFAIL"},
            {"name": "to", "result": "TIMEOUT"}, {"name": "up", "result": "UNEXPECTEDPASS"}]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n\n", encoding="utf-8")
    rc, out = run_cli(tmp_path, "--meson", log)
    r = ids(out)
    assert rc == 0
    assert r["meson::unit"] == PASSED and r["meson::fail"] == FAILED and r["meson::skip"] == SKIPPED
    assert r["meson::xf"] == PASSED and r["meson::to"] == FAILED and r["meson::up"] == FAILED
    assert r["unit::A.x"] == PASSED and r["unit::A.y"] == FAILED and r["fail::t"] == PASSED


def test_meson_single_json_document(tmp_path):
    log = tmp_path / "testlog.json"
    log.write_text('[\n {"name": "a", "result": "OK"},\n {"name": "b", "result": "FAIL"}\n]\n', encoding="utf-8")
    rc, out = run_cli(tmp_path, "--meson", log)
    assert rc == 0 and ids(out) == {"meson::a": PASSED, "meson::b": FAILED}


def test_automake_trs(tmp_path):
    d = tmp_path / "src"
    (d / "tests").mkdir(parents=True)
    (d / "tests" / "test-foo.trs").write_text(":test-result: PASS\n:global-test-result: PASS\n:recheck: no\n")
    (d / "tests" / "test-foo.log").write_text("[       OK ] A.one (0 ms)\n[  FAILED  ] A.two (0 ms)\nPASS: test-foo\n")
    (d / "tests" / "bar.trs").write_text(":test-result: XFAIL\n:global-test-result: XFAIL\n")
    (d / "baz.trs").write_text(":test-result: FAIL\n:global-test-result: FAIL\n")
    (d / "skp.trs").write_text(":test-result: SKIP\n:global-test-result: SKIP\n")
    (d / "x.trs").write_text(":test-result: XPASS\n:global-test-result: XPASS\n")
    (d / "e.trs").write_text(":test-result: ERROR\n")                       # no global line
    (d / "tap.trs").write_text(":test-result: PASS 1 - first\n:test-result: FAIL 2 - second\n"
                               ":test-result: SKIP 3\n:global-test-result: FAIL\n:recheck: yes\n")
    (d / ".git").mkdir()
    (d / ".git" / "evil.trs").write_text(":global-test-result: PASS\n")
    rc, out = run_cli(tmp_path, "--automake", d)
    r = ids(out)
    assert rc == 0
    assert r["automake::tests/test-foo"] == PASSED and r["automake::tests/bar"] == PASSED
    assert r["automake::baz"] == FAILED and r["automake::skp"] == SKIPPED and r["automake::x"] == FAILED
    assert r["automake::e"] == FAILED and r["automake::tap"] == FAILED
    assert r["tests/test-foo::A.one"] == PASSED and r["tests/test-foo::A.two"] == FAILED
    assert r["tap::first"] == PASSED and r["tap::second"] == FAILED and "tap::#3" not in r
    assert not any("evil" in k for k in r)


def test_automake_serial_log_only_without_trs(tmp_path):
    log = tmp_path / "check.log"
    log.write_text("PASS: t1\nFAIL: t2\nXFAIL: t3\nSKIP: t4\nXPASS: t5\nERROR: t6\n[       OK ] G.a (0 ms)\n")
    d = tmp_path / "empty"
    d.mkdir()
    rc, out = run_cli(tmp_path, "--automake", d, "--log", log)
    r = ids(out)
    assert rc == 0
    assert (r["automake::t1"], r["automake::t2"], r["automake::t3"], r["automake::t4"]) == (PASSED, FAILED, PASSED,
                                                                                              SKIPPED)
    assert r["automake::t5"] == FAILED and r["automake::t6"] == FAILED and r["make::G.a"] == PASSED
    # a tree with .trs files: the PASS:/FAIL: lines of the same log are not level-1 results
    (d / "a.trs").write_text(":global-test-result: PASS\n")
    rc, out = run_cli(tmp_path, "--automake", d, "--log", log)
    r = ids(out)
    assert "automake::t1" not in r and r["automake::a"] == PASSED


def test_dejagnu_sum(tmp_path):
    d = tmp_path / "t"
    (d / "testsuite").mkdir(parents=True)
    (d / "testsuite" / "gdb.sum").write_text(
        "Running x.exp ...\nPASS: gdb.base/a.exp: step 1\nFAIL: gdb.base/a.exp: step 2\nXFAIL: gdb.base/b.exp: known\n"
        "UNSUPPORTED: gdb.base/c.exp: no\nUNTESTED: gdb.base/d.exp\nUNRESOLVED: gdb.base/e.exp: ?\nKPASS: k\nKFAIL: kf\n"
        "XPASS: xp\n# of expected passes 1\n")
    rc, out = run_cli(tmp_path, "--automake", d)
    r = ids(out)
    assert rc == 0
    assert r["dejagnu:gdb::gdb.base/a.exp: step 1"] == PASSED and r["dejagnu:gdb::gdb.base/a.exp: step 2"] == FAILED
    assert r["dejagnu:gdb::gdb.base/b.exp: known"] == PASSED
    assert r["dejagnu:gdb::gdb.base/c.exp: no"] == SKIPPED and r["dejagnu:gdb::gdb.base/d.exp"] == SKIPPED
    assert r["dejagnu:gdb::gdb.base/e.exp: ?"] == FAILED and r["dejagnu:gdb::k"] == FAILED
    assert r["dejagnu:gdb::kf"] == PASSED and r["dejagnu:gdb::xp"] == FAILED


# ------------------------------------------------------------------------------------------------ merging / robustness

def test_duplicates_merge():
    res = C.Results()
    res.add("c", "n", SKIPPED)
    res.add("c", "n", PASSED)
    assert res.d[("c", "n")] == PASSED
    res.add("c", "n", FAILED)
    res.add("c", "n", PASSED)
    assert res.d[("c", "n")] == FAILED
    res.add("c", "  n (3 ms)", PASSED)           # same name after cleaning
    assert len(res) == 1
    res.add("c", "   ", PASSED)
    assert len(res) == 1


def test_xml_output_escapes(tmp_path):
    res = C.Results()
    res.add("a<b>", 'q"&\x01x\n', PASSED)
    out = tmp_path / "o.xml"
    C.write_junit(str(out), res)
    assert list(P.load_results(str(out))) == ['a<b>::q"&?x']


EMPTY = '<?xml version="1.0" encoding="UTF-8"?>\n<testsuites tests="0" failures="0"></testsuites>\n'


def test_existing_log_without_cases_writes_empty_report(tmp_path, capsys):
    out = tmp_path / "junit.xml"
    out.write_text("stale")
    log = tmp_path / "x.log"
    log.write_text("gcc -c a.c\nnothing here\n")
    rc = C.main([str(out), "--log", str(log), "--ctest", str(tmp_path / "missing.xml")])
    assert rc == 0 and out.read_bytes() == EMPTY.encode()
    assert "no test cases" in capsys.readouterr().err
    assert ids(out) == {}


def test_ctest_xml_with_zero_tests(tmp_path):
    x = tmp_path / "ctest.xml"
    x.write_text('<?xml version="1.0"?>\n<testsuite name="(empty)" tests="0" failures="0" disabled="0" skipped="0">'
                 '</testsuite>\n')
    rc, out = run_cli(tmp_path, "--ctest", x)
    assert rc == 0 and out.read_bytes() == EMPTY.encode()


def test_empty_log_file(tmp_path):
    log = tmp_path / "empty.log"
    log.write_text("")
    rc, out = run_cli(tmp_path, "--log", log)
    assert rc == 0 and out.read_bytes() == EMPTY.encode()


def test_truncated_ctest_xml_without_cases_is_empty_report(tmp_path, capsys):
    x = tmp_path / "ctest.xml"
    x.write_text("<testsuite><testcase name='a' sta")
    rc, out = run_cli(tmp_path, "--ctest", x)
    assert rc == 0 and out.read_bytes() == EMPTY.encode()
    assert "ctest.xml" in capsys.readouterr().err


def test_existing_automake_dir_without_trs_is_empty_report(tmp_path):
    d = tmp_path / "src"
    d.mkdir()
    rc, out = run_cli(tmp_path, "--automake", d)
    assert rc == 0 and out.read_bytes() == EMPTY.encode()


def test_all_inputs_missing_writes_nothing_and_exit_1(tmp_path, capsys):
    out = tmp_path / "junit.xml"
    out.write_text("stale")
    rc = C.main([str(out), "--ctest", str(tmp_path / "missing.xml"), "--meson", str(tmp_path / "m.json"),
                 "--automake", str(tmp_path / "nodir"), "--log", str(tmp_path / "none.log")])
    assert rc == 1 and not out.exists()
    out.write_text("stale")
    assert C.main([str(out)]) == 1 and not out.exists()          # no inputs given at all
    assert "nothing written" in capsys.readouterr().err


def test_missing_ctest_plus_existing_log_with_cases(tmp_path):
    log = tmp_path / "x.log"
    log.write_text("[       OK ] G.a (1 ms)\n[  FAILED  ] G.b (1 ms)\n")
    rc, out = run_cli(tmp_path, "--ctest", tmp_path / "missing.xml", "--log", log)
    assert rc == 0 and ids(out) == {"make::G.a": PASSED, "make::G.b": FAILED}


def test_malformed_sources_do_not_raise(tmp_path, capsys):
    bad_xml = tmp_path / "bad.xml"
    bad_xml.write_text("<testsuite><testcase name='a' status='run'><system-out>[  OK  ] x\n</system-out></testcase>"
                       "<testcase name='b' stat")
    bin_log = tmp_path / "bin.log"
    bin_log.write_bytes(bytes(range(256)) * 50 + b"\xff\xfe\n[       OK ] G.ok (1 ms)\n\x00\x00")
    bad_json = tmp_path / "t.json"
    bad_json.write_text("{{{{ nope")
    rc, out = run_cli(tmp_path, "--ctest", bad_xml, "--meson", bad_json, "--log", bin_log, "--log", tmp_path,
                      "--automake", tmp_path / "nodir")
    r = ids(out)
    assert rc == 0                              # the truncated XML kept its first complete testcase
    assert r["ctest::a"] == PASSED and "ctest::b" not in r and r["make::G.ok"] == PASSED
    err = capsys.readouterr().err
    assert "bad.xml" in err and "t.json" in err and "nodir" in err


def test_not_xml_at_all(tmp_path):
    f = tmp_path / "c.xml"
    f.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
    res = C.Results()
    C.read_ctest(str(f), res)
    assert len(res) == 0


def test_huge_log_is_fast(tmp_path):
    big = tmp_path / "big.log"
    line_a = b"gcc -O2 -Wall -Wextra -DFOO=1 -I../include -c src/some/file/name.c -o build/some/file/name.o\n"
    line_b = b"/usr/bin/ld: warning: foo.o: missing .note.GNU-stack: ok test case 1 ... [ 42%] Building\n"
    chunk = (line_a * 50 + line_b * 30 + b"[       OK ] S.a (1 ms)\n") * 40
    n = 25 * 1024 * 1024 // len(chunk)
    with open(big, "wb") as f:
        for _ in range(n):
            f.write(chunk)
        f.write(b"x" * (3 * 1024 * 1024) + b"\n")              # one 3 MB line
        f.write(b"[  FAILED  ] S.last (1 ms)\n")
    t0 = time.time()
    rc, out = run_cli(tmp_path, "--log", big)
    dt = time.time() - t0
    assert rc == 0 and ids(out) == {"make::S.a": PASSED, "make::S.last": FAILED}
    assert dt < 30, dt


def test_empty_meson_testlog_is_an_empty_report_and_a_missing_one_is_nothing(tmp_path):
    """meson projects without tests: the meson test command leaves an empty testlog.json (langs._MESON_EMPTY_LOG)"""
    log = tmp_path / "testlog.json"
    log.write_text("")
    rc, out = run_cli(tmp_path, "--meson", log)
    assert rc == 0 and out.read_bytes() == EMPTY.encode()
    rc, out = run_cli(tmp_path, "--meson", tmp_path / "missing.json")
    assert rc == 1 and not out.exists()


# ------------------------------------------------------------------------------------------------ ctest cut-off output

def test_truncated_ctest_output_gives_no_case_ids(tmp_path):
    # real ctest 3.25 junit of a passing 40-case gtest program with the default 1024-byte limit: the output ends in the
    # middle of "[       OK ] Suite.Case14 ..." plus the marker.  Parsing it would make the id "Suite.Case14 ..." / depend on the cut.
    txt = fx("ctest_gtest_truncated.xml")
    assert "exceeds the threshold of 1024 bytes" in txt
    rc, out = run_cli(tmp_path, "--ctest", FX / "ctest_gtest_truncated.xml")
    r = ids(out)
    assert rc == 0
    assert r == {"ctest::gtp": PASSED}


def test_truncated_output_is_reported_in_info(tmp_path):
    res = C.Results()
    info = {}
    C.read_ctest(str(FX / "ctest_gtest_truncated.xml"), res, info)
    assert {k: v[:3] for k, v in info.items()} == {"gtp": (0, True, "")}


def test_complete_output_of_same_program_still_parsed(tmp_path):
    xml = (FX / "ctest_gtest_truncated.xml").read_text()
    full = "".join("[ RUN      ] Suite.Case%d\n[       OK ] Suite.Case%d (0 ms)\n" % (i, i) for i in range(40))
    start = xml.index("<system-out>") + len("<system-out>")
    end = xml.index("</system-out>")
    p = tmp_path / "full.xml"
    p.write_text(xml[:start] + full + xml[end:], encoding="utf-8")
    rc, out = run_cli(tmp_path, "--ctest", p)
    r = ids(out)
    assert r["gtp::Suite.Case14"] == PASSED and r["gtp::Suite.Case39"] == PASSED and len(r) == 41


# ------------------------------------------------------------------------------------------------ Qt Test

def test_qt_test_lines():
    got = cases(fx("qt_test.txt"))
    assert got == [("TestQString::initTestCase", PASSED), ("TestQString::toUpper", PASSED),
                   ("TestQString::toLower", FAILED), ("TestQString::known", PASSED), ("TestQString::needsNet", SKIPPED),
                   ("TestQString::data(row one)", PASSED), ("TestQString::cleanupTestCase", PASSED)]


def test_automake_serial_lines_are_not_qt():
    assert cases("PASS: test-foo\nFAIL: test-bar\nSKIP: test/x\n") == []


# ------------------------------------------------------------------------------------------------ JUnit-style re-run reports

def test_junit_cases_catch2():
    assert C._junit_cases(str(FX / "catch2_junit.xml")) == [
        ("alpha works", PASSED), ("beta/with slash/sub one", PASSED), ("beta/with slash/sub two", FAILED),
        ("gamma passes", PASSED)]


def test_junit_cases_doctest():
    got = C._junit_cases(str(FX / "doctest_junit.xml"))
    assert got == [("alpha works", PASSED), ("beta/sub one", PASSED), ("beta/sub two", FAILED), ("gamma passes", PASSED)]


def test_junit_cases_gtest_xml_uses_classname():
    assert C._junit_cases(str(FX / "gtest_output.xml"), classes=True) == [("Suite.Case1", PASSED), ("Suite.Failing", FAILED)]


def test_conflicting_reporter_args():
    assert C._conflicting("catch", ["-r", "console"]) and C._conflicting("catch", ["--reporter=xml"])
    assert C._conflicting("catch", ["--list-tests"]) and C._conflicting("catch", ["-o", "x"])
    assert not C._conflicting("catch", ["[tag]", "test name", "--success"])
    assert C._conflicting("doctest", ["-r=xml"]) and C._conflicting("doctest", ["--list-test-cases"])
    assert not C._conflicting("doctest", ["-tc=foo*"])
    assert C._conflicting("gtest", ["--gtest_output=json:x"]) and not C._conflicting("gtest", ["--gtest_filter=A.*"])


def test_detect_framework(tmp_path):
    def mk(name, body):
        p = tmp_path / name
        p.write_bytes(b"\x7fELF" + b"\0" * 100 + body + b"\0" * (C._SCAN_CHUNK // 2))
        return str(p)
    assert C.detect_framework(mk("a", b"xx[doctest] listing")) == "doctest"
    assert C.detect_framework(mk("b", b"Catch2 v3.5")) == "catch"
    assert C.detect_framework(mk("d", b"gtest_output")) == "gtest"
    assert C.detect_framework(mk("e", b"libgtest.so.1.12.1")) == "gtest"
    assert C.detect_framework(mk("f", b"nothing here")) is None
    p = tmp_path / "script.sh"
    p.write_text("#!/bin/sh\necho Catch2\n")
    assert C.detect_framework(str(p)) is None                                      # not an ELF file
    # a marker split over a scan-chunk boundary is found
    big = tmp_path / "split"
    big.write_bytes(b"\x7fELF" + b"\0" * (C._SCAN_CHUNK - 4 - 3) + b"[doctest]" + b"\0" * 10)
    assert C.detect_framework(str(big)) == "doctest"


# ------------------------------------------------------------------------------------------------ re-run (needs a POSIX shell)

import os  # noqa: E402
import pytest  # noqa: E402

posix = pytest.mark.skipif(os.name == "nt", reason="runs shell scripts as fake test programs")


def _fake_prog(path, marker, body):
    path.write_text("#!/bin/sh\n# " + marker + "\n" + body, encoding="utf-8")
    path.chmod(0o755)


@posix
def test_rerun_catch2_doctest_and_leaves_discovered_tests_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "_ELF", b"#!/b")                      # the fake programs are shell scripts
    catch_xml = (FX / "catch2_junit.xml").read_text()
    doc_xml = (FX / "doctest_junit.xml").read_text()
    (tmp_path / "catch.xml").write_text(catch_xml)
    (tmp_path / "doc.xml").write_text(doc_xml)
    # Catch2: "-r junit -o FILE"; doctest: "-r=junit -o=FILE"
    _fake_prog(tmp_path / "c2", "Catch2 v2", 'while [ $# -gt 0 ]; do [ "$1" = -o ] && { cp ' + str(tmp_path / "catch.xml") + ' "$2"; }; shift; done; exit 1\n')
    _fake_prog(tmp_path / "dt", "[doctest]", 'for a in "$@"; do case "$a" in -o=*) cp ' + str(tmp_path / "doc.xml") + ' "${a#-o=}";; esac; done; exit 1\n')
    _fake_prog(tmp_path / "crash", "Catch2", "kill -SEGV $$\n")                           # no report: no cases, no failure of ccjunit
    _fake_prog(tmp_path / "plain", "nothing", "exit 0\n")                                  # not a known framework
    _fake_prog(tmp_path / "disc", "Catch2", "exit 0\n")                                    # one executable, two ctest tests: per-case tests already
    _fake_prog(tmp_path / "hasl2", "Catch2", "exit 0\n")                                   # printed its cases: left alone
    tests = [{"name": n, "command": [str(tmp_path / e)] + a, "properties": [{"name": "WORKING_DIRECTORY", "value": str(tmp_path)}]}
             for n, e, a in (("c2test", "c2", []), ("dttest", "dt", ["-tc=foo"]), ("crashy", "crash", []), ("plainy", "plain", []),
                             ("d1", "disc", ["A"]), ("d2", "disc", ["B"]), ("hasl2", "hasl2", []))]
    monkeypatch.setattr(C, "ctest_tests", lambda build: tests)
    res = C.Results()
    res.add("ctest", "c2test", PASSED)
    info = {"hasl2": (3, False)}
    added = C.rerun_missing(res, str(tmp_path), info, timeout=30)
    assert added == 8
    d = {f"{c}::{n}": s for (c, n), s in res.d.items()}
    assert d["c2test::alpha works"] == PASSED and d["c2test::beta/with slash/sub two"] == FAILED
    assert d["dttest::beta/sub one"] == PASSED and d["dttest::beta/sub two"] == FAILED
    assert not any(k.startswith(("crashy::", "plainy::", "d1::", "d2::", "hasl2::")) for k in d)


@posix
def test_rerun_timeout_and_conflicting_args(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "_ELF", b"#!/b")
    _fake_prog(tmp_path / "slow", "Catch2", "sleep 30\n")
    t = {"name": "slow", "command": [str(tmp_path / "slow")], "properties": []}
    t0 = time.time()
    assert C.rerun_cases(t, "catch", str(tmp_path), 1) is None
    assert time.time() - t0 < 10
    _fake_prog(tmp_path / "rep", "Catch2", "exit 0\n")
    monkeypatch.setattr(C, "ctest_tests", lambda b: [{"name": "rep", "command": [str(tmp_path / "rep"), "-r", "console"], "properties": []}])
    res = C.Results()
    assert C.rerun_missing(res, str(tmp_path), {}, 5) == 0


@posix
def test_rerun_gtest_only_for_cut_off_output(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "_ELF", b"#!/b")
    (tmp_path / "g.xml").write_text((FX / "gtest_output.xml").read_text())
    _fake_prog(tmp_path / "gt", "gtest_output", 'for a in "$@"; do case "$a" in --gtest_output=xml:*) cp ' + str(tmp_path / "g.xml") + ' "${a#--gtest_output=xml:}";; esac; done\n')
    monkeypatch.setattr(C, "ctest_tests", lambda b: [{"name": "gt", "command": [str(tmp_path / "gt")], "properties": []}])
    res = C.Results()
    assert C.rerun_missing(res, str(tmp_path), {"gt": (0, False)}, 5) == 0          # no output, not cut off: nothing to recover
    assert C.rerun_missing(res, str(tmp_path), {"gt": (0, True)}, 5) == 2           # cut off: cases from the xml
    assert {f"{c}::{n}": s for (c, n), s in res.d.items()} == {"gt::Suite.Case1": PASSED, "gt::Suite.Failing": FAILED}


@posix
def test_cli_ctest_build_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "_ELF", b"#!/b")
    (tmp_path / "catch.xml").write_text((FX / "catch2_junit.xml").read_text())
    _fake_prog(tmp_path / "c2", "Catch2", 'while [ $# -gt 0 ]; do [ "$1" = -o ] && { cp ' + str(tmp_path / "catch.xml") + ' "$2"; }; shift; done; exit 1\n')
    monkeypatch.setattr(C, "ctest_tests", lambda b: [{"name": "c2", "command": [str(tmp_path / "c2")], "properties": []}])
    xml = tmp_path / "ctest.xml"
    xml.write_text('<testsuite><testcase name="c2" status="fail"><failure/><system-out>All tests passed? no.\n</system-out></testcase></testsuite>')
    rc, out = run_cli(tmp_path, "--ctest", xml, "--ctest-build", tmp_path)
    r = ids(out)
    assert rc == 0 and r["ctest::c2"] == FAILED                                    # the binary-level test keeps ctest's verdict
    assert r["c2::gamma passes"] == PASSED and r["c2::beta/with slash/sub two"] == FAILED


# ------------------------------------------------------------------------------------------------ id format, leaves, re-run skips, TAP streams

def test_tap_streams_have_their_own_plans():
    two = "1..2\nok 1 - a\nok 2 - b\n1..3\nok 1 - c\nok 2 - d\nnot ok 3 - e\n"
    assert cases(two) == [("a", PASSED), ("b", PASSED), ("c", PASSED), ("d", PASSED), ("e", FAILED)]
    # the later stream is shorter: the earlier results beyond its plan are not dropped, out-of-range ones in each stream are
    assert cases("1..3\nok 1 - a\nok 2 - b\nok 3 - c\n1..1\nok 1 - d\nok 2 - far\n") == [
        ("a", PASSED), ("b", PASSED), ("c", PASSED), ("d", PASSED)]
    # plans at the end of each stream; numbering restarts split the streams
    assert cases("ok 1 - a\nok 2 - b\n1..2\nok 1 - c\n1..1\n") == [("a", PASSED), ("b", PASSED), ("c", PASSED)]
    # a TAP version header, then the plan, then a second version header
    assert cases("TAP version 13\n1..1\nok 1 - a\nTAP version 13\nok 1 - b\nok 2 - c\n") == [
        ("a", PASSED), ("b", PASSED), ("c", PASSED)]
    assert cases("ok 1 - a\nok 2 - b\n") == []


def test_tap_skip_all_plan_does_not_swallow_the_next_stream():
    # "1..0" is a stream without tests; the next stream (its plan at the end) keeps its results
    assert cases("1..0 # SKIP nothing here\nok 1 - a\nok 2 - b\n1..2\n") == [("a", PASSED), ("b", PASSED)]
    assert cases("1..0 # SKIP\n") == []


def test_tap_trailing_plan_counts_undescribed_results():
    assert cases("ok 1 - a\nok 2 - b\nnot ok 3\n1..3\n") == [("a", PASSED), ("b", PASSED)]
    assert cases("ok 1 - a\nok 2\nok 3 - c\n1..3\n") == [("a", PASSED), ("c", PASSED)]


def test_tap13_streams_with_trailing_plans_keep_all_results():
    text = "TAP version 13\nok 1 - a1\nok 2 - a2\n1..2\nTAP version 13\nok 1 - b1\nok 2 - b2\nok 3 - b3\nok 4 - b4\n1..4\n"
    assert [n for n, _ in cases(text)] == ["a1", "a2", "b1", "b2", "b3", "b4"]


def test_tap_planless_stream_between_planned_streams_does_not_take_the_next_plan():
    # the middle stream has no plan (2 results); the third stream's leading plan says 3, so it is not the middle stream's trailing plan
    text = "1..2\nok 1 - a\nok 2 - b\nok 1 - x\nok 2 - y\n1..3\nok 1 - c\nok 2 - d\nnot ok 3 - e\n"
    assert cases(text) == [("a", PASSED), ("b", PASSED), ("c", PASSED), ("d", PASSED), ("e", FAILED)]
    # a trailing plan that counts exactly the planless stream still belongs to it
    assert cases("ok 1 - a\nok 2 - b\n1..2\n") == [("a", PASSED), ("b", PASSED)]


# ------------------------------------------------------------------------------------------------ ctest timeouts and re-run skips

def _stub_rerun(monkeypatch, tests, seen):
    monkeypatch.setattr(C, "ctest_tests", lambda b: tests)
    monkeypatch.setattr(C, "detect_framework", lambda p: "catch")
    monkeypatch.setattr(C, "rerun_cases", lambda t, fw, b, tmo: seen.append(t["name"]) or [("case", PASSED)])


def _t(name, *props):
    return {"name": name, "command": ["/x/" + name], "properties": [{"name": k, "value": v} for k, v in props]}


def test_rerun_skips_disabled_fixtures_notrun(monkeypatch, tmp_path):
    tests = [_t("plain"), _t("dis", ("DISABLED", True)), _t("dis2", ("DISABLED", "ON")), _t("fix", ("FIXTURES_REQUIRED", ["db"])),
             _t("off", ("DISABLED", "OFF")), _t("nr"), _t("dis3"), _t("failed")]
    seen = []
    _stub_rerun(monkeypatch, tests, seen)
    info = {"nr": (0, False, "notrun"), "dis3": (0, False, "disabled"), "failed": (0, False, "")}
    C.rerun_missing(C.Results(), str(tmp_path), info, 5)
    assert seen == ["plain", "off", "failed"]


# What cmake 3.22.1 (ubuntu:22.04) and 3.25.1 (debian:bookworm) write for `ctest --timeout 4` on tests with TIMEOUT 2 (slowt), no
# property (dflt, killed at the command line's 4 s), a fast failure, a failure after 2 s with TIMEOUT 3, a pass and a DISABLED test
# (measured 2026-11-09): a timeout is a plain failure with an empty message; only its time is the limit.
REAL_CTEST_TIMEOUTS = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="(empty)" tests="6" failures="4" disabled="1" skipped="0" hostname="" time="4" timestamp="2026-11-09T17:25:49">
	<testcase name="slowt" classname="slowt" time="2.00267" status="fail">
		<failure message=""/>
		<system-out></system-out>
	</testcase>
	<testcase name="dflt" classname="dflt" time="4.00133" status="fail">
		<failure message=""/>
		<system-out></system-out>
	</testcase>
	<testcase name="fastfail" classname="fastfail" time="0.00260714" status="fail">
		<failure message=""/>
		<system-out></system-out>
	</testcase>
	<testcase name="latefail" classname="latefail" time="2.00328" status="fail">
		<failure message=""/>
		<system-out></system-out>
	</testcase>
	<testcase name="ok" classname="ok" time="0.00279922" status="run">
		<system-out></system-out>
	</testcase>
	<testcase name="dis" classname="dis" time="0" status="disabled">
		<system-out>Disabled</system-out>
	</testcase>
</testsuite>
"""


def test_read_ctest_records_why_ctest_did_not_finish_and_the_time(tmp_path):
    x = tmp_path / "ct.xml"
    x.write_text(REAL_CTEST_TIMEOUTS)
    info = {}
    C.read_ctest(str(x), C.Results(), info)
    assert {k: v[2] for k, v in info.items()} == {"slowt": "", "dflt": "", "fastfail": "", "latefail": "", "ok": "", "dis": "disabled"}
    assert info["slowt"][3] == pytest.approx(2.00267) and info["dis"][3] == 0


def test_rerun_skips_the_tests_ctest_timed_out_real_junit(monkeypatch, tmp_path):
    x = tmp_path / "ct.xml"
    x.write_text(REAL_CTEST_TIMEOUTS)
    res, info = C.Results(), {}
    C.read_ctest(str(x), res, info)
    tests = [_t("slowt", ("TIMEOUT", 2.0)), _t("dflt"), _t("fastfail"), _t("latefail", ("TIMEOUT", 3.0)), _t("ok"),
             _t("dis", ("DISABLED", True))]
    seen = []
    _stub_rerun(monkeypatch, tests, seen)
    C.rerun_missing(res, str(tmp_path), info, 4)               # the command line's --timeout is 4
    # slowt: time 2.003 >= its TIMEOUT 2; dflt: 4.001 >= the default 4; latefail failed at 2.003 < its TIMEOUT 3: a real failure
    assert seen == ["fastfail", "latefail", "ok"]


def test_timed_out_rules():
    def t(*props):
        return {"name": "x", "properties": [{"name": k, "value": v} for k, v in props]}
    assert C._timed_out(t(), C.FAILED, 300.01, 300)
    assert C._timed_out(t(("TIMEOUT", 2)), C.FAILED, 2.0, 300)                 # %g rounding: 2.0000004 is written as 2
    assert C._timed_out(t(("TIMEOUT", 1234.5674)), C.FAILED, 1234.57, 300)
    assert not C._timed_out(t(("TIMEOUT", 2)), C.PASSED, 5.0, 300)             # a pass is never a timeout
    assert not C._timed_out(t(("TIMEOUT", 2)), C.FAILED, 1.9, 300)
    assert not C._timed_out(t(("TIMEOUT", 0)), C.FAILED, 999.0, 300)           # TIMEOUT 0: no limit
    assert not C._timed_out(t(), C.FAILED, 299.0, 300)
    assert not C._timed_out(t(), None, 400.0, 300)


@posix
def test_rerun_keeps_parent_entries(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "_ELF", b"#!/b")
    (tmp_path / "catch.xml").write_text(
        '<testsuites><testsuite><testcase classname="g" name="T"><failure message="m"/></testcase>'
        '<testcase classname="g" name="T/a"/><testcase classname="g" name="T/b"/><testcase classname="g" name="U"/></testsuite></testsuites>')
    _fake_prog(tmp_path / "c2", "Catch2", 'while [ $# -gt 0 ]; do [ "$1" = -o ] && { cp ' + str(tmp_path / "catch.xml") + ' "$2"; }; shift; done; exit 1\n')
    monkeypatch.setattr(C, "ctest_tests", lambda b: [{"name": "c2", "command": [str(tmp_path / "c2")], "properties": []}])
    res = C.Results()
    C.rerun_missing(res, str(tmp_path), {}, 30)
    assert dict(res.d) == {("c2", "T"): FAILED, ("c2", "T/a"): PASSED, ("c2", "T/b"): PASSED, ("c2", "U"): PASSED}


# ------------------------------------------------------------------------------------------------ id compatibility with snap2

GOLDEN = HERE / "golden_ccjunit_ids.json"

# Ids that legitimately differ from the snap2 golden file (label -> reason).  Empty: every id of every input is the same.
_NO_BORROW = ("finding 16 (planless stream next to a planned one): snap2 had one plan for the whole text, so a stream without a plan "
              "of its own was judged by (and kept through) a neighbour's plan; now it has no plan and gives no ids")
_OWN_PLAN = ("per-stream plans: snap2 applied only the last plan to all results, so an earlier stream's results beyond a later, "
             "shorter plan (or a later stream's beyond an earlier plan) were dropped; now each stream is judged by its own plan")
ALLOWED_DIFFS: dict[str, str] = {
    "log:planless_between": _NO_BORROW,
    "log:tap13_trailing_then_planless_prog": _NO_BORROW,
    "log:trailing_dup_numbers_after_restart": _NO_BORROW,
    "log:tap_later_plan_shorter": _OWN_PLAN,
    "log:tap_trailing_plans_restart": _OWN_PLAN,
    "log:tap_two_version_headers": _OWN_PLAN,
}


def test_ids_are_the_snap2_ids():
    """70 emitted C/C++ tasks hold snap2's ids (``<ctest-name>::<case>``, Catch2/doctest parents included, no wrapping, no
    leaf-only folding).  The golden file was produced by snap2's ccjunit over the fixtures and synthetic inputs of
    ccjunit_golden_ids.py (`python ccjunit_golden_ids.py <snap2>/ccjunit.py golden_ccjunit_ids.json`)."""
    import json
    sys.path.insert(0, str(HERE))
    import ccjunit_golden_ids as G
    want = json.loads(GOLDEN.read_text(encoding="utf-8"))
    got = G.produce(C)
    assert set(got) == set(want)
    bad = {k: (want[k], got[k]) for k in want if want[k] != got[k] and k not in ALLOWED_DIFFS}
    assert not bad, bad
    for label, reason in ALLOWED_DIFFS.items():
        assert reason, label                                                    # every allowed difference states why


def test_golden_covers_the_framework_shapes():
    import json
    want = json.loads(GOLDEN.read_text(encoding="utf-8"))
    flat = {tuple(x[:2]) for v in want.values() for x in v}
    assert ("ctest", "Suite.Ok") in flat or any(c == "ctest" for c, _ in flat)
    assert ("c2", "parse handles X") in flat and ("c2", "parse handles X/sub A") in flat       # Catch2 parent entry next to its section
    assert ("c2", "beta") in flat and ("c2", "beta/sub one") in flat                            # doctest parent entry
    assert not any(n.startswith("[") for _, n in flat)                                          # no bracket wrapping


# ------------------------------------------------------------------------------------------------ test programs without a ctest test
# Shapes of the diagnosed keys (2026-11-09).  CI lines of the projects, which run the program by hand:
#   assimp 6005        bin/unit (gtest, test/CMakeLists.txt has no add_test)      assimp's CI runs ./bin/unit
#   mc-calib 96        tests/boost_tests_run (Boost.Test)                         CI: ./tests/boost_tests_run
#   libcsp 716         tests/csp_tests (libcheck)                                 CI: ./tests/csp_tests
#   dd-trace-cpp 105   test/tests (Catch2)                                        circleci: .build/test/tests
#   strobealign 288    test-strobealign (doctest, at the build root)              CI: ./test-strobealign
#   tuning-library 73  tuning-library-tests (Catch2, at the build root)           CI: ./tuning-library-tests
#   baresip re 1203    test/retest, add_subdirectory(test EXCLUDE_FROM_ALL)       CI: cmake --build build -t retest, then ./test/retest
# (synthetic stand-ins: shell scripts carrying the framework's marker string; real binaries were run on the host, see the report)

def _orphan_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "_ELF", b"#!/b")
    b = tmp_path / "build"
    for d in ("test", "tests", "examples", "tools", "_deps/gt", "CMakeFiles", "bench"):
        (b / d).mkdir(parents=True)
    for d in ("test/CMakeFiles/unit.dir", "tests/CMakeFiles/helper_test.dir", "tools/CMakeFiles/gen.dir"):
        (b / d).mkdir(parents=True)
    gx = tmp_path / "gt.xml"
    gx.write_text('<testsuites><testsuite><testcase classname="Suite" name="Ok"/>'
                  '<testcase classname="Suite" name="Bad"><failure message="m"/></testcase></testsuite></testsuites>')
    cx = tmp_path / "c2.xml"
    cx.write_text('<testsuites><testsuite><testcase classname="g" name="T"/><testcase classname="g" name="T/a"/></testsuite></testsuites>')
    gt = 'for a in "$@"; do case "$a" in --gtest_output=xml:*) cp ' + str(gx) + ' "${a#--gtest_output=xml:}";; esac; done; exit 1\n'
    c2 = 'while [ $# -gt 0 ]; do [ "$1" = -o ] && { cp ' + str(cx) + ' "$2"; }; shift; done; exit 0\n'
    boost = ('echo \'Entering test module "m"\'; echo \'a.cc(3): Entering test suite "s"\'; echo \'a.cc(4): Entering test case "ok"\'; '
             'echo \'a.cc(4): Leaving test case "ok"; testing time: 1us\'; echo \'a.cc(5): Entering test case "bad"\'; '
             'echo \'a.cc(5): error: in "s/bad": check failed\'; echo \'a.cc(5): Leaving test case "bad"; testing time: 1us\'; '
             'echo \'a.cc(3): Leaving test suite "s"\'; exit 201\n')
    check = ('echo "t.c:10:P:core:test_one:0: Passed"; echo "t.c:12:F:core:test_two:0: failed"; exit 1\n')
    _fake_prog(b / "test" / "unit", "libgtest", gt)                       # assimp: bin/unit-like, built in a test directory
    _fake_prog(b / "boost_tests_run", "BOOST_TEST_LOG_LEVEL", boost)      # mc-calib
    _fake_prog(b / "tests" / "csp_tests", "CK_VERBOSITY", check)          # libcsp
    dt = 'for a in "$@"; do case "$a" in -o=*) cp ' + str(cx) + ' "${a#-o=}";; esac; done; exit 0'+chr(92)+'n'
    _fake_prog(b / "test-strobealign", "[doctest]", dt)                    # strobealign
    _fake_prog(b / "dd_tests", "Catch2 v2", c2)
    # not tests: an example and a tool carrying a framework marker or none, a vendored copy, a benchmark
    _fake_prog(b / "examples" / "ex", "libgtest", gt)
    _fake_prog(b / "tools" / "gen", "nothing", "exit 0\n")
    _fake_prog(b / "_deps" / "gt" / "gtest_unit", "libgtest", gt)
    _fake_prog(b / "bench" / "bench_run", "Catch2", c2)
    # custom harnesses: a test program of a test directory counts, the same name elsewhere and other names do not
    _fake_prog(b / "tests" / "helper_test", "asserts", "exit 0\n")
    _fake_prog(b / "tests" / "make_data", "asserts", "exit 0\n")
    _fake_prog(b / "buddy_tests", "asserts", "exit 0\n")
    (b / "tests" / "data.bin").write_bytes(b"\0\0")
    return b


@posix
def test_orphan_programs_selection(tmp_path, monkeypatch):
    b = _orphan_tree(tmp_path, monkeypatch)
    got = {rel: fw for rel, fw, _ in C.orphan_programs(str(b))}
    assert got == {"boost_tests_run": "boost", "dd_tests": "catch", "test-strobealign": "doctest", "test/unit": "gtest",
                   "tests/csp_tests": "check", "tests/helper_test": None}
    assert [r for r, _, _ in C.orphan_programs(str(b))] == sorted(got)           # deterministic order


@posix
def test_run_orphans_ids_and_stability(tmp_path, monkeypatch):
    b = _orphan_tree(tmp_path, monkeypatch)
    outs = []
    for _ in range(2):
        res = C.Results()
        assert C.run_orphans(res, str(b), 20) == 6
        outs.append(dict(res.d))
    assert outs[0] == outs[1] and list(outs[0]) == list(outs[1])                 # same ids in the same order
    d = outs[0]
    assert d[("ctest", "unit")] == FAILED and d[("unit", "Suite.Ok")] == PASSED and d[("unit", "Suite.Bad")] == FAILED
    assert d[("ctest", "boost_tests_run")] == FAILED
    assert d[("boost_tests_run", "s/ok")] == PASSED and d[("boost_tests_run", "s/bad")] == FAILED
    assert {k for k in d if k[0] == "csp_tests"} and d[("ctest", "csp_tests")] == FAILED
    assert d[("dd_tests", "T")] == PASSED and d[("dd_tests", "T/a")] == PASSED          # Catch2 parent entry kept
    assert d[("test-strobealign", "T")] == PASSED and d[("ctest", "test-strobealign")] == PASSED
    assert d[("ctest", "helper_test")] == PASSED and not any(k[0] == "helper_test" for k in d)     # custom harness: program-level only
    assert not any("ex" == k[1] or "gen" == k[1] or "gtest_unit" == k[1] or "bench_run" == k[1] for k in d)


@posix
def test_run_orphans_timeout_is_a_failure_without_cases(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "_ELF", b"#!/b")
    b = tmp_path / "build"
    b.mkdir()
    _fake_prog(b / "slow_tests", "BOOST_TEST_LOG_LEVEL", 'echo \'a.cc(1): Entering test case "x"\'; echo \'a.cc(1): Leaving test case "x"\'; sleep 30\n')
    res = C.Results()
    t0 = time.time()
    C.run_orphans(res, str(b), 1)
    assert time.time() - t0 < 15 and dict(res.d) == {("ctest", "slow_tests"): FAILED}


@posix
def test_run_orphans_uses_the_targets_build_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "_ELF", b"#!/b")
    b = tmp_path / "build"
    (b / "sub" / "CMakeFiles" / "t_tests.dir").mkdir(parents=True)
    (b / "bin").mkdir()
    _fake_prog(b / "bin" / "t_tests", "BOOST_TEST_LOG_LEVEL", 'pwd > "' + str(tmp_path / "cwd.txt") + '"\n')
    (b / "sub" / "CMakeFiles" / "t_tests.dir").mkdir(exist_ok=True)
    C.run_orphans(C.Results(), str(b), 5)
    assert (tmp_path / "cwd.txt").read_text().strip() == str(b / "sub")


@posix
def test_main_runs_orphans_only_when_ctest_registered_nothing(tmp_path, monkeypatch, capsys):
    b = _orphan_tree(tmp_path, monkeypatch)
    empty = tmp_path / "ct_empty.xml"
    empty.write_text('<testsuite name="(empty)" tests="0" failures="0" disabled="0" skipped="0" time="0"></testsuite>')
    monkeypatch.setattr(C, "ctest_tests", lambda build: [])
    out = tmp_path / "o.xml"
    assert C.main([str(out), "--ctest", str(empty), "--ctest-build", str(b), "--rerun-timeout", "20"]) == 0
    ids_ = ids(out)
    assert ids_["unit::Suite.Ok"] == PASSED and ids_["ctest::boost_tests_run"] == FAILED
    # a project whose ctest works is untouched: nothing is run, nothing added
    real = tmp_path / "ct_real.xml"
    real.write_text('<testsuite><testcase name="t1" status="run"><system-out>x</system-out></testcase></testsuite>')
    monkeypatch.setattr(C, "run_orphans", lambda *a, **k: (_ for _ in ()).throw(AssertionError("orphans run")))
    monkeypatch.setattr(C, "ctest_tests", lambda build: [{"name": "t1", "command": ["/nonexistent"], "properties": []}])
    out2 = tmp_path / "o2.xml"
    assert C.main([str(out2), "--ctest", str(real), "--ctest-build", str(b)]) == 0
    assert ids(out2) == {"ctest::t1": PASSED}


def _fake_ninja(tmp_path, monkeypatch, targets):
    """A ninja stand-in over a build directory: `-t targets all` lists `targets` ("path: rule"); building a path copies its
    `<path>.src` to the path (the program), or fails with exit 1 when the source says FAIL; every call is logged."""
    log = tmp_path / "ninja.log"
    nin = tmp_path / "bin" / "ninja"
    nin.parent.mkdir(exist_ok=True)
    listing = "".join("printf '%s\\n' '" + t + "'\n" for t in targets)
    nl = chr(10)
    script = ["#!/bin/sh", 'echo "$@" >> ' + str(log), 'if [ "$3" = -t ]; then', listing.rstrip(nl), "exit 0", "fi",
              'T="$2/$4"', 'if grep -q FAIL "$T.src"; then exit 1; fi', 'cp "$T.src" "$T" && chmod +x "$T"']
    nin.write_text(nl.join(script) + nl)
    nin.chmod(0o755)
    monkeypatch.setenv("PATH", str(nin.parent) + os.pathsep + os.environ["PATH"])
    return log


@posix
def test_test_targets_are_rebuilt_every_call_and_a_failed_build_leaves_no_binary(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "_ELF", b"#!/b")
    b = tmp_path / "build"
    (b / "test").mkdir(parents=True)
    (b / "build.ninja").write_text("")
    log = _fake_ninja(tmp_path, monkeypatch, ["test/retest: CXX_EXECUTABLE_LINKER__retest_Debug", "examples/demo: CXX_EXECUTABLE_LINKER__d",
                                              "test/libx.a: CXX_STATIC_LIBRARY_LINKER__x", "all: phony"])
    src = b / "test" / "retest.src"
    prog = b / "test" / "retest"

    def prog_text(msg):                                   # a framework-marked program that prints msg
        return "#!/bin/sh\n# BOOST_TEST_LOG_LEVEL\necho 'a.cc(1): Entering test case \"" + msg + "\"'; echo 'a.cc(1): Leaving test case \"" + msg + "\"'\n"

    def run():
        res = C.Results()
        C.run_orphans(res, str(b), 20, jobs=3)
        return dict(res.d)

    src.write_text(prog_text("old"))
    assert run() == {("ctest", "retest"): PASSED, ("retest", "old"): PASSED}           # unbuilt EXCLUDE_FROM_ALL target: built
    src.write_text(prog_text("new"))                                                   # the next E2E step: other code, same build dir
    assert run() == {("ctest", "retest"): PASSED, ("retest", "new"): PASSED}           # ninja is asked again (no existence check) and rebuilds
    src.write_text("FAIL")                                                             # the code does not build any more
    assert run() == {}                                                                 # the stale binary is deleted, nothing runs
    assert not prog.exists()
    calls = [c for c in log.read_text().splitlines() if " -t targets" not in c]
    assert calls == ["-C " + str(b) + " -j3 test/retest"] * 3                         # -j from the caller, the example and the library are left alone


@posix
def test_orphan_ids_do_not_depend_on_which_same_name_programs_built(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "_ELF", b"#!/b")
    b = tmp_path / "build"
    for d in ("tests/a", "tests/b"):
        (b / d).mkdir(parents=True)
    (b / "build.ninja").write_text("")
    _fake_ninja(tmp_path, monkeypatch, ["tests/a/unit_tests: CXX_EXECUTABLE_LINKER__a", "tests/b/unit_tests: CXX_EXECUTABLE_LINKER__b"])
    ok = "#!/bin/sh\n# BOOST_TEST_LOG_LEVEL\n"
    (b / "tests/a/unit_tests.src").write_text(ok)
    (b / "tests/b/unit_tests.src").write_text(ok)
    res = C.Results()
    C.run_orphans(res, str(b), 20)
    both = set(res.d)
    assert both == {("ctest", "tests/a/unit_tests"), ("ctest", "tests/b/unit_tests")}
    (b / "tests/b/unit_tests.src").write_text("FAIL")                                  # the other run: only one of them builds
    for f in (b / "tests/a/unit_tests", b / "tests/b/unit_tests"):
        f.unlink()
    res = C.Results()
    C.run_orphans(res, str(b), 20)
    assert set(res.d) == {("ctest", "tests/a/unit_tests")}                              # same id as in the run where both built


def _mini_elf(sections):
    """A 64-bit little-endian ELF image with the given (name, bytes) PROGBITS sections and no segments."""
    import struct as st
    names = b"\0" + b"".join(n.encode() + b"\0" for n, _ in sections) + b".shstrtab\0"
    body = b"".join(d for _, d in sections) + names
    off = 64
    hdrs = [st.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)]
    pos, noff = off, 1
    for n, d in sections:
        hdrs.append(st.pack("<IIQQQQIIQQ", noff, 1, 2, 0, pos, len(d), 0, 0, 1, 0))
        pos += len(d)
        noff += len(n) + 1
    hdrs.append(st.pack("<IIQQQQIIQQ", noff, 3, 0, 0, pos, len(names), 0, 0, 1, 0))
    shoff = off + len(body)
    head = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8) + st.pack("<HHIQQQIHHHHHH", 2, 62, 1, 0, 0, shoff, 0, 64, 0, 0, 64, len(hdrs), len(hdrs) - 1)
    return head + body + b"".join(hdrs)


def test_detect_framework_reads_only_the_string_sections(tmp_path, monkeypatch):
    f = tmp_path / "prog"
    f.write_bytes(_mini_elf([(".text", b"\x90" * 100), (".rodata", b"xx [doctest] yy"), (".debug_str", b"Catch2" * 10)]))
    assert C.detect_framework(str(f)) == "doctest"
    g = tmp_path / "prog2"
    g.write_bytes(_mini_elf([(".text", b"BOOST_TEST_LOG_LEVEL"), (".rodata.str1.1", b"nothing"), (".dynstr", b"libgtest.so.1.12\0")]))
    assert C.detect_framework(str(g)) == "gtest"                                        # .dynstr (DT_NEEDED) counts, .text does not
    assert C.detect_framework(str(g), C._ORPHAN_MARKERS) == "gtest"
    h = tmp_path / "prog3"
    h.write_bytes(_mini_elf([(".text", b"[doctest] Catch2 gtest_output"), (".rodata", b"plain")]))
    assert C.detect_framework(str(h)) is None
    # the scan stops at the top-ranked framework: a read that would fail after it is never reached
    reads = []
    real_open = open

    class Spy:
        def __init__(self, fh):
            self.fh = fh

        def __getattr__(self, n):
            return getattr(self.fh, n)

        def read(self, n=-1):
            reads.append(n)
            return self.fh.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.fh.close()

    big = tmp_path / "big"
    big.write_bytes(_mini_elf([(".rodata", b"[doctest]" + b"\0" * 100), (".rodata.more", b"\0" * (3 * C._SCAN_CHUNK))]))
    monkeypatch.setattr(C, "open", lambda p, m="r": Spy(real_open(p, m)), raising=False)
    assert C.detect_framework(str(big)) == "doctest"
    assert not any(isinstance(r, int) and r >= C._SCAN_CHUNK for r in reads)             # the 12 MB section was not read



# ------------------------------------------------------------------------------------------------ pg_regress and Redis Tcl runner output
# pg_regress_pg15.txt / pg_regress_pg16.txt: real stdout of pg_regress on the host (2026-11-09; Debian 12 PG 15.x and Ubuntu 24.04 PG 16.x) for
# a schedule of pass_one, a parallel group (fail_two, pass_four), ign_three (wrong expected output), crash_five (the backend is
# terminated: "test process exited with exit code 2") and after_crash.
# redis_*.txt: real output of `./runtest --single <unit> --clients 1` of Redis 7.2.4 with small test files (a pass, a failure, a skip, a
# server crash, a client exception, a hang killed by `--timeout 8`).

PG_WANT = {"pg_regress::pass_one": PASSED, "pg_regress::fail_two": FAILED, "pg_regress::pass_four": PASSED,
           "pg_regress::ign_three": FAILED, "pg_regress::crash_five": FAILED, "pg_regress::after_crash": PASSED}


def _run_input(tmp_path, flag, fixture):
    rc, out = run_cli(tmp_path, flag, FX / fixture)
    assert rc == 0
    return ids(out)


def test_pg_regress_old_layout_real(tmp_path):
    assert _run_input(tmp_path, "--pg-regress", "pg_regress_pg15.txt") == PG_WANT


def test_pg_regress_tap_layout_real(tmp_path):
    assert _run_input(tmp_path, "--pg-regress", "pg_regress_pg16.txt") == PG_WANT


def test_pg_regress_ids_do_not_contain_timings():
    got = []
    C.parse_pg_regress(["ok 1         - a_test                                  14 ms\n", "ok 1         - a_test                                  9 ms\n",
                        "test b_test                       ... ok           52 ms\n", "     c_test                       ... FAILED       3 ms\n"],
                       lambda n, s: got.append((n, s)))
    assert got == [("a_test", PASSED), ("a_test", PASSED), ("b_test", PASSED), ("c_test", FAILED)]


def test_pg_regress_ignored_skipped_and_killed():
    def run(text):
        got = []
        C.parse_pg_regress(text.splitlines(True), lambda n, s: got.append((n, s)))
        return got
    # a failure that pg_regress ignores (hand-written from its sources, not captured): neither passed nor failed
    assert run("test x1                            ... failed (ignored)       5 ms\n     x2                           ... FAILED (ignored)\n"
               "ok 3         - x3 (ignored)                     4 ms\nnot ok 4     - x4                               4 ms (ignored)\n"
               "test x5                            ... skipped\n") == [
        ("x1", SKIPPED), ("x2", SKIPPED), ("x3", SKIPPED), ("x4", SKIPPED), ("x5", SKIPPED)]
    # `test NAME ... ` with no result at the end: the run was killed (timeout) in that test
    assert run("test fine                          ... ok           5 ms\ntest hangs                         ... ") == [("fine", PASSED), ("hangs", FAILED)]
    assert run("test hangs                         ... \ntest next                          ... ok  1 ms\n") == [("next", PASSED)]
    # other output is not a result
    assert run("# parallel group (2 tests):  a b\nparallel group (2 tests):  a b\n== running regression test queries ==\n1..3\nBail out!\n") == []


def test_pg_regress_bail_out_keeps_the_tests_before_it(tmp_path):
    f = tmp_path / "pg.out"
    f.write_text("ok 1         - a                                       4 ms\n# syntax error in schedule\nBail out!")
    rc, out = run_cli(tmp_path, "--pg-regress", f)
    assert rc == 0 and ids(out) == {"pg_regress::a": PASSED}


def test_redis_mix_real(tmp_path):
    got = _run_input(tmp_path, "--redis-tests", "redis_mix.txt")
    assert got == {"redis::unit/zmix::passing test": PASSED, "redis::unit/zmix::failing test": FAILED,
                   "redis::unit/zmix::incr works (with parens)": PASSED, "redis::unit/zmix::skipped by name": SKIPPED,
                   "redis::unit/zmix::(exception)": FAILED}


def test_redis_crash_ends_in_an_exception_real(tmp_path):
    got = _run_input(tmp_path, "--redis-tests", "redis_boom.txt")
    assert got == {"redis::unit/zboom::before the crash": PASSED, "redis::unit/zboom::server dies": PASSED,
                   "redis::unit/zboom::(exception)": FAILED}


def test_redis_timeout_real(tmp_path):
    got = _run_input(tmp_path, "--redis-tests", "redis_hang.txt")
    assert got == {"redis::unit/zhang::before the hang": PASSED, "redis::unit/zhang::(timeout)": FAILED}


def test_redis_two_units_real(tmp_path):
    got = _run_input(tmp_path, "--redis-tests", "redis_two.txt")
    assert got["redis::unit/type/incr::INCR against non existing key"] == PASSED
    assert got["redis::unit/type/incr::INCR fails against key with spaces (left)"] == PASSED       # parentheses that are not a timing stay
    assert got["redis::unit/zmix::failing test"] == FAILED and got["redis::unit/zmix::skipped by name"] == PASSED
    assert not [k for k in got if re.search(r"\(\d+ ms\)", k)]


def test_redis_formats_err_without_unit_ignore_leak_and_duplicates():
    got = []
    C.parse_redis_tests(
        ("Testing unit/a\n[ok]: dup (3 ms)\n[ok]: same name (1 ms)\n[ignore]: tagged: slow tag\n"
         "[err]: Detected a memory leak in test 'leaky': leaks\n[err]: broken in tests/unit/other/b.tcl\nsome detail\n"
         "[err]: dup in tests/unit/a.tcl\n[ok]: dup (9 ms)\n\x1b[0;32m[ok]\x1b[0m: colored (1 ms)\n[1/2 done]: unit/a (1 seconds)\n"
         "Testing unit/b\n[ok]: same name (1 ms)\n[ready]: 12\n").splitlines(True), lambda u, n, s: got.append((u, n, s)))
    assert got == [("unit/a", "dup", PASSED), ("unit/a", "same name", PASSED), ("unit/a", "tagged: slow tag", SKIPPED),
                   ("unit/a", "leaky", FAILED), ("unit/other/b", "broken", FAILED), ("unit/a", "dup", FAILED),
                   ("unit/a", "dup", PASSED), ("unit/a", "colored", PASSED), ("unit/b", "same name", PASSED)]


def test_redis_duplicate_in_one_unit_merges_failed_first(tmp_path):
    f = tmp_path / "r.out"
    f.write_text("Testing unit/a\n[ok]: dup (3 ms)\n[err]: dup in tests/unit/a.tcl\n[ok]: dup (9 ms)\n")
    rc, out = run_cli(tmp_path, "--redis-tests", f)
    assert ids(out) == {"redis::unit/a::dup": FAILED}


def test_pg_and_redis_inputs_join_ctest_results(tmp_path):
    res_rc, out = run_cli(tmp_path, "--ctest", FX / "ctest_programs.xml", "--pg-regress", FX / "pg_regress_pg16.txt",
                          "--redis-tests", FX / "redis_hang.txt", "--pg-regress", tmp_path / "missing.out")
    got = ids(out)
    assert res_rc == 0 and "pg_regress::pass_one" in got and "redis::unit/zhang::(timeout)" in got and any(k.startswith("ctest::") for k in got)
    # only these inputs: an existing file is an input even when it holds no result
    e = tmp_path / "empty.out"
    e.write_text("nothing\n")
    rc, out2 = run_cli(tmp_path, "--pg-regress", e)
    assert rc == 0 and out2.read_bytes() == EMPTY.encode()
