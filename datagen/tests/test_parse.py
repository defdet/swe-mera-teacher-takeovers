"""Unit tests for verifier/parse.py that do not need the organizers' binary (semantics were fixed against it in
test_parse_vs_binary.py)."""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "verifier"))
import parse as P  # noqa: E402

PARSE = Path(__file__).resolve().parent.parent / "verifier" / "parse.py"


def write(tmp, name, body):
    p = tmp / name
    p.write_text('<?xml version="1.0"?><testsuites><testsuite name="s">' + body + "</testsuite></testsuites>")
    return str(p)


def test_statuses_and_ids(tmp_path):
    f = write(tmp_path, "a.xml",
              '<testcase classname="m.C" name="a"/><testcase classname="" name="b"><failure/></testcase>'
              '<testcase classname="m.C" name="c"><error/></testcase><testcase classname="m.C" name="d"><skipped/></testcase>')
    assert P.load_cases(f) == [("m.C::a", "passed"), ("b", "failed"), ("m.C::c", "failed"), ("m.C::d", "skipped")]


def test_nested_suites_and_namespace(tmp_path):
    p = tmp_path / "n.xml"
    p.write_text('<testsuites><testsuite name="o"><testsuite name="i"><testcase classname="c" name="t"/></testsuite></testsuite></testsuites>')
    assert P.load_cases(str(p)) == [("c::t", "passed")]


def test_prefix_boundary():
    cs = [("c::test_a[1]", "passed"), ("c::test_ab", "passed"), ("c::TestFoo/sub", "passed"), ("c::TestFoo_bar", "failed")]
    ok, out = P.validate(cs, ["c::test_a"], [])
    assert ok                                     # test_a[1] extends test_a at '['; test_ab does not count
    ok, out = P.validate([("c::test_ab", "passed")], ["c::test_a"], [])
    assert not ok and out["ignored_tests"] == ["c::test_a"]
    ok, _ = P.validate(cs, ["c::TestFoo"], [])
    assert ok                                     # the '/' subtest counts, the failing TestFoo_bar does not match
    ok, _ = P.validate([("c::TestFoo_bar", "failed")], ["c::TestFoo"], [])
    assert not ok


def test_passed_parent_satisfies_listed_subtest():
    # observed in the organizers' binary: a listed subtest is covered by its passed parent test
    assert P.validate([("c::T", "passed")], ["c::T/x"], [])[0]
    assert P.validate([("c::T", "passed"), ("c::T/x", "failed")], ["c::T/x"], [])[0]
    assert not P.validate([("c::T", "failed")], ["c::T/x"], [])[0]
    ok, out = P.validate([("c::T", "passed")], ["c::T_x"], [])
    assert not ok and out["ignored_tests"] == ["c::T_x"]


def test_skipped_and_failed_siblings():
    ok, out = P.validate([("c::t", "skipped")], [], ["c::t"])
    assert not ok and out["status"] == "fail" and out["ignored_tests"] == []
    ok, _ = P.validate([("c::t[1]", "failed"), ("c::t[2]", "passed")], ["c::t"], [])
    assert ok                                     # a passing sibling is enough


def test_generate_definitions():
    before = [("a", "passed"), ("b", "failed"), ("c", "passed"), ("d", "skipped")]
    after = [("a", "passed"), ("b", "failed")]
    gold = [("a", "passed"), ("b", "passed"), ("c", "failed"), ("d", "passed"), ("e", "passed")]
    g = P.generate(before, after, gold)
    assert g["fail_to_pass"] == ["b", "d", "e"] and g["pass_to_pass"] == ["a"]
    assert (g["before_passed"], g["before_failed"], g["gold_passed"], g["gold_failed"], g["after_passed"]) == (2, 1, 4, 1, 1)


def test_load_results_best_status(tmp_path):
    f = write(tmp_path, "r.xml", '<testcase classname="c" name="t"><failure/></testcase><testcase classname="c" name="t"/>'
                                 '<testcase classname="c" name="u"><skipped/></testcase>')
    assert P.load_results(f) == {"c::t": "passed", "c::u": "skipped"}


def test_cli_exit_codes(tmp_path):
    j = write(tmp_path, "j.xml", '<testcase classname="c" name="t"/><testcase classname="c" name="u"><failure/></testcase>')
    t = tmp_path / "t.json"
    t.write_text(json.dumps({"tests": {"fail_to_pass": ["c::t"], "pass_to_pass": []}}))
    r = subprocess.run([sys.executable, str(PARSE), j, str(t), str(tmp_path / "o.json")], capture_output=True, text=True)
    assert r.returncode == 0 and json.loads((tmp_path / "o.json").read_text())["status"] == "ok"
    t.write_text(json.dumps({"tests": {"fail_to_pass": ["c::t"], "pass_to_pass": ["c::u"]}}))
    r = subprocess.run([sys.executable, str(PARSE), j, str(t)], capture_output=True, text=True)
    assert r.returncode == 1 and json.loads(r.stdout)["status"] == "fail"
    r = subprocess.run([sys.executable, str(PARSE), str(tmp_path / "missing.xml"), str(t)], capture_output=True, text=True)
    assert r.returncode == 2
