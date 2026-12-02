"""Produces the id lists that tests/golden_ccjunit_ids.json holds (and that test_ccjunit.py compares).

    python ccjunit_golden_ids.py PATH_TO_REFERENCE_ccjunit.py OUT.json     (regenerates the golden file from a reference module)

The reference is the ccjunit of the 2026-11-09 snapshot "snap2" (before the id wrapping): 70 C/C++ tasks already emitted hold
its ids (``<ctest-name>::<case>``, Catch2/doctest parents included), and the code is to be merged into the live pipeline, so the
ids of every input below must stay the same.  Only inputs and the ids written for them are in the golden file.
"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FX = HERE / "fixtures_cc"

# synthetic inputs (the fixtures are real captures; these cover the shapes they do not)
CATCH_PARENT = ('<testsuites><testsuite name="u">'
                '<testcase classname="u.global" name="parse handles X" status="run"><failure message="m"/></testcase>'
                '<testcase classname="u.global" name="parse handles X/sub A" status="run"/>'
                '<testcase classname="u.global" name="parse handles X/sub B" status="run"/>'
                '<testcase classname="u.global" name="vector" status="run"/>'
                '<testcase classname="u.global" name="vector resize" status="run"/>'
                '<testcase classname="u.global" name="a]b [tag] \\ x" status="run"/>'
                '</testsuite></testsuites>')
DOCTEST_PARENT = ('<doctest><TestSuite name="s"><TestCase name="beta" filename="a.cpp" line="3"><SubCase name="one"/></TestCase>'
                  '</TestSuite></doctest>')
DOCTEST_JUNIT = ('<testsuites><testsuite name="doctest" errors="0" failures="0" tests="3">'
                 '<testcase classname="a.cpp" name="beta" status="run"/>'
                 '<testcase classname="a.cpp" name="beta/sub one" status="run"/>'
                 '<testcase classname="a.cpp" name="beta/sub two" status="run"><failure message="x"/></testcase>'
                 '</testsuite></testsuites>')
GTEST_CTEST = ('<testsuite><testcase name="gt" status="run"><system-out>[ RUN      ] S.A\n[       OK ] S.A (0 ms)\n'
               '[ RUN      ] S.B\n[  FAILED  ] S.B (1 ms)\n[==========] 2 tests ran.\n[  PASSED  ] 1 test.\n[  FAILED  ] 1 test, listed below:\n'
               '[  FAILED  ] S.B\n</system-out></testcase>'
               '<testcase name="plain" status="run"><system-out>nothing here</system-out></testcase>'
               '<testcase name="bad" status="fail"><failure message="Failed"/><system-out>x</system-out></testcase>'
               '<testcase name="off" status="disabled"><skipped/></testcase>'
               '<testcase name="nr" status="notrun"><skipped/></testcase>'
               '<testcase name="Suite.Name/1" status="run"/></testsuite>')
TAP_TEXTS = {
    "tap_plain": "1..3\nok 1 - alpha\nnot ok 2 - beta\nok 3 - gamma # SKIP no\n",
    "tap_trailing_plan": "ok 1 - a\nok 2 - b\n1..2\n",
    "tap_version": "TAP version 13\n1..2\nok 1 first thing\nnot ok 2 second thing\n",
    "tap_todo": "1..2\nnot ok 1 - x # TODO later\nok 2 - y\n",
    "tap_no_plan": "ok 200 bytes written\nok 3 - looks like tap\n",
    "tap_out_of_range": "1..2\nok 1 - a\nok 3 - far\n",
    "tap_two_streams_one_plan_each": "1..2\nok 1 - a\nok 2 - b\n1..2\nok 1 - c\nok 2 - d\n",
    # shapes of the Opus review (2026-11-09) and of the stream tests
    "tap13_trailing_x2": "TAP version 13\nok 1 - a1\nok 2 - a2\n1..2\nTAP version 13\nok 1 - b1\nok 2 - b2\nok 3 - b3\nok 4 - b4\n1..4\n",
    "trailing_plan_last_undescribed": "ok 1 - a\nok 2 - b\nnot ok 3\n1..3\n",
    "trailing_plan_mid_undescribed": "ok 1 - a\nok 2\nok 3 - c\n1..3\n",
    "leading_plans_x2": "1..2\nok 1 - a\nok 2 - b\n1..3\nok 1 - x\nok 2 - y\nnot ok 3 - z\n",
    "skip_all_then_trailing": "1..0 # SKIP nothing\nok 1 - q\nok 2 - r\n1..2\n",
    "planless_between": "1..2\nok 1 - a\nok 2 - b\nok 1 - p\nok 2 - q\n1..3\nok 1 - x\nok 2 - y\nok 3 - z\n",
    "trailing_with_skip_todo": "ok 1 - a\nok 2 - b # SKIP no\nnot ok 3 - c # TODO later\n1..3\n",
    "trailing_dup_numbers_after_restart": "ok 1 - a\nok 2 - b\nok 1 - c\n1..1\n",
    "tap13_trailing_then_planless_prog": "TAP version 13\nok 1 - a1\n1..1\nok 1 - zz\nok 2 - yy\n",
    "tap_later_plan_shorter": "1..3\nok 1 - a\nok 2 - b\nok 3 - c\n1..1\nok 1 - d\nok 2 - far\n",
    "tap_trailing_plans_restart": "ok 1 - a\nok 2 - b\n1..2\nok 1 - c\n1..1\n",
    "tap_two_version_headers": "TAP version 13\n1..1\nok 1 - a\nTAP version 13\nok 1 - b\nok 2 - c\n",
    "tap_planless_only": "ok 1 - a\nok 2 - b\n",
}
MAKE_LOG = ("[==========] Running 2 tests from 1 test suite.\n[ RUN      ] Inst/P.Go/0\n[       OK ] Inst/P.Go/0 (0 ms)\n"
            "[  FAILED  ] Inst/P.Go/1, where GetParam() = 3\nSuite: s1\n  Test: t1 ...passed\n  Test: t2 ...FAILED\n"
            "PASS   : TestQString::toUpper()\nFAIL!  : TestQString::toLower()\n"
            "src/t.c:12:P:core:test_one:0: Passed\nsrc/t.c:20:F:core:test_two:0: failed\n"
            "[PASS] suite::test_a: (0.00s)\n[FAIL] suite::test_b: (0.00s)\n")


def load(path):
    spec = importlib.util.spec_from_file_location("ccjunit_ref", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def _ids(C, res):
    """The written report, read back by plain XML parsing: [[classname, name, status], ...] in file order."""
    import xml.etree.ElementTree as ET
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "j.xml"
        C.write_junit(str(out), res)
        got = []
        for tc in ET.parse(out).getroot().iter("testcase"):
            kids = [c.tag for c in tc]
            got.append([tc.get("classname"), tc.get("name"), "failed" if "failure" in kids else "skipped" if "skipped" in kids else "passed"])
        return got


def produce(C):
    """{label: written ids} for the module C."""
    out = {}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        def ctest_xml(label, text):
            p = td / (label + ".xml")
            p.write_text(text, encoding="utf-8")
            res = C.Results()
            C.read_ctest(str(p), res)
            out["ctest:" + label] = _ids(C, res)
        for f in sorted(FX.glob("ctest_*.xml")):
            ctest_xml(f.stem, f.read_text(encoding="utf-8", errors="replace"))
        ctest_xml("synthetic_gtest_plain_disabled", GTEST_CTEST)
        for f in sorted(FX.glob("*.txt")):
            if f.name.startswith(("pg_regress_", "redis_", "check_normal", "check_log_", "cutest_", "phpt_")):
                continue                      # inputs of the --pg-regress / --redis-tests routes (newer than the golden file)
            res = C.Results()
            p = td / f.name
            p.write_bytes(f.read_bytes())
            C.read_log(str(p), res, serial=False)
            out["log:" + f.name] = _ids(C, res)
        logs = dict(TAP_TEXTS, make_mixed=MAKE_LOG)
        for label, text in logs.items():
            res = C.Results()
            p = td / (label + ".txt")
            p.write_text(text, encoding="utf-8")
            C.read_log(str(p), res, serial=False)
            out["log:" + label] = _ids(C, res)
        # what the re-run of a Catch2 / doctest binary adds under the ctest test's name
        junits = {"catch2_junit.xml": (FX / "catch2_junit.xml").read_text(encoding="utf-8"),
                  "doctest_junit.xml": (FX / "doctest_junit.xml").read_text(encoding="utf-8"),
                  "catch_parent": CATCH_PARENT, "doctest_synth": DOCTEST_JUNIT}
        for label, text in junits.items():
            p = td / (label + ".xml")
            p.write_text(text, encoding="utf-8")
            res = C.Results()
            for case, st in C._junit_cases(str(p)):
                res.add("c2", case, st)
            out["rerun:" + label] = _ids(C, res)
    return out


if __name__ == "__main__":
    ref = load(sys.argv[1])
    Path(sys.argv[2]).write_text(json.dumps(produce(ref), indent=1, sort_keys=True) + "\n", encoding="utf-8")
