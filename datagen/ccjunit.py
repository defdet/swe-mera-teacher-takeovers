#!/usr/bin/env python3
"""Per-program and per-case test results of C/C++ builds -> one JUnit file (stdlib only, python >= 3.10).

Runs inside the env images (``/opt/swemera/ccjunit.py``; Ubuntu 22.04 python 3.10, Debian 12 python 3.11).

    python3 ccjunit.py OUT [--ctest CTEST_JUNIT_XML] [--meson TESTLOG_JSON] [--automake DIR] [--log FILE]...

Writes ``OUT`` (``<testsuites><testsuite><testcase classname=.. name=..>`` with ``<failure/>`` / ``<skipped/>``).
If at least one given input exists (a ``--ctest``/``--meson``/``--log`` file, an ``--automake`` directory) ``OUT`` is
always written and the exit code is 0; with zero cases it is the empty report
``<testsuites tests="0" failures="0"></testsuites>`` (a truncated ctest XML counts as existing).  Only when no input
exists (or none was given) it writes nothing (an old ``OUT`` is removed) and exits 1.  A malformed or missing source is
reported on stderr and skipped; nothing raises.  Logs are read line by line (100 MB logs take a few seconds).

Ids (the verifier forms ``classname::name``):
  level 1, one case per test program: ``ctest::<test>``, ``meson::<test>``, ``automake::<path of .trs w/o .trs>``,
            ``dejagnu:<stem>::<test>``;
  level 2, one case per case found in the program's output: ``<program>::<case>`` (classname = the level-1 name, so
            the id never extends a level-1 id); ``--log`` texts (plain make) give ``make::<case>``.
  A level-2 case named like its own program is dropped (gtest_discover_tests already makes one ctest test per case).

Framework line parsers (all run on every text, results are unioned); marked V were checked against real output in
rewive/swe-mera-c:v3 / -cpp:v3 on 2026-11-09 (fixtures in tests/fixtures_cc), D were written from documentation only:
  V gtest / cmocka / utest.h ``[       OK ] N``, ``[  FAILED  ] N``, ``[  SKIPPED ] N`` (summary block ignored)
  V check (CK_LOG_FILE_NAME=-, or CK_VERBOSITY=verbose with CK_ENV)  ``f.c:12:P:tcase:test:0: Passed`` / ``:F:`` / ``:E:``.  A program that
    runs with CK_NORMAL names only its failures on stdout; ``CK_LOG_FILE_NAME=-`` (TEST_ENV) makes Check's log go to stdout, and that
    log has a line for every test in this format (Check 0.15.2: a named file would be overwritten by each test program)
  V CuTest (iniparser): the summary line of dots and ``F`` has one character per test in registration order, ``OK (N tests)`` /
    ``Runs: N Passes: P Fails: F`` ends it and ``N) name: ...`` names the failures.  The names of the passed tests come from the
    ``SUITE_ADD_TEST(suite, name)`` lines of the sources (``CUTEST_ROOTS``), accepted only when they number exactly N and put every
    failure's name at its position; otherwise nothing is emitted
  V PHP phpt (php-src ``make test``)  ``PASS|FAIL|SKIP|XFAIL|XLEAK|LEAK|BORK|WARN title [path.phpt]``, also behind the progress text
    ``TEST 12/20 [path.phpt]`` that run-tests.php glues to it  -> the path of the phpt file
  V CUnit basic                   ``Suite: s`` + ``Test: t ...passed|FAILED``  -> ``s/t``
  V Criterion (CRITERION_VERBOSITY_LEVEL=1) ``[PASS] suite::test: (0.00s)`` / ``[FAIL]`` (``[SKIP]``, ``[CRASH]`` D)
  V Boost.Test (BOOST_TEST_LOG_LEVEL=test_suite BOOST_TEST_COLOR_OUTPUT=no)  Entering/Leaving test case/suite,
    ``error: in "suite/case":``  -> ``suite/sub/case``
  V TAP (``ok 3 - d``, ``not ok 4 d``, ``# SKIP``, ``# TODO``; also Criterion/cmocka tap output)
  V ctest's own JUnit (ESC is written as the text ``[NON-XML-CHAR-0x1B]`` there; stripped like an ANSI escape)
  D Unity, munit, acutest, bvdberg ctest.h, pytest -rA / -v, python unittest -v, automake .trs/.log, DejaGnu .sum,
    meson testlog.json
  D Qt Test (``PASS   : Cls::fn()``)
  Catch2 and doctest print no per-case lines by default: ``--ctest-build`` re-runs their binaries (see below).

PostgreSQL and Redis routes: ``--pg-regress FILE`` (``/testbed/.swemera/pg_regress.out``, pg_regress stdout, both the PG >= 16 TAP layout
``ok 12 - name 123 ms`` / ``not ok 13 + name`` and the older ``test name ... ok`` / ``     name ... FAILED``) gives ``pg_regress::<test>``;
``--redis-tests FILE`` (``/testbed/.swemera/redis_tests.out``, the output of ``./runtest --clients 1``; ``[ok]``, ``[err]``, ``[skip]``,
``[ignore]``, ``[exception]``, ``[TIMEOUT]``) gives ``redis::<unit>::<test>``.  Timings are removed from the names.

Re-run (``--ctest-build BUILD_DIR``, CMake projects): a ctest test that gave no per-case lines (or whose output ctest cut off,
see below) is run once more when its command is one executable that (a) no other ctest test uses (those are per-case tests
from gtest_discover_tests / catch_discover_tests already) and (b) contains the marker strings of Catch2 (``Catch2``), doctest
(``[doctest]``) or, only for cut-off output, GoogleTest (``gtest_output``): the same command, working directory and
ENVIRONMENT as ``ctest --show-only=json-v1`` reports (never for a test that is DISABLED, requires fixtures, or that ctest
reported as disabled, not run or timed out, see ``_timed_out``: its ctest-level result stays), plus ``-r junit -o F`` (Catch2), ``-r=junit -o=F`` (doctest) or
``--gtest_output=xml:F`` (GoogleTest); the cases come from F.  Time cost: one more run of those binaries, sequential, each
under ctest's per-test timeout (``--rerun-timeout``, default 300 s, a TIMEOUT property wins).  A binary that crashes or times out
writes no F: it gives no cases (the verifier counts a listed test that is missing as failed) and its ``ctest::`` case keeps
the failure.  Catch2/doctest sections give ``case/section`` ids.

Test programs without a ctest test (``--ctest-build``, only when ctest registered no test at all: "No tests were found"): the
build tree is searched for executables that carry the marker strings of GoogleTest, Catch2, doctest, Boost.Test
(``BOOST_TEST_LOG_LEVEL``) or libcheck (``CK_VERBOSITY``) and that are not in an example / benchmark / tool / vendored directory
(assimp ``bin/unit``, mc-calib ``boost_tests_run``, libcsp ``csp_tests``, dd-trace-cpp ``test/tests``, strobealign
``test-strobealign``, tuning-library ``tuning-library-tests``: the programs their CIs run by hand).  Each runs once with the
framework's reporter (as in the re-run above; Boost.Test and libcheck through their verbose output), working directory = its target's
build-tree directory, under ``--rerun-timeout``; ids ``ctest::<program>`` (exit status) and ``<program>::<case>``.  A program of a
custom harness (no marker) is run only if it is named ``test*`` / ``*_test(s)`` and built in a test directory; it gets the
``ctest::<program>`` id by exit code only.  Test targets that are EXCLUDE_FROM_ALL (baresip ``test/retest``) are built first.

ctest cuts a passing test's output at 1024 bytes by default, in the middle of a line (a marker line follows).  Per-case
parsing of such an output is skipped altogether (the cut point depends on the bytes of the timings: ids would differ from run to run);
the adapters raise the limit (``--test-output-size-*`` and CTestCustom.cmake) so that this only happens for gigantic outputs.
"""
from __future__ import annotations

import argparse
import struct
import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

# One POSIX-sh line the adapters paste in front of their test commands (names verified in the images:
# Criterion 2.4 reads CRITERION_VERBOSITY_LEVEL, Boost.Test 1.7x/1.8x BOOST_TEST_LOG_LEVEL / BOOST_TEST_COLOR_OUTPUT
# (it colours even into a pipe), check CK_VERBOSITY via CK_ENV, check CK_LOG_FILE_NAME=- writes its log, one line per test, to stdout;
# known trade-off of that one (kept on purpose: the same in every step, duplicate ids merge, an explicit srunner_set_log still wins):
# a program whose stdout is compared with an expected text, such as check's own test_output.sh, fails in every step and loses its
# pass_to_pass;
# Open MPI / PRRTE refuse to run as root without the *_ALLOW_RUN_AS_ROOT pair).
TEST_ENV = "export GTEST_COLOR=no NO_COLOR=1 TERM=dumb PYTEST_ADDOPTS=-rA QT_QPA_PLATFORM=offscreen CK_VERBOSITY=verbose CK_LOG_FILE_NAME=- CRITERION_VERBOSITY_LEVEL=1 BOOST_TEST_LOG_LEVEL=test_suite BOOST_TEST_COLOR_OUTPUT=no OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 PRTE_ALLOW_RUN_AS_ROOT=1 PRTE_ALLOW_RUN_AS_ROOT_CONFIRM=1"

EMPTY_JUNIT = '<?xml version="1.0" encoding="UTF-8"?>\n<testsuites tests="0" failures="0"></testsuites>\n'

PASSED, FAILED, SKIPPED = "passed", "failed", "skipped"
_RANK = {FAILED: 3, PASSED: 2, SKIPPED: 1}
MAX_NAME = 300
MAX_LINE = 4000          # characters of a line that are looked at
_READ_CHUNK = 65536

_TRUNC = re.compile(r"removed since it exceeds the threshold")      # ctest: "[This part of the test output was removed since it exceeds the threshold of N bytes.]"
_ANSI = re.compile(r"(?:\x1b|\[NON-XML-CHAR-0x1B\])\[[0-9;?]*[ -/]*[@-~]")
_NONXML = re.compile(r"\[NON-XML-CHAR-0x[0-9A-Fa-f]+\]|\x1b")
_TIMING = re.compile(r"\s*\(\s*\d+(?:\.\d+)?\s*(?:ms|us|ns|s|sec|secs|seconds|m|min)\s*\)\s*$")
_WS = re.compile(r"\s+")
_BAD_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f]")


def warn(msg: str) -> None:
    print("ccjunit: " + msg, file=sys.stderr)


def strip_ansi(s: str) -> str:
    if "\x1b" in s or "NON-XML-CHAR" in s:
        s = _ANSI.sub("", s)
        s = _NONXML.sub("", s)
    return s


def clean_name(s: str) -> str:
    """ANSI escapes, trailing timing, repeated whitespace removed; capped at 300 characters."""
    s = strip_ansi(s)
    s = _WS.sub(" ", s).strip()
    while True:
        t = _TIMING.sub("", s)
        if t == s:
            break
        s = t
    return s[:MAX_NAME].strip()


class Results:
    """(classname, name) -> status, insertion ordered; duplicates merge (failed > passed > skipped)."""

    def __init__(self) -> None:
        self.d: dict[tuple[str, str], str] = {}

    def add(self, cls: str, name: str, status: str) -> None:
        cls, name = clean_name(cls), clean_name(name)
        if not name:
            return
        k = (cls, name)
        old = self.d.get(k)
        if old is None or _RANK[status] > _RANK[old]:
            self.d[k] = status

    def __len__(self) -> int:
        return len(self.d)


# ---------------------------------------------------------------------------------------------------------------------
# framework line parsers

_GT = re.compile(r"\[\s*(OK|FAILED|SKIPPED)\s*\]\s+(\S+)")
_GT_SUMMARY = re.compile(r"\[=+\]\s+\d+\s+\S.*\b(?:ran|run)\b")
_GT_START = re.compile(r"\[=+\]\s+Running\b|\[\s*RUN\s*\]")
_GT_STATUS = {"OK": PASSED, "FAILED": FAILED, "SKIPPED": SKIPPED}
_CRIT = re.compile(r"\[(PASS|FAIL|SKIP|CRASH|ABORT|TIMEOUT|ERROR)\]\s+(\S+?)(?::(?=\s|$)|\s|$)")
_CRIT_STATUS = {"PASS": PASSED, "FAIL": FAILED, "SKIP": SKIPPED, "CRASH": FAILED, "ABORT": FAILED,
                "TIMEOUT": FAILED, "ERROR": FAILED}
_UNITY = re.compile(r"^.+?:\d+:([A-Za-z_][\w.\-]*):(PASS|FAIL|IGNORE)\b")
_UNITY_STATUS = {"PASS": PASSED, "FAIL": FAILED, "IGNORE": SKIPPED}
_CHECK = re.compile(r"^.+?:\d+:([PFE]):([^:]*):([^:]+):-?\d+:")
_CHECK_STATUS = {"P": PASSED, "F": FAILED, "E": FAILED}
_CU_DOTS = re.compile(r"^[.F]+$")
_CU_FAIL = re.compile(r"^\d+\) (\S+?):")
_CU_OK = re.compile(r"^OK \((\d+) tests?\)$")
_CU_THERE = re.compile(r"^There (?:was|were) \d+ failures?:$")
_CU_BANG = "!!!FAILURES!!!"
_CU_RUNS = re.compile(r"^Runs: (\d+) Passes: \d+ Fails: \d+")
_SUITE_ADD = re.compile(r"SUITE_ADD_TEST\s*\(\s*\w+\s*,\s*(\w+)\s*\)")
_PHPT = re.compile(r"(?:^|\])(PASS|FAIL|SKIP|XFAIL|XLEAK|LEAK&FAIL|LEAK|BORK|WARN) (.+?) \[([^\]\s]+\.phpt)\]")
_PHPT_STATUS = {"PASS": PASSED, "XFAIL": PASSED, "XLEAK": PASSED, "WARN": PASSED, "FAIL": FAILED, "BORK": FAILED, "LEAK": FAILED, "LEAK&FAIL": FAILED,
                "SKIP": SKIPPED}
# where the sources of the code under test are in the env images: the build copy (a generated AllTests.c lives only there) and the checkout
CUTEST_ROOTS = ("/opt/swemera/src", "/testbed")
_CU_CACHE: dict = {}


def cutest_candidates(roots) -> list[list[str]]:
    """Possible registration orders of the CuTest cases under ``roots``: the ``SUITE_ADD_TEST(suite, name)`` names of each source file
    (in file order) and, as the last candidate, the names of all files in path order."""
    key = tuple(roots)
    if key in _CU_CACHE:
        return _CU_CACHE[key]
    out: list[list[str]] = []
    for root in roots:
        per_file: list[list[str]] = []
        for dp, dns, fns in os.walk(root):
            dns[:] = sorted(d for d in dns if d != ".git")
            for fn in sorted(fns):
                if not fn.endswith((".c", ".cc", ".cpp", ".cxx", ".h")):
                    continue
                names: list[str] = []
                try:
                    with open(os.path.join(dp, fn), "r", encoding="utf-8", errors="replace") as f:
                        for line in f:
                            if "SUITE_ADD_TEST" not in line:
                                continue
                            m = _SUITE_ADD.search(line)
                            if m and "//" not in line[:m.start()]:
                                names.append(m.group(1))
                except OSError:
                    continue
                if names:
                    per_file.append(names)
        out += per_file
        if len(per_file) > 1:
            out.append([n for names in per_file for n in names])
    _CU_CACHE[key] = out
    return out


def _cutest_names(dots: str, fails: list[str]) -> list[str] | None:
    """The test names for a CuTest result line (one character per test), or None when the sources do not give them unambiguously."""
    want = [i for i, c in enumerate(dots) if c == "F"]
    found = []
    for names in cutest_candidates(CUTEST_ROOTS):
        if len(names) != len(dots) or (names in found):
            continue
        if len(fails) == len(want) and all(names[i] == f for i, f in zip(want, fails)):
            found.append(names)
    return found[0] if len(found) == 1 else None
_BOOST_ENTER = re.compile(r'Entering test (suite|case) "([^"]+)"')
_BOOST_LEAVE = re.compile(r'Leaving test (suite|case) "([^"]+)"')
_BOOST_ERR = re.compile(r'(?:fatal )?error: in "([^"]+)"')
_BOOST_SKIP = re.compile(r'Test (?:case|suite) "([^"]+)" is skipped')
_TAP_NUM = re.compile(r"^(not ok|ok)\s+(\d+)(?:\s+-)?(?:\s+(.*))?$")
_TAP_DASH = re.compile(r"^(not ok|ok)\s+-(?:\s+(.*))?$")
_TAP_DIRECTIVE = re.compile(r"\s#\s*(SKIP|TODO)\b", re.I)
_MUNIT = re.compile(r"^\s*(/\S*)\s+\[\s*(OK|FAIL|SKIP|ERROR)\s*\]")
_MUNIT_STATUS = {"OK": PASSED, "FAIL": FAILED, "SKIP": SKIPPED, "ERROR": FAILED}
_ACUTEST = re.compile(r"^Test (.+?)\.\.\.\s*\[?\s*(OK|FAILED|SKIPPED)\s*\]?\s*$")
_CUNIT_SUITE = re.compile(r"^\s*Suite:\s*(.+?)\s*$")
_CUNIT_TEST = re.compile(r"^\s*Test:\s*(.+?)\s*\.\.\.\s*(passed|FAILED|skipped|inactive)\b")
_CUNIT_STATUS = {"passed": PASSED, "FAILED": FAILED, "skipped": SKIPPED, "inactive": SKIPPED}
_BVD = re.compile(r"^TEST\s+\d+/\d+\s+(\S+)\s+\[(OK|FAIL|SKIPPED)\]")
_BVD_STATUS = {"OK": PASSED, "FAIL": FAILED, "SKIPPED": SKIPPED}
_PYT_SUMMARY = re.compile(r"^(PASSED|FAILED|ERROR|XFAIL|XPASS|SKIPPED)\s+(\S+::\S.*?)(?:\s+-\s.*)?$")
_PYT_V = re.compile(r"^(\S+::\S.*?)\s+(PASSED|FAILED|ERROR|XFAIL|XPASS|SKIPPED)\b(?:\s+\[\s*\d+%\])?\s*$")
_PYT_XDIST = re.compile(r"^\[gw\d+\]\s+\[\s*\d+%\]\s+(PASSED|FAILED|ERROR|XFAIL|XPASS|SKIPPED)\s+(\S+::\S.*?)\s*$")
_PYT_STATUS = {"PASSED": PASSED, "FAILED": FAILED, "ERROR": FAILED, "XFAIL": SKIPPED, "XPASS": PASSED,
               "SKIPPED": SKIPPED}
_QT = re.compile(r"^(PASS|FAIL!|XFAIL|XPASS|SKIP|BPASS|BFAIL|BXPASS|BXFAIL)\s+:\s+(\S*::\w+)\((.*?)\)")
_QT_STATUS = {"PASS": PASSED, "FAIL!": FAILED, "XFAIL": PASSED, "XPASS": FAILED, "SKIP": SKIPPED, "BPASS": PASSED,
              "BFAIL": FAILED, "BXPASS": FAILED, "BXFAIL": PASSED}
_TAP_PLAN = re.compile(r"^(?:1\.\.(\d+)|TAP version \d+)")
_UNITTEST = re.compile(r"^(\w+) \(([\w.]+)\) \.\.\. (ok|FAIL|ERROR|skipped\b.*|expected failure|unexpected success)\s*$")


class TextParser:
    """Feeds on the lines of one program output / log and emits (case, status) through ``emit``."""

    def __init__(self, emit) -> None:
        self.emit = emit
        self.in_summary = False
        self.cunit_suite = ""
        self.suites: list[str] = []        # boost: open suites
        self.case: str | None = None       # boost: open case path
        self.case_failed = False
        self.case_name = ""
        # TAP results are held back until finish().  Every stream (a plan line, results, and a plan line at the end or the
        # start of the next one) is a segment with its own plan: [plan, [(number, desc, status), ...]]; plan None = no plan
        # line seen, -1 = "TAP version" seen, else N of "1..N".
        self.tap_segs: list[list] = [[None, []]]
        self.cu: list | None = None            # CuTest: [dots line, failure names, phase] while a result block is read
        self.cu_runs: list[tuple[str, list[str]]] = []

    # -- helpers
    def _tap(self, kind: str, num: str | None, desc: str | None) -> None:
        """TAP results are held back until finish(): only a text with a plan line ("1..N" or "TAP version") is a TAP stream (a
        program printing "ok 200 bytes written" is not), the number has to lie in 1..N, and a result without a description gets no
        id (a positional "#n" shifts when a test is inserted and collides between programs sharing one log)."""
        desc = desc or ""
        status = PASSED if kind == "ok" else FAILED
        m = _TAP_DIRECTIVE.search(" " + desc)
        if m:
            desc = (" " + desc)[:m.start()].strip()
            if m.group(1).upper() == "SKIP":
                status = SKIPPED
            else:                                   # TODO: a failure is expected
                status = PASSED
        desc = clean_name(desc)
        if desc.startswith("- "):
            desc = desc[2:].strip()
        if not desc or desc.isdigit():
            desc = None                             # no id, but the result still counts towards the stream's plan and numbering
        n = int(num) if num else 0
        seg = self.tap_segs[-1]
        if seg[0] == 0 or (n and seg[1] and 0 < seg[1][-1][0] >= n):    # after "1..0" (a skipped stream), or the numbering restarts: the next stream
            seg = [None, []]
            self.tap_segs.append(seg)
        seg[1].append((n, desc, status))

    def _cutest(self, line: str) -> bool:
        """The CuTest result block, in the order CuSuiteSummary / CuSuiteDetails print it: the dots line, then either ``OK (N tests)`` or
        ``There was|were N failure(s):``, the failures ``N) name: message`` (a message may continue on further lines), ``!!!FAILURES!!!``
        and ``Runs: N Passes: P Fails: F``.  The state is kept only while each line is the one that may follow: the first line that cannot
        belong to the block ends it (and is left to the other parsers), except inside the failure list, where a message may continue on any text and the
        block ends at its ``!!!FAILURES!!!`` line (the lines in between are passed on, not swallowed), so the dots line of another framework never holds on to later
        lines.  True when the line belongs to the block."""
        if _CU_DOTS.match(line):
            self.cu = [line, [], "dots"]
            return True
        if self.cu is None:
            return False
        phase = self.cu[2]
        if phase == "dots":
            if _CU_THERE.match(line):
                self.cu[2] = "list"
                return True
            m = _CU_OK.match(line)
            if m:
                if int(m.group(1)) == len(self.cu[0]):
                    self.cu_runs.append((self.cu[0], self.cu[1]))
                self.cu = None
                return True
        elif phase == "list":
            m = _CU_FAIL.match(line)
            if m:
                self.cu[1].append(m.group(1))
                return True
            if line == _CU_BANG:
                self.cu[2] = "runs"
                return True
            return False                                # the continuation of a failure message: the other parsers see it, the state stays
        elif phase == "runs":
            m = _CU_RUNS.match(line)
            if m:
                if int(m.group(1)) == len(self.cu[0]):
                    self.cu_runs.append((self.cu[0], self.cu[1]))
                self.cu = None
                return True
        self.cu = None
        return False

    def feed(self, line: str) -> None:
        if len(line) > MAX_LINE:
            line = line[:MAX_LINE]
        if "\x1b" in line or "NON-XML-CHAR" in line:
            line = strip_ansi(line)
        line = line.rstrip()
        if not line:
            return
        c0 = line[0]
        emit = self.emit
        if ".phpt]" in line:
            m = _PHPT.search(line)
            if m:
                emit(m.group(3), _PHPT_STATUS[m.group(1)])
                return
        if (c0 == "." or c0 == "F" or self.cu is not None) and self._cutest(line):
            return
        if c0 == "1" or c0 == "T":
            m = _TAP_PLAN.match(line)
            if m:
                n = int(m.group(1)) if m.group(1) else -1
                seg = self.tap_segs[-1]
                if not seg[1]:                              # the plan heads the stream
                    if seg[0] is None or n != -1:
                        seg[0] = n
                elif seg[0] == -1 and n > 0:
                    seg[0] = n                              # "TAP version" header, results, then the plan: its trailing plan
                elif seg[0] is None and n > 0 and n in (len(seg[1]), max(r[0] for r in seg[1])):
                    seg[0] = n                              # results without a plan, then a plan that counts exactly them: the trailing plan
                else:                                       # a plan after results that it does not describe: the next stream begins
                    self.tap_segs.append([n, []])
                return
        if c0 == "[":
            if self.in_summary:
                if _GT_START.match(line):
                    self.in_summary = False
            elif _GT_SUMMARY.match(line):
                self.in_summary = True
                return
            m = _GT.match(line)
            if m:
                if not self.in_summary:
                    name = m.group(2).rstrip(",")
                    if not name.isdigit():
                        emit(name, _GT_STATUS[m.group(1)])
                return
            m = _CRIT.match(line)
            if m:
                emit(m.group(2), _CRIT_STATUS[m.group(1)])
                return
            m = _PYT_XDIST.match(line) if line.startswith("[gw") else None
            if m:
                emit(m.group(2), _PYT_STATUS[m.group(1)])
            return
        if c0 == "o" or c0 == "n":
            if line.startswith("ok ") or line.startswith("not ok "):
                m = _TAP_NUM.match(line)
                if m:
                    self._tap(m.group(1), m.group(2), m.group(3))
                    return
                m = _TAP_DASH.match(line)
                if m:
                    self._tap(m.group(1), None, m.group(2))
                    return
        if ":" in line:
            if ":PASS" in line or ":FAIL" in line or ":IGNORE" in line:
                m = _UNITY.match(line)
                if m:
                    emit(m.group(1), _UNITY_STATUS[m.group(2)])
                    return
            if ":P:" in line or ":F:" in line or ":E:" in line:
                m = _CHECK.match(line)
                if m:
                    emit(m.group(3), _CHECK_STATUS[m.group(1)])
                    return
        if "test case" in line or "test suite" in line or "error: in" in line or "is skipped" in line:
            if self._boost(line):
                return
        if "Test:" in line or "Suite:" in line:
            m = _CUNIT_SUITE.match(line)
            if m:
                self.cunit_suite = m.group(1)
                return
            m = _CUNIT_TEST.match(line)
            if m:
                name = m.group(1)
                emit(f"{self.cunit_suite}/{name}" if self.cunit_suite else name, _CUNIT_STATUS[m.group(2)])
                return
        if "[ " in line or "OK" in line or "FAILED" in line or "SKIPPED" in line:
            if c0 == "T" and line.startswith("Test "):
                m = _ACUTEST.match(line)
                if m:
                    emit(m.group(1), _GT_STATUS[m.group(2)])
                    return
            if "[ OK" in line or "[ FAIL" in line or "[ SKIP" in line or "[ ERROR" in line:
                m = _MUNIT.match(line)
                if m:
                    emit(m.group(1), _MUNIT_STATUS[m.group(2)])
                    return
        if c0 in "PFXSB" and ":" in line:
            m = _QT.match(line)
            if m:
                emit(m.group(2) + ("(" + m.group(3) + ")" if m.group(3) else ""), _QT_STATUS[m.group(1)])
                return
        if c0 == "T" and line.startswith("TEST "):
            m = _BVD.match(line)
            if m:
                emit(m.group(1), _BVD_STATUS[m.group(2)])
                return
        if ("PASSED" in line or "FAILED" in line or "ERROR" in line or "SKIPPED" in line or "XFAIL" in line
                or "XPASS" in line) and "::" in line:
            m = _PYT_SUMMARY.match(line)
            if m:
                emit(m.group(2).strip(), _PYT_STATUS[m.group(1)])
                return
            m = _PYT_V.match(line)
            if m:
                emit(m.group(1).strip(), _PYT_STATUS[m.group(2)])
                return
        if " ... " in line:
            m = _UNITTEST.match(line)
            if m:
                test, path, res = m.groups()
                name = path if path.endswith("." + test) else f"{path}.{test}"
                if res == "ok" or res == "expected failure":
                    st = PASSED
                elif res.startswith("skipped"):
                    st = SKIPPED
                else:
                    st = FAILED
                emit(name, st)

    def _boost(self, line: str) -> bool:
        m = _BOOST_ENTER.search(line)
        if m:
            if m.group(1) == "suite":
                self.suites.append(m.group(2))
            else:
                self.case_name = m.group(2)
                self.case = "/".join(self.suites + [m.group(2)])
                self.case_failed = False
            return True
        m = _BOOST_LEAVE.search(line)
        if m:
            if m.group(1) == "suite":
                if m.group(2) in self.suites:
                    while self.suites and self.suites.pop() != m.group(2):
                        pass
            elif self.case is not None and m.group(2) == self.case_name:
                self.emit(self.case, FAILED if self.case_failed else PASSED)
                self.case = None
            return True
        m = _BOOST_ERR.search(line)
        if m:
            if self.case is not None:
                self.case_failed = True
            else:
                self.emit(m.group(1), FAILED)
            return True
        m = _BOOST_SKIP.search(line)
        if m:
            self.emit("/".join(self.suites + [m.group(1)]), SKIPPED)
            return True
        return False

    def finish(self) -> None:
        for plan, results in self.tap_segs:
            if plan is None:
                continue
            for num, desc, status in results:
                if desc is not None and (plan < 0 or num == 0 or 1 <= num <= plan):
                    self.emit(desc, status)
        self.tap_segs = [[None, []]]
        for dots, fails in self.cu_runs:
            names = _cutest_names(dots, fails)
            if names:
                for name, c in zip(names, dots):
                    self.emit(name, FAILED if c == "F" else PASSED)
        self.cu_runs = []
        if self.case is not None and self.case_failed:     # the program died inside a failed case
            self.emit(self.case, FAILED)
        self.case = None


def parse_text(text: str, emit) -> None:
    p = TextParser(emit)
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        p.feed(line)
    p.finish()


def parse_file(path: str, emit) -> None:
    """Line-by-line over a (possibly huge, possibly binary) file."""
    p = TextParser(emit)
    with open(path, "r", encoding="utf-8", errors="replace", newline=None) as f:
        while True:
            line = f.readline(_READ_CHUNK)
            if not line:
                break
            p.feed(line)
    p.finish()


# ---------------------------------------------------------------------------------------------------------------------
# sources

def _level2(res: Results, program: str, text: str) -> tuple[int, bool]:
    """Cases found in the output of one program -> (number of cases, output was cut off by ctest).  A cut-off output is not
    parsed at all (see the module docstring)."""
    pname = clean_name(program)
    if _TRUNC.search(text):
        return 0, True
    n = 0

    def emit(case: str, status: str) -> None:
        nonlocal n
        if clean_name(case) != pname:
            res.add(pname, case, status)
            n += 1

    parse_text(text, emit)
    return n, False


def _tag(el) -> str:
    t = el.tag
    return t.rsplit("}", 1)[-1] if isinstance(t, str) else ""


_CT_TESTING = re.compile(r"^\d+/\d+ Testing: (.*)$")
_CT_NOEXE = "Unable to find executable"       # the message ctest puts on a test whose program does not exist (verified with 3.22.1 and 3.25.1)


def _ctest_dirs(build_dir: str, names: list[str]) -> list[str] | None:
    """The working directory of each test of a ctest run, in the order of ``names`` (the junit report's order = the order ctest ran them).
    Source 1: ``Testing/Temporary/LastTest.log`` of the same run (``N/M Testing: <name>`` then ``Directory: <dir>``); used only when its
    test names are exactly ``names`` in order.  Source 2: ``ctest --show-only=json-v1`` (the WORKING_DIRECTORY property, index order),
    used only when it lists the same names (any order; a name's n-th report entry is its n-th registered test)."""
    try:
        with open(os.path.join(build_dir, "Testing", "Temporary", "LastTest.log"), "rb") as f:
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        lines = []
    seq: list[tuple[str, str | None]] = []
    for ln in lines:
        m = _CT_TESTING.match(ln)
        if m:
            seq.append((m.group(1).strip(), None))
        elif seq and seq[-1][1] is None and ln.startswith("Directory: "):
            seq[-1] = (seq[-1][0], ln[len("Directory: "):].strip())
    if [n for n, _ in seq] == [n.strip() for n in names] and all(d for _, d in seq):
        return [d for _, d in seq]       # type: ignore[misc]
    tests = ctest_tests(build_dir)
    by: dict[str, list[str]] = {}
    for t in tests:
        wd = _props(t).get("WORKING_DIRECTORY")
        by.setdefault(t["name"].strip(), []).append(wd if isinstance(wd, str) else "")
    want: dict[str, int] = {}
    for n in names:
        want[n.strip()] = want.get(n.strip(), 0) + 1
    if not tests or any(len(by.get(n, [])) != c or not all(by[n]) for n, c in want.items()):
        return None
    used: dict[str, int] = {}
    out = []
    for n in names:
        n = n.strip()
        out.append(by[n][used.get(n, 0)])
        used[n] = used.get(n, 0) + 1
    return out


def _dup_labels(names: list[str], dirs: list[str], build_dir: str) -> list[str | None]:
    """``<name> [<working directory relative to the build directory>]`` for the entries whose name occurs more than once (None for the
    others).  The label depends on where the test runs, not on its position, so it is the same in the before, after and gold runs of a task."""
    count: dict[str, int] = {}
    for n in names:
        count[n] = count.get(n, 0) + 1
    seen: dict[str, int] = {}
    out: list[str | None] = []
    for n, d in zip(names, dirs):
        if count[n] < 2:
            out.append(None)
            continue
        try:
            rel = os.path.relpath(d, build_dir)
        except ValueError:
            rel = d
        rel = rel.replace(os.sep, "/")
        if rel.startswith(".."):
            rel = d
        lab = "%s [%s]" % (n, rel)
        seen[lab] = seen.get(lab, 0) + 1
        out.append(lab if seen[lab] == 1 else "%s [%s #%d]" % (n, rel, seen[lab]))
    return out


def read_ctest(path: str, res: Results, info: dict | None = None, build_dir: str | None = None) -> None:
    """``info`` (optional) collects, per ctest test name, (cases found in its output, output cut off by ctest, why ctest did not
    run it to completion: "", "disabled" or "notrun"; the junit ``time`` in seconds, for ``_timed_out``).

    Tests that share a name (ctest allows it in different directories) merge into the plain name as always (failed > passed > skipped), and
    each also gets ``<name> [<working directory>]`` (needs ``build_dir``: its LastTest.log or ctest's JSON listing), so one of them cannot
    hide the other.  A test whose program does not exist (``Unable to find executable``: its target did not build) is a failure, a
    disabled one or one with missing required files stays skipped."""
    try:
        f = open(path, "rb")
    except OSError as e:
        warn(f"--ctest {path}: {e}")
        return
    labels: list[str | None] = []
    if build_dir:
        names = []
        try:
            with open(path, "rb") as f0:
                for _ev, el in ET.iterparse(f0, events=("end",)):
                    if _tag(el) == "testcase":
                        names.append(el.get("name") or "")
                        el.clear()
        except (ET.ParseError, ValueError, OSError):
            names = []
        if len(set(names)) < len(names):
            dirs = _ctest_dirs(build_dir, names)
            if dirs is None:
                warn(f"ctest tests with the same name, no working directories to tell them apart: {sorted({n for n in names if names.count(n) > 1})[:5]}")
            else:
                labels = _dup_labels([n.strip() for n in names], dirs, build_dir)
    n = 0
    with f:
        try:
            for _ev, el in ET.iterparse(f, events=("end",)):
                if _tag(el) != "testcase":
                    continue
                name = el.get("name") or ""
                kids = [_tag(c) for c in el]
                st = el.get("status") or ""
                if st == "run":
                    status = PASSED
                elif st == "fail":
                    status = FAILED
                elif st in ("disabled", "notrun"):
                    status = SKIPPED
                    if st == "notrun" and any(_tag(c) == "skipped" and (c.get("message") or "").startswith(_CT_NOEXE) for c in el):
                        status = FAILED
                elif "skipped" in kids:
                    status = SKIPPED
                else:
                    status = PASSED
                if "failure" in kids or "error" in kids:
                    status = FAILED
                res.add("ctest", name, status)
                if n < len(labels) and labels[n]:
                    res.add("ctest", labels[n], status)
                n += 1
                if info is not None:
                    why = "disabled" if st == "disabled" else "notrun" if st == "notrun" else ""
                    try:
                        secs = float(el.get("time") or 0)
                    except ValueError:
                        secs = 0.0
                    info[name] = (0, False, why, secs)
                for c in el:
                    if _tag(c) == "system-out" and c.text:
                        k, cut = _level2(res, name, c.text)
                        if info is not None:
                            info[name] = (k, cut) + tuple(info[name][2:] if name in info else ("", 0.0))
                        if cut:
                            warn(f"ctest test {name}: output cut off by ctest, no per-case ids from it")
                el.clear()
        except (ET.ParseError, ValueError, OSError) as e:
            warn(f"--ctest {path}: {e} (kept {n} complete testcases)")


# ---------------------------------------------------------------------------------------------------------------------
# re-run of ctest programs whose frameworks print no case names (Catch2, doctest) or whose output ctest cut off

_FW_MARKERS = (("doctest", (b"[doctest]",)), ("catch", (b"Catch2",)), ("gtest", (b"gtest_output", b"libgtest")))
_ELF = b"\x7fELF"
DEFAULT_RERUN_TIMEOUT = 300            # same as the adapters' `ctest --timeout 300`; a TIMEOUT test property wins
_SCAN_CHUNK = 1 << 22


def _elf_scan_ranges(f) -> list[tuple[int, int]] | None:
    """(offset, size) of the sections of a 64-bit little-endian ELF file that can hold the marker strings: ``.rodata*`` (string literals)
    and ``.dynstr`` (DT_NEEDED names).  None when the section table cannot be read (not a real ELF file): the caller scans the file."""
    try:
        f.seek(0)
        h = f.read(64)
        if len(h) < 64 or h[4] != 2 or h[5] != 1:
            return None
        shoff, shentsize, shnum, shstrndx = struct.unpack_from("<Q", h, 40)[0], *struct.unpack_from("<HHH", h, 58)
        if not shoff or shentsize < 64 or not shnum or shstrndx >= shnum:
            return None
        f.seek(shoff)
        raw = f.read(shentsize * shnum)
        if len(raw) < shentsize * shnum:
            return None
        sec = [struct.unpack_from("<IIQQQQ", raw, k * shentsize) for k in range(shnum)]     # name, type, flags, addr, offset, size
        nm = sec[shstrndx]
        f.seek(nm[4])
        names = f.read(nm[5])
        out = []
        for name, typ, _fl, _ad, off, size in sec:
            if typ == 8:                                                                   # SHT_NOBITS
                continue
            n = names[name:names.find(b"\0", name)]
            if n.startswith(b".rodata") or n == b".dynstr":
                out.append((off, size))
        return out
    except (OSError, struct.error):
        return None


def detect_framework(path: str, markers=_FW_MARKERS) -> str | None:
    """The first framework of ``markers`` (default ``doctest`` / ``catch`` / ``gtest``) whose marker strings are in ``path``, an ELF
    executable (statically linked: ``[doctest]``, ``Catch2``, ``gtest_output``; GoogleTest as a shared library: ``libgtest`` in DT_NEEDED).
    Only the sections that hold string literals are read (the whole file when its section table is unreadable), and the read stops as
    soon as the framework that ranks first is found."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != _ELF:
                return None
            ranges = _elf_scan_ranges(f) or [(0, os.fstat(f.fileno()).st_size)]
            found: set[str] = set()
            top = markers[0][0]
            for off, size in ranges:
                tail = b""
                f.seek(off)
                while size > 0:
                    chunk = f.read(min(_SCAN_CHUNK, size))
                    if not chunk:
                        break
                    size -= len(chunk)
                    buf = tail + chunk
                    for fw, marks in markers:
                        if fw not in found and any(m in buf for m in marks):
                            found.add(fw)
                    tail = buf[-32:]
                    if top in found:
                        break
                if top in found:
                    break
    except OSError:
        return None
    for fw, _ in markers:
        if fw in found:
            return fw
    return None


def ctest_tests(build_dir: str) -> list[dict]:
    """``ctest --show-only=json-v1`` of a build directory ([] when ctest says nothing usable)."""
    try:
        p = subprocess.run(["ctest", "--show-only=json-v1"], cwd=build_dir, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120)
        d = json.loads(p.stdout.decode("utf-8", "replace"))
        t = d.get("tests", [])
        return [x for x in t if isinstance(x, dict) and isinstance(x.get("name"), str)] if isinstance(t, list) else []
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        warn(f"--ctest-build {build_dir}: ctest --show-only=json-v1: {e}")
        return []


def _props(test: dict) -> dict:
    out = {}
    for pr in test.get("properties", []) or []:
        if isinstance(pr, dict) and isinstance(pr.get("name"), str):
            out[pr["name"]] = pr.get("value")
    return out


# arguments that make the added reporter flags meaningless or conflicting: such a test is left alone
_REPORTER_ARGS = {
    "catch": ("-r", "--reporter", "-o", "--out", "-l", "--list", "-?", "-h", "--help", "--version", "-#"),
    "doctest": ("-r", "--reporters", "-o", "--out", "-ltc", "-lts", "-lr", "--list", "-h", "--help", "-v", "--version", "-c",
                "--count", "-d", "--duration"),
    "gtest": ("--gtest_output", "--gtest_list_tests", "--help", "-h", "--gtest_help"),
}


def _conflicting(fw: str, args: list[str]) -> bool:
    for a in args:
        for pref in _REPORTER_ARGS[fw]:
            if a == pref or (a.startswith(pref) and len(a) > len(pref) and (a[len(pref)] in "=:" or pref.startswith("--"))):
                return True
    return False


def _junit_cases(path: str, classes: bool = False) -> list[tuple[str, str]]:
    """(name, status) of the ``<testcase>`` elements of a JUnit-style report (Catch2, doctest, GoogleTest xml)."""
    out = []
    tree = ET.parse(path)
    for el in tree.getroot().iter():
        if _tag(el) != "testcase":
            continue
        name = el.get("name") or ""
        if classes and el.get("classname"):
            name = el.get("classname") + "." + name
        kids = [_tag(c) for c in el]
        if "failure" in kids or "error" in kids:
            st = FAILED
        elif "skipped" in kids or el.get("status") in ("notrun", "disabled", "skipped") or el.get("result") in ("skipped", "suppressed"):
            st = SKIPPED
        else:
            st = PASSED
        out.append((name, st))
    return out


def rerun_cases(test: dict, fw: str, build_dir: str, timeout: int) -> list[tuple[str, str]] | None:
    """Runs one ctest test once more with the framework's JUnit/XML reporter -> its (case, status) list; None when it could not run."""
    cmd = [str(x) for x in test.get("command") or []]
    pr = _props(test)
    env = dict(os.environ)
    for kv in pr.get("ENVIRONMENT") or []:
        if isinstance(kv, str) and "=" in kv:
            k, v = kv.split("=", 1)
            env[k] = v
    cwd = pr.get("WORKING_DIRECTORY") if isinstance(pr.get("WORKING_DIRECTORY"), str) else build_dir
    if not os.path.isdir(cwd):
        cwd = build_dir
    try:
        tmo = int(float(pr["TIMEOUT"])) if pr.get("TIMEOUT") not in (None, "", 0, "0") else timeout
    except (ValueError, TypeError):
        tmo = timeout
    with tempfile.TemporaryDirectory(prefix="ccjunit-") as td:
        out = os.path.join(td, "report.xml")
        if fw == "catch":
            cmd += ["-r", "junit", "-o", out]
        elif fw == "doctest":
            cmd += ["-r=junit", "-o=" + out]
        else:
            cmd += ["--gtest_output=xml:" + out]
        try:
            p = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError as e:
            warn(f"re-run {test['name']}: {e}")
            return None
        try:
            p.wait(timeout=tmo)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, 9)
            except OSError:
                pass
            p.wait()
            warn(f"re-run {test['name']}: timeout after {tmo} s, no per-case ids")
            return None
        if not os.path.isfile(out):
            warn(f"re-run {test['name']}: exit {p.returncode} and no report (crash?), no per-case ids")
            return None
        try:
            return _junit_cases(out, classes=(fw == "gtest"))
        except (ET.ParseError, OSError) as e:
            warn(f"re-run {test['name']}: report unreadable: {e}")
            return None


def _truthy(v) -> bool:
    """CMake boolean as json-v1 gives it (true, "ON", "TRUE", "1", ...); other strings are false."""
    if isinstance(v, str):
        v = v.strip().upper()
        return v in ("ON", "YES", "TRUE", "Y") or (v.lstrip("-").isdigit() and int(v) != 0)
    return bool(v)


# ctest writes a timeout as an ordinary failure (``status="fail"``, ``<failure message=""/>``, no text; checked with cmake 3.22.1 and
# 3.25.1), but the test's ``time`` is its limit plus the kill latency, which no failing test that ran to its end can reach.  The
# junit prints ``time`` with %g (6 significant digits): half a unit of the last digit is 5e-6 of the value.
_TIME_ROUNDING = 5e-6


def _timed_out(test: dict, status: str | None, secs: float, default: float) -> bool:
    """True when ctest killed the test at its limit: the TIMEOUT property (0 = none) of ``--show-only=json-v1``, else ``default``
    (the adapters' ``ctest --timeout``)."""
    if status != FAILED:
        return False
    pr = _props(test)
    try:
        lim = float(pr["TIMEOUT"]) if pr.get("TIMEOUT") not in (None, "") else float(default)
    except (ValueError, TypeError):
        lim = float(default)
    return lim > 0 and secs >= lim * (1 - _TIME_ROUNDING)


def rerun_missing(res: Results, build_dir: str, info: dict, timeout: int = DEFAULT_RERUN_TIMEOUT) -> int:
    """Per-case ids for the ctest tests without any.  Returns the number of cases added."""
    tests = ctest_tests(build_dir)
    if not tests:
        return 0
    exe_count: dict[str, int] = {}
    for t in tests:
        c = t.get("command") or []
        if c:
            exe_count[str(c[0])] = exe_count.get(str(c[0]), 0) + 1
    added = 0
    ran = 0
    for t in tests:                                             # ctest's own order (deterministic)
        name = t["name"]
        iv = tuple(info.get(name, (0, False)))
        iv += ("", 0.0)[len(iv) - 2:]                            # entries from older callers may lack the last two fields
        k, cut, why, secs = iv[0], iv[1], iv[2], iv[3]
        if k > 0 and not cut:
            continue
        pr = _props(t)
        if why or _truthy(pr.get("DISABLED")) or pr.get("FIXTURES_REQUIRED") or _timed_out(t, res.d.get(("ctest", clean_name(name))), secs, timeout):
            continue                                            # disabled / not run / timed out in ctest, or needs fixture tests: no second run
        cmd = t.get("command") or []
        if not cmd or exe_count.get(str(cmd[0]), 0) != 1:
            continue                                            # one executable behind many ctest tests: already per-case tests
        exe = str(cmd[0])
        if not os.path.isabs(exe):
            exe = os.path.join(build_dir, exe)
        fw = detect_framework(exe)
        if fw is None or (fw == "gtest" and not cut):
            continue
        if _conflicting(fw, [str(a) for a in cmd[1:]]):
            warn(f"re-run {name}: the command line sets a reporter/listing flag, left alone")
            continue
        cases = rerun_cases(dict(t, command=[exe] + [str(a) for a in cmd[1:]]), fw, build_dir, timeout)
        ran += 1
        if cases is None:
            continue
        pname = clean_name(name)
        for case, st in cases:
            if clean_name(case) != pname:
                res.add(pname, case, st)
                added += 1
    if ran:
        warn(f"re-ran {ran} ctest programs, {added} cases")
    return added


# ---------------------------------------------------------------------------------------------------------------------
# test programs that ctest does not know ("No tests were found")
#
# Some projects build their test executable without add_test (assimp bin/unit, mc-calib boost_tests_run, libcsp csp_tests, dd-trace-cpp
# test/tests, strobealign test-strobealign, tuning-library-tests); their CI runs the program itself.  When ctest registered no test
# at all, the programs of the build tree that carry a test framework are run the way the CI does, with the re-run machinery above.

_ORPHAN_MARKERS = _FW_MARKERS + (
    ("boost", (b"BOOST_TEST_LOG_LEVEL", b"libboost_unit_test_framework")),
    ("check", (b"CK_VERBOSITY", b"libcheck.so")),
)
# directory names of a build tree (and of the source directory that a target's CMakeFiles/<t>.dir mirrors) that hold test programs
_TEST_DIRS = frozenset({"test", "tests", "unittest", "unittests", "unit_test", "unit_tests", "testsuite"})
# never a test of the project itself: examples, benchmarks, tools, vendored or fetched code, CMake's own directories
_NOT_TEST_DIRS = frozenset({"example", "examples", "sample", "samples", "demo", "demos", "bench", "benchs", "benchmark", "benchmarks",
                            "tool", "tools", "doc", "docs", "_deps", "third_party", "thirdparty", "3rdparty", "external", "extern",
                            "vendor", "cmakefiles", "testing", "install", "_cpack_packages"})
_TEST_NAME = re.compile(r"^(?:test|tests|unittest|unittests)(?:[_-].*)?$|^.*[_-](?:test|tests|unittest|unittests)$", re.I)


def _dir_parts(rel: str) -> list[str]:
    return [p.lower() for p in rel.replace("\\", "/").split("/") if p and p != "."]


def _scan_build_tree(build_dir: str) -> tuple[list[str], dict[str, set[str]]]:
    """(relative paths of the executable ELF files, target name -> directories (relative to the build directory) that hold its
    ``CMakeFiles/<target>.dir``: the build-tree mirror of the directory that defines the target)."""
    exes: list[str] = []
    mirror: dict[str, set[str]] = {}
    for root, dirs, files in os.walk(build_dir):
        rel = os.path.relpath(root, build_dir)
        rel = "" if rel == "." else rel
        if os.path.basename(root) == "CMakeFiles":
            for d in dirs:
                if d.endswith(".dir"):
                    mirror.setdefault(d[:-4], set()).add(os.path.dirname(rel))
            dirs[:] = []
            continue
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d.lower() not in ("_deps", "testing"))
        for f in sorted(files):
            full = os.path.join(root, f)
            if ".so" in f or f.endswith((".a", ".o", ".dylib")) or os.path.islink(full):
                continue
            try:
                if not os.stat(full).st_mode & 0o111:
                    continue
                with open(full, "rb") as fh:
                    if fh.read(4) != _ELF:
                        continue
            except OSError:
                continue
            exes.append(os.path.join(rel, f) if rel else f)
    return exes, mirror


def orphan_programs(build_dir: str) -> list[tuple[str, str | None, str]]:
    """The test programs of a build tree: [(relative path, framework or None for a custom harness, working directory)], sorted.
    A program with a framework's marker strings counts unless it sits in an example / benchmark / tool / vendored directory.  A
    program without one counts only when its name says it is a test (``test*``, ``*_test``, ``*_tests``) and it is built in a test
    directory (by its path or by the source directory its ``CMakeFiles/<name>.dir`` mirrors).  The working directory is the one
    ``add_test`` would use: the target's build-tree directory."""
    exes, mirror = _scan_build_tree(build_dir)
    out = []
    for rel in sorted(exes):
        name = os.path.basename(rel)
        homes = [os.path.dirname(rel)] + sorted(mirror.get(name, ()))
        parts = [p for h in homes for p in _dir_parts(h)]
        if any(p in _NOT_TEST_DIRS for p in parts) or name.lower() in ("a.out",):
            continue
        fw = detect_framework(os.path.join(build_dir, rel), _ORPHAN_MARKERS)
        if fw is None and not (_TEST_NAME.match(name) and any(p in _TEST_DIRS for p in parts)):
            continue
        cwd = os.path.join(build_dir, sorted(mirror[name])[0]) if mirror.get(name) else os.path.dirname(os.path.join(build_dir, rel))
        out.append((rel, fw, cwd if os.path.isdir(cwd) else build_dir))
    return out


DEFAULT_BUILD_JOBS = 2                 # the adapters' build is `cmake --build <dir> -j2` (langs.py)


def _ninja_executables(build_dir: str) -> list[str] | None:
    """Output paths (relative to the build directory) of all executable targets of the build graph (``ninja -t targets all``), built or
    not; None when there is no Ninja build."""
    if not os.path.isfile(os.path.join(build_dir, "build.ninja")):
        return None
    try:
        p = subprocess.run(["ninja", "-C", build_dir, "-t", "targets", "all"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as e:
        warn(f"ninja -t targets: {e}")
        return None
    out = []
    for line in p.stdout.decode("utf-8", "replace").splitlines():
        path, _, rule = line.partition(": ")
        if "EXECUTABLE_LINKER" in rule:
            out.append(path)
    return out


def _is_test_dir_path(path: str) -> bool:
    parts = _dir_parts(os.path.dirname(path))
    return not any(x in _NOT_TEST_DIRS for x in parts) and any(x in _TEST_DIRS for x in parts)


def build_test_targets(build_dir: str, graph: list[str] | None, jobs: int = DEFAULT_BUILD_JOBS) -> int:
    """Brings the executable targets of the build graph that sit in a test directory up to date, one ``ninja -j<jobs>`` call each: a
    target that the default build skips (``add_subdirectory(test EXCLUDE_FROM_ALL)``: baresip re-1203, whose CI builds ``-t retest``)
    is built, and a built one is rebuilt when its sources changed (the E2E steps of one task share the build directory, and a binary
    of an earlier step must not be run for the next step's code).  Ninja decides what is up to date.  A failed build deletes the target's
    output so that no stale program runs.  No time limit of its own: the build is part of the step, which the eval timeout bounds.
    Returns the number of targets that are up to date afterwards."""
    ok = 0
    for path in graph or []:
        if not _is_test_dir_path(path):
            continue
        try:
            q = subprocess.run(["ninja", "-C", build_dir, "-j%d" % jobs, path], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
            rc = q.returncode
        except OSError as e:
            warn(f"building the test target {path}: {e}")
            rc = 1
        if rc == 0:
            ok += 1
            continue
        warn(f"building the test target {path}: exit {rc}")
        try:
            os.unlink(os.path.join(build_dir, path))
        except OSError:
            pass
    return ok


def _run_text_program(exe: str, cwd: str, timeout: int) -> tuple[str, list[tuple[str, str]]]:
    """Runs a program once with the frameworks' verbose-output variables (TEST_ENV) -> (level-1 status, (case, status) list of its
    output).  A timeout is a failure without cases (a cut-off output would give ids that depend on the speed)."""
    env = dict(os.environ)
    for kv in TEST_ENV[len("export "):].split():
        k, _, v = kv.partition("=")
        env[k] = v
    cases: list[tuple[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="ccjunit-") as td:
        out = os.path.join(td, "out.txt")
        try:
            with open(out, "wb") as fo:
                p = subprocess.Popen([exe], cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=fo, stderr=subprocess.STDOUT,
                                     start_new_session=True)
                try:
                    rc = p.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(p.pid, 9)
                    except OSError:
                        pass
                    p.wait()
                    warn(f"run {exe}: timeout after {timeout} s, no per-case ids")
                    return FAILED, []
        except OSError as e:
            warn(f"run {exe}: {e}")
            return FAILED, []
        parse_file(out, lambda c, s: cases.append((c, s)))
    return (PASSED if rc == 0 else FAILED), cases


def run_orphans(res: Results, build_dir: str, timeout: int = DEFAULT_RERUN_TIMEOUT, jobs: int = DEFAULT_BUILD_JOBS) -> int:
    """Test programs without a ctest test (see above) -> ``ctest::<program>`` (pass / fail of the program) and ``<program>::<case>``
    for the cases of its own report.  Returns the number of programs run.  The program name is its file name, the relative path
    when two programs share one; "share" is judged on the build graph (every executable target outside the example / tool / vendored
    directories, built or not) plus the programs found, so the id of a program does not depend on which of them happened to build."""
    graph = _ninja_executables(build_dir)
    build_test_targets(build_dir, graph, jobs)
    progs = orphan_programs(build_dir)
    known = {r for r in (graph or []) if not any(x in _NOT_TEST_DIRS for x in _dir_parts(os.path.dirname(r)))}
    known |= {r for r, _, _ in progs}
    count: dict[str, int] = {}
    for r in known:
        count[os.path.basename(r)] = count.get(os.path.basename(r), 0) + 1
    names = [os.path.basename(r) for r, _, _ in progs]
    ran = added = 0
    for (rel, fw, cwd), name in zip(progs, names):
        exe = os.path.join(build_dir, rel)
        pname = clean_name(name if count.get(name, 0) <= 1 else rel)
        if fw in ("catch", "doctest", "gtest"):
            cases = rerun_cases({"name": pname, "command": [exe], "properties": [{"name": "WORKING_DIRECTORY", "value": cwd}]},
                                fw, build_dir, timeout)
            st = FAILED if cases is None or any(s == FAILED for _, s in cases) else PASSED
        else:
            st, cases = _run_text_program(exe, cwd, timeout)
            if fw is None:
                cases = []                      # a custom harness (its own asserts): the program-level result only
        ran += 1
        res.add("ctest", pname, st)
        for case, cst in cases or []:
            if clean_name(case) != pname:
                res.add(pname, case, cst)
                added += 1
    if ran:
        warn(f"ran {ran} test programs without a ctest test, {added} cases")
    return ran


# ---------------------------------------------------------------------------------------------------------------------
# raw runner output of the PostgreSQL (pg_regress) and Redis (Tcl framework) routes: the adapters write it to fixed files

PG_REGRESS_OUT = "/testbed/.swemera/pg_regress.out"
REDIS_TESTS_OUT = "/testbed/.swemera/redis_tests.out"

_PG_TAP = re.compile(r"^(not )?ok\s+\d+\s+[-+]\s+(.+?)\s*$")                               # PG >= 16:  ok 12         - name   123 ms
_PG_OLD = re.compile(r"^(?:test\s+|\s{4,})(\S+)\s+\.\.\.\s*(.*?)\s*$")                      # PG <= 15:  test name ... ok  123 ms  /      name ... FAILED
_PG_TIMING = re.compile(r"\s+\d+(?:\.\d+)?\s*ms\b")
_PG_IGNORED = re.compile(r"\(ignored\)|\bfailed \(ignored\)", re.I)


def _pg_status(rest: str) -> str | None:
    """Status of the text after the test name (timings stripped): ok / FAILED [(why)] / failed (ignored) / skipped."""
    low = rest.lower()
    if _PG_IGNORED.search(rest):
        return SKIPPED                          # a failure that pg_regress itself ignores: neither passed nor failed
    if low.startswith("ok"):
        return PASSED
    if low.startswith("failed"):
        return FAILED
    if low.startswith("skipped"):
        return SKIPPED
    return None


def parse_pg_regress(lines, emit) -> None:
    """pg_regress stdout -> emit(test name, status).  Both layouts: ``ok 12 - name 123 ms`` / ``not ok 13 + name`` (PG >= 16, ``+``
    marks a member of a parallel group) and ``test name ... ok 123 ms`` / ``     name ... FAILED`` (<= 15).  Timings are removed from
    the name.  A last ``test name ...`` line without a result is a run that was killed in that test (timeout): failed."""
    pending: str | None = None
    for raw in lines:
        line = strip_ansi(raw.rstrip("\r\n"))[:MAX_LINE]
        m = _PG_TAP.match(line)
        if m:
            body = _PG_TIMING.sub("", m.group(2))
            ign = bool(_PG_IGNORED.search(body))
            name = _PG_IGNORED.sub("", body).strip()
            if name:
                emit(name, SKIPPED if ign else (FAILED if m.group(1) else PASSED))
            pending = None
            continue
        m = _PG_OLD.match(line)
        if m:
            rest = _PG_TIMING.sub("", m.group(2)).strip()
            if not rest:
                pending = m.group(1) if line.startswith("test") else None
                continue
            st = _pg_status(rest)
            if st is not None:
                emit(m.group(1), st)
                pending = None
    if pending:
        emit(pending, FAILED)


def read_pg_regress(path: str, res: Results) -> None:
    n = 0

    def emit(name: str, status: str) -> None:
        nonlocal n
        res.add("pg_regress", name, status)
        n += 1

    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            parse_pg_regress(iter(lambda: f.readline(_READ_CHUNK), ""), emit)
    except OSError as e:
        warn(f"--pg-regress {path}: {e}")


_RD_LINE = re.compile(r"^\[(ok|err|skip|ignore|exception|TIMEOUT)\]:\s*(.*?)\s*$")
_RD_TESTING = re.compile(r"^Testing\s+(\S.*?)\s*$")
_RD_ERR_FILE = re.compile(r"^(.*\S)\s+in\s+(\S+\.tcl)$")
_RD_LEAK = re.compile(r"^Detected a memory leak in test '(.*?)'")
_RD_TIMING = re.compile(r"\s*\(\d+ ms\)$")
_RD_STATUS = {"ok": PASSED, "err": FAILED, "skip": SKIPPED, "ignore": SKIPPED, "exception": FAILED, "TIMEOUT": FAILED}


def _redis_unit(path: str) -> str:
    """``tests/unit/type/list.tcl`` / ``unit/type/list`` -> ``unit/type/list`` (the form of the ``Testing`` lines)."""
    path = path.strip()
    if path.startswith("./"):
        path = path[2:]
    if path.startswith("tests/"):
        path = path[len("tests/"):]
    return path[:-4] if path.endswith(".tcl") else path


def parse_redis_tests(lines, emit) -> None:
    """Output of Redis' ``runtest`` (tests/test_helper.tcl) -> emit(unit, name, status).  ``[ok]: name (N ms)``, ``[err]: name in
    tests/<unit>.tcl``, ``[skip]: name``, ``[ignore]: name: reason``, ``[exception]: ...`` (the test client died or the server
    crashed; the run stops) and ``[TIMEOUT]: ...``.  Only the ``[err]`` line names its unit; the other lines belong to the unit of the
    last ``Testing <unit>`` line, which is exact for ``--clients 1`` (parallel clients interleave their output).  An exception or a
    timeout is a failed test ``(exception)`` / ``(timeout)`` of that unit."""
    unit = ""
    for raw in lines:
        line = strip_ansi(raw.rstrip("\r\n"))[:MAX_LINE]
        m = _RD_TESTING.match(line)
        if m:
            unit = _redis_unit(m.group(1))
            continue
        m = _RD_LINE.match(line)
        if not m:
            continue
        kind, data = m.group(1), m.group(2)
        st = _RD_STATUS[kind]
        u = unit
        if kind == "err":
            mf = _RD_ERR_FILE.match(data)
            if mf:
                data, u = mf.group(1), _redis_unit(mf.group(2))
            else:
                ml = _RD_LEAK.match(data)
                if ml:
                    data = ml.group(1)
        elif kind == "ok":
            data = _RD_TIMING.sub("", data)
        elif kind == "exception":
            data = "(exception)"
        elif kind == "TIMEOUT":
            data = "(timeout)"
        if data:
            emit(u, data, st)


def read_redis_tests(path: str, res: Results) -> None:
    def emit(unit: str, name: str, status: str) -> None:
        res.add("redis::" + unit if unit else "redis", name, status)

    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            parse_redis_tests(iter(lambda: f.readline(_READ_CHUNK), ""), emit)
    except OSError as e:
        warn(f"--redis-tests {path}: {e}")


_MESON_STATUS = {"OK": PASSED, "EXPECTEDFAIL": PASSED, "SKIP": SKIPPED}


def _meson_entry(obj, res: Results) -> bool:
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return False
    result = str(obj.get("result", "")).upper()
    res.add("meson", obj["name"], _MESON_STATUS.get(result, FAILED))
    out = obj.get("stdout")
    if isinstance(out, str) and out:
        _level2(res, obj["name"], out)
    return True


def read_meson(path: str, res: Results) -> None:
    try:
        f = open(path, "r", encoding="utf-8", errors="replace")
    except OSError as e:
        warn(f"--meson {path}: {e}")
        return
    n = bad = 0
    with f:
        while True:
            line = f.readline(1 << 28)
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if _meson_entry(obj, res):
                n += 1
    if bad:                                # a pretty-printed JSON document instead of JSON lines
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as g:
                obj = json.load(g)
            items = obj if isinstance(obj, list) else obj.get("tests", []) if isinstance(obj, dict) else []
            for o in items:
                if _meson_entry(o, res):
                    n += 1
        except (ValueError, OSError, AttributeError):
            pass
        if n == 0:
            warn(f"--meson {path}: not JSON")


_AUTOMAKE_STATUS = {"PASS": PASSED, "XFAIL": PASSED, "SKIP": SKIPPED, "FAIL": FAILED, "XPASS": FAILED,
                    "ERROR": FAILED}
_DEJA = re.compile(r"^(PASS|FAIL|XPASS|XFAIL|UNRESOLVED|UNSUPPORTED|UNTESTED|KFAIL|KPASS): (.+)$")
_DEJA_STATUS = {"PASS": PASSED, "XFAIL": PASSED, "KFAIL": PASSED, "FAIL": FAILED, "XPASS": FAILED,
                "KPASS": FAILED, "UNRESOLVED": FAILED, "UNSUPPORTED": SKIPPED, "UNTESTED": SKIPPED}
_TRS_GLOBAL = re.compile(r"^:global-test-result:\s*(\w+)")
_TRS_RESULT = re.compile(r"^:test-result:\s*(\w+)(?:\s+(\d+)(?:\s*-\s*(.*))?)?\s*$")
_SERIAL = re.compile(r"^(PASS|FAIL|XFAIL|XPASS|SKIP|ERROR): (\S+)")


def _read_trs(path: str, name: str, res: Results) -> bool:
    glob = None
    singles: list[str] = []
    tap: list[tuple[str, str, str]] = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip()
                if line.startswith(":global-test-result:"):
                    m = _TRS_GLOBAL.match(line)
                    if m:
                        glob = m.group(1).upper()
                elif line.startswith(":test-result:"):
                    m = _TRS_RESULT.match(line)
                    if not m:
                        continue
                    r = m.group(1).upper()
                    if m.group(2) is not None:
                        tap.append((r, m.group(2), m.group(3) or ""))
                    else:
                        singles.append(r)
    except OSError as e:
        warn(f"{path}: {e}")
        return False
    if glob is not None and glob in _AUTOMAKE_STATUS:
        status = _AUTOMAKE_STATUS[glob]
    else:
        allr = singles + [t[0] for t in tap]
        sts = [_AUTOMAKE_STATUS.get(r) for r in allr]
        sts = [s for s in sts if s]
        if not sts:
            return False
        status = FAILED if FAILED in sts else PASSED if PASSED in sts else SKIPPED
    res.add("automake", name, status)
    pname = clean_name(name)
    for r, num, desc in tap:
        st = _AUTOMAKE_STATUS.get(r)
        if not st:
            continue
        d = clean_name(desc)
        if d and not d.isdigit():                  # no positional "#n" ids (they shift when a test is inserted)
            res.add(pname, d, st)
    log = path[:-4] + ".log"
    if os.path.isfile(log):
        def emit(case: str, status: str) -> None:
            if clean_name(case) != pname:
                res.add(pname, case, status)
        try:
            parse_file(log, emit)
        except OSError as e:
            warn(f"{log}: {e}")
    return True


def read_automake(root: str, res: Results) -> int:
    """Returns the number of .trs files read."""
    if not os.path.isdir(root):
        warn(f"--automake {root}: not a directory")
        return 0
    ntrs = 0
    for dp, dns, fns in os.walk(root):
        if ".git" in dns:
            dns.remove(".git")
        dns.sort()
        for fn in sorted(fns):
            full = os.path.join(dp, fn)
            if fn.endswith(".trs"):
                rel = os.path.relpath(full, root).replace(os.sep, "/")[:-4]
                try:
                    if _read_trs(full, rel, res):
                        ntrs += 1
                except Exception as e:             # noqa: BLE001 - never crash on one bad file
                    warn(f"{full}: {e}")
            elif fn.endswith(".sum"):
                cls = "dejagnu:" + fn[:-4]
                try:
                    with open(full, "r", encoding="utf-8", errors="replace") as f:
                        while True:
                            line = f.readline(_READ_CHUNK)
                            if not line:
                                break
                            if line[:1] not in ("P", "F", "X", "U", "K"):
                                continue
                            m = _DEJA.match(line.rstrip())
                            if m:
                                res.add(cls, m.group(2), _DEJA_STATUS[m.group(1)])
                except OSError as e:
                    warn(f"{full}: {e}")
    return ntrs


def read_log(path: str, res: Results, serial: bool) -> None:
    def emit(case: str, status: str) -> None:
        res.add("make", case, status)

    try:
        parse_file(path, emit)
    except OSError as e:
        warn(f"--log {path}: {e}")
        return
    if serial:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                while True:
                    line = f.readline(_READ_CHUNK)
                    if not line:
                        break
                    if line[:1] not in ("P", "F", "X", "S", "E"):
                        continue
                    m = _SERIAL.match(line)
                    if m:
                        res.add("automake", m.group(2), _AUTOMAKE_STATUS[m.group(1)])
        except OSError:
            pass


# ---------------------------------------------------------------------------------------------------------------------

def _attr(s: str) -> str:
    s = _BAD_XML.sub("?", s)
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
            .replace("\n", " "))


def write_junit(path: str, res: Results) -> None:
    n = len(res)
    nf = sum(1 for s in res.d.values() if s == FAILED)
    ns = sum(1 for s in res.d.values() if s == SKIPPED)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", errors="replace", newline="\n") as f:
        if n == 0:                         # same bytes as the pipeline's EMPTY_JUNIT
            f.write(EMPTY_JUNIT)
            f.close()
            os.replace(tmp, path)
            return
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<testsuites>\n')
        f.write(f'<testsuite name="ccjunit" tests="{n}" failures="{nf}" errors="0" skipped="{ns}">\n')
        for (cls, name), st in res.d.items():
            head = f'<testcase classname="{_attr(cls)}" name="{_attr(name)}"'
            if st == PASSED:
                f.write(head + "/>\n")
            elif st == FAILED:
                f.write(head + '><failure message="failed"/></testcase>\n')
            else:
                f.write(head + "><skipped/></testcase>\n")
        f.write("</testsuite>\n</testsuites>\n")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--ctest", action="append", default=[])
    ap.add_argument("--ctest-build", action="append", default=[], metavar="BUILD_DIR",
                    help="CMake build directory: re-run Catch2/doctest programs (and gtest ones with cut-off output) for case ids")
    ap.add_argument("--rerun-timeout", type=int, default=DEFAULT_RERUN_TIMEOUT)
    ap.add_argument("--build-jobs", type=int, default=DEFAULT_BUILD_JOBS, help="ninja -j for test targets built here (the adapters' build uses 2)")
    ap.add_argument("--meson", action="append", default=[])
    ap.add_argument("--automake", action="append", default=[])
    ap.add_argument("--log", action="append", default=[])
    ap.add_argument("--pg-regress", action="append", default=[], metavar="FILE", help="pg_regress stdout (ids pg_regress::<test>)")
    ap.add_argument("--redis-tests", action="append", default=[], metavar="FILE", help="Redis Tcl test framework output (ids redis::<unit>::<test>)")
    a = ap.parse_args(argv)
    res = Results()
    ntrs = 0
    info: dict = {}
    for p in a.ctest:
        try:
            read_ctest(p, res, info, a.ctest_build[0] if a.ctest_build else None)
        except Exception as e:                     # noqa: BLE001
            warn(f"--ctest {p}: {e}")
    for b in a.ctest_build:
        if not info and not ctest_tests(b):        # ctest registered no test at all: the test programs of the build tree
            try:
                run_orphans(res, b, a.rerun_timeout, a.build_jobs)
            except Exception as e:                 # noqa: BLE001
                warn(f"--ctest-build {b}: test programs without a ctest test: {e}")
            continue
        if not len(res):
            break                                  # nothing ran: nothing to re-run
        try:
            rerun_missing(res, b, info, a.rerun_timeout)
        except Exception as e:                     # noqa: BLE001
            warn(f"--ctest-build {b}: {e}")
    for p in a.meson:
        try:
            read_meson(p, res)
        except Exception as e:                     # noqa: BLE001
            warn(f"--meson {p}: {e}")
    for p in a.automake:
        try:
            ntrs += read_automake(p, res)
        except Exception as e:                     # noqa: BLE001
            warn(f"--automake {p}: {e}")
    for p in a.pg_regress:
        try:
            read_pg_regress(p, res)
        except Exception as e:                     # noqa: BLE001
            warn(f"--pg-regress {p}: {e}")
    for p in a.redis_tests:
        try:
            read_redis_tests(p, res)
        except Exception as e:                     # noqa: BLE001
            warn(f"--redis-tests {p}: {e}")
    for p in a.log:
        try:
            read_log(p, res, serial=bool(a.automake) and ntrs == 0)
        except Exception as e:                     # noqa: BLE001
            warn(f"--log {p}: {e}")
    have_input = (any(os.path.isfile(p) for p in a.ctest + a.meson + a.log + a.pg_regress + a.redis_tests)
                  or any(os.path.isdir(p) for p in a.automake))
    try:
        if os.path.exists(a.out):
            os.unlink(a.out)
    except OSError:
        pass
    if not have_input:
        warn("no input exists, nothing written")
        return 1
    if not len(res):
        warn("no test cases collected, writing an empty report")
    try:
        write_junit(a.out, res)
    except OSError as e:
        warn(f"cannot write {a.out}: {e}")
        return 1
    print(f"ccjunit: {len(res)} cases -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
