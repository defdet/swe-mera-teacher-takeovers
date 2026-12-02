#!/usr/bin/env python3
"""Our re-implementation of the organizers' ``parse`` binary (validate and generate modes).

Written from the behaviour of the binary treated as a black box on synthetic XML (see
``tests/test_parse_vs_binary.py``), not from its code.  Both modes read JUnit XML (any nesting of
``<testsuites>`` / ``<testsuite>``); a testcase's id is ``classname::name`` (just ``name`` when classname is empty).

validate:  parse JUNIT TASK_TESTS [OUT]
    TASK_TESTS = {"tests": {"fail_to_pass": [...], "pass_to_pass": [...]}}
    A junit testcase *matches* a listed id when the two are equal or one extends the other at a non-identifier
    boundary (``[A-Za-z0-9_]`` continues an identifier, anything else, e.g. ``[`` ``/`` ``(`` space, does not): the
    testcase is a parametrised id or Go subtest of the listed id, or its parent test.  Each listed id needs >= 1
    matching testcase that passed (a failing or skipped match does not matter if another match passed, even the
    parent of a failing subtest); no matching testcase = ignored = failure; matches without a passed one = failure.
    Exit 0 iff every listed id is fine.
    OUT = {"status": "ok"|"fail", "passed_tests", "failed_tests", "skipped_tests", "ignored_tests"}; the first
    three list ALL testcases of the report by outcome in document order (a duplicated id once per occurrence),
    ignored_tests the listed ids (pass_to_pass first, repeats kept) without any matching testcase.
generate:  parse generate BEFORE AFTER GOLD [OUT]
    OUT (alphabetical keys): <x>_passed / <x>_failed = number of passed / failed testcase entries (skipped count
    nowhere); fail_to_pass = gold's passed entries whose id has no passed entry in before (document order of gold,
    duplicates kept); pass_to_pass = before's passed entries whose id passed in gold (document order of before,
    duplicates kept).
"""
from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET

PASSED, FAILED, SKIPPED = "passed", "failed", "skipped"


def _tag(el: ET.Element) -> str:
    t = el.tag
    return t.rsplit("}", 1)[-1] if isinstance(t, str) else ""


def load_cases(path: str) -> list[tuple[str, str]]:
    """JUnit file -> [(id, PASSED|FAILED|SKIPPED)] in document order."""
    root = ET.parse(path).getroot()
    out = []
    for tc in root.iter():
        if _tag(tc) != "testcase":
            continue
        cls = tc.get("classname") or ""
        name = tc.get("name") or ""
        tid = f"{cls}::{name}" if cls else name
        status = PASSED
        for ch in tc:
            t = _tag(ch)
            if t in ("failure", "error"):
                status = FAILED
                break
            if t == "skipped":
                status = SKIPPED
        out.append((tid, status))
    return out


def load_results(path: str) -> dict[str, str]:
    """{id: PASSED if any entry passed else FAILED if any failed else SKIPPED} (what the pipeline needs)."""
    res: dict[str, str] = {}
    rank = {PASSED: 3, FAILED: 2, SKIPPED: 1}
    for tid, st in load_cases(path):
        if tid not in res or rank[st] > rank[res[tid]]:
            res[tid] = st
    return res


def _ident(c: str) -> bool:
    return c.isascii() and (c.isalnum() or c == "_")


def _matches(expected: str, got: str) -> bool:
    """Related at an identifier boundary: equal, or one extends the other (``got`` a subtest / parametrised variant of
    ``expected``, or ``got`` the parent test of ``expected``)."""
    if got == expected:
        return True
    a, b = (got, expected) if len(got) > len(expected) else (expected, got)
    return a.startswith(b) and not _ident(a[len(b)])


def validate(cases: list[tuple[str, str]], f2p: list[str], p2p: list[str]) -> tuple[bool, dict]:
    expected = list(p2p) + list(f2p)
    ok = True
    ignored = []
    for e in expected:
        hit = False
        passed = False
        for tid, st in cases:
            if _matches(e, tid):
                hit = True
                passed = passed or st == PASSED
        if not hit:
            ignored.append(e)
            ok = False
        elif not passed:
            ok = False
    return ok, {
        "status": "ok" if ok else "fail",
        "passed_tests": [t for t, s in cases if s == PASSED],
        "failed_tests": [t for t, s in cases if s == FAILED],
        "skipped_tests": [t for t, s in cases if s == SKIPPED],
        "ignored_tests": ignored,
    }


def generate(before: list, after: list, gold: list) -> dict:
    def cnt(cs, st):
        return sum(1 for _, s in cs if s == st)

    def pset(cs):
        return {t for t, s in cs if s == PASSED}

    bp, gp = pset(before), pset(gold)
    f2p = [t for t, s in gold if s == PASSED and t not in bp]
    gp = pset(gold)
    p2p = [t for t, s in before if s == PASSED and t in gp]
    return {
        "after_failed": cnt(after, FAILED),
        "after_passed": cnt(after, PASSED),
        "before_failed": cnt(before, FAILED),
        "before_passed": cnt(before, PASSED),
        "fail_to_pass": f2p,
        "gold_failed": cnt(gold, FAILED),
        "gold_passed": cnt(gold, PASSED),
        "pass_to_pass": p2p,
    }


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[1] == "generate":
        if len(argv) < 5:
            print("Usage: parse generate <before.xml> <after.xml> <gold.xml> [out.json]")
            return 2
        res = generate(load_cases(argv[2]), load_cases(argv[3]), load_cases(argv[4]))
        txt = json.dumps(res, indent=2, ensure_ascii=False)
        if len(argv) > 5:
            with open(argv[5], "w", encoding="utf-8") as f:
                f.write(txt)
        print(txt)
        return 0
    if len(argv) < 3:
        print("Usage: parse <junit.xml> <task.json> [output.json]")
        return 2
    try:
        cases = load_cases(argv[1])
    except (ET.ParseError, OSError) as e:
        print(f"cannot read junit: {e}")
        return 2
    with open(argv[2], encoding="utf-8") as f:
        tt = json.load(f)["tests"]
    ok, out = validate(cases, tt.get("fail_to_pass", []), tt.get("pass_to_pass", []))
    txt = json.dumps(out, indent=2, ensure_ascii=False)
    if len(argv) > 3:
        with open(argv[3], "w", encoding="utf-8") as f:
            f.write(txt)
    print(txt)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
