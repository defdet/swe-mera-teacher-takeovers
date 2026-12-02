"""Differential test: our verifier/parse.py against the organizers' `parse` binary used as a black box on synthetic
JUnit XML.  The binary is taken from the upstream clone (tasks/*/tests/parse); the test is skipped if it is absent
or not executable.  Nothing of the binary's code is read, only its stdout / exit code / output JSON.
"""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
from xml.sax.saxutils import quoteattr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "verifier"))
import parse as ours  # noqa: E402

ROOT = Path(os.environ.get("DG_ROOT", Path(__file__).resolve().parents[2]))
BINS = [ROOT / "SWE-MERA-CHALLENGE" / "tasks" / t / "tests" / "parse" for t in ("py-001", "go-001")]
BINS = [b for b in BINS if b.exists() and os.access(b, os.X_OK)]
SEEDS = int(os.environ.get("DG_SEEDS", "200"))
pytestmark = pytest.mark.skipif(not BINS, reason="organizer parse binary not available")


def xml(cases):
    out = ['<?xml version="1.0" encoding="UTF-8"?>', "<testsuites>", f'<testsuite name="s" tests="{len(cases)}">']
    for cls, name, st in cases:
        a = f'classname={quoteattr(cls)} name={quoteattr(name)}'
        if st == "pass":
            out.append(f"<testcase {a} time=\"0.1\"/>")
        elif st == "fail":
            out.append(f"<testcase {a}><failure message=\"x\">boom</failure></testcase>")
        elif st == "error":
            out.append(f"<testcase {a}><error message=\"x\"/></testcase>")
        elif st == "skip":
            out.append(f"<testcase {a}><skipped/></testcase>")
        elif st == "pass_out":
            out.append(f"<testcase {a}><system-out>hi</system-out></testcase>")
    out += ["</testsuite>", "</testsuites>"]
    return "\n".join(out)


def run_bin(binp, args):
    p = subprocess.run([str(binp), *args], capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout


def rand_cases(rng, n=12):
    names = ["test_a", "test_b", "test_b[1]", "test_b[2]", "test_c", "TestFoo", "TestFoo/sub", "TestFoo/sub/deep", "TestFoo_bar",
             "TestFoo bar", "test d", "x.y", "test_ünï"]
    classes = ["pkg.mod", "pkg.mod.Cls", "", "a/b"]
    sts = ["pass", "pass", "pass", "fail", "error", "skip", "pass_out"]
    cases = []
    for _ in range(n):
        cases.append((rng.choice(classes), rng.choice(names), rng.choice(sts)))
    return cases


@pytest.mark.parametrize("binp", BINS, ids=lambda b: b.parent.parent.name)
@pytest.mark.parametrize("seed", range(SEEDS))
def test_validate_agrees(binp, seed, tmp_path):
    rng = random.Random(seed)
    cases = rand_cases(rng)
    ids = sorted({f"{c}::{n}" for c, n, _ in cases})
    extra = ["pkg.mod::test_b", "pkg.mod::TestFoo", "nope::missing", "pkg.mod::test"]
    pool = ids + extra
    f2p = rng.sample(pool, rng.randint(0, min(3, len(pool)))) + ([pool[0]] if rng.random() < 0.2 else [])
    p2p = rng.sample(pool, rng.randint(0, min(4, len(pool))))
    (tmp_path / "j.xml").write_text(xml(cases), encoding="utf-8")
    (tmp_path / "t.json").write_text(json.dumps({"tests": {"fail_to_pass": f2p, "pass_to_pass": p2p}}))
    rc, so = run_bin(binp, [str(tmp_path / "j.xml"), str(tmp_path / "t.json"), str(tmp_path / "o.json")])
    cs = ours.load_cases(str(tmp_path / "j.xml"))
    ok, out = ours.validate(cs, f2p, p2p)
    theirs = json.loads((tmp_path / "o.json").read_text()) if (tmp_path / "o.json").exists() else None
    assert (rc == 0) == ok, (cases, f2p, p2p, theirs, out)
    assert theirs == out, (cases, f2p, p2p, theirs, out)


@pytest.mark.parametrize("binp", BINS, ids=lambda b: b.parent.parent.name)
@pytest.mark.parametrize("seed", range(SEEDS))
def test_generate_agrees(binp, seed, tmp_path):
    rng = random.Random(1000 + seed)
    files = []
    for n in ("b", "a", "g"):
        cases = rand_cases(rng, 14)
        p = tmp_path / f"{n}.xml"
        p.write_text(xml(cases), encoding="utf-8")
        files.append(str(p))
    rc, so = run_bin(binp, ["generate", *files, str(tmp_path / "o.json")])
    assert rc == 0, so
    theirs = json.loads((tmp_path / "o.json").read_text())
    out = ours.generate(*[ours.load_cases(f) for f in files])
    assert theirs == out, (theirs, out)


# hand-picked parent / child / boundary situations (found by seeds 265, 302, 348 of the 400-seed run; the binary also
# accepts a passed *parent* of a listed subtest)
P = ("c", "T", "pass")
PROBES = [
    ([P], ["c::T/x"]), ([P], ["c::T[1]"]), ([P], ["c::T_x"]), ([P], ["c::Tx"]), ([P], ["c::T "]),
    ([P, ("c", "T/x", "fail")], ["c::T/x"]), ([P, ("c", "T/x", "skip")], ["c::T/x"]),
    ([("c", "T", "fail"), ("c", "T/x", "pass")], ["c::T/x"]), ([("c", "T", "fail")], ["c::T/x"]),
    ([("c", "T", "skip")], ["c::T/x"]), ([P, ("c", "T/x", "fail")], ["c::T/x/y"]),
    ([("c", "T/x", "pass")], ["c::T/x/y"]), ([("c", "T/x", "pass")], ["c::T/x y"]),
    ([("c", "T x", "pass")], ["c::T x y"]), ([P], ["d::T/x"]), ([("", "T", "pass")], ["T/x"]),
    ([("c", "T", "skip")], ["c::T"]), ([("c", "T", "skip"), ("c", "T/x", "pass")], ["c::T"]),
    ([("c", "T[2]", "skip"), P], ["c::T[2]"]), ([("c", "T[2]", "fail"), P], ["c::T[2]"]),
    ([("c", "T/sub", "fail"), ("c", "T", "pass_out")], ["c::T/sub"]),
]


@pytest.mark.parametrize("binp", BINS, ids=lambda b: b.parent.parent.name)
@pytest.mark.parametrize("i", range(len(PROBES)))
@pytest.mark.parametrize("which", ["f2p", "p2p"])
def test_probe_cases_agree(binp, i, which, tmp_path):
    cases, exp = PROBES[i]
    f2p, p2p = (exp, []) if which == "f2p" else ([], exp)
    (tmp_path / "j.xml").write_text(xml(cases), encoding="utf-8")
    (tmp_path / "t.json").write_text(json.dumps({"tests": {"fail_to_pass": f2p, "pass_to_pass": p2p}}))
    rc, so = run_bin(binp, [str(tmp_path / "j.xml"), str(tmp_path / "t.json"), str(tmp_path / "o.json")])
    ok, out = ours.validate(ours.load_cases(str(tmp_path / "j.xml")), f2p, p2p)
    assert json.loads((tmp_path / "o.json").read_text()) == out and (rc == 0) == ok
