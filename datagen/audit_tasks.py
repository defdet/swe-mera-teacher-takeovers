"""Audit emitted tasks for defects that make them unsolvable or unfair (found in the heldout-v1 failure analysis,
docs/results-heldout-v1-ds.md). Curation only: reads gold and test patches; nothing here reaches an agent or training.

    python3 audit_tasks.py [--tasks t1,t2 | --tasks-file f] [--no-repo] [--out audit.jsonl]

One JSON line per task with these flags (empty list / 0 = clean):
  f2p_in_fix          fail_to_pass tests whose name occurs in solution/fix.patch but not in tests/test.patch: the test is
                      defined by the gold fix (Rust inline #[cfg(test)] modules: rust-00157, rust-00180). Unsolvable.
  test_src_files      files tests/test.patch touches under a source root (src/main/, lib/, ... without a test-like
                      name or dir): the split classed source as test (kotlin-00033: src/main/.../spec/). An agent fix of
                      those files makes the test patch fail to apply.
  fix_test_files      files solution/fix.patch touches that look like test files or test config (ruby-00318:
                      config/settings/test.yaml): hidden tests depend on gold-only test setup.
  hidden_names        identifiers the added test lines use that the gold fix adds, that appear neither in instruction.md
                      nor in the original repo (snapshot), and that test.patch does not add itself (go-00121
                      passThroughProcessor, javascript-00052 insertRMTR, csharp-00101 LumexInputBase). With --no-repo
                      the repo check is skipped (more false positives). A count, not a verdict: one name the issue
                      implies (a rule or option name) can be fair.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = ROOT / "tasks"
RECIPES = ROOT / "recipes"

TEST_DIR = re.compile(r"(^|/)(tests?|specs?|__tests__|__snapshots__|testdata|test-data|fixtures?|testing|e2e|it|"
                      r"integration[-_]tests?|unittests?|testcases?|spec_helpers?|[^/]*[._-][Tt]ests?|[^/]*Tests?)(/|$)")
TEST_BASE = re.compile(r"(^test[_.-]|[_.-]tests?\.|[_.-]specs?\.|tests?\.[a-z0-9]+$|Tests?\.[a-z0-9]+$|"
                       r"Specs?\.[a-z0-9]+$|^conftest\.py$|\.snap$|\.phpt$)", re.I)
SRC_ROOT = re.compile(r"(^|/)(src/main|lib|src|app|pkg|internal|cmd)/")
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{5,}")
# Tokens too generic to tell anything (keywords and common words in several languages).
STOP = set("""
assert assertEquals assertTrue assertFalse assertThat expect should return public private protected static final
string String number boolean object Object function import export default require module describe before after
println printf fmt Errorf Sprintf testing errors context unwrap expect_err assert_eq assert_ne Result Option
include include_once require_once namespace extends implements interface override struct class method values
""".split())


def parse_diff(text):
    """-> {path: {"added": [...], "removed": [...], "context": [...]}}"""
    files, cur = {}, None
    for line in text.splitlines():
        if line.startswith("diff --git "):
            m = re.match(r"diff --git a/(.*) b/(.*)", line)
            cur = files.setdefault(m.group(2) if m else line, {"added": [], "removed": [], "context": []})
        elif cur is None or line.startswith(("+++ ", "--- ", "index ", "new file", "deleted file", "similarity", "rename ")):
            continue
        elif line.startswith("+"):
            cur["added"].append(line[1:])
        elif line.startswith("-"):
            cur["removed"].append(line[1:])
        elif line.startswith(" "):
            cur["context"].append(line[1:])
    return files


def is_test_path(p):
    return bool(TEST_DIR.search(p.rsplit("/", 1)[0] if "/" in p else "") or TEST_BASE.search(p.rsplit("/", 1)[-1]))


def test_name_key(name):
    """The part of a test id most likely to appear verbatim in source: the last :: / . / # / > segment."""
    n = re.sub(r"\[.*\]$|\(.*\)$", "", name.strip())
    seg = re.split(r"::|#|\s>\s|/", n)[-1].strip()
    if "." in seg and " " not in seg:
        seg = seg.rsplit(".", 1)[-1]
    seg = re.sub(r"^case_\d+_?", "", seg)
    return seg if len(seg) >= 6 else None


def repo_contains(task, names):
    """Which of `names` occur anywhere in the original repo snapshot (streamed through tar, nothing extracted)."""
    snap = RECIPES / task / "snapshot.tar.zst"
    if not names or not snap.exists():
        return set()
    pat = re.compile(r"\b(" + "|".join(map(re.escape, sorted(names, key=len, reverse=True))) + r")\b")
    found, tail = set(), ""
    p = subprocess.Popen(["tar", "--zstd", "-xOf", str(snap)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        while len(found) < len(names):
            chunk = p.stdout.read(1 << 22)
            if not chunk:
                break
            s = tail + chunk.decode("latin-1")
            found.update(pat.findall(s))
            tail = s[-200:]
    finally:
        p.kill()
        p.wait()
    return found


def audit(task, use_repo=True):
    d = TASKS / task
    inst = (d / "instruction.md").read_text(errors="replace")
    fix_t = (d / "solution" / "fix.patch").read_text(errors="replace")
    test_t = (d / "tests" / "test.patch").read_text(errors="replace")
    cfg = json.loads((d / "tests" / "config.json").read_text())
    fix, test = parse_diff(fix_t), parse_diff(test_t)
    fix_added = "\n".join(l for f in fix.values() for l in f["added"])
    fix_old = "\n".join(l for f in fix.values() for l in f["removed"] + f["context"])
    test_added = "\n".join(l for f in test.values() for l in f["added"])

    f2p_in_fix = []
    for name in cfg.get("fail_to_pass", []):
        k = test_name_key(name)
        if k and k not in test_t and k in fix_added:
            f2p_in_fix.append(name)

    test_src = [p for p in test if not is_test_path(p) and SRC_ROOT.search(p)]
    test_src += [p for p in test if "src/main/" in p and p not in test_src and not TEST_BASE.search(p.rsplit("/", 1)[-1])]
    fix_tests = [p for p in fix if is_test_path(p)]

    used = set(IDENT.findall(test_added)) - STOP
    test_defined = set()
    for f in test.values():
        for l in f["added"]:
            m = re.search(r"\b(?:def|func|fn|class|struct|interface|type|function|const|let|var|val|object|enum|"
                          r"module|trait|impl)\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]*)", l)
            if m:
                test_defined.add(m.group(1))
    low_inst = inst.lower()
    cand = {n for n in used if n in fix_added and not re.search(r"\b%s\b" % re.escape(n), fix_old)
            and n.lower() not in low_inst and n not in test_defined}
    if use_repo:
        cand -= repo_contains(task, cand)
    return {"task": task, "f2p_in_fix": f2p_in_fix, "test_src_files": test_src, "fix_test_files": fix_tests,
            "hidden_names": len(cand), "hidden_names_sample": sorted(cand)[:12]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="")
    ap.add_argument("--tasks-file")
    ap.add_argument("--no-repo", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.tasks_file:
        tasks = Path(a.tasks_file).read_text().split()
    elif a.tasks:
        tasks = a.tasks.split(",")
    else:
        tasks = sorted(p.name for p in TASKS.iterdir() if (p / "tests" / "test.patch").exists())
    out = open(a.out, "w") if a.out else sys.stdout
    for t in tasks:
        try:
            r = audit(t, not a.no_repo)
        except Exception as e:  # noqa: BLE001  (a malformed task is itself a finding)
            r = {"task": t, "error": repr(e)}
        out.write(json.dumps(r) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
