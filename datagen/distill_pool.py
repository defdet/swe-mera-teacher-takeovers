"""Task pool for DeepSeek teacher collection (docs/distillation-plan.md section 4): script filters, then dossiers for
the LLM solvability pass, then the final list. Curation only: reads gold and test patches; nothing here reaches an
agent or training data.

    python3 distill_pool.py train  --out pool/train.txt                        # usable train tasks (grpo/split.py)
    python3 distill_pool.py script --audit pool/audit.jsonl --out pool/script.jsonl
    python3 distill_pool.py dossiers --tasks-file F --out-dir pool/dossiers [--audit pool/audit.jsonl]
    python3 distill_pool.py final  --script pool/script.jsonl --verdicts DIR [--keep ok,likely] --out pool/final.jsonl

Stages:
  train     split.usable (validated, Harbor gate oracle 1 / nop 0, judge passed, strict f2p) and split.role == "train"
            (eval split, held-out sets and their repos, eval repos and the held-out language ruby are excluded), and
            not a public-49 task or repo (configs/swemera-exclusion.json).
  script    drops a task on audit_tasks.py flags that make it unsolvable by construction: f2p_in_fix, test_src_files,
            an audit error, or hidden_names >= 2 (heldout-v1 calibration, docs/results-heldout-v1-ds.md: 0 of 28
            solved tasks had >= 2; 11 of 12 class-A tasks had >= 1). fix_test_files and hidden_names == 1 are kept and
            passed to the LLM pass as hints.
  dossiers  one text file per task for the LLM pass: issue text, gold fix, hidden test patch, fail_to_pass ids, the
            changed graded tests, audit hints. Changed graded tests: pass_to_pass is the organizers' strict definition
            (passed on the original code without the test patch), so an existing test the test patch edits is graded
            on its new expectations; they are read off the e2e run with the test patch alone (changed_tests; the
            pool-filter review of 2026-11-07 found kept tasks that hinge on them). Each patch is cut to DOSSIER_CHARS
            [invented: a worst-case dossier stays ~20k tokens] by fit_patch: files that mention a graded test's name
            first (snapshot and case files too; they share the room, windows placed on the test names), build files
            with the code, other data files and lockfiles last or only by name (calibration v1 dropped go-00145
            because its f2p test body was cut; the Opus review of 2026-11-07 found the window still anchored on package
            names and a first cut file hiding all later ones).
  final     keeps a task if its LLM verdict is in --keep (default "ok"; rubric: datagen/distill_rubric.md). Verdict
            files are read in name order; a later row for a task overrides an earlier one (redo batches r* after p*).
"""

import argparse
import bisect
import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
W = ROOT.parent
TASKS = ROOT / "tasks"
sys.path.insert(0, str(W / "grpo"))
sys.path.insert(0, str(ROOT / "verifier"))
sys.path.insert(0, str(ROOT))
import split  # noqa: E402
import parse as vparse  # noqa: E402
import rules  # noqa: E402

DOSSIER_CHARS = {"issue": 12000, "fix": 24000, "test": 24000}  # [invented] see the module docstring
DROP_FLAGS = ("f2p_in_fix", "test_src_files")
VERDICTS = ("ok", "likely", "guess", "unsolvable")
CHANGED_SHOWN = 30  # [invented] changed graded tests named in a dossier
# shown last and cut first: data, snapshots, lockfiles, generated files
LOCKFILE = re.compile(r"((^|/)(package-lock\.json|yarn\.lock|pnpm-lock\.yaml|go\.sum|Cargo\.lock|composer\.lock|"
                      r"Gemfile\.lock|poetry\.lock|uv\.lock)|\.(lock|sum|min\.js|map))$", re.IGNORECASE)
DATA_FILE = re.compile(r"(\.(json|ya?ml|snap|txt|csv|tsv|xml|html?|svg|md|rst|lock|sum|min\.js|map|po|pot|ipynb|"
                       r"golden|out|expected|fixture)$|(^|/)(package-lock\.json|yarn\.lock|pnpm-lock\.yaml|go\.sum|"
                       r"Cargo\.lock|composer\.lock|Gemfile\.lock|poetry\.lock|uv\.lock)$)", re.IGNORECASE)
BUILD_FILE = re.compile(r"(^|/)(pom\.xml|build\.gradle(\.kts)?|settings\.gradle(\.kts)?|build\.sbt|package\.json|"
                        r"Cargo\.toml|go\.mod|composer\.json|pyproject\.toml|setup\.(py|cfg)|requirements[^/]*\.txt|"
                        r"Gemfile|[^/]*\.gemspec|[^/]*\.csproj|CMakeLists\.txt)$")


def train_tasks() -> list[dict]:
    cfg = split.load_config(W / "configs/grpo-split.json")
    rows = split.latest_rows(TASKS / "REGISTRY.jsonl")
    ev, held = set(split.eval_set(rows, cfg)), split.heldout_repos(rows, cfg)
    # the mining prefilter's exclusions (datagen/rules.py Exclusions: the public 49 and their repos under old and new
    # names, the HF sets, the extra Docker Hub tags); it should already have kept them out (Opus review 2026-11-07)
    ex = rules.Exclusions.load(str(W / "configs/swemera-exclusion.json"))
    if "public49_instance" not in ex.inst_reason.values():
        sys.exit("configs/swemera-exclusion.json lists no public49 tasks")

    def excluded(r: dict) -> str | None:
        iid = (r.get("instance_id") or "").lower()
        pr = re.search(r"-(\d+)$", iid)
        return ex.repo(r["repo"]) or ex.inst_reason.get(iid) or (ex.instance(r["repo"], int(pr[1])) if pr else None)

    return [r for r in rows if split.usable(r, cfg) and split.role(r, cfg, ev, held) == "train" and not excluded(r)]


def changed_tests(task: str, p2p: list[str]) -> tuple[list[str], list[str]] | None:
    """Graded existing tests the hidden test patch changes: pass_to_pass tests (passed on the original code without the
    test patch, pass on gold with it) that do not pass on the e2e run with the test patch alone. -> (failed there,
    missing from its report: their package or file did not build or run, so they may be unchanged), or None when that
    run is not on disk or produced no tests (the test patch alone broke the build)."""
    try:
        iid = json.loads((ROOT / "recipes" / task / "recipe.json").read_text())["instance_id"]
    except (OSError, ValueError, KeyError):
        return None
    for key in (iid, iid.lower()):
        f = ROOT / "dglogs" / key / "e2e" / "after_junit.xml"
        if f.exists():
            try:
                after = vparse.load_cases(str(f))
            except Exception:  # noqa: BLE001 - a broken report is the same as none
                return None
            if not after:
                return None
            passed, seen = {n for n, s in after if s == vparse.PASSED}, {n for n, _ in after}
            changed = [n for n in p2p if n not in passed]
            return [n for n in changed if n in seen], [n for n in changed if n not in seen]
    return None


def script_verdict(a: dict) -> tuple[bool, list[str]]:
    if "error" in a:
        return False, [f"audit_error: {a['error'][:200]}"]
    why = [f"{k}: {len(a[k])}" for k in DROP_FLAGS if a.get(k)]
    if a.get("hidden_names", 0) >= 2:
        why.append(f"hidden_names: {a['hidden_names']}")
    return not why, why


def cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n[... {len(text) - limit} more characters cut ...]\n"


def file_sections(patch: str) -> list[tuple[str, str]]:
    """(path, section text) per `diff --git` block, in patch order."""
    out = []
    for block in re.split(r"(?m)^(?=diff --git )", patch):
        if block.strip():
            m = re.match(r"diff --git a/.* b/(.*)", block)
            out.append((m.group(1) if m else "?", block))
    return out


def share_out(items: list, room: int, cut_to) -> tuple[list, int]:
    """Spreads `room` characters over `items` (texts, or (path, text)), smallest first: an item that fits an equal share
    of what is left is kept whole, a longer one is cut to that share by cut_to(item, share), or left out (None) when
    the share is under 1500 characters. Returns the kept texts (in item order) and the characters used."""
    text = (lambda x: x[1]) if items and isinstance(items[0], tuple) else (lambda x: x)
    out, used = [None] * len(items), 0
    order = sorted(range(len(items)), key=lambda i: len(text(items[i])))
    for n, i in enumerate(order):
        share = (room - used) // (len(order) - n)
        if len(text(items[i])) <= share:
            out[i] = text(items[i])
        elif share > 1500:
            out[i] = cut_to(items[i], share)
        else:
            continue
        used += len(out[i])
    return out, used


def rank(path: str, text: str, keys: list[str]) -> int:
    """0 a file that mentions a test name (a snapshot, golden or YAML case file too: it holds the test's cases), 1 other
    code, 2 a build file, 3 data/lockfiles."""
    if BUILD_FILE.search(path):  # before DATA_FILE: pom.xml, package.json, requirements.txt are build files
        return 2
    if LOCKFILE.search(path):
        return 3
    if any(k in text for k in keys):
        return 0
    return 3 if DATA_FILE.search(path) else 1


def fit_patch(patch: str, limit: int, keys: tuple[list[str], list[str]]) -> str:
    """The patch within `limit` characters, the most telling files first: files that mention a fail_to_pass test
    (f2p_keys tops) share the room (share_out: a long one is cut by fit_hunks on the names), then code and build files
    share what is left, then data/lockfiles are shown if they fit whole. Files left out are listed with their size, so
    the reader knows what it does not see."""
    keys, tops = keys
    sections = file_sections(patch)
    ranks = [rank(path, text, tops) for path, text in sections]
    shown, room = [None] * len(sections), limit
    for group in ((0,), (1, 2)):
        idx = [i for i, r in enumerate(ranks) if r in group]
        got, used = share_out([sections[i] for i in idx], room, lambda s, n: fit_hunks(s[1], n, keys, s[0]))
        for i, g in zip(idx, got):
            shown[i] = g
        room -= used
    for i, r in enumerate(ranks):
        if r == 3 and len(sections[i][1]) <= room:
            shown[i] = sections[i][1]
            room -= len(shown[i])
    order = sorted(range(len(sections)), key=lambda i: (ranks[i], i))  # patch order within a rank
    left = []
    for i in order:
        if shown[i] is None:
            lines = sections[i][1].splitlines()
            plus = sum(1 for l in lines if l.startswith("+") and not l.startswith("+++"))
            minus = sum(1 for l in lines if l.startswith("-") and not l.startswith("---"))
            left.append(f"{sections[i][0]} (+{plus}/-{minus} lines)")
    out = "".join(shown[i] for i in order if shown[i] is not None)
    if left:
        out += "[files not shown, to save space: " + "; ".join(left) + "]\n"
    return out


def fit_hunks(section: str, room: int, keys: list[str], path: str) -> str:
    """One file's diff within `room`: its header, then the hunks that mention a fail_to_pass name share the room
    (share_out: a long one is cut by window), then the others share what is left; shown in patch order."""
    parts = re.split(r"(?m)^(?=@@ )", section)
    head, hunks = parts[0], parts[1:]
    keep, room = [None] * len(hunks), room - len(head)
    for named in (True, False):
        idx = [i for i, h in enumerate(hunks) if any(k in h for k in keys) == named]
        got, used = share_out([hunks[i] for i in idx], room, lambda h, n: window(h, n, keys))
        for i, g in zip(idx, got):
            keep[i] = g
        room -= used
    dropped = sum(g is None for g in keep)
    out = head + "".join(g for g in keep if g is not None)
    if dropped:
        out += f"[... {dropped} more hunks of {path} cut ...]\n"
    return out


def window(hunk: str, n: int, keys: list[str]) -> str:
    """`n` characters of a long hunk on line boundaries, placed to take in the most fail_to_pass names (a new test file
    is one hunk, and its fail_to_pass tests can sit anywhere in it): it starts a little before an occurrence of a name,
    and a name counts as taken in when it occurs in the first 3/4, so the last test's body shows too. Cuts are marked."""
    pos = sorted((m.start(), k) for k in keys for m in itertools.islice(re.finditer(re.escape(k), hunk), 10))
    at = [p for p, _ in pos]
    best, s = 0, 0
    for p, _ in pos:
        lo = max(0, p - n // 8)
        got = len({k for _, k in pos[bisect.bisect_left(at, lo):bisect.bisect_left(at, lo + n * 3 // 4)]})
        if got > best:
            best, s = got, lo
    s = max(0, min(s, len(hunk) - n))  # near the end of the hunk: start earlier rather than leave room unused
    start = hunk.rfind("\n", 0, s) + 1 if s else 0
    start = 0 if start < 200 else start  # keep the @@ line when the names are near the top
    end = hunk.rfind("\n", start, start + n) + 1 or start + n
    out = hunk[:hunk.find("\n") + 1] if start else ""
    if start:
        out += f"[... {start} characters of this hunk cut ...]\n"
    out += hunk[start:end]
    if end < len(hunk):
        out += f"[... {len(hunk) - end} more characters of this hunk cut ...]\n"
    return out


def f2p_keys(f2p: list[str]) -> tuple[list[str], list[str]]:
    """The test-level names in the fail_to_pass ids ("<class, module, file or package>::<test>"): (names, tops). Names
    order hunks and place windows: the method or title (the last dotted part of the test, kept whole when it has
    spaces), Go subtest parts, and a leading title with spaces (mocha ids "<title>::<full title>"). Tops rank the files:
    the same without Go subtests, whose names are generic (`Success` would rank every test file of the package).
    Class, package and directory parts are left out: `client` or `parser` occur at the top of every file of a package,
    and a window anchored there misses a test at the end of a long new file. A title of 6+ words is cut to its last 5:
    ScalaTest reports "<subject> should <test text>", and only the test text is one literal. Quoted case labels
    (`CompareOAS("issue_59_case2")`, `with data set "empty list"`) are names too: they name the case's data file or row."""
    names, tops = set(), set()
    for fid in f2p:
        for label in re.findall(r'"([^"]{6,})"', fid.split("::")[-1]):
            names.add(label)
            tops.add(label)
        fid = re.sub(r"\s+with data set .*$", "", fid)  # PHPUnit data providers: testParse with data set #225
        for _ in range(2):  # testFoo(String)[1]
            fid = re.sub(r"(\[.*\]|\(.*\))$", "", fid)
        parts = fid.split("::")
        go = re.match(r"((?:Test|Example|Fuzz)\w*)/(.+)", parts[-1])
        found = [(go[1], True)] + [(s, False) for s in go[2].split("/")] if go else \
            [(s, True) for s in re.split(r"\s>\s", parts[-1])]
        if len(parts) > 1 and " " in parts[0]:
            found.append((parts[0], True))
        for name, top in found:
            head = name.strip().split(" ", 1)[0]  # a dotted prefix of a title with spaces: com.x.FooTest.returns 1.0 for x
            name = name.strip()[max(head.rfind("."), head.rfind("#")) + 1:].strip()
            if name.count(" ") >= 5:
                name = " ".join(name.split()[-5:])
            if len(name) >= 6:
                for n in {name, name.replace("_", " ")}:  # Go subtests: t.Run("a key maximum") is reported as a_key_maximum
                    names.add(n)
                    if top:
                        tops.add(n)
    by_len = lambda s: sorted(s, key=len, reverse=True)[:60]
    return by_len(names), by_len(tops)


def issue_text(instruction: str) -> str:
    m = re.search(r"<issue_description>\s*(.*?)\s*</issue_description>", instruction, re.S)
    return m.group(1) if m else instruction


def dossier(task: str, audit: dict | None) -> str:
    d = TASKS / task
    cfg = json.loads((d / "tests" / "config.json").read_text())
    f2p, p2p = cfg.get("fail_to_pass", []), cfg.get("pass_to_pass", [])
    toml = (d / "task.toml").read_text(errors="replace")
    lang = re.search(r'language\s*=\s*"([^"]+)"', toml)
    hints = []
    if audit:
        if audit.get("hidden_names"):
            hints.append(f"identifiers the new tests use that only the gold fix adds and that appear neither in the issue "
                         f"nor in the original repository: {', '.join(audit.get('hidden_names_sample', []))}")
        if audit.get("fix_test_files"):
            hints.append(f"files in the gold fix that look like test files or test config: "
                         f"{', '.join(audit['fix_test_files'][:10])}")
    ch = changed_tests(task, p2p)
    if ch is None:
        changed = ("unknown: the run with the test patch alone left no test results (it did not build, or the run "
                   "is not on disk). Treat every existing test the test patch edits as graded.")
        anchors = f2p
    else:
        failed, missing = ch
        changed = (f"{len(failed)} fail with the test patch alone, so the patch changed them"
                   + (": " + "; ".join(failed[:CHANGED_SHOWN]) + (" ..." if len(failed) > CHANGED_SHOWN else "")
                      if failed else "")
                   + (f". {len(missing)} more did not run with the test patch alone (their package or file did not "
                      f"build), so they may be unchanged: " + "; ".join(missing[:10]) + (" ..." if len(missing) > 10 else "")
                      if missing else ""))
        anchors = f2p + failed[:CHANGED_SHOWN]
    parts = [
        f"# TASK {task}",
        f"language: {lang.group(1) if lang else '?'}; command_test: {cfg.get('command_test', '')[:300]}",
        f"fail_to_pass ({len(f2p)}): " + "; ".join(f2p[:40]) + (" ..." if len(f2p) > 40 else ""),
        f"pass_to_pass: {len(p2p)} existing tests, all graded too",
        "changed graded tests (pass_to_pass tests the hidden test patch edits): " + changed,
        "audit hints (automatic, may be noisy): " + (" | ".join(hints) if hints else "none"),
        "## ISSUE (all the solver sees, plus the repository)",
        cut(issue_text((d / "instruction.md").read_text(errors="replace")), DOSSIER_CHARS["issue"]),
        "## GOLD FIX (hidden from the solver)",
        fit_patch((d / "solution" / "fix.patch").read_text(errors="replace"), DOSSIER_CHARS["fix"], f2p_keys(anchors)),
        "## HIDDEN TEST PATCH (added after the solver finishes; fail_to_pass come from it, and it may edit existing "
        "tests, which stay graded)",
        fit_patch((d / "tests" / "test.patch").read_text(errors="replace"), DOSSIER_CHARS["test"], f2p_keys(anchors)),
        f"# END TASK {task}",
    ]
    return "\n\n".join(parts) + "\n"


def read_jsonl(path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--out", required=True)
    p = sub.add_parser("script")
    p.add_argument("--audit", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("dossiers")
    p.add_argument("--tasks-file", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--audit")
    p = sub.add_parser("final")
    p.add_argument("--script", required=True)
    p.add_argument("--verdicts", required=True, help="directory of *.jsonl verdict files from the LLM pass")
    p.add_argument("--keep", default="ok", help="comma-separated verdicts to keep (ok, likely)")
    p.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.cmd == "train":
        rows = train_tasks()
        Path(a.out).write_text("".join(r["task_id"] + "\n" for r in sorted(rows, key=lambda r: r["task_id"])))
        print(len(rows), dict(Counter(r["language"].lower() for r in rows)))
    elif a.cmd == "script":
        langs = {r["task_id"]: r["language"].lower() for r in train_tasks()}
        audits = {x["task"]: x for x in read_jsonl(a.audit)}
        missing = sorted(set(langs) - set(audits))
        if missing:
            sys.exit(f"{len(missing)} train tasks have no audit row, e.g. {missing[:5]}")
        out, kept, dropped = [], Counter(), Counter()
        for t in sorted(langs):
            keep, why = script_verdict(audits[t])
            out.append({"task": t, "language": langs[t], "keep": keep, "why": why})
            (kept if keep else dropped)[langs[t]] += 1
            for w in why:
                dropped["reason:" + w.split(":")[0]] += 1
        Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in out))
        print("kept", sum(kept.values()), dict(sorted(kept.items())))
        print("dropped", dict(sorted(dropped.items())))
    elif a.cmd == "dossiers":
        audits = {x["task"]: x for x in read_jsonl(a.audit)} if a.audit else {}
        out = Path(a.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        tasks = Path(a.tasks_file).read_text().split()
        for t in tasks:
            (out / f"{t}.txt").write_text(dossier(t, audits.get(t)))
        print(len(tasks), "dossiers in", out)
    elif a.cmd == "final":
        keep_set = {k.strip() for k in a.keep.split(",") if k.strip()}
        if not keep_set or keep_set - set(VERDICTS):
            sys.exit(f"--keep {a.keep!r}: give verdicts out of {', '.join(VERDICTS)}")
        script = {x["task"]: x for x in read_jsonl(a.script)}
        # files are read in name order and a later verdict for the same task replaces an earlier one, so redo
        # batches (r*.jsonl) override the first pass (p*.jsonl); a bad line fails the command, since skipping it would
        # keep the task's earlier verdict (Opus review 2026-11-07)
        verdicts, bad = {}, 0
        for f in sorted(Path(a.verdicts).glob("*.jsonl")):
            for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                try:
                    x = json.loads(line) if line.strip() else None
                except ValueError:
                    x = None
                    print(f"{f.name}:{n}: unparsable line", file=sys.stderr)
                if isinstance(x, dict) and isinstance(x.get("verdict"), str):
                    x["verdict"] = x["verdict"].strip().lower()
                if x is not None and not (isinstance(x, dict) and "task" in x and x.get("verdict") in VERDICTS):
                    print(f"{f.name}:{n}: no task or a verdict out of {VERDICTS}", file=sys.stderr)
                    x = None
                if x is None:
                    bad += bool(line.strip())
                else:
                    verdicts[x["task"]] = x
        if bad:
            sys.exit(f"{bad} bad verdict lines (above): fix or redo them, nothing written")
        unknown = sorted(t for t in verdicts if t not in script or not script[t]["keep"])
        if unknown:
            print(f"{len(unknown)} verdicts for tasks the script stage dropped or never saw, e.g. {unknown[:5]}",
                  file=sys.stderr)
        out, c, conf = [], Counter(), Counter()
        for t, s in sorted(script.items()):
            if not s["keep"]:
                continue
            v = verdicts.get(t)
            if v is None:
                c["no_verdict"] += 1
                continue
            keep = v["verdict"] in keep_set
            c[(s["language"], v.get("verdict"))] += 1
            conf[(v.get("verdict"), v.get("confidence"))] += 1
            if keep:
                out.append({"task": t, "language": s["language"]})
        Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in out))
        print("final", len(out), "bad lines", bad, dict(sorted(c.items(), key=str)))
        print("verdict x confidence", dict(sorted(conf.items(), key=str)))


if __name__ == "__main__":
    main()
