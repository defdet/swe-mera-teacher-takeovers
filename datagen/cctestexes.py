#!/usr/bin/env python3
"""Tolerant image builds (runs inside the env images as /opt/swemera/cctestexes.py; stdlib only).

An image build whose build command failed is still usable when only things the tests do not need failed (bluechi: the SELinux policy target; dialog: the default
target runs a test that needs dfrotz; ceems: a lint step in `make all`).  Exit status 0 = tolerate, 1 = the build really failed.

    cctestexes.py --ctest BUILD_DIR --ninja-log FILE   the failed ninja outputs (the `FAILED:` lines of FILE)
    cctestexes.py --meson BUILD_DIR --ninja-log FILE   the same for a meson build
    cctestexes.py --make-log FILE                      the targets `make -k` failed (`*** [target] Error`)

Who may be tolerated is decided in two places, so that a later build can never tolerate more than the image build did:
  * the image build (the Dockerfile RUN line sets SWEMERA_IMAGE_BUILD=1) tolerates a build when the failed targets are not needed by the tests -- every absolute
    test command ctest / meson lists exists; for make, every failed target is a phony test / check / lint / documentation target (no program or file of that
    name in its directory) or a program under a test directory -- and records the failed targets in /opt/swemera/build_tolerated.txt (make targets as
    `<directory relative to the make root>::<target>`);
  * any other run (repo-build of an eval step, the agent's repo-build) tolerates the build only when every failed target is in that record and, for ninja
    builds, no registered test executable is still out of date (a recorded target that a test now links would otherwise silently drop that test).  Without the
    record nothing is tolerated: a target that built in the image and fails now fails the build.

make's own propagation lines are not targets: `all`, `all-am`, `all-recursive`, `*-recursive`, `*-am` and directory names (the recursion into SUBDIRS) are
dropped when some other target failed; when only such lines exist the build is refused.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time

RECORD = os.environ.get("SWEMERA_TOLERATED", "/opt/swemera/build_tolerated.txt")
IMAGE_BUILD = os.environ.get("SWEMERA_IMAGE_BUILD") == "1"

# names of phony targets that are not part of building the tests: the test runs themselves, linters, documentation, packaging
NON_BUILD_NAME = re.compile(r"(?i)(?:^|[-_])(?:tests?|checks?|distcheck|lint\w*|tidy|format|style|docs?|coverage|cppcheck|install|dist|spell\w*|analy[sz]e)(?:$|[-_])")
# a target with one of these suffixes is a file the build needs (an object, a library, a source), whatever its directory or name says
FILE_SUFFIX = re.compile(r"(?i)\.(?:o|lo|a|la|so(?:\.[\d.]+)?|obj|d|gcno|gcda|c|cc|cpp|cxx|h|hh|hpp|s|asm|py|pyc)$")
TEST_DIR = re.compile(r"(?i)^(?:tests?|testing|testsuite|unit-?tests?|utests?)$")


RUN_TIMEOUT = 300       # seconds: the timeout of one helper subprocess, and the total budget of the out-of-date check (a dry run is cheap; the same bound as before)


def _run_full(cmd, cwd=None, timeout=RUN_TIMEOUT):
    """-> (return code, stdout + stderr); (1, "") when the command cannot run or times out"""
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except (OSError, subprocess.SubprocessError):
        return 1, ""


def _run(cmd, cwd=None, timeout=RUN_TIMEOUT):
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _read(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _all_exist(paths):
    paths = [p for p in paths if p.startswith("/")]
    ok = bool(paths) and all(os.path.exists(p) for p in paths)
    if not ok:
        missing = [p for p in paths if not os.path.exists(p)]
        print("cctestexes: %d test commands, missing: %s" % (len(paths), " ".join(missing[:5]) or "(none registered)"))
    return ok


def ctest_built(build):
    out = _run(["ctest", "-N", "-V"], cwd=build)
    return _all_exist(sorted({m.group(1) for m in re.finditer(r"(?m)^\s*(?:\d+: )?Test command: *(\S+)", out)}))


def meson_built(build):
    try:
        tests = json.loads(_run(["meson", "introspect", build, "--tests"]) or "[]")
    except ValueError:
        return False
    return _all_exist(sorted({t["cmd"][0] for t in tests if t.get("cmd")}))


def ninja_failures(log):
    """outputs of the failed ninja edges: the words of the `FAILED:` lines"""
    return sorted({w for m in re.finditer(r"(?m)^FAILED: *(.*)$", _read(log)) for w in m.group(1).split()})


_ENTER = re.compile(r"^make(?:\[(\d+)\])?: (Entering|Leaving) directory ['`\"](.*?)['\"]\s*$")
_ERROR = re.compile(r"^make(?:\[(\d+)\])?: \*\*\* \[([^\]\n]*)\] Error")
# recipe wrappers of automake / recursive makefiles: they fail whenever a sub-make failed
_WRAPPER = re.compile(r"^(?:all|default|\.DEFAULT_GOAL)$|-(?:recursive|am)$")
SOURCE_EXT = (".c", ".cc", ".cpp", ".cxx", ".C", ".m", ".S", ".s")


def make_failures(log):
    """-> ['<directory relative to the current directory>::<target>'] of the `make: *** [Makefile:12: target] Error N` lines, the directory taken from the
    `make[N]: Entering directory` lines (the current directory for the top make; with `-jN` the output of parallel jobs can interleave, so a line may get the
    directory of a neighbouring job -- left as is, the retry that makes the log is `-j1`).  The propagation lines of recursive makes (the wrappers `all`, `all-am`,
    `*-recursive` and a directory that holds the failing sub-make) are dropped when some other target failed; when only they exist the result is []."""
    cwd, dirs, real, wrappers = os.getcwd(), {}, set(), set()
    for line in _read(log).split("\n"):
        m = _ENTER.match(line)
        if m:
            level = int(m.group(1) or 0)
            if m.group(2) == "Entering":
                dirs[level] = m.group(3)
            else:
                dirs.pop(level, None)
            continue
        m = _ERROR.match(line)
        if not m:
            continue
        d = dirs.get(int(m.group(1) or 0), cwd)
        t = m.group(2).rsplit(": ", 1)[-1].strip()
        if not t:
            continue
        rel = os.path.relpath(d, cwd)
        (wrappers if _WRAPPER.search(t) or os.path.isdir(os.path.join(d, t)) else real).add(rel + "::" + t)
    return sorted(real)


def _split_key(key):
    d, _, t = key.partition("::")
    return d, t


def _is_program(directory, name):
    """a source file of that name sits next to the makefile: `name` is a program, not a phony target"""
    return any(os.path.exists(os.path.join(directory, name + e)) for e in SOURCE_EXT)


def non_build_target(t, reldir=".", cwd=None):
    """True for a target that no test needs built: a phony test / check / lint / documentation target (a name from NON_BUILD_NAME that is not also a program with a
    source file next to the makefile: a flat Makefile's `test_main`, `install` or `format` program stays a build failure), or a target under a test directory --
    never an object, a library or a source file (src/format.o, libfoo_la-format.lo, check.o, tests/libcore.a ...).  `reldir`: the directory of the make."""
    if FILE_SUFFIX.search(t):
        return False
    parts = [p for p in (reldir.strip("/").split("/") + t.strip("/").split("/")[:-1]) if p and p != "."]
    if any(TEST_DIR.match(p) for p in parts):
        return True
    name = t.strip("/").split("/")[-1]
    directory = os.path.join(cwd or os.getcwd(), reldir, posixpath_dirname(t))
    return bool(NON_BUILD_NAME.search(name)) and not _is_program(directory, name)


def posixpath_dirname(t):
    return t.rsplit("/", 1)[0] if "/" in t else ""


def _record(failed):
    try:
        os.makedirs(os.path.dirname(RECORD), exist_ok=True)
        old = set(_read(RECORD).split("\n"))
        with open(RECORD, "w") as f:
            f.write("\n".join(sorted((old | set(failed)) - {""})) + "\n")
    except OSError as e:
        print("cctestexes: cannot write %s: %s" % (RECORD, e))


def decide(failed, image_ok):
    """tolerate the build?  failed = the failed targets; image_ok = the image build's own criterion holds"""
    if not failed:
        print("cctestexes: the build failed but no failed target is listed")
        return False
    if IMAGE_BUILD:
        if image_ok:
            _record(failed)
            print("cctestexes: image build: tolerated and recorded: %s" % " ".join(failed[:8]))
        return image_ok
    known = set(_read(RECORD).split("\n"))
    new = [t for t in failed if t not in known]
    if new:
        print("cctestexes: failed targets the image build did not tolerate: %s" % " ".join(new[:8]))
        return False
    print("cctestexes: only targets the image build tolerated failed: %s" % " ".join(failed[:8]))
    return True


def _test_executables(kind, build, timeout=RUN_TIMEOUT):
    if kind == "ctest":
        out = _run(["ctest", "-N", "-V"], cwd=build, timeout=timeout)
        return sorted({m.group(1) for m in re.finditer(r"(?m)^\s*(?:\d+: )?Test command: *(\S+)", out)})
    try:
        return sorted({t["cmd"][0] for t in json.loads(_run(["meson", "introspect", build, "--tests"], timeout=timeout) or "[]") if t.get("cmd")})
    except ValueError:
        return []


def _ninja_cmd(build, manifest):
    """`ninja -C build`, on the wrapper manifest when there is one (see out_of_date_tests)"""
    return ["ninja", "-C", build] + (["-f", manifest] if manifest else [])


def _ninja_targets(build, timeout, manifest=None):
    """names of every target of the build file (`ninja -t targets all`: one call), None when the call fails.  A test command that is a script the build
    directory holds (a configure_file'd one) is no target; handing it to `ninja -n` makes the whole call fail."""
    rc, out = _run_full(_ninja_cmd(build, manifest) + ["-t", "targets", "all"], timeout=timeout)
    if rc != 0:
        return None
    return {line.partition(": ")[0] for line in out.split("\n") if ": " in line}


def _mentions(text, words):
    """True when one of `words` (outputs of this build's failed edges) occurs in `text` as a whole path token"""
    return any(re.search(r"(?<![\w/.+-])" + re.escape(w) + r"(?![\w.+-])", text) for w in words)


UNDECIDED = "(culprits undecided: a test depends on a failed output, the dry runs could not name it in time)"
MAX_CULPRITS = 8        # [invented] the message prints 8 executables at most (`stale[:8]`); one is enough to refuse, so the search stops after 8


def _dry_manifest():
    """a manifest that only includes the build's: `ninja -f <it>` has no rule to regenerate itself, so a project whose build.ninja always looks out of date
    (file(GLOB ... CONFIGURE_DEPENDS) re-checks its glob on every run) still gets its targets planned instead of only the manifest regeneration.  The file lives
    in the temporary directory, never in the build tree."""
    fd, path = tempfile.mkstemp(prefix="swemera-dry-", suffix=".ninja")
    with os.fdopen(fd, "w") as f:
        f.write("include build.ninja\n")
    return path


def out_of_date_tests(kind, build, failed):
    """registered test executables inside the build directory whose dry-run build plan (`ninja -n -v -d explain`) contains one of THIS build's failed outputs: a
    test that links a target that failed to build keeps its executable of an earlier build, which the stale removal of command_test deletes -- the test would
    silently vanish.  Having work to do is not enough (an always-run custom target, vcs_tag(), a configure_file'd script give every build work).  `-d explain`
    adds ninja's reasons (`output gen.h doesn't exist`), which name a generated header that no command line mentions (a custom command `COMMAND sh gen.sh` that
    the consumer only #includes).  Every dry run goes through a wrapper manifest that only includes build.ninja (`_dry_manifest`).  The cost is linear-ish in the
    test count: the executables ninja does not know are dropped first (one `ninja -t targets all`), then one combined dry run, and only after a hit a bisection
    that names the culprits -- at most MAX_CULPRITS of them, one is enough to refuse.  A non-zero status counts as not stale; the whole check -- the test listing
    included -- shares one time budget (RUN_TIMEOUT).  A check that never got a combined answer is not stale; but a combined run that hit a failed output has proven
    that some test depends on it, so when the bisection cannot name the culprits (budget gone, every sub-call failed) the result is [UNDECIDED], a refusal.
    Not covered (rev13, left as is): a test command outside the build directory or behind a wrapper script."""
    deadline = time.monotonic() + RUN_TIMEOUT

    def left():
        return deadline - time.monotonic()
    root = os.path.realpath(build)
    exes = []
    for exe in _test_executables(kind, build, max(left(), 1)):
        p = os.path.realpath(exe)
        if p.startswith(root + os.sep):
            exes.append(os.path.relpath(p, root))
    exes = sorted(set(exes))
    if not exes or not failed:
        return []
    manifest = _dry_manifest()
    try:
        known = _ninja_targets(build, max(left(), 1), manifest)
        if known is not None:
            exes = [e for e in exes if e in known]
        if not exes:
            return []

        def plan(rels):
            if left() <= 0:
                return 1, ""
            return _run_full(_ninja_cmd(build, manifest) + ["-n", "-v", "-d", "explain"] + rels, timeout=left())
        found = []

        def culprits(rels, answer=None):
            if left() <= 0 or len(found) >= MAX_CULPRITS:
                return
            rc, out = answer if answer is not None else plan(rels)
            if rc == 0 and not _mentions(out, failed):
                return
            if len(rels) == 1:
                if rc == 0:                              # (a hit; a failing call is an unknown target: not stale)
                    found.append(rels[0])
                return
            mid = len(rels) // 2                         # (a failing call with several targets: one of them is unknown, the others are still judged)
            culprits(rels[:mid])
            culprits(rels[mid:])
        combined = plan(exes)
        culprits(exes, combined)
        if not found and combined[0] == 0 and _mentions(combined[1], failed):
            return [UNDECIDED]
        return found
    finally:
        try:
            os.unlink(manifest)
        except OSError:
            pass


def main(argv):
    a = argv[1:]
    if len(a) == 4 and a[0] in ("--ctest", "--meson") and a[2] == "--ninja-log":
        kind = a[0][2:]
        failed = ninja_failures(a[3])
        ok = decide(failed, (ctest_built if kind == "ctest" else meson_built)(a[1]) if IMAGE_BUILD else False)
        if ok and not IMAGE_BUILD:
            stale = out_of_date_tests(kind, a[1], failed)
            if stale:
                print("cctestexes: test executables that are out of date after the build: %s" % " ".join(stale[:8]))
                ok = False
        return 0 if ok else 1
    if len(a) == 2 and a[0] == "--make-log":
        failed = make_failures(a[1])
        bad = [k for k in failed if not non_build_target(_split_key(k)[1], _split_key(k)[0])]
        if bad and IMAGE_BUILD:
            print("cctestexes: failed targets that matter: %s" % " ".join(bad[:5]))
        return 0 if decide(failed, not bad) else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
