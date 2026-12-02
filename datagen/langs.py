"""Per-language adapters: base image, build command, test command (always writing /testbed/junit.xml).

The organizers' build/test commands are chosen per task (most likely by an agent); we derive them from the
snapshot with small deterministic detectors.  Every command body is POSIX sh (the verifier runs
``sh -c <command>``), identical in /task/{build,test}.sh and tests/config.json.

``detect(lang, root)`` -> ``Plan`` or raises ``Unsupported``.  ``root`` is the checked-out snapshot dir.
"""
from __future__ import annotations

import glob
import json
import os
import posixpath
import re
import shlex
import stat
from dataclasses import dataclass, field, replace

BASE_IMAGES = {
    "python": "python:3.11",
    "go": "rewive/swe-mera-golang:latest",
    "php": "rewive/swe-mera-php:8.3",
    "typescript": "rewive/swe-mera-typescript:v3",
    "javascript": "rewive/swe-mera-javascript:v3",
    "java": "rewive/swe-mera-java:v2stability",
    "rust": "rewive/swe-mera-rust:v3",
    "kotlin": "rewive/swe-mera-java:v2stability",
    "scala": "rewive/swe-mera-scala:v3",
    "ruby": "rewive/swe-mera-ruby:latest",
    "cpp": "rewive/swe-mera-cpp:v3",
    "c": "rewive/swe-mera-c:v3",
    "csharp": "rewive/swe-mera-csharp:v3",
}
# Dependency / build caches that are safe to reuse between tasks of the same repository (artifacts keyed by coordinates or content
# hash).  Paths relative to a home directory ("root", "home/*") and relative to "/"; whatever does not exist in an image is skipped.
DEPCACHE_HOME_DIRS = (".m2/repository", ".gradle/caches/modules-2", ".gradle/wrapper/dists", ".npm/_cacache", ".cache/yarn",
                      ".cache/pip", ".cache/uv", ".cache/go-build", "go/pkg/mod", ".cargo/registry", ".nuget/packages",
                      ".ivy2/cache", ".cache/coursier", ".cache/composer", ".composer/cache")
DEPCACHE_ABS_DIRS = ("go/pkg/mod", "usr/local/cargo/registry", "opt/swemera/coursier")
# order = scheduling priority of the GRPO-first languages
PRIORITY = ["python", "go", "php", "typescript", "javascript", "java", "rust", "cpp", "ruby", "scala", "kotlin", "csharp", "c"]

JUNIT = "/testbed/junit.xml"
# Task containers get 2 CPUs through a CFS quota, but Node (<= 20) sizes worker pools from the host's CPU count (48 here): jest started 47
# workers, every suite took ~100 s and tests with a 5 s timeout that spawn node failed in the gate but not in E2E (commander.js, 2026-10-31).
# Pool sizes of such tools are pinned to the allocation.  Same value as the cmake/ctest -j2 below.
TASK_CPUS = 2
MERGE ="python3 /opt/swemera/merge_junit.py " + JUNIT


# ------------------------------------------------------------------------------- scoped test commands
# Fallback mode: run only the test files touched by the PR's test patch.  `files` is the list of such paths.
EXT = {"python": (".py",), "go": ("_test.go",), "php": (".php",), "typescript": (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"),
       "javascript": (".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"), "java": (".java",), "kotlin": (".kt",), "scala": (".scala",),
       "ruby": (".rb",), "csharp": (".cs",)}
SKIP_BASENAMES = {"conftest.py", "__init__.py"}


def diff_files(diff: str) -> list:
    """Paths added or modified by a unified diff (deleted files and renames' old names excluded)."""
    out, cur = [], None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            cur = line[4:].strip()
            if cur == "/dev/null":
                continue
            if cur.startswith("b/"):
                cur = cur[2:]
            if cur not in out:
                out.append(cur)
    return out


def scoped_files(lang: str, diff: str) -> list:
    ext = EXT.get(lang, ())
    return [f for f in diff_files(diff) if f.endswith(ext) and os.path.basename(f) not in SKIP_BASENAMES]


def _q(files):
    return " ".join(shlex.quote(f) for f in files)


def _existing(files, junit):
    """Shell prelude for a scoped command: the positional parameters ("$@") become the listed files that exist.  eval-before runs
    without the test patch, so the PR's new test files are not there yet; naming a missing file aborts most runners.  No file
    left: an empty report.  POSIX sh on purpose: the Harbor verifier runs command_test with subprocess shell=True, i.e. /bin/sh
    (dash), where bash arrays are a syntax error (ruby-00014, ruby-00029: oracle reward 0 although the E2E under bash passed)."""
    return ("set --; for f in " + _q(files) + "; do if [ -e \"$f\" ]; then set -- \"$@\" \"$f\"; fi; done" + chr(10) +
            "if [ $# -eq 0 ]; then echo '<testsuites></testsuites>' > " + junit + "; exit 0; fi" + chr(10))


def _java_classes(files):
    names, fq = [], []
    for f in files:
        base = re.sub(r"\.(java|kt|scala)$", "", os.path.basename(f))
        names.append(base)
        m = re.search(r"src/(?:test|[a-zA-Z]*[tT]est)/(?:java|kotlin|scala)/(.+)\.(?:java|kt|scala)$", f)
        if m:
            fq.append(m.group(1).replace("/", "."))
    return names, fq


class Unsupported(Exception):
    pass


@dataclass
class Plan:
    lang: str
    base: str
    build: str
    test: str
    variant: str
    notes: list = field(default_factory=list)
    apt: tuple = ()      # c/cpp: system packages the build needs (pipeline repair loop; Dockerfile.env prelude)
    cmake: str = ""      # c/cpp: a newer CMake release to install ("" = the image's)
    cc: str = ""         # c/cpp: "clang-NN" = compile with the distro's clang (ENV CC / CXX in the prelude), "" = the image's gcc


def _has(root, *names):
    return any(os.path.exists(os.path.join(root, n)) for n in names)


def _read(root, name):
    try:
        with open(os.path.join(root, name), encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


READ_MAX = 4 << 20   # bytes of one checkout file that _read_bounded returns (most callers look at the first 400 kB, the CI-file scan reads all of it and is linear; a link to /dev/zero used to exhaust memory)


def _read_bounded(root, name):
    """_read for the C/C++ scans (they walk whole trees of untrusted checkouts): text of the file `name` under `root`, "" for a file that is missing, not a
    regular file, or reached through a symlink that leaves `root`; at most READ_MAX bytes.  The other languages keep _read (a manifest that is a symlink to
    a file outside the sub-root project is read, a Cargo.lock over 4 MB is read whole)."""
    try:
        p = os.path.join(root, name)
        real, base = os.path.realpath(p), os.path.realpath(root)
        if os.path.commonpath([real, base]) != base:
            return ""
        with open(real, "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                return ""
            return re.sub(r"\r\n?", "\n", f.read(READ_MAX).decode("utf-8", "replace"))   # (text mode's universal newlines, as before)
    except (OSError, ValueError):
        return ""


# ------------------------------------------------------------------------------------------ python
def _python(root, files=None, cutoff=None):
    if not _has(root, "pyproject.toml", "setup.py", "setup.cfg", "requirements.txt", "tox.ini", "pytest.ini"):
        raise Unsupported("python: no packaging/requirements files")
    # Dependencies are resolved as of the PR date (uv --exclude-newer): unpinned requirements otherwise pick up today's
    # releases, which break repos of 2025 (numba vs llvmlite/numpy, 2026-10-31).  Falls back to plain pip.
    steps = r"""build_py() {
  $PIP pytest || return 1
  HAVE=0
  for f in requirements-dev.txt requirements_dev.txt requirements-test.txt requirements_test.txt requirements/test.txt requirements/tests.txt requirements/dev.txt test-requirements.txt dev-requirements.txt; do
    if [ -f "$f" ]; then $PIP -r "$f" || return 1; HAVE=1; fi
  done
  # test requirements kept next to the tests or in a requirements/ directory (best effort; heavy optional-library lists skipped)
  for f in tests/requirements*.txt test/requirements*.txt requirements/*test*.txt requirements/*dev*.txt requirements/*tools*.txt; do
    case "$f" in *libraries*|*docs*|*lint*) continue;; esac
    if [ -f "$f" ]; then $PIP -r "$f" || true; HAVE=1; fi
  done
  if [ -f requirements.txt ]; then $PIP -r requirements.txt || true; HAVE=1; fi
  if [ -f pyproject.toml ] || [ -f setup.py ] || [ -f setup.cfg ]; then
    # applications (flat layout, no version) cannot be pip-installed; with requirement files the tests run from the source tree
    $PIP -e ".[test,tests,testing,dev]" || $PIP -e . || [ "$HAVE" = 1 ] || return 1
  fi
  if [ -f pyproject.toml ]; then
    # test-like extras and PEP 735 dependency groups (names containing test/tests/testing/dev/ci as a word)
    EX=$(python3 -c 'import tomllib;d=tomllib.load(open("pyproject.toml","rb"));w={"test","tests","testing","dev","ci"};print(",".join(k for k in (d.get("project",{}).get("optional-dependencies") or {}) if w & set(k.lower().replace("_","-").split("-"))))' 2>/dev/null || true)
    GR=$(python3 -c 'import tomllib;d=tomllib.load(open("pyproject.toml","rb"));w={"test","tests","testing","dev","ci"};print(" ".join(k for k in (d.get("dependency-groups") or {}) if w & set(k.lower().replace("_","-").split("-"))))' 2>/dev/null || true)
    if [ -n "$EX" ]; then $PIP -e ".[$EX]" || true; fi
    for g in $GR; do $PIP --group "pyproject.toml:$g" || true; done
  fi
}
"""
    pin = r"""CUT="@CUT@"
if pip install -q uv; then
  export UV_EXCLUDE_NEWER="$CUT"
  if [ -n "${PIP_CONSTRAINT:-}" ]; then export UV_CONSTRAINT="$PIP_CONSTRAINT"; fi
  PIP="uv pip install -q --system"
  LATE=$(date -u -d "$CUT + 183 days" +%Y-%m-%dT%H:%M:%SZ)
  build_py || { echo "swemera: install as of $CUT failed, retrying as of $LATE (dev dependencies of the base commit)" >&2; export UV_EXCLUDE_NEWER="$LATE"; build_py; } || { echo "swemera: pinned installs failed, retrying with plain pip" >&2; unset UV_EXCLUDE_NEWER UV_CONSTRAINT; PIP="pip install -q"; build_py || exit 1; }
else
  PIP="pip install -q"; build_py || exit 1
fi"""
    plain = r"""PIP="pip install -q"
build_py || exit 1"""
    steps += pin.replace("@CUT@", cutoff) if cutoff else plain
    test = "python -m pytest --junit-xml=" + JUNIT + (" " + _q(files) if files else "")  # -m: the repo root is on sys.path (conftest imports of `tests`)
    return Plan("python", BASE_IMAGES["python"], steps, test, "pytest" + ("+scoped" if files else "") + ("+pin" if cutoff else ""))


# ----------------------------------------------------------------------------------------------- go
def _go_module(root):
    """Directory (relative, '' = root) of the Go module to test: root go.mod, else the go.mod within two levels that
    has the most *_test.go files (monorepos such as kagent keep it in go/)."""
    if _has(root, "go.mod"):
        return ""
    best, n_best = None, -1
    for dp, dns, fns in os.walk(root):
        rel = os.path.relpath(dp, root)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        dns[:] = [d for d in dns if d not in (".git", "node_modules", "vendor") and depth < 2]
        if "go.mod" in fns and depth > 0:
            n = sum(1 for _, _, f2 in os.walk(dp) for x in f2 if x.endswith("_test.go"))
            if n > n_best:
                best, n_best = rel, n
    return best


def _go(root, files=None):
    mod = _go_module(root)
    if mod is None:
        raise Unsupported("go: no go.mod")
    pre, post = ("(cd " + shlex.quote(mod) + " && ", ")") if mod else ("", "")
    build = pre + "go mod download" + post + chr(10) + pre + "go build ./... || true" + post
    if files:
        dirs = set()
        for f in files:
            d = os.path.dirname(f)
            if mod and (d == mod or d.startswith(mod + "/")):
                d = d[len(mod):].lstrip("/")
            dirs.add("./" + d if d else ".")
        return Plan("go", BASE_IMAGES["go"], build, pre + "gotestsum --junitfile " + JUNIT + " -- " + _q(sorted(dirs)) + post, "gotestsum+scoped")
    return Plan("go", BASE_IMAGES["go"], build, pre + "gotestsum --junitfile " + JUNIT + " ./..." + post, "gotestsum")


# ---------------------------------------------------------------------------------------------- php
def _php(root, files=None):
    if not _has(root, "composer.json"):
        raise Unsupported("php: no composer.json")
    comp = _read(root, "composer.json")
    build = ("git config --global --add safe.directory /testbed || true\n"
             "composer install --no-interaction --prefer-dist --no-progress -q --ignore-platform-reqs || "
             "composer install --no-interaction --prefer-dist --no-progress -q --ignore-platform-reqs --no-scripts")
    pest = "pestphp/pest" in comp
    if pest:
        test = "vendor/bin/pest --no-coverage --colors=never --log-junit " + JUNIT
        var = "pest"
    else:
        cfg = ""
        for c in ("phpunit.xml", "phpunit.xml.dist"):
            if _has(root, c):
                cfg = " -c " + c
                break
        test = "vendor/bin/phpunit" + cfg + " --no-coverage --colors=never --log-junit " + JUNIT
        var = "phpunit"
        if not cfg and not _has(root, "tests", "test", "Tests"):
            raise Unsupported("php: no phpunit config nor tests dir")
    if files:
        # phpunit takes a single path: run each file, then merge the reports
        one = test.replace("--log-junit " + JUNIT, "--log-junit /tmp/swemera_j_$i.xml")
        test = ("rm -f /tmp/swemera_j_*.xml" + chr(10) + "i=0" + chr(10) + "for f in " + _q(files) + "; do i=$((i+1)); " + one + " \"$f\" || true; done" + chr(10)
                + "ls /tmp/swemera_j_*.xml | " + MERGE + " -")
        var += "+scoped"
    return Plan("php", BASE_IMAGES["php"], build, test, var)


# ------------------------------------------------------------------------------------- node (ts/js)
JASMINE_JUNIT = r'''// Loaded with `jasmine --helper=...`: writes a JUnit report (the runner has no built-in one).
const fs = require("fs");
const out = process.env.SWEMERA_JUNIT || "/testbed/junit.xml";
const cases = [];
const t0 = {};
const esc = (s) => String(s).replace(/[^\u0009\u000A\u000D\u0020-\uD7FF\uE000-\uFFFD\u{10000}-\u{10FFFF}]/gu, "")
  .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const msg = (r) => (r.failedExpectations || []).map((f) => f.message || "").join("; ").slice(0, 300);
jasmine.getEnv().addReporter({
  specStarted(r) { t0[r.id] = Date.now(); },
  specDone(r) {
    const full = r.fullName || r.description;
    const suite = full.endsWith(r.description) ? full.slice(0, full.length - r.description.length).trim() : "";
    cases.push({ suite: suite || "jasmine", name: r.description, status: r.status, msg: msg(r), time: (Date.now() - (t0[r.id] || Date.now())) / 1000 });
  },
  suiteDone(r) {
    if ((r.failedExpectations || []).length) cases.push({ suite: r.fullName, name: "(suite-level failure)", status: "failed", msg: msg(r), time: 0 });
  },
  jasmineDone() {
    const bySuite = new Map();
    for (const c of cases) { if (!bySuite.has(c.suite)) bySuite.set(c.suite, []); bySuite.get(c.suite).push(c); }
    const xml = ['<?xml version="1.0" encoding="UTF-8"?>', "<testsuites>"];
    for (const [suite, cs] of bySuite) {
      xml.push('<testsuite name="' + esc(suite) + '" tests="' + cs.length + '">');
      for (const c of cs) {
        xml.push('<testcase classname="' + esc(suite) + '" name="' + esc(c.name) + '" time="' + c.time.toFixed(3) + '">');
        if (c.status === "failed") xml.push('<failure message="' + esc(c.msg) + '"/>');
        else if (c.status !== "passed") xml.push("<skipped/>");
        xml.push("</testcase>");
      }
      xml.push("</testsuite>");
    }
    xml.push("</testsuites>");
    fs.writeFileSync(out, xml.join("\n"));
  },
});
'''


def _ws_dirs(root, pj):
    """Workspace package directories (npm/yarn `workspaces`, pnpm-workspace.yaml), relative to root, at most 40."""
    pats = pj.get("workspaces") or []
    if isinstance(pats, dict):
        pats = pats.get("packages") or []
    pnpm = _read(root, "pnpm-workspace.yaml")
    if pnpm:
        blk = pnpm.split("packages:", 1)[-1]
        for line in blk.splitlines()[1:]:
            m = re.match(r"\s*-\s*['\"]?([^'\"#\s]+)", line)
            if m:
                pats = list(pats) + [m.group(1)]
            elif line.strip() and not line.lstrip().startswith("#"):
                break
    out = []
    for pat in pats:
        if not isinstance(pat, str) or pat.startswith("!"):
            continue
        for d in sorted(glob.glob(os.path.join(root, pat))):
            rel = os.path.relpath(d, root).replace(os.sep, "/")
            if os.path.isfile(os.path.join(d, "package.json")) and "node_modules" not in rel and rel not in out:
                out.append(rel)
    return out[:40]


# the JUnit reporters the adapters install next to the repository (a new reporter release must not change how results are written)
REPORTER_PINS = {"jest-junit": "jest-junit@16.0.0", "mocha-junit-reporter": "mocha-junit-reporter@2.2.1"}


def _node_fw(deps, tscript, files, out):
    """(framework, junit reporter npm package or '', test command) for a package, or None when no known runner."""
    NP = "NODE_PATH=/opt/swemera/reporters/node_modules "  # reporters live outside the repo (workspace: protocols break `npm install` in it)
    if "vitest" in deps or "vitest" in tscript:
        return "vitest", "", "npx vitest run " + (_q(files) + " " if files else "") + "--reporter=default --reporter=junit --outputFile.junit=" + out
    if "jest" in deps or "jest" in tscript or "ts-jest" in deps:
        return "jest", "jest-junit", (NP + "JEST_JUNIT_OUTPUT_FILE=" + out + " JEST_JUNIT_CLASSNAME='{filepath}' "
                "JEST_JUNIT_TITLE='{classname} {title}' npx jest --ci --maxWorkers=%d " % TASK_CPUS + (_q(files) + " " if files else "") + "--reporters=default --reporters=jest-junit")  # files first: the array option --reporters swallows trailing positionals
    if "mocha" in deps or tscript.startswith("mocha") or " mocha" in tscript:
        args = ""
        if files:
            args = " " + _q(files)
        elif tscript.startswith("mocha "):
            args = " " + tscript[len("mocha "):].split("&&")[0].split(";")[0]
        # mocha-junit-reporter requires the repo's own `mocha` (a peer dependency, not installed next to the reporter):
        # the node_modules directory that holds mocha goes on NODE_PATH too (nock, sequelize, etherpad, zotero: ERR_MOCHA_INVALID_REPORTER)
        NPM = NP.rstrip() + ":$(node -p 'p=require(\"path\");p.dirname(p.dirname(require.resolve(\"mocha/package.json\")))' 2>/dev/null) "
        return "mocha", "mocha-junit-reporter", NPM + "npx mocha" + args + " --reporter mocha-junit-reporter --reporter-options mochaFile=" + out
    if "jasmine" in deps or re.search(r"\bjasmine\b", tscript):
        helper = "--helper=/opt/swemera/node/jasmine_junit.cjs"
        run = "npm test -- " if re.search(r"\bjasmine\b", tscript) else "npx jasmine "
        return "jasmine", "", "SWEMERA_JUNIT=" + out + " " + run + helper + (" " + _q(files) if files else "")
    m = re.search(r"(?:^|[;&|]\s*)((?:\S+=\S+\s+)*node\s(?:\S+\s)*?)--test\b([^;&|]*)", tscript)
    if m:  # node:test runner (built-in junit reporter, Node >= 20.10)
        flags = "--test --test-reporter=junit --test-reporter-destination=" + out
        if files:
            return "node-test", "", "node " + flags + " " + _q(files)
        return "node-test", "", m.group(1) + flags + m.group(2)
    return None


def _node(lang, root, files=None):
    if not _has(root, "package.json"):
        raise Unsupported("node: no package.json")
    try:
        pj = json.loads(_read(root, "package.json"))
    except Exception:
        raise Unsupported("node: unreadable package.json")
    deps = {}
    for k in ("dependencies", "devDependencies"):
        deps.update(pj.get(k) or {})
    scripts = pj.get("scripts") or {}
    tscript = scripts.get("test", "")
    if _has(root, "pnpm-lock.yaml"):
        pm, inst = "pnpm", "pnpm install --frozen-lockfile || pnpm install --no-frozen-lockfile || pnpm install --no-frozen-lockfile --no-strict-peer-dependencies"
    elif _has(root, "yarn.lock"):
        if "__metadata:" in _read(root, "yarn.lock"):  # yarn berry lockfile; the image ships yarn 4
            pm, inst = "yarn", "yarn install --immutable || yarn install --no-immutable"
        else:  # classic (v1) lockfile
            pm, inst = "yarn1", "npx --yes yarn@1.22.22 install --frozen-lockfile --ignore-engines || npx --yes yarn@1.22.22 install --ignore-engines"
    else:
        pm, inst = "npm", "npm ci --no-audit --no-fund || npm install --no-audit --no-fund || npm install --no-audit --no-fund --legacy-peer-deps"
    r = _node_fw(deps, tscript, files, JUNIT)
    reporters = set()
    if r:
        fw, reporter, test = r
        if reporter:
            reporters.add(reporter)
    else:
        # monorepo: the runner is declared in the workspace packages; run each package and merge the reports
        parts = []
        for i, d in enumerate(_ws_dirs(root, pj)):
            try:
                wpj = json.loads(_read(root, d + "/package.json"))
            except Exception:
                continue
            wdeps = dict(deps)
            for k in ("dependencies", "devDependencies"):
                wdeps.update(wpj.get(k) or {})
            wfiles = None
            if files:
                wfiles = [f[len(d) + 1:] for f in files if f.startswith(d + "/")]
                if not wfiles:
                    continue
            out = "/testbed/junit-%d.xml" % i
            wr = _node_fw(wdeps, (wpj.get("scripts") or {}).get("test", ""), wfiles, out)
            if wr:
                parts.append((d, out, wr))
        if not parts:
            raise Unsupported("node: no jest/vitest/mocha/jasmine/node:test")
        fw = parts[0][2][0] if len({p[2][0] for p in parts}) == 1 else "mixed"
        lines = []
        for d, out, (_, reporter, cmd) in parts:
            if reporter:
                reporters.add(reporter)
            lines.append("(cd " + shlex.quote(d) + " && " + cmd + ") || true")
            lines.append("[ ! -f " + out + " ] || sed -i " + shlex.quote("s|classname=\"|classname=\"" + d + "/|g") + " " + out)
        lines.append("ls /testbed/junit-[0-9]*.xml 2>/dev/null | " + MERGE + " -; rm -f /testbed/junit-[0-9]*.xml")
        test = chr(10).join(lines)
        fw += "+workspaces"
    if "vitest" in test:  # environment variables of vitest 0.x-3.x (an unknown CLI flag could fail an older version)
        test = "export " + " ".join("VITEST_MAX_%s=%d" % (k, TASK_CPUS) for k in ("THREADS", "FORKS", "WORKERS")) + chr(10) + test
    add = ""
    if reporters:
        add = chr(10) + "mkdir -p /opt/swemera/reporters && npm install --prefix /opt/swemera/reporters --no-audit --no-fund --legacy-peer-deps " + " ".join(REPORTER_PINS.get(r, r) for r in sorted(reporters)) + " || exit 1"
    build = inst + add
    return Plan(lang, BASE_IMAGES[lang], build, test, fw + ("+scoped" if files else ""))


# -------------------------------------------------------------------------------------------- java
def _is_android(root):
    """True if the build contains an Android *application* module (top two directory levels): such builds need the
    Android SDK, which the base image does not have.  Android library modules next to a JVM core (okhttp) do not count."""
    pat = re.compile(r"com\.android\.application|android\.application")
    for dp, dns, fns in os.walk(root):
        depth = os.path.relpath(dp, root).count(os.sep) + (0 if dp == root else 1)
        dns[:] = [d for d in dns if d not in (".git", "node_modules", "build", ".gradle") and depth < 2]
        for fn in fns:
            if fn in ("build.gradle", "build.gradle.kts"):
                try:
                    if pat.search(open(os.path.join(dp, fn), encoding="utf-8", errors="replace").read()):
                        return True
                except OSError:
                    pass
    return False


def _gradle_texts(root, maxdepth=4):
    """Contents of the gradle/toml build files (top maxdepth levels, build/ and .gradle/ skipped)."""
    out = []
    for dp, dns, fns in os.walk(root):
        depth = 0 if dp == root else os.path.relpath(dp, root).count(os.sep) + 1
        dns[:] = [d for d in dns if d not in (".git", "node_modules", "build", ".gradle") and depth < maxdepth]
        for fn in fns:
            if fn.endswith((".gradle", ".gradle.kts", ".toml")) and len(out) < 300:
                out.append(_read(root, os.path.relpath(os.path.join(dp, fn), root)))
    return out


def _jdk(n):
    """(install snippet, export snippet) for an apt-provided JDK (the java image is Ubuntu 22.04 with Temurin 21 in /opt/java)."""
    home = "/usr/lib/jvm/java-%d-openjdk-amd64" % n
    inst = ("[ -d %s ] || { apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq --no-install-recommends openjdk-%d-jdk-headless >/dev/null || exit 1; }" % (home, n))
    return inst, "export JAVA_HOME=%s PATH=%s/bin:$PATH" % (home, home)


# The reports are merged from wherever they are found, and `git clean -fd` keeps ignored build output: reports of an earlier run
# (the agent's own test runs) would be graded as this run's.  Only these build-output locations are cleared.
STALE_SUREFIRE = "find . -path '*/surefire-reports/TEST-*.xml' -delete"
STALE_GRADLE = "find . -path '*/build/test-results/*' -name 'TEST-*.xml' -delete"


def _java(lang, root, files=None):
    names, fq = _java_classes(files or [])
    if _has(root, "pom.xml"):
        pre, home_n = "", None
        old = re.search(r"<(?:maven\.compiler\.(?:source|target|release)|java\.version|jdk\.version)>\s*(?:1\.)?([1-7])\s*<", _read(root, "pom.xml"))
        if old:  # JDK 21 cannot target Java <= 7
            inst, exp = _jdk(8)
            pre = inst + chr(10) + exp + chr(10)
        build = (pre + "mvn -B -ntp -q -DskipTests -Dmaven.javadoc.skip=true -Dgpg.skip -Drat.skip=true "
                 "-Dcheckstyle.skip=true -Dspotless.check.skip=true -Denforcer.skip=true install || "
                 "mvn -B -ntp -q -DskipTests test-compile")
        sel = (" -Dtest=" + ",".join(names) + " -DfailIfNoTests=false -Dsurefire.failIfNoSpecifiedTests=false") if files else ""
        test = ((_jdk(8)[1] + chr(10) if old else "") +
                STALE_SUREFIRE + chr(10) +
                "mvn -B -ntp -fae -Dmaven.test.failure.ignore=true -Dcheckstyle.skip=true -Drat.skip=true "
                "-Denforcer.skip=true -Dspotless.check.skip=true" + sel + " test\n"
                "find . -path '*/surefire-reports/TEST-*.xml' | " + MERGE + " -")
        return Plan(lang, BASE_IMAGES[lang], build, test, "maven" + ("+scoped" if files else ""))
    if _has(root, "build.gradle", "build.gradle.kts", "settings.gradle", "settings.gradle.kts"):
        if _is_android(root):
            raise Unsupported("java: Android project (no Android SDK in the base image)")
        texts = _gradle_texts(root)
        blob = chr(10).join(texts)
        if re.search(r"org\.jetbrains\.intellij|intellijPlatform", blob):
            raise Unsupported("java: IntelliJ platform plugin build (downloads an IDE distribution)")
        if files and not fq:
            raise Unsupported("java: cannot derive test classes for gradle")
        # JDKs: toolchain requests (Gradle does not accept 21 for a 17 request) and the wrapper's own Gradle version
        # (JDK 21 needs Gradle >= 8.5; 7.3-8.4 run on 17, 5.x-7.2 on 11, older on 8)
        majors = set()
        for m in re.finditer(r"JavaLanguageVersion\.of\(\s*['\"]?(\d+)|jvmToolchain\(\s*(\d+)|languageVersion\s*(?:=|\.set\()\s*(?:JavaLanguageVersion\.of\(\s*)?(\d+)", blob):
            majors.add(int([g for g in m.groups() if g][0]))
        gw, use = "gradle", None
        if _has(root, "gradlew"):
            m = re.search(r"gradle-(\d+)\.(\d+)", _read(root, "gradle/wrapper/gradle-wrapper.properties"))
            if m:
                wv = (int(m.group(1)), int(m.group(2)))
                gw = "./gradlew"
                if wv < (8, 5):
                    use = 17 if wv >= (7, 3) else 11 if wv >= (5, 0) else 8
        bad = sorted(n for n in majors if n not in (8, 11, 17, 21))
        if bad:
            raise Unsupported("java: toolchain JDK %s not available" % bad)
        need = sorted((majors - {21}) | ({use} if use else set()))
        installs = [_jdk(n)[0] for n in need]
        env = _jdk(use)[1] + chr(10) if use else ""
        build = (chr(10).join(installs) + chr(10) if installs else "") + env + gw + " --no-daemon -q testClasses || " + gw + " --no-daemon -q classes"
        sel = "".join(" --tests " + shlex.quote(c) for c in fq) if files else ""
        test = (env + STALE_GRADLE + chr(10) + gw + " --no-daemon --continue test" + sel + " || true\n"
                "find . -path '*/build/test-results/*' -name 'TEST-*.xml' | " + MERGE + " -")
        return Plan(lang, BASE_IMAGES[lang], build, test, "gradle" + ("+scoped" if files else "") + ("+jdk%d" % use if use else ""))
    raise Unsupported("java: no maven/gradle build")


# -------------------------------------------------------------------------------------------- rust
def _rust_dir(root):
    """Directory of the cargo workspace/package: the root, else a Cargo.toml within two levels (prefer [workspace],
    then the one with the most .rs files); None if there is none."""
    if _has(root, "Cargo.toml"):
        return ""
    best, key_best = None, (-1, -1)
    for dp, dns, fns in os.walk(root):
        rel = os.path.relpath(dp, root)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        dns[:] = [d for d in dns if d not in (".git", "node_modules", "target", "vendor") and depth < 2]
        if "Cargo.toml" in fns and depth > 0:
            ws = 1 if "[workspace]" in _read(root, os.path.join(rel, "Cargo.toml")) else 0
            n = sum(1 for _, _, f2 in os.walk(dp) for x in f2 if x.endswith(".rs"))
            if (ws, n) > key_best:
                best, key_best = rel, (ws, n)
    return best


# crates whose build scripts need system packages the base image lacks -> Debian packages (matched against Cargo.lock/Cargo.toml)
RUST_NATIVE = (
    (r'name = "bindgen"|^bindgen[\s.=]', "clang libclang-dev"),               # pgdog, litebox: bindgen panics "Unable to find libclang"
    (r'name = "openssl-sys"', "libssl-dev pkg-config"),
    (r'name = "(prost-build|tonic-build|protobuf-codegen|protobuf-codegen-pure|protoc-rust)"|^(prost-build|tonic-build)[\s.=]', "protobuf-compiler"),
    (r'name = "cmake"', "cmake"),
)
# `rust-toolchain(.toml)` with `channel = "stable"` makes rustup add the listed components to the toolchain that the image ships in a
# lower layer; overlayfs cannot rename a directory out of a lower layer (EXDEV, "Invalid cross-device link").  Copying the toolchain
# up first (stellar-contracts) turns its directories into upper-layer ones.
RUST_COPYUP = ('RH="${RUSTUP_HOME:-$HOME/.rustup}"; for d in "$RH"/toolchains/*; do [ -d "$d" ] && cp -a "$d" "$d.cp" && rm -rf "$d" && mv "$d.cp" "$d"; done' )


# A committed Cargo.lock pins the crate versions of its day, and some of them no longer compile on the image's rustc (`time` < 0.3.35:
# E0282 "type annotations needed for Box<_>", arkade-os rust-sdk-54; `ethnum` 1.5.0: E0512, stellar-contracts-175).  When the build fails in
# a crate, only that crate moves (`cargo update -p`, semver-compatible); the loop ends as soon as nothing changes in the lock, i.e. the
# crate is one of the repository's own (a lint or an error in its code is not ours to fix).  The `fallback` resolver also honours the
# repository's own rust-version: with `rust-version = "1.63.0"` it locked `time` 0.3.20 (arkade-os rust-sdk-54, no committed lock), so when
# the update under `fallback` moves nothing, the crate is updated once more with the declared rust-version ignored (`allow`).
RUST_COMPILE = r"""swemera_cargo() {
  local i c
  for i in 1 2 3 4 5 6; do
    cargo test --no-run --workspace --all-targets > /tmp/swemera_cb.log 2>&1 && { cat /tmp/swemera_cb.log; return 0; }
    cat /tmp/swemera_cb.log
    c=$(sed 's/\x1b\[[0-9;]*m//g' /tmp/swemera_cb.log | sed -n 's/.*could not compile `\([^`]*\)`.*/\1/p' | head -1)
    [ -n "$c" ] && [ -f Cargo.lock ] && cp Cargo.lock /tmp/swemera_lock.bak || return 1
    cargo update -p "$c" > /tmp/swemera_cu.log 2>&1 || { cat /tmp/swemera_cu.log; return 1; }
    if cmp -s Cargo.lock /tmp/swemera_lock.bak; then
      CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS=allow cargo update -p "$c" > /tmp/swemera_cu.log 2>&1 || { cat /tmp/swemera_cu.log; return 1; }
      cmp -s Cargo.lock /tmp/swemera_lock.bak && return 1
    fi
    echo "swemera: compile of $c failed, updated only that crate in Cargo.lock" >&2
  done
  return 1
}"""


def _rust(root):
    sub = _rust_dir(root)
    if sub is None:
        raise Unsupported("rust: no Cargo.toml")
    pre, post = ("(cd " + shlex.quote(sub) + " && ", ")") if sub else ("", "")
    base = os.path.join(root, sub) if sub else root
    manifests = _read(base, "Cargo.lock") + _read(base, "Cargo.toml") + "".join(
        _read(os.path.join(base, d), "Cargo.toml") for d in sorted(os.listdir(base)) if os.path.isdir(os.path.join(base, d)))[:2000000]
    pkgs = sorted({p for rx, pk in RUST_NATIVE if re.search(rx, manifests, re.M) for p in pk.split()})
    head = ""
    if pkgs:
        head += "apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq --no-install-recommends " + " ".join(pkgs) + " >/dev/null 2>&1 || true" + chr(10)
    if _has(base, "rust-toolchain", "rust-toolchain.toml"):
        head += RUST_COPYUP + chr(10)
    # A repository without a Cargo.lock is resolved on the day we build it, and today's newest crates may need a compiler newer than the
    # image's ("rustc 1.94.0 is not supported by the following packages: parking_lot requires rustc 1.95", forgecode-351).  With
    # `fallback` cargo prefers the newest versions whose rust-version fits the installed compiler (cargo >= 1.84).
    resolver = "export CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS=fallback" + chr(10)
    build = (resolver + head + pre + "cargo fetch || true" + post + chr(10) + RUST_COMPILE + chr(10) +
             pre + "swemera_cargo || cargo test --no-run --workspace || true" + post)
    # The report is looked up under /testbed, not in <crate dir>/target: the gold patch of nexus-sdk-6 turns the crate directory into a
    # member of a new root workspace, so the target directory (and nextest's store) moves to /testbed/target.
    find = ("J=$(find /testbed \\( -name debug -o -name release -o -name .git -o -name node_modules \\) -prune -o "
            "-path '*/nextest/ci/junit.xml' -newer \"$T0\" -print -quit 2>/dev/null)")
    test = (resolver + 'T0=$(mktemp)' + chr(10) +
            pre + "cargo nextest run --workspace --no-fail-fast --config-file /opt/swemera/nextest.toml --profile ci || true" + post + chr(10) +
            find + chr(10) +
            'cp "$J" ' + JUNIT)   # no report newer than this run: cp fails (a stale report from an earlier run is not used)
    return Plan("rust", BASE_IMAGES["rust"], build, test, "nextest")


# -------------------------------------------------------------------------------------------- scala (sbt)
SBT_KEEP = r'''d=$(grep -a -o '"/[^"]*/bin/sbt"' /usr/local/bin/sbt 2>/dev/null | tr -d '"' | xargs -r dirname | xargs -r dirname)
if [ -n "$d" ] && [ -x "$d/bin/sbt" ] && [ ! -d /opt/swemera/sbt ]; then
  mkdir -p /opt/swemera/sbt && cp -a "$d/." /opt/swemera/sbt/ && { echo '#!/usr/bin/env sh'; echo 'exec /opt/swemera/sbt/bin/sbt "$@"'; } > /usr/local/bin/sbt
fi'''


SBT_TAG = "v999.0.0"


def _sbt(root, files=None):
    """sbt build (the scala image ships sbt 1.10.7).  sbt writes JUnit XML to <project>/target/test-reports by default."""
    # The image's sbt is a coursier launcher that execs a distribution under /root/.cache, and the task Dockerfile's sanitizer runs
    # `rm -rf /root/.cache`: "sbt: not found" in the gate.  Keep the distribution and the dependency cache under /opt/swemera instead.
    keep = SBT_KEEP
    opts = ('export SBT_OPTS="-Xmx2560m -Xss4m -Dsbt.color=false -Dsbt.supershell=false" COURSIER_CACHE=/opt/swemera/coursier' + chr(10) +
            # sbt-dynver / sbt-git derive the version from git tags; the task snapshot is a fresh one-commit repository without any.
            # dynver's assertTagVersion (playframework) needs a tag on HEAD, and sbt-typelevel refuses a version below its
            # tlBaseVersion (fs2 3.10, cats 2.12, http4s 0.23): a v0.0.0 tag fails the second, so the tag is far above any base version.
            "git tag -f " + SBT_TAG + " >/dev/null 2>&1 || true")
    sbt = "sbt -batch"
    build = keep + chr(10) + opts + chr(10) + sbt + " Test/compile || " + sbt + " compile"
    if files:
        names, fq = _java_classes(files)
        sel = " ".join(fq or ["*" + n for n in names])
        run = sbt + " " + shlex.quote("testOnly " + sel)
    else:
        run = sbt + " test"
    clean = "find . -type d -name test-reports -path '*/target/*' -prune -exec rm -rf {} +"
    test = (opts + chr(10) + clean + chr(10) + run + " || true" + chr(10) +
            "find . -path '*/target/test-reports/*' -name 'TEST-*.xml' | " + MERGE + " -")
    return Plan("scala", BASE_IMAGES["scala"], build, test, "sbt" + ("+scoped" if files else ""))


# --------------------------------------------------------------------------------------------- ruby
RUBY_NATIVE = {  # gem -> Debian packages with the headers its extension needs (the base image has the toolchain only)
    "pcaprub": "libpcap-dev", "pg": "libpq-dev", "mysql2": "default-libmysqlclient-dev", "sqlite3": "libsqlite3-dev",
    "charlock_holmes": "libicu-dev", "rugged": "cmake pkg-config libssl-dev", "curb": "libcurl4-openssl-dev", "rmagick": "libmagickwand-dev",
    "libxml-ruby": "libxml2-dev", "re2": "libre2-dev", "ffi": "libffi-dev", "nokogiri": "libxml2-dev libxslt1-dev", "xmlsec": "libxmlsec1-dev",
    "ruby-vips": "libvips-dev", "execjs": "", "psych": "libyaml-dev", "redcarpet": "", "eventmachine": "libssl-dev", "unf_ext": "",
}


# Rails apps keep their local configuration as templates (tracks: config/site.yml.tmpl); `git clean -fdx` between the eval steps removes the copies
RUBY_CONFIG_TEMPLATES = ('for t in config/*.yml.tmpl config/*.yml.sample config/*.yml.example config/*.rb.sample config/*.rb.example; do '
                         '[ -f "$t" ] && [ ! -e "${t%.*}" ] && cp "$t" "${t%.*}"; done; true')


# `bundle install` of a committed Gemfile.lock fails when an old locked gem cannot be built on this Ruby (devise-i18n: stringio 3.0.5).
# Re-resolving everything (dropping the lock) moves every dependency years forward (Rails 8 for a Rails 6 gem: ActiveSupport::ProxyObject
# is gone, activeresource-383), so first update only the gem that failed, `--conservative` (nothing else that the lock pins moves).
# The last resort is the old behaviour: no lock, era caps, a fresh resolution.
RUBY_BUNDLE_INSTALL = r"""GEMS='bundle install --jobs 4 --retry 3'
swemera_bundle() {
  local i g
  for i in 1 2 3 4 5 6; do
    $GEMS > /tmp/swemera_bi.log 2>&1 && { cat /tmp/swemera_bi.log; return 0; }
    cat /tmp/swemera_bi.log
    g=$(sed -n 's/.*An error occurred while installing \([^ ]*\) (.*/\1/p' /tmp/swemera_bi.log | head -1)
    [ -n "$g" ] && [ -f Gemfile.lock ] || return 1
    echo "swemera: bundle install failed on $g, updating only that gem" >&2
    bundle update --conservative "$g" > /tmp/swemera_bu.log 2>&1 && { cat /tmp/swemera_bu.log; return 0; }
    cat /tmp/swemera_bu.log
  done
  return 1
}
swemera_bundle || { echo 'swemera: bundle install failed, retrying without Gemfile.lock' >&2; rm -f Gemfile.lock
  [ -z "$SWEMERA_GEM_CAPS" ] || RUBYOPT="-r/opt/swemera/ruby/gemcap.rb" bundle lock >/dev/null 2>&1 || true; $GEMS; } || exit 1"""


# Rails family, first release of every minor: the gems of a repository without a committed lockfile are resolved as of the merge date
# (what a developer would have got then), so a Rails 6 gem is not tested on Rails 8 (activeresource-383: ActiveSupport::ProxyObject is
# gone).  Python gets the same from `uv --exclude-newer`; rubygems has no such switch, hence a cap `< first minor released after the merge`.
RAILS_RELEASES = (("5.0", "2016-06-30"), ("5.1", "2017-04-27"), ("5.2", "2018-04-09"), ("6.0", "2019-08-16"), ("6.1", "2020-12-09"),
                  ("7.0", "2021-12-15"), ("7.1", "2023-10-05"), ("7.2", "2024-08-09"), ("8.0", "2024-11-07"), ("8.1", "2025-10-22"))
RAILS_GEMS = ("rails", "railties", "activesupport", "activerecord", "actionpack", "actionview", "actionmailer", "activejob", "activemodel",
              "actioncable", "activestorage", "actiontext", "actionmailbox")


def _rails_caps(text, cutoff):
    """['rails=< 7.1', ...] for the Rails gems the (lower-cased) manifest text names; [] without a merge date."""
    nxt = next((v for v, d in RAILS_RELEASES if d > (cutoff or "")[:10]), None) if cutoff else None
    return [g + "=< " + nxt for g in RAILS_GEMS if nxt and re.search(r"[\"']" + g + r"[\"']|^\s+" + g + r" \(", text, re.M)]


def _ruby(root, files=None, hint=None, cutoff=None):
    gemspecs = [f for f in os.listdir(root) if f.endswith(".gemspec")]
    if not (_has(root, "Gemfile") or gemspecs):
        raise Unsupported("ruby: no Gemfile/gemspec")
    text = (_read(root, "Gemfile") + _read(root, "Gemfile.lock") + "".join(_read(root, g) for g in gemspecs)).lower()
    spec_dir, test_dir = os.path.isdir(os.path.join(root, "spec")), os.path.isdir(os.path.join(root, "test"))
    hs = hint or files or []  # the test patch decides when both frameworks are present
    if any(re.search(r"(^|/)spec/|_spec\.rb$", f) for f in hs) and spec_dir:
        fw = "rspec"
    elif any(re.search(r"(^|/)test/|(_test|(^|/)test_[^/]*)\.rb$", f) for f in hs) and test_dir:
        fw = "test-unit" if "test-unit" in text and "minitest" not in text else "minitest"
    elif spec_dir and ("rspec" in text or not test_dir):
        fw = "rspec"
    elif test_dir:
        fw = "test-unit" if "test-unit" in text and "minitest" not in text else "minitest"
    else:
        raise Unsupported("ruby: no spec/ or test/ directory")
    if fw == "rspec" and "rspec" not in text and re.search(r"\bbacon\b", text):
        raise Unsupported("ruby: spec/ directory run by bacon, not rspec")   # cocoapods/xcodeproj
    pre = []
    if re.search(r"bundler[\"']?\s*,\s*[\"'](?:~>|>=|<|=)?\s*[12]\.|bundled with\s+2\.", text):
        # the image ships bundler 4, which a Gemfile/gemspec constraint (< 3, ~> 2) or the lockfile rejects
        pre.append("gem install bundler -v 2.5.23 --no-document || gem install bundler -v 2.5.23 --no-document --user-install")
        pre.append("export BUNDLER_VERSION=2.5.23")
    # Rails <= 7.0 (activesupport) uses ::Logger without requiring it and relied on concurrent-ruby requiring it; concurrent-ruby >= 1.3.5
    # does not, so `bundle install`ed apps die with "uninitialized constant ActiveSupport::LoggerThreadSafeLevel::Logger" on Ruby 3.3
    # (tracks-2706).  Only for those: a locked logger gem newer than the default one cannot be activated after it.
    if re.search(r"activesupport \((?:[0-6]\.|7\.0\.)", text) and not re.search(r"^\s+logger \(", text, re.M):
        # (a lockfile that pins logger >= the default gem would fail "You have already activated logger 1.6.0": zendesk_api_client_rb)
        # decided on the lockfile as it is when the command runs: if the build had to drop the committed lock (devise-i18n), the fresh
        # one pins a logger gem newer than the default and the preload would fail it (zendesk_api_client_rb)
        pre.append("if grep -qE '^    activesupport \\(([0-6]\\.|7\\.0\\.)' Gemfile.lock 2>/dev/null && ! grep -qE '^    logger \\(' Gemfile.lock; then "
                   "export RUBYOPT=\"-rlogger${RUBYOPT:+ $RUBYOPT}\"; fi")
    pkgs = sorted({pk for g, pk in RUBY_NATIVE.items() if re.search(r"^\s+" + re.escape(g) + r" \(|gem ['\"]" + re.escape(g) + r"['\"]", text, re.M)})
    if re.search(r"\bragel\b", _read(root, "Rakefile")):
        pkgs = sorted(set(pkgs) | {"ragel"})  # puma: the C parser is regenerated whenever the .rl files look newer than the .c
    if pkgs:
        pre.append("apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq --no-install-recommends " + " ".join(pkgs) + " >/dev/null 2>&1 || true")
    svc = []
    if re.search(r"\bredis\b", text):  # sidekiq, resque...: the tests talk to a local redis
        pre.append("apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq --no-install-recommends redis-server >/dev/null 2>&1 || true")
        svc.append("(redis-server --daemonize yes --save '' >/dev/null 2>&1 || true); sleep 1")
    caps = (["minitest=< 5.25"] if fw == "minitest" else []) + _rails_caps(text, cutoff)  # minitest 6 has no plugin autoload (see the hook)
    # Rails <= 7.0 relies on concurrent-ruby requiring ::Logger, which concurrent-ruby >= 1.3.5 no longer does.  A fresh resolution (no
    # committed lock, or the lock had to be dropped) of such a Rails therefore also caps it (tracks-2706: its lock needs libv8 3.16, so it is dropped)
    if re.search(r"activesupport \((?:[0-6]\.|7\.0\.)", text) or any(
            tuple(map(int, c.rsplit(" ", 1)[1].split("."))) <= (7, 1) for c in caps if not c.startswith("minitest")):
        caps.append("concurrent-ruby=< 1.3.5")
    prefix = chr(10).join(pre) + (chr(10) if pre else "")
    cfg = RUBY_CONFIG_TEMPLATES + chr(10)
    build = prefix + cfg + ("if [ ! -f Gemfile ]; then { echo 'source \"https://rubygems.org\"'; echo gemspec; echo 'gem \"rake\"'; echo 'gem \"" +
             ("rspec" if fw == "rspec" else "minitest") + "\"'; } > Gemfile; fi" + chr(10) +
             (("export SWEMERA_GEM_CAPS=" + shlex.quote(";".join(caps)) + chr(10) +
               "[ -f Gemfile.lock ] || RUBYOPT=\"-r/opt/swemera/ruby/gemcap.rb\" bundle lock >/dev/null 2>&1 || echo 'swemera: bundle lock with era caps failed' >&2" + chr(10)) if caps else "") +
             RUBY_BUNDLE_INSTALL + "".join(chr(10) + l for l in pre if l.startswith("if grep")))  # (the lock may have changed)
    if re.search(r"rake-compiler|extensiontask", text + _read(root, "Rakefile").lower()) or any(
            f == "extconf.rb" for _dp, _dn, fns in os.walk(os.path.join(root, "ext")) for f in fns):
        build += chr(10) + "bundle exec rake compile || true"  # C extensions (puma, nokogiri-style gems) must be compiled before the tests load them
    if fw == "rspec":
        build += chr(10) + "gem install --no-document --install-dir /opt/swemera/gems rspec_junit_formatter -v 0.6.0 || exit 1"
        test = ("export RUBYLIB=\"$(ls -d /opt/swemera/gems/gems/rspec_junit_formatter-*/lib | head -1)${RUBYLIB:+:$RUBYLIB}\"" + chr(10) +
                (_existing(files, JUNIT) if files else "") +
                "bundle exec rspec -r rspec_junit_formatter --format progress --format RspecJunitFormatter --out " + JUNIT +
                (' "$@"' if files else "") + " || true")
        var = "rspec"
    else:
        loader = ("ARGV.each { |f| require File.expand_path(f) if File.exist?(f) }" if files else
                  "Dir.glob('test/**/{*_test,test_*}.rb').sort.each { |f| require File.expand_path(f) }")
        helper = " -r/opt/swemera/ruby/swemera_testunit.rb" if fw == "test-unit" else ""  # test-unit: explicit helper (no plugin discovery)
        if not files and fw == "minitest" and "TestTask" in _read(root, "Rakefile"):
            run = "bundle exec rake test"
        else:
            run = "bundle exec ruby -Ilib -Itest" + helper + " -e " + shlex.quote(loader) + (' "$@"' if files else "")
        # MT_COMPAT=1: minitest 5.19..5.24 only defines the old `MiniTest` constant with it (mocha 1.x adapters, gollum-1941)
        hook = " RUBYOPT=\"-r/opt/swemera/ruby/swemera_minitest.rb${RUBYOPT:+ $RUBYOPT}\"" if fw == "minitest" else ""  # minitest 6: no plugin autoload
        test = ("export RUBYLIB=\"/opt/swemera/ruby${RUBYLIB:+:$RUBYLIB}\" SWEMERA_JUNIT=" + JUNIT + " MT_COMPAT=1" + hook + chr(10) +
                (_existing(files, JUNIT) if files else "") + run + " || true")
        var = fw
    test = "".join(l + chr(10) for l in pre if l.startswith(("export ", "if grep"))) + cfg + "".join(l + chr(10) for l in svc) + test
    return Plan("ruby", BASE_IMAGES["ruby"], build, test, var + ("+scoped" if files else ""))


# ---------------------------------------------------------------------------------------------- c / c++
def _cmake_files(root):
    """CMakeLists.txt plus the .cmake / CMakeLists.txt files of cmake/, CMake/, tests/, test/ (relative paths)."""
    cands = ["CMakeLists.txt"]
    for sub in ("cmake", "CMake", "tests", "test"):
        d = os.path.join(root, sub)
        if os.path.isdir(d):
            cands += [os.path.join(sub, f) for f in sorted(os.listdir(d))[:60] if f.endswith((".cmake", "CMakeLists.txt"))]
    return cands


def _cmake_option_names(root):
    return [m.group(1) for rel in _cmake_files(root)
            for m in re.finditer(r"(?im)^\s*(?:cmake_dependent_)?option\s*\(\s*([A-Za-z0-9_]+)", _read_bounded(root, rel)[:400000])]


_NEGATED = re.compile(r"(?:^|_)(?:NO|DISABLE|DISABLED|SKIP|WITHOUT|OMIT)(?:_|$)")
# documentation / man page / SELinux-policy switches (token-bounded: DOC, DOCS, MAN, MAN_PAGES, GTK_DOC, API_DOCS, DOXYGEN, SELINUX, ...)
_DOC_SWITCH = re.compile(r"(?:^|_)(?:DOCS?|DOCUMENTATION|MANUAL|MANS?|MANPAGES?|MAN_PAGES?|APIDOCS?|API_DOCS?|GTK_?DOCS?|GI_?DOCGEN|DOXYGEN|SPHINX|"
                         r"DOCBOOK|XMLTO|DEVHELP|SELINUX)(?:_|$)")


# Names that are about something else than running the tests, whatever else they say: coverage, sanitizers, fuzzing, benchmarks, install/package steps,
# examples, docs, valgrind, header checks, static analysis (cppcheck, clang-tidy, lint, include-what-you-use, ABI compatibility = abidiff), -Werror and
# formatting/style checks.  The static-analysis tools are `find_program(... REQUIRED)` or change the compile line: switching them ON fails the configure
# step or the build (ENABLE_CPPCHECK, ENABLE_ABI_CHECK).  ABI/ASAN/... are matched as whole tokens, the rest as substrings.
_NON_TEST = re.compile(r"COVER|SANITIZ|FUZZ|BENCH|INSTALL|EXAMPLE|DOC|VALGRIND|MEMCHECK|HEADERS|PACKAGE|CPPCHECK|TIDY|LINT|IWYU|INCLUDE_WHAT_YOU_USE|WERROR|STATIC_ANALY|ANALYZER|"
                       r"(?:^|_)(?:ABI|ASAN|UBSAN|TSAN|MSAN|LSAN|FORMAT|FORMATTING|STYLE)(?:_|$)")
# Names that change the compiled code or add run-time checks; they only count as test switches when the name also says TEST (BUILD_RUNTIME_TESTS)
_NON_TEST_UNLESS_TEST = re.compile(r"RUNTIME|ASSERT|BOUNDS|(?:^|_)(?:MEMORY|LEAK|LEAKS|PARANOID|DEBUG)(?:_|$)")
# A "check" without "test" is a test switch only as BUILD_CHECK(S) / ENABLE_CHECK(S) / [PREFIX_]WITH_CHECKS / CHECKS_ENABLE (autotools `make check` style):
# ENABLE_TYPE_CHECKS, WITH_BOUNDS_CHECKING, ENABLE_ABI_CHECK say what is checked and are not test runs.
_CHECK_SWITCH = re.compile(r"^(?:[A-Z0-9]+_)*(?:BUILD|ENABLE|WITH|DO|RUN|USE)_CHECKS?$|^CHECKS?_(?:BUILD|ENABLE|ENABLED|ON)$")


def _is_test_switch(name):
    u = name.upper().replace("-", "_")
    if _NEGATED.search(u) or _NON_TEST.search(u):
        return False
    if "TEST" in u:
        return not _NON_TEST_UNLESS_TEST.search(u) or bool(re.search(r"TESTS?(?:_|$)", u))
    return "CHECK" in u and bool(_CHECK_SWITCH.match(u))


def _is_doc_switch(name):
    u = name.upper().replace("-", "_")
    return bool(_DOC_SWITCH.search(u) and not _NEGATED.search(u) and not re.search(r"TEST|CHECK", u))


_IF_SUBDIR = re.compile(r"(?is)\bif\s*\(\s*([A-Za-z0-9_]+)\s*\)\s*(?:#[^\n]*\n\s*)*add_subdirectory\s*\(\s*[\"']?([^\s)$\"']+)")


def _cmake_dead_options(root):
    """option() names that guard nothing but `add_subdirectory(<literal dir>)` of a directory this checkout does not have (realm-core:
    `if (REALM_BUILD_TEST_CLIENT) add_subdirectory(test/client)`): switching them ON breaks the configure step."""
    dead = set()
    for rel in _cmake_files(root):
        base = os.path.dirname(rel)
        for m in _IF_SUBDIR.finditer(_read_bounded(root, rel)[:400000]):
            if not os.path.isdir(os.path.join(root, base, m.group(2))):
                dead.add(m.group(1))
    return dead


def _cmake_test_options(root, top=None):
    """-D flags enabling the test targets: BUILD_TESTING plus every option() of the root files whose name looks like a test switch (_is_test_switch; not a
    dead one, see _cmake_dead_options) plus the switches of the rest of the project (_cmake_more_switches).  `top` = the repository root when `root` is
    a project directory below it (its .gitmodules names the vendored directories).  Not the switches of an accelerator backend (_cmake_accelerator_options),
    and not a `X_TESTS` switch whose feature switch `X` is an option that is OFF (hiredis: ENABLE_SSL_TESTS needs ENABLE_SSL): the feature switch is
    turned on too when the project's CI sets it, else the tests of the feature are left out."""
    names = {"BUILD_TESTING"}
    dead = _cmake_dead_options(root)
    names.update(n for n in _cmake_option_names(root) if _is_test_switch(n) and n not in dead)
    names |= _cmake_more_switches(root, top) - dead
    names |= _cmake_ci_switches(root, top) - dead
    defaults = _cmake_option_defaults(root)
    if defaults:
        ci = _ci_cmake_truthy(root, top)
        for n in sorted(names):
            for p in _cmake_feature_parents(n, defaults):
                if defaults.get(p) in _CMAKE_FALSE:
                    if p in ci:
                        names.add(p)
                    else:
                        names.discard(n)
                        break
    # (after the parent loop: a CI-enabled parent such as ENABLE_CUDA must not bring the backend back; and no test switch of an accelerator backend either)
    names = {n for n in names if n not in set(_cmake_accelerator_options(root)) and not _ACCELERATOR.search(n.upper())}
    return sorted(names)


_CMAKE_FALSE = frozenset(("OFF", "FALSE", "NO", "0", "N"))
_CMAKE_TRUE = frozenset(("ON", "TRUE", "YES", "1", "Y"))
# Accelerator backends the images cannot have (no CUDA / Level Zero / ROCm / SYCL SDK, no GPU): a default-ON option that builds one fails the configure step
# (unified-memory-framework: UMF_BUILD_CUDA_PROVIDER, UMF_BUILD_LEVEL_ZERO_PROVIDER).  OpenCL and Vulkan are not in the list: their headers and loaders are
# apt packages, so a missing one is an ordinary dependency (ccdeps), not an unavailable backend.
_ACCELERATOR = re.compile(r"(?:^|_)(?:CUDA|LEVEL_?ZERO|ROCM|HIP|SYCL|DPCPP)(?:_|$)")


def _cmake_option_defaults(root):
    """{option name: its literal default, upper case} of the option() / cmake_dependent_option() calls in the root files (a computed default is left out)"""
    out = {}
    for rel in _cmake_files(root):
        for m in re.finditer(r'(?im)^\s*(?:cmake_dependent_)?option\s*\(\s*([A-Za-z0-9_]+)\s+("[^"]*"|[^\s")]+)\s+([^\s)]+)', _read_bounded(root, rel)[:400000]):
            v = m.group(3).strip('"').upper()
            if v in _CMAKE_FALSE or v in _CMAKE_TRUE:
                out.setdefault(m.group(1), v)
    return out


def _cmake_accelerator_options(root):
    """option() names of the root files that build an accelerator backend (_ACCELERATOR) and default ON: the plan turns them OFF"""
    return sorted(n for n, v in _cmake_option_defaults(root).items() if v in _CMAKE_TRUE and _ACCELERATOR.search(n.upper()) and not _NEGATED.search(n.upper()))


def _cmake_feature_parents(name, defaults):
    """options (of `defaults`) that name the feature a test switch tests: the name without its TEST word (ENABLE_SSL_TESTS -> ENABLE_SSL, SSL_TESTS -> SSL)"""
    toks = name.upper().split("_")
    out = []
    for i, t in enumerate(toks):
        if t in ("TEST", "TESTS", "TESTING"):
            rest = toks[:i] + toks[i + 1:]
            if rest and any(r not in ("BUILD", "ENABLE", "WITH", "USE", "DO", "RUN") for r in rest):
                p = "_".join(rest)
                if p != name.upper() and p in defaults:
                    out.append(p)
            break
    return out


def _ci_cmake_truthy(root, top=None):
    """names of the cmake -D flags that the project's CI sets to a true value"""
    out = set()
    for _n, t in _ci_files(root, top):
        out |= {n for n, v in _ci_cmake_flags(t).items() if v.upper() in _CMAKE_TRUE}
    return out


# ---- test switches the option()-in-the-top-files scan misses (2026-11-09, ctest "No tests were found!!!" in 89 of 94 candidates with an empty gold report)
#
# Which CMake files are scanned: the ones the build reads, found by following add_subdirectory() and include() from the root CMakeLists.txt (no depth
# limit; a file nothing includes is not part of the build).  Code that is not the project's own is left out:
#  * BUNDLED: a path component named like a vendor directory (third_party, 3rdparty, external, ext, contrib, vendor, deps, ...) or a path listed in
#    .gitmodules (a submodule is somebody else's repository): not read, not followed.  Their switches (FMT_TEST, CATCH_BUILD_TESTING) test that
#    library, and turning them on builds and registers the library's own test suite in ctest.
#  * SHARED: a component named lib / libs / library / libraries holds the project's own code in some repositories and bundled libraries in others;
#    and a directory below the root with its own project() whose name is not the root project's (name prefix, see _name_prefix) is a component or a
#    bundled library.  A bundled library prefixes its switches with its own name, the project's own components with the project's (FKYAML_BUILD_TEST,
#    SPHERICART_BUILD_TESTS in a sphericart/ component), so a SHARED directory only contributes switches that start with the root project's name
#    (at a token boundary), and a directory with a foreign project() also the generic ones (BUILD_TESTS, ENABLE_TESTING, BUILD_UNIT_TESTS):
#    those are what a project-less tests/ directory defines too.  The directory name alone cannot tell the two cases apart.
CMAKE_BUNDLED_DIRS = frozenset(("third_party", "third-party", "thirdparty", "3rdparty", "3rd_party", "3rd-party", "external", "externals", "extern", "ext",
                                "contrib", "vendor", "vendors", "deps", "dependencies", "submodules", "subprojects", "_deps", "node_modules", "build"))
CMAKE_SHARED_DIRS = frozenset(("lib", "libs", "library", "libraries"))
# a value, not a switch: setting it to ON would break the configure step
_NOT_A_SWITCH = re.compile(r"TIMEOUT|(?:^|_)(?:DIR|DIRS|PATH|PATHS|VERSION|FILE|FILES|NAME|NAMES|SOURCE|SOURCES|TARGET|TARGETS|ARGS|FLAGS|OUTPUT|PREFIX|URL|REGEX|"
                           r"EXECUTABLE|COMMAND|COMMANDS|SUFFIX|LIST|FOUND|AVAILABLE|DEFAULT|MODE|TYPE|STANDARD|LEVEL|FILTER|EXTENSIONS?|LIBRARIES|LIBRARY|INCLUDE|INCLUDES|INCLUDED|"
                           r"MAX|THREADS|DESTINATION|COUNT|SIZE|MULTIPLIER|SEED|RESULT|DESCRIPTOR|DATA|PASSED|ARCHITECTURE|PREFIXES)(?:_|$)|^HAVE_|^GTEST_")
# option, cmake_dependent_option, set_option, pika_option, option_if_not_defined: (name, description, default)
_OPTION_CMD = re.compile(r"(?im)^[ \t]*(?:[A-Za-z0-9]+_)*option(?:_[A-Za-z0-9]+)*[ \t]*\(\s*([A-Za-z][A-Za-z0-9_]*)(?:\s+\"[^\"]*\"(?:\s+([^\s)\"]+))?)?")
_BOOL_DEFAULT = frozenset(("ON", "OFF", "TRUE", "FALSE", "YES", "NO", "Y", "N", "0", "1", "IGNORE", "NOTFOUND"))
# an undefined name that an if() tests is only taken when it reads like a switch that runs tests (a TEST word; *_CHECK names are not taken here)
_TESTED_SWITCH = re.compile(r"^(?:[A-Z0-9]+_)*(?:(?:BUILD|ENABLE|WITH|WITHOUT|DO|RUN|USE)_(?:[A-Z0-9]+_)*(?:TESTS?|TESTING)|(?:TESTS?|TESTING)_(?:BUILD|ENABLE|ENABLED|ON))(?:_[A-Z0-9]+)*$")
# a switch without any project word: BUILD_TESTS, ENABLE_TESTING, BUILD_UNIT_TESTS, WITH_TESTS
_GENERIC_SWITCH = re.compile(r"^(?:BUILD|ENABLE|WITH|DO|RUN|USE)_(?:(?:UNIT|ALL|C|CXX|CPP)_)?(?:TESTS?|TESTING)$")
_SET_CACHE_BOOL = re.compile(r"(?is)\bset\s*\(\s*([A-Za-z][A-Za-z0-9_]*)\s+[^()]*?\bCACHE\s+BOOL\b")
_SET_CACHE_OTHER = re.compile(r"(?is)\bset\s*\(\s*([A-Za-z][A-Za-z0-9_]*)\s+[^()]*?\bCACHE\s+(?:STRING|PATH|FILEPATH)\b")
_IF_COND = re.compile(r"(?is)\b(?:if|elseif|while)\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)")
_ADD_SUBDIR = re.compile(r"(?is)\badd_subdirectory\s*\(\s*(\"[^\"]*\"|[^\s)]+)")
_INCLUDE_CMD = re.compile(r"(?is)\binclude\s*\(\s*(\"[^\"]*\"|[^\s)]+)")
_PROJECT_CMD = re.compile(r"(?im)^[ \t]*project\s*\(\s*[\"']?([A-Za-z0-9_.+-]+)")
_ADD_TEST_CMD = re.compile(r"(?is)\b(?:add_test|pytest_discover_tests)\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)")
_CMAKE_DIR_VARS = (("${CMAKE_CURRENT_SOURCE_DIR}", "cur"), ("${CMAKE_CURRENT_LIST_DIR}", "cur"), ("${CMAKE_SOURCE_DIR}", "root"), ("${PROJECT_SOURCE_DIR}", "root"),
                   ("${CMAKE_HOME_DIRECTORY}", "root"))


def _cmake_text(root, rel):
    """The file's commands without whole-line comments (a commented-out add_subdirectory() is not followed)."""
    return re.sub(r"(?m)^[ \t]*#.*$", "", _read_bounded(root, rel)[:400000])


def _name_prefix(name, project):
    """True when the switch `name` starts with the project's name at a token boundary (FKYAML_BUILD_TEST for project(fkYAML), MYLIB_ENABLE_X for my-lib)."""
    p = re.sub(r"[^A-Z0-9]", "", project.upper())
    if len(p) < 2:
        return False
    acc = ""
    for tok in name.upper().split("_"):
        acc += tok
        if acc == p:
            return True
        if len(acc) >= len(p):
            return False
    return False


def _gitmodule_dirs(root, top):
    """Submodule paths of .gitmodules (in `top`, the repository root), relative to `root`."""
    out = []
    base = os.path.relpath(root, top).replace(os.sep, "/") if top else "."
    for m in re.finditer(r"(?m)^\s*path\s*=\s*(\S+)", _read_bounded(top or root, ".gitmodules")):
        p = posixpath.normpath(m.group(1).strip().strip("\"'"))
        if base != ".":
            if not p.startswith(base + "/"):
                continue
            p = p[len(base) + 1:]
        if p and p != "." and not p.startswith(".."):
            out.append(p)
    return out


def _cmake_reach(root, top=None):
    """[(relative path, level)] of the CMakeLists.txt / *.cmake files the build of `root` reads and that are the project's own (see the comment above
    CMAKE_BUNDLED_DIRS), shallowest first.  Level 0 = the project's own directory, 1 = below a foreign project(), 2 = a SHARED directory.
    An add_subdirectory() / include() whose path cannot be resolved without running CMake (`add_subdirectory(${dir})`) makes every child directory with
    a CMakeLists.txt of that directory reachable.  The conditions of if() are not evaluated: both arms are followed."""
    subm = _gitmodule_dirs(root, top)
    cache = {}

    def bundled(d):
        if any(part.lower() in CMAKE_BUNDLED_DIRS or part.startswith(".") for part in d.split("/") if part and part != "."):
            return True
        return any(d == m or d.startswith(m + "/") for m in subm)

    def isfile(rel):
        return os.path.isfile(os.path.join(root, rel))

    def resolve(arg, cur):
        """`arg` as a path relative to `root` ('' = the root), None when it needs CMake's variables or leaves the tree"""
        arg, base = arg.strip().strip("\""), cur
        for var, kind in _CMAKE_DIR_VARS:
            if arg.startswith(var):
                base, arg = (cur if kind == "cur" else ""), arg[len(var):].lstrip("/") or "."
                break
        if "$" in arg or "@" in arg or not arg or arg.startswith("/"):
            return None
        p = posixpath.normpath(posixpath.join(base, arg))
        if p == ".." or p.startswith("../"):
            return None
        return "" if p == "." else p

    modules = []     # lazily: every *.cmake outside the bundled directories (include(Name) finds Name.cmake along CMAKE_MODULE_PATH)

    def module_files(name):
        if not modules:
            modules.append({})
            for dp, dns, fns in os.walk(root):
                rel = os.path.relpath(dp, root).replace(os.sep, "/")
                dns[:] = sorted(d for d in dns if not bundled(posixpath.normpath(posixpath.join(rel, d))))
                for fn in fns:
                    if fn.endswith(".cmake"):
                        modules[0].setdefault(fn, []).append(posixpath.normpath(posixpath.join(rel, fn)))
        return modules[0].get(name + ".cmake", [])

    def project_of(d):
        if d not in cache:
            m = _PROJECT_CMD.search(_cmake_text(root, posixpath.join(d, "CMakeLists.txt")) if isfile(posixpath.join(d, "CMakeLists.txt")) else "")
            cache[d] = m.group(1) if m else ""
        return cache[d]

    rootname = project_of("")

    def level(fd):
        parts = [p.lower() for p in fd.split("/") if p]
        if any(p in CMAKE_SHARED_DIRS for p in parts):
            return 2
        d = ""
        for p in parts:                     # every directory from the root's child to the file's own: a project() of a different name makes it a component
            d = posixpath.join(d, p)
            nm = project_of(d)
            # (a subproject whose name is the root's or extends / shortens it at a token boundary is the project's own main library: root sphericart_meta,
            # subproject sphericart; any other name is a component or a bundled library)
            if nm and not (_name_prefix(nm.replace("-", "_"), rootname) or _name_prefix(rootname.replace("-", "_"), nm)):
                return 1
        return 0

    out, seen, todo = [], set(), ["CMakeLists.txt"]
    while todo:
        rel = todo.pop(0)
        if rel in seen or not isfile(rel):
            continue
        seen.add(rel)
        fd = posixpath.dirname(rel)
        out.append((rel, level(fd)))
        text = _cmake_text(root, rel)
        for m in _ADD_SUBDIR.finditer(text):
            d = resolve(m.group(1), fd)
            if d is None:
                if "$" in m.group(1):
                    try:
                        kids = sorted(os.listdir(os.path.join(root, fd)))
                    except OSError:
                        kids = []
                    for k in kids:
                        kd = posixpath.join(fd, k)
                        if os.path.isdir(os.path.join(root, kd)) and not bundled(kd):
                            todo.append(posixpath.join(kd, "CMakeLists.txt"))
            elif not bundled(d):
                todo.append(posixpath.join(d, "CMakeLists.txt"))
        for m in _INCLUDE_CMD.finditer(text):
            arg = m.group(1).strip("\"")
            if arg.endswith(".cmake") or "/" in arg:
                for base in (fd, ""):
                    f = resolve(arg, base)
                    if f and isfile(f):
                        if not bundled(posixpath.dirname(f)):
                            todo.append(f)
                        break
            elif re.fullmatch(r"[A-Za-z0-9_+.-]+", arg):
                todo.extend(f for f in module_files(arg) if not bundled(posixpath.dirname(f)))
    out.sort(key=lambda t: (t[0].count("/"), t[0]))
    return out


def _switch_allowed(name, lvl, project):
    if lvl == 0:
        return True
    return _name_prefix(name, project) or (lvl == 1 and bool(_GENERIC_SWITCH.match(name)))


def _cmake_more_switches(root, top=None):
    """Test switches that `option()` in the root files does not show: an option()-like command (set_option, pika_option, option_if_not_defined, ...) or
    `set(X OFF CACHE BOOL ...)` in any CMakeLists.txt / *.cmake the build reads (_cmake_reach), and the test-looking names that an if()/elseif() condition
    tests (the project reads them from the cache or from an include we cannot see).  Names defined as a STRING / PATH cache value, value-like names, and the
    switches of an if(X) add_subdirectory(<missing directory>) are left out, as are the ones a vendored or foreign directory defines (_switch_allowed)."""
    best, other, dead = {}, set(), set()          # best: name -> lowest level of a file that defines it
    rootname = (_PROJECT_CMD.search(_cmake_text(root, "CMakeLists.txt")) or [None, ""])[1]
    for rel, lvl in _cmake_reach(root, top):
        text = _cmake_text(root, rel)
        names = {m.group(1) for m in _OPTION_CMD.finditer(text) if not m.group(2) or m.group(2).upper() in _BOOL_DEFAULT or m.group(2).startswith("$")}
        names.update(m.group(1) for m in _SET_CACHE_BOOL.finditer(text))
        for m in _IF_COND.finditer(text):
            names.update(t for t in re.findall(r"[A-Z][A-Z0-9_]+", m.group(1)) if _TESTED_SWITCH.match(t))
        names.update(_cmake_guards(text)[0])
        for n in names:
            best[n] = min(best.get(n, 9), lvl)
        other.update(m.group(1) for m in _SET_CACHE_OTHER.finditer(text))
        base = os.path.dirname(rel)
        for m in _IF_SUBDIR.finditer(text):
            if not os.path.isdir(os.path.join(root, base, m.group(2))):
                dead.add(m.group(1))
    return {n for n, lvl in best.items() if n not in other and n not in dead and n.upper() == n and _is_test_switch(n) and not _NOT_A_SWITCH.search(n)
            and not n.startswith("CMAKE_") and _switch_allowed(n, lvl, rootname)}


# ---- plain-variable test guards and the CI's -D flags (2026-11-10, ccdiag B1: small-33/43, universal_robots_client_library-172/269)
#
# `if(BUILDING_TESTS) enable_testing() add_subdirectory(tests) endif()` has no option() and no BUILD/ENABLE/WITH verb, and `if(NOT SMALL_DEVELOPER_MODE) return()`
# in front of `option(SMALL_BUILD_TESTS ...)` hides that option unless the developer mode is on.  The project's CI knows how it runs its tests: its `-D<NAME>=<value>`
# cmake flags are read (_cmake_ci_switches) and the test related ones are passed too.
_CMAKE_GUARD_CMD = re.compile(r"(?is)\b(if|elseif|else|endif|add_subdirectory|enable_testing|include|option|return)\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)")
_CMAKE_GUARD_VAR = re.compile(r"^\s*(NOT\s+)?(?:\$\{)?([A-Z][A-Z0-9_]*)\}?\s*$")
_TEST_DIR_NAME = re.compile(r"(?i)(?:^|[-_])(?:tests?|testing|unittests?|utests?)(?:$|[-_])")
# Words (whole name tokens) of suites that need hardware, a network, a service or a long time: a CI flag that enables them is never taken (urclient: INTEGRATION_TESTS
# "require a robot reachable at 192.0.2.10", every gtest case becomes a 300 s ctest test that hangs on the bridge network).  External resources: INTEGRATION,
# HARDWARE, HW, ROBOT, NETWORK, ONLINE, LIVE, REMOTE, DEVICE, E2E, MANUAL.  Timeout risk (ctest gives every test 300 s): SLOW, STRESS, PERF, PERFORMANCE.  SYSTEM and
# ACCEPTANCE are left out on purpose: they name ordinary offline suites in many projects.
_EXTERNAL_SUITE = re.compile(r"(?:^|_)(?:INTEGRATION|HARDWARE|HW|ROBOT|NETWORK|ONLINE|LIVE|REMOTE|DEVICE|E2E|MANUAL|SLOW|STRESS|PERF|PERFORMANCE)(?:_|$)")


def _cmake_guards(text):
    """-> (test_guards, option_guards) of one CMake file's text:
    test_guards: variables whose name has a TEST word and that guard `enable_testing()`, `include(CTest)` or `add_subdirectory(<test directory>)` through a plain
    `if(VAR)` / `if(${VAR})` (BUILDING_TESTS); the project reads them from the cache, so they are test switches although nothing declares them;
    option_guards: variables of any name that guard an option() with a test switch name -- `if(VAR)` around it, or `if(NOT VAR) return()` before it (SMALL_DEVELOPER_MODE)."""
    stack, file_guards, tests, opts = [], set(), set(), set()
    for m in _CMAKE_GUARD_CMD.finditer(text):
        cmd, args = m.group(1).lower(), m.group(2).strip()
        if cmd == "if":
            g = _CMAKE_GUARD_VAR.match(args)
            stack.append((bool(g.group(1)), g.group(2)) if g else None)
        elif cmd in ("elseif", "else"):
            if stack:
                stack[-1] = None
        elif cmd == "endif":
            if stack:
                stack.pop()
        elif cmd == "return":
            if stack and stack[-1] and stack[-1][0]:
                file_guards.add(stack[-1][1])
        else:
            first = args.split()[0].strip("\"") if args.split() else ""
            enclosing = {v for s in stack if s and not s[0] for v in [s[1]]}
            if cmd == "enable_testing" or (cmd == "include" and first == "CTest") or (cmd == "add_subdirectory" and _TEST_DIR_NAME.search(posixpath.basename(first.rstrip("/")))):
                tests.update(v for v in enclosing if "TEST" in v)
            elif cmd == "option" and _is_test_switch(first):
                opts.update(enclosing | file_guards)
    return tests, opts


def _ci_files(root, top):
    base = top or root
    names = [".gitlab-ci.yml", ".travis.yml", "azure-pipelines.yml", "appveyor.yml"]
    try:
        names += [".github/workflows/" + f for f in sorted(os.listdir(os.path.join(base, ".github", "workflows"))) if f.endswith((".yml", ".yaml"))]
    except OSError:
        pass
    return [(n, _read_bounded(base, n)) for n in names]            # (bounded by _read_bounded's READ_MAX)


_CI_NON_LINUX = re.compile(r"(?i)windows|\bwin(?:32|64|dows)?\b|macos|mac-|darwin|osx|msvc|visual studio|xcode|mingw")
_CI_LINUX = re.compile(r"(?i)ubuntu|linux|debian|fedora|alpine")
_CI_FLAG = re.compile(r"(?<![\w-])-D ?([A-Za-z_][A-Za-z0-9_]*)(?::[A-Za-z]+)?=(\"[^\"]*\"|'[^']*'|[^\s\"'\\]+)")


def _strip_yaml_comment(ln):
    """`ln` without its YAML comment: a `#` at the line start or after whitespace, outside single / double quotes (an unbalanced quote keeps the rest of the line: a
    comment that survives only makes a platform word count)."""
    if "#" not in ln:
        return ln
    q = ""
    for i, ch in enumerate(ln):
        if q:
            if ch == q:
                q = ""
        elif ch in "\"'":
            q = ch
        elif ch == "#" and (i == 0 or ln[i - 1] in " \t"):
            return ln[:i].rstrip()
    return ln


# GitLab's top-level keys that are no job: a `default: tags:` selects the runner of the jobs only
_GITLAB_NONJOB = frozenset("default stages variables include workflow image services cache before_script after_script".split())


def _ci_job_lines(text):
    """-> [(logical line, score)] of one CI file: the lines with their backslash continuations joined and a platform score -- 0 a non-Linux job or matrix entry,
    2 a Linux one, 1 unknown.  A line takes the platform of its matrix entry (the `- os:` / `name:` text around it), any other one the nearest `runs-on:` /
    `vmImage:` / `image:` line above it.  Linear in the file size (the scans used to walk up from every line, and the joins were quadratic; the file is
    read up to READ_MAX): parent[i] = the nearest earlier non-blank line with a smaller indent (a monotonic stack), run_on[i] = the nearest earlier runs-on /
    vmImage / image line, and prefix counts of the lines with a non-Linux / Linux word, so that the text of a matrix entry is never joined again."""
    lines = [_strip_yaml_comment(ln) for ln in text.replace("\r\n", "\n").split("\n")]       # (a comment is no platform: `runs-on: windows-latest # ubuntu is too slow`)
    n_lines = len(lines)
    indents = [len(ln) - len(ln.lstrip()) for ln in lines]
    parent = [None] * n_lines
    run_on = [None] * n_lines
    stack = []
    last_ro = ro_job = glob_ro = None
    ro_text = {}                                         # the text of a runs-on line, with the list items that follow an empty `runs-on:`
    tag_nonlin = set()                                   # GitLab jobs (their key line) that a `tags: [windows]` selects: a non-Linux runner whatever the default image
    own_tags = set()                                     # GitLab jobs with a `tags:` of their own, whatever it selects
    no_default = set()                                   # GitLab jobs that may not take `default: tags:`: `extends:` (the template can set tags), a `<<:` merge, `inherit: default:` false / a list without tags
    default_nonlin = False                               # `default: tags: [windows]`: the jobs without their own `tags:`
    nonlin = [0] * (n_lines + 1)
    linux = [0] * (n_lines + 1)
    for idx, ln in enumerate(lines):
        blank = not ln.strip() or ln.lstrip().startswith("#")        # (a comment says nothing about the structure: it neither ends a job nor nests)
        if last_ro is not None and ro_job is not None and not blank and indents[idx] <= indents[ro_job]:
            last_ro, ro_job = glob_ro, None              # a line at the job key's indentation or less: the next job; it falls back to a top-level image / pool
        run_on[idx] = last_ro
        if not blank:
            while stack and indents[stack[-1]] >= indents[idx]:
                stack.pop()
            parent[idx] = stack[-1] if stack else None
            stack.append(idx)
        # only a GitLab job-level `tags:` (the job is a top-level key; GitHub's `with: tags:` of a build-push step and `on: push: tags:` sit deeper)
        if not blank and re.match(r"\s*(?:-\s*)?tags\s*:", ln) and parent[idx] is not None and indents[parent[idx]] == 0 and not lines[parent[idx]].lstrip().startswith("-"):
            own_tags.add(parent[idx])
            txt, q = ln, idx + 1
            while q < n_lines and lines[q].lstrip().startswith("-") and indents[q] >= indents[idx]:
                txt += " " + lines[q]
                q += 1
            if _CI_NON_LINUX.search(txt) and not _CI_LINUX.search(txt):
                tag_nonlin.add(parent[idx])
                if lines[parent[idx]].split(":")[0].strip() == "default":
                    default_nonlin = True
        if not blank and parent[idx] is not None and indents[parent[idx]] == 0 and not lines[parent[idx]].lstrip().startswith("-"):
            if re.match(r"\s*(?:extends|<<)\s*:", ln):
                no_default.add(parent[idx])              # (the template or the merged anchor may set tags; resolving them is not tried: the job's platform stays unknown)
            elif re.match(r"\s*inherit\s*:\s*\{", ln):
                fm = re.search(r"\bdefault\s*:\s*(\[[^\]]*\]|[^\s,}\]]+)", ln)       # the flow form: `inherit: {default: false}`, `{variables: false, default: [image]}`
                if fm and not re.match(r"(?:true|yes|on)$", fm.group(1), re.I) and not re.search(r"\btags\b", fm.group(1)):
                    no_default.add(parent[idx])
            elif re.match(r"\s*inherit\s*:\s*$", ln):
                q = idx + 1
                while q < n_lines and (not lines[q].strip() or indents[q] > indents[idx]):
                    q += 1
                k = next((i for i in range(q - idx - 1) if re.match(r"\s*default\s*:", lines[idx + 1 + i])), None)
                if k is not None:
                    d = idx + 1 + k                      # the `default:` line; its value is inline (`false`, `[image, tags]`) or the `-` items below it
                    txt = lines[d].split(":", 1)[1].strip() + " " + " ".join(x for x in lines[d + 1:q] if x.lstrip().startswith("-"))
                    if not re.match(r"(?:true|yes|on)\s*$", txt, re.I) and not re.search(r"\btags\b", txt):
                        no_default.add(parent[idx])      # `inherit: default: false`, or a list without `tags`
        if re.match(r"\s*(?:-\s*)?(?:runs-on|vmImage|image)\s*:", ln):
            job = parent[idx]
            # [invented] the intermediate keys pool / container / default: Azure, GitHub and GitLab keep the image one level below the job (or the file); only an
            # `image:` / `vmImage:` line climbs (a job that is itself called `container`, `pool` or `default` keeps its `runs-on:`)
            if job is not None and re.match(r"\s*(?:-\s*)?(?:image|vmImage)\s*:", ln) and re.match(r"\s*(?:-\s*)?(?:pool|container|default)\s*:", lines[job]):
                job = parent[job]                        # `pool: vmImage:`, `container: image:`, GitLab `default: image:`: the job is one level higher
            last_ro, ro_job = idx, job
            if job is None:
                glob_ro = idx
            txt, q = ln, idx + 1
            if ln.rstrip().endswith(":"):                # list form: `runs-on:` followed by `- self-hosted` / `- windows` items
                while q < n_lines and lines[q].lstrip().startswith("-") and indents[q] >= indents[idx]:
                    txt += " " + lines[q]
                    q += 1
            if _CI_NON_LINUX.search(txt) and _CI_LINUX.search(txt):
                txt = ""                                 # a list that names both a Windows / macOS image and a Linux one (appveyor): unknown, not non-Linux
            ro_text[idx] = txt
        nonlin[idx + 1] = nonlin[idx] + (1 if _CI_NON_LINUX.search(ln) else 0)
        linux[idx + 1] = linux[idx] + (1 if _CI_LINUX.search(ln) else 0)
    out = []
    k = 0
    while k < n_lines:
        start = k
        parts = [lines[k]]
        while parts[-1].rstrip().endswith("\\") and k + 1 < n_lines:
            k += 1
            parts[-1] = parts[-1].rstrip()[:-1]
            parts.append(lines[k].strip())
        joined = " ".join(parts)
        k += 1
        entry = parent[start] if lines[start].strip() else None
        if entry is not None and not lines[entry].lstrip().startswith("-"):
            entry = None                                 # the nearest lower-indent line is no matrix entry
        ro = ro_text[run_on[start]] if run_on[start] is not None else ""
        non_linux = bool(_CI_NON_LINUX.search(joined) or _CI_NON_LINUX.search(ro))
        is_linux = bool(_CI_LINUX.search(joined) or _CI_LINUX.search(ro))
        if entry is not None:                            # the matrix entry's own text (lines entry .. start-1); a step item (`- run: |`) is one too, so the
            non_linux = non_linux or nonlin[start] > nonlin[entry]        # job's runs-on line above is consulted as well: the lines of a block scalar belong to their job
            is_linux = is_linux or linux[start] > linux[entry]
        q, top = start, None
        while q is not None and not non_linux:           # a GitLab job selected by `tags: [windows]`
            non_linux = q in tag_nonlin
            top, q = q, parent[q]
        if default_nonlin and not non_linux and top is not None and top not in own_tags and top not in no_default and indents[top] == 0 and lines[top].strip():
            non_linux = lines[top].split(":")[0].strip() not in _GITLAB_NONJOB      # `default: tags: [windows]` reaches the jobs that set no tags
        out.append((joined, 0 if non_linux else 2 if is_linux else 1))
    return out


def _ci_cmake_flags(text):
    """-> {NAME: value} of the `-D<NAME>=<value>` flags on the cmake lines of one CI file; where jobs differ the Linux one wins, and a flag only a Windows /
    macOS job sets is dropped.  A line counts as a cmake line when it (after joining `\\` continuations) mentions cmake (platforms: see _ci_job_lines)."""
    best = {}                                        # name -> (score, value)
    for joined, score in _ci_job_lines(text):
        if not score or "cmake" not in joined.lower() or "-D" not in joined:
            continue
        for m in _CI_FLAG.finditer(joined):
            v = m.group(2).strip("\"'")
            if "$" in v or not v:
                continue
            if m.group(1) not in best or score > best[m.group(1)][0]:
                best[m.group(1)] = (score, v)
    return {n: v for n, (_s, v) in best.items()}


def _cmake_ci_switches(root, top=None):
    """Test switches the project's own CI passes to cmake (see the comment above _cmake_guards): a `-D<NAME>=ON|1|TRUE|YES` of a CI file (.github/workflows,
    .gitlab-ci.yml, .travis.yml, azure-pipelines.yml, appveyor.yml) that guards test registration or a test
    option of the build files (_cmake_guards: BUILDING_TESTS, SPHERICART_BUILD_TESTS, and a developer-mode variable in front of an option(..._TESTS)).  Toolchains,
    sanitizers, coverage, install paths, build types, anything else _NON_TEST excludes, suites of external resources (_EXTERNAL_SUITE) and flags the CI sets OFF
    are never taken."""
    ci = {}
    for _n, t in _ci_files(root, top):
        for n, v in _ci_cmake_flags(t).items():
            if v.upper() in ("ON", "1", "TRUE", "YES", "Y") and n.upper() == n:
                ci.setdefault(n, v)
    if not ci:
        return set()
    test_guards, opt_guards, text = set(), set(), ""
    for rel, _lvl in _cmake_reach(root, top):
        t = _cmake_text(root, rel)
        text += t + "\n"
        g = _cmake_guards(t)
        test_guards |= g[0]
        opt_guards |= g[1]
    out = set()
    for n in ci:
        u = n.upper()
        if u.startswith("CMAKE_") or _NEGATED.search(u) or _NON_TEST.search(u) or _EXTERNAL_SUITE.search(u):
            continue
        # only a flag that guards test registration (enable_testing(), include(CTest), add_subdirectory(<test dir>)) or an option() with a test switch name is taken;
        # a variable the build files test with if() is a boolean whatever its name says (SMALL_DEVELOPER_MODE), so _NOT_A_SWITCH is not asked here
        if n in test_guards or n in opt_guards:
            out.add(n)
    return out


def _cmake_enable_testing_missing(root):
    """True when the root CMakeLists.txt neither calls enable_testing() nor include(CTest) while a CMakeLists.txt / *.cmake below it that the build reads
    does (kuzu: only test/CMakeLists.txt calls it).  CMake then writes no CTestTestfile.cmake in the top build directory and `ctest` there finds "No tests
    were found!!!".  The plan passes -DCMAKE_PROJECT_INCLUDE=<file that calls enable_testing()> (verified with CMake 3.22 and 3.25)."""
    pat = re.compile(r"(?im)^[ \t]*(?:enable_testing[ \t]*\(|include[ \t]*\(\s*[\"']?CTest\b)")
    if pat.search(_cmake_text(root, "CMakeLists.txt")):
        return False
    return any(pat.search(_cmake_text(root, rel)) for rel, _lvl in _cmake_reach(root) if rel != "CMakeLists.txt")


def _cmake_registers_pytest(root):
    """True when a CMakeLists.txt / *.cmake of the project's own build registers pytest as a ctest test (add_test(... pytest ...), pytest_discover_tests()):
    the CMake route runs those tests, so a pyproject.toml next to them does not make the project a Python package to build with pip."""
    for rel, _lvl in _cmake_reach(root):
        for m in _ADD_TEST_CMD.finditer(_cmake_text(root, rel)):
            if m.group(0).lstrip().startswith("pytest_discover_tests") or re.search(r"(?i)\bpy\.?test\b", m.group(1)):
                return True
    return False


def _cmake_doc_options(root):
    """option() names that switch documentation / man pages on (BUILD_DOCS, ENABLE_DOC, WITH_MAN, USE_DOXYGEN, ...): the plan turns them OFF."""
    return sorted({n for n in _cmake_option_names(root) if _is_doc_switch(n)})


# Example / benchmark / demo programs are built by `cmake --build` (all targets) but never run by the grading: matplotplusplus has ~1000 example targets and
# its Debug build tree reached 47 GB.  A top-level option() named for them is turned OFF -- unless a test needs the targets: the project registers tests
# (add_test, *_discover_tests) in the directories the switch guards (or, when no `if(SWITCH) add_subdirectory(dir)` shows them, in any directory called
# examples / benchmarks / demos / ...), or an add_test elsewhere names such a directory or word (examples-as-tests: a ctest test that runs an example).
_EXAMPLE_WORDS = r"(?:EXAMPLES?|DEMOS?|SAMPLES?|BENCH|BENCHES|BENCHMARKS?|TUTORIALS?|SHOWCASES?)"
# A switch whose whole job is building them: [BUILD|ENABLE|WITH_][<project>_]<word>[_PROGRAMS|_APPS|...].  Feature switches that merely contain the word
# (ENABLE_SAMPLE_RATE_CONVERSION, USE_DEMO_LICENSE, WITH_BENCH_TIMER) are not matched: they compile code out of the library.
# Any 0-2 leading tokens may be the project's (MATPLOTPP_BUILD_EXAMPLES for project(Matplot++), CATCH_BUILD_EXAMPLES of a vendored Catch2, TF_BUILD_BENCHMARKS), and one
# token may sit between the verb and the word (BUILD_MPP_EXAMPLES).  Without a verb the name is the bare word, or ONE prefix token that looks like the project's
# name (MPP_EXAMPLES for project(mpp), MATPLOTPP_EXAMPLES for Matplot++): any other noun or verb (INSTALL_EXAMPLES, DOWNLOAD_SAMPLES, RUN_BENCHMARKS, AUDIO_SAMPLES,
# USE_EXAMPLES) names something else -- data the tests read, a feature -- and is left alone.
_EXAMPLE_SUFFIX = r"(?:_(?:PROGRAMS?|APPS?|APPLICATIONS?|BINARIES|TARGETS|ALL))?$"
_EXAMPLE_SWITCH = re.compile(r"^(?:(?:[A-Z0-9]+_){0,2}(?:BUILD|ENABLE|WITH)_(?:[A-Z0-9]+_)?)?" + _EXAMPLE_WORDS + _EXAMPLE_SUFFIX)
_EXAMPLE_PREFIXED = re.compile(r"^([A-Z0-9]+)_" + _EXAMPLE_WORDS + _EXAMPLE_SUFFIX)
_NOT_A_PROJECT_PREFIX = frozenset(("USE", "HAVE", "HAS", "IS", "INSTALL", "DOWNLOAD", "FETCH", "COPY", "RUN", "SUPPORT", "BUILD", "ENABLE", "WITH"))
_EXAMPLE_DIR = re.compile(r"(?i)^(?:examples?|demos?|samples?|benchm?arks?|tutorials?|showcases?)$")
_TEST_REGISTRATION = re.compile(r"(?is)\b(?:add_test|[a-z0-9_]*_discover_tests|gtest_add_tests|add_custom_target\s*\(\s*check)\b")
_CMAKE_WRAPPER_DEF = re.compile(r"(?is)\b(?:function|macro)\s*\(\s*([A-Za-z0-9_]+)(.*?)\bend(?:function|macro)\s*\(")
_CMAKE_DEPENDENT_OPTION = re.compile(r"(?is)\bcmake_dependent_option\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)")
_CMAKE_TARGET_DEF = re.compile(r"(?is)\badd_(?:executable|library)\s*\(\s*([A-Za-z0-9_.+:-]+)")
_CMAKE_TARGET_USE = re.compile(r"(?is)\b(target_link_libraries|add_dependencies)\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)")
_CMAKE_GENEX_TARGET = re.compile(r"\$<TARGET_[A-Z_]+:([^>\s]+)>")
_CMAKE_TOKEN = re.compile(r"[A-Za-z0-9_.+-]+(?:::[A-Za-z0-9_.+-]+)*")


def _is_example_switch(name, project=""):
    """True for a switch whose job is to build examples / demos / samples / benchmarks / tutorials (see _EXAMPLE_SWITCH); `project` = the root project()'s name: a verb-less
    PREFIX_WORD name counts only when its prefix looks like it (Matplot++ / MATPLOTPP_); with a BUILD/ENABLE/WITH verb any prefix is taken.  Test, doc and negated switches are never one."""
    u = name.upper().replace("-", "_")
    if _is_test_switch(name) or "TEST" in u or _is_doc_switch(name) or _NEGATED.search(u):
        return False
    if _EXAMPLE_SWITCH.match(u):
        return True
    m = _EXAMPLE_PREFIXED.match(u)
    p = re.sub(r"[^A-Z0-9]", "", project.upper())
    return bool(m and m.group(1) not in _NOT_A_PROJECT_PREFIX and len(m.group(1)) >= 2 and len(p) >= 2 and (p.startswith(m.group(1)) or m.group(1).startswith(p)))


def _cmake_example_options(root, top=None):
    """option() names of the root files that switch examples / benchmarks / demos on and that no test depends on (see the comment above): OFF.
    A switch stays ON when a test, a test switch or other code needs what it guards: tests registered in its directories directly or through a
    function()/macro() that calls add_test; an add_test, target_link_libraries or add_dependencies outside them that names a target they define
    ($<TARGET_FILE:hello>, a library under examples/); a cmake_dependent_option() that lists it among its conditions (and is not itself about examples / docs: BUILD_EXAMPLES_GUI)."""
    rootname = (_PROJECT_CMD.search(_cmake_text(root, "CMakeLists.txt")) or [None, ""])[1]
    names = [n for n in _cmake_option_names(root) if _is_example_switch(n, rootname)]
    if not names:
        return []
    cand = []
    for n in sorted(set(names)):
        w = re.findall(_EXAMPLE_WORDS, n.upper().replace("-", "_"))[-1]
        cand.append((n, w[:4].lower()))       # (the word's stem: exam, demo, samp, benc, tuto, show)
    reach = _cmake_reach(root, top)
    texts = {rel: _cmake_text(root, rel) for rel, _l in reach}
    guarded = {}
    for rel, text in texts.items():
        for m in _IF_SUBDIR.finditer(text):
            guarded.setdefault(m.group(1), []).append(posixpath.normpath(posixpath.join(posixpath.dirname(rel), m.group(2))))

    wrappers = {m.group(1).lower() for t in texts.values() for m in _CMAKE_WRAPPER_DEF.finditer(t) if _TEST_REGISTRATION.search(m.group(2))}
    wrapper_call = re.compile(r"(?is)\b(?:%s)\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)" % "|".join(map(re.escape, sorted(wrappers)))) if wrappers else None

    def under(rel, dirs):
        d = posixpath.dirname(rel)
        return any(d == x or d.startswith(x + "/") for x in dirs)

    def registers_tests(dirs):
        return any(_TEST_REGISTRATION.search(t) or (wrapper_call and wrapper_call.search(t)) for rel, t in texts.items() if under(rel, dirs))

    by_name = [rel for rel in texts if any(_EXAMPLE_DIR.match(p) for p in posixpath.dirname(rel).split("/"))]
    word_dirs = {p for rel in by_name for p in [posixpath.dirname(rel)]}
    outside_tests = []        # add_test bodies of files outside the example directories: do they run an example?
    for rel, t in texts.items():
        if rel not in by_name:
            outside_tests += [m.group(1) for m in _ADD_TEST_CMD.finditer(t)]
            if wrapper_call:
                outside_tests += [m.group(1) for m in wrapper_call.finditer(t)]
    depend = {}               # option -> options that cmake_dependent_option() makes depend on it
    for t in texts.values():
        for m in _CMAKE_DEPENDENT_OPTION.finditer(t):
            args = re.findall(r'"[^"]*"|[^\s"]+', m.group(1))
            if len(args) > 3:
                for c in re.findall(r"[A-Za-z][A-Za-z0-9_]*", args[3]):
                    depend.setdefault(c, set()).add(args[0].strip('"'))
    cand_names = {n for n, _s in cand}

    def referenced_targets(dirs, rels):
        """tokens of the commands of the files `rels` (outside the example directories) that use a target: test commands, link and dependency lists"""
        toks = set()
        for rel in rels:
            t = texts[rel]
            for m in _ADD_TEST_CMD.finditer(t):
                body = m.group(1)
                body = re.sub(r"^\s*NAME\s+\S+", "", body, flags=re.I) if re.match(r"\s*NAME\b", body, re.I) else re.sub(r"^\s*\S+", "", body)
                toks.update(_CMAKE_TOKEN.findall(body))
            for m in _CMAKE_TARGET_USE.finditer(t):
                toks.update(_CMAKE_TOKEN.findall(re.sub(r"^\s*\S+", "", m.group(2))))      # (the first argument is the target that gets the link)
            toks.update(m.group(1) for m in _CMAKE_GENEX_TARGET.finditer(t))
        return toks

    out = []
    for n, stem in cand:
        dirs = guarded.get(n) or sorted(d for d in word_dirs if any(p.lower().startswith(stem) for p in d.split("/")))
        if registers_tests(dirs) or any(stem in b.lower() or any(d and d in b for d in dirs) for b in outside_tests):
            continue
        if any(c not in cand_names and not _is_doc_switch(c) and not (re.search(r"(?:^|_)" + _EXAMPLE_WORDS + r"(?:_|$)", c.upper()) and "TEST" not in c.upper())
               for c in depend.get(n, ())):
            continue
        defined = {m.group(1) for rel, t in texts.items() if under(rel, dirs) for m in _CMAKE_TARGET_DEF.finditer(t)}
        if defined and defined & referenced_targets(dirs, [rel for rel in texts if rel not in by_name and not under(rel, dirs)]):
            continue
        out.append(n)
    return out


def _cmake_toolchain(root):
    """(flags, stub paths) for a CMake project that points CMAKE_TOOLCHAIN_FILE at a vcpkg / conan toolchain.
    flags: -DCMAKE_TOOLCHAIN_FILE=<empty file> -DVCPKG_MANIFEST_MODE=OFF (our apt packages are used instead).
    A plain `set(CMAKE_TOOLCHAIN_FILE "vcpkg/scripts/buildsystems/vcpkg.cmake")` (microsoft/sfs-client) shadows the cache variable, so the -D
    does not win there (verified with cmake 3.22 and 3.25): CMake resolves a relative toolchain path against the build directory first, so
    the stubs are copies of the empty file at those relative paths inside the build directory (outside /testbed)."""
    hit, stubs = False, []
    for rel in _cmake_files(root):
        text = _read_bounded(root, rel)[:400000]
        for m in re.finditer(r"(?is)\bset\s*\(\s*CMAKE_TOOLCHAIN_FILE\b([^)]*)\)", text):
            body = m.group(1)
            if not re.search(r"vcpkg|conan", body, re.I):
                continue
            hit = True
            lit = re.match(r"\s*\"?([^\s\"$()]+\.cmake)\"?\s*$", re.sub(r"\bCACHE\b.*$", "", body, flags=re.S | re.I))
            if lit and not lit.group(1).startswith(("/", "~")) and ".." not in lit.group(1).split("/") and lit.group(1) not in stubs:
                stubs.append(lit.group(1))
    if not hit:
        return "", []
    return " -DCMAKE_TOOLCHAIN_FILE=" + NULL_TOOLCHAIN + " -DVCPKG_MANIFEST_MODE=OFF", stubs


CC = ("c", "cpp")
NO_CC_ROOT = {l: l + ": no cmake/meson/autotools/make build with tests" for l in CC}   # (in NO_ROOT: a subdirectory may hold the project)
CC_TEST_ENV_DEFAULT = ("export GTEST_COLOR=no NO_COLOR=1 TERM=dumb PYTEST_ADDOPTS=-rA QT_QPA_PLATFORM=offscreen CK_VERBOSITY=verbose "
                       "BOOST_TEST_LOG_LEVEL=test_suite")
NULL_TOOLCHAIN = "/opt/swemera/null-toolchain.cmake"   # empty toolchain file: stands in for a vcpkg / conan one (see _cmake_toolchain)
NULL_TOOLCHAIN_TEXT = "# swemera: intentionally empty. Replaces the project's vcpkg / conan toolchain file; the dependencies come from apt.\n"
ENABLE_TESTING = "/opt/swemera/enable-testing.cmake"   # -DCMAKE_PROJECT_INCLUDE of a project whose root CMakeLists.txt lacks enable_testing() (_cmake_enable_testing_missing)
# Build contexts can contain future-dated files. CMake records each file it reads
# as a dependency of build.ninja, and ninja then finds an input "from the future" and reruns CMake for ever ("manifest 'build.ninja' still dirty after
# 100 tries"; CMAKE_TOOLCHAIN_FILE and CMAKE_PROJECT_INCLUDE files, reproduced with CMake 3.25.1).  Every file of /opt/swemera gets a past mtime first (a fixed
# date, like the Dockerfile's for /testbed: later runs of the same line change nothing, so the test run does not make the build look out of date).
OPT_PAST = "find /opt/swemera -maxdepth 1 -type f -exec touch -d '2020-01-01 00:00:00' {} + 2>/dev/null || true"
# Debug builds keep the assertions (no NDEBUG) and -O0 but carry no debug info: it is most of an object file's size (a 1135-target project's Debug build tree
# reached 47 GB) and nothing here runs a debugger.  -g0 comes after a project's -g in CMAKE_CXX_FLAGS (the config flags are appended last); a -g added
# by a target's own compile options, or a project that set()s CMAKE_*_FLAGS_DEBUG itself (a normal variable shadows the cache entry), keeps its choice.
NO_DEBUG_INFO_CMAKE = "-DCMAKE_C_FLAGS_DEBUG=-g0 -DCMAKE_CXX_FLAGS_DEBUG=-g0"
ENABLE_TESTING_TEXT = "# swemera: the root CMakeLists.txt of this project never calls enable_testing(), so ctest in the top build directory sees no tests." + chr(10) + "enable_testing()" + chr(10)
CC_MIRROR = "/opt/swemera/src"   # autotools / plain Makefile projects build in a mirror of /testbed (ccsync.py), so /testbed stays clean
MAKE_TARGETS = ("check", "test", "tests", "unittest", "unittests", "runtests", "run-tests", "test-all")
# Pieces of the command-word chain of _LINT_RECIPE.  _LINT_VAL is an assignment value: no whitespace, no `;` `&` `|`, and a `(` only as a balanced group without
# whitespace (`$(CC)`, `x(y)`).  A bare `(` must stay out of it: `(` is a chain start itself, so `A=( ` x N made every `(` start a new O(N) chain (quadratic,
# 29 s at N=10,000).  The launcher names are [invented] (see the regex comment).
_LINT_VAL = r"(?:[^\s;&|()]|\([^\s;&|()]*\))*"
_LINT_LAUNCH = "env|npx|yarn|pnpm|npm|exec|timeout|xargs|sudo|nice|time|command|nohup|if|while|until|!"
_LINT_SUB = r"run(?:-script)?|dlx"                          # [invented] `npm run eslint`, `yarn dlx eslint`
# a recipe (or prerequisite) that lints: `make check` of lunamark (luacheck), mruby (pre-commit), supernovas / uwsgi (cppcheck) runs no test
_LINT_RX = re.compile(r"(?im)cppcheck|luacheck|pre-commit|clang-tidy|clang-format|shellcheck|flake8|pylint|\blint\w*|\banaly[sz]e\b|\.py[ \t]+--check(?![\w-])|\bsparse\b|\bsplint\b|"
                          # a formatter / checker run in its check mode: `black --check`, `cmake-format --check`, `git diff --check` ...  (sha256sum --check and md5sum -c are no linters)
                          # [invented] the tool names and their check flags below (black, isort, cmake-format, yapf, autopep8, ruff, prettier, shfmt, gersemi, codespell, eslint;
                          # --check, --check-only, --diff, --dry-run, isort -c, shfmt -d): the formatters / linters a `check` recipe runs instead of tests -- not derived from an organizer or a repository
                          # (whole tool names, so `--black-box` is none; `[ \t]` and `[^\n]`, so a pattern never spans lines; isort -c and shfmt -d are their check flags;
                          # codespell and eslint only check, whatever the flags)
                          # (a flag belongs to its tool only inside one simple command: `[^\n;&|]*` stops at a line end, `;`, `&&`, `||` and `|`; bare codespell / eslint count
                          # as the command word only: at the start of a recipe line after `@` `-` `+`, after `;` `&` `|` `(`, possibly behind `env VAR=x` and a directory)
                          # [invented] the scan bound {0,1000} (characters after a tool name) and {0,50} (tokens between `git diff` and --check): a flag that far from its tool
                          # is none of the recipes seen; the bounds keep a line of 20,000 `prettier/x.o` prerequisites linear (it took 77 s with `*`)
                          r"(?<![\w-])(?:black|isort|cmake-format|cmake_format|yapf|autopep8|ruff|prettier|shfmt|gersemi)(?![\w-])[^\n;&|]{0,1000}[ \t]--(?:check|check-only|diff|dry-run)(?![\w-])|"
                          r"(?<![\w-])isort(?![\w-])[^\n;&|]{0,1000}[ \t]-c(?![\w-])|(?<![\w-])shfmt(?![\w-])[^\n;&|]{0,1000}[ \t]-d(?![\w-])|"
                          # codespell / eslint as the command word: after a line start, `@ - +`, `;` `&` `|` `(`, `then` / `do` / `else`, `sh -c '`; behind assignments and the usual
                          # launchers (env npx yarn pnpm npm exec timeout xargs sudo nice time command nohup if while until !) with their options and numbers (`timeout 300`,
                          # `npm exec --`, `env -i`); with a directory prefix, also `$(NODE_BIN)/`.  `./t/eslint.sh` is a test script, not the linter.  Every token class
                          # starts with its own character class (assignment `\w=`, option `-`, number digit, launcher word), so the chain is one way to match: linear per start,
                          # and no token crosses `;` `&` `|`.  [invented] the launcher names
                          r"(?:^|[;&|(]|(?<![\w=-])(?:then|do|else|elif)(?![\w-])|(?<![\w-])(?:sh|bash)[ \t]+-c[ \t]+)[ \t]*(?:[@+-][ \t]*)*"
                          r"(?:\w+=" + _LINT_VAL + r"[ \t]+)*"
                          r"(?:(?:" + _LINT_LAUNCH + r")(?![\w-])[ \t]+(?:(?:--|--?(?!-)[\w-]+(?:=" + _LINT_VAL + r"|[ \t]+(?!(?:" + _LINT_LAUNCH + "|" + _LINT_SUB + r"|codespell|eslint)(?![\w-]))[A-Za-z_][^\s;&|=]*)?"
                          r"|\d+[smhd]?|\w+=" + _LINT_VAL + "|(?:" + _LINT_SUB + r")(?![\w-]))[ \t]+)*)*"
                          r"[\"']?(?!\.\.?/(?:codespell|eslint))(?:(?:\$[({]\w+[)}]|\$\$?\w+|\$\(shell[ \t]+[^\s;&|()]+(?:[ \t]+[^\s;&|()]+){0,3}\)|[^\s;&|()/$\"']*)/)*[\"']?(?:codespell|eslint)(?![\w=-]|\.\w)|"   # [invented] {0,3}: words of a $(shell ...) directory prefix (`$(shell npm bin)`)
                          r"(?<![\w-])python[\d.]*[ \t]+-m[ \t]+codespell(?:_lib)?(?![\w-])|"
                          # a prerequisite that is itself such a target (`check: unit codespell`; the rules text puts the prerequisites on their own line, recipes start with a tab)
                          r"^[ ]*(?:[^\n;&|\t]{0,1000}[ ])?(?:codespell|eslint)(?![\w-]|\.\w)|"
                          r"(?<![\w-])ruff[ \t]+(?:check|format)(?![\w-])|(?<![\w-])git[ \t]+diff[ \t]+(?:[^\s;&|]+[ \t]+){0,50}--check(?![\w-])|(?<![\w-])clang-format(?![\w-])[^\n;&|]{0,1000}--dry-run")
# A `;` `&` `|` inside a quoted string is no command separator (`@echo "done; eslint next"`): they are blanked before the search, except in the quoted script of
# `sh -c '...'` / `bash -c "..."` (a command line of its own).  One left-to-right pass.  A double-quoted string holds `\"` (and any other backslash pair, so a
# backslash-newline continues it); a single-quoted one holds a backslash-newline.  An opening quote without its closing one in the logical line is no quote, and
# neither is any later quote of its kind in that line (it would have to close it): the scan resumes after the line, so the pass stays linear.
_LINT_OPEN = re.compile(r"""((?:(?<![\w-])(?:sh|bash)[ \t]+-c[ \t]+)?)(["'])""")
_LINT_BODY = {"\"": re.compile(r"""(?:[^"\\\n]|\\[\s\S])*"""), "'": re.compile(r"""(?:[^'\n]|(?<=\\)\n)*""")}


def _lint_blank(text):
    """`text` with the `;` `&` `|` inside quoted strings (not the script of `sh -c`) replaced by commas, and a newline there by a space"""
    out, pos, last, failed = [], 0, 0, {}
    while True:
        m = _LINT_OPEN.search(text, pos)
        if not m:
            break
        q, qs = m.group(2), m.end() - 1
        if qs < failed.get(q, 0):
            pos = qs + 1
            continue
        end = _LINT_BODY[q].match(text, qs + 1).end()
        if end >= len(text) or text[end] != q:
            failed[q] = end
            pos = qs + 1
            continue
        if not m.group(1):
            out.append(text[last:m.start()])
            out.append(re.sub(r"[;&|\n]", lambda x: " " if x.group(0) == "\n" else ",", text[m.start():end + 1]))      # (a backslash-newline inside the quote is no line start)
            last = end + 1
        pos = end + 1
    out.append(text[last:])
    return "".join(out)


class _LintRecipe:
    """`_LINT_RX` applied to the recipe text with the separators inside quotes blanked."""

    def __init__(self, rx):
        self._rx = rx
        self.pattern = rx.pattern

    def search(self, text):
        return self._rx.search(_lint_blank(text))


_LINT_RECIPE = _LintRecipe(_LINT_RX)
CTEST_JUNIT = "/opt/swemera/ctest-junit.xml"
# A keep-going ninja build (-k 0) that had errors leaves the OLD outputs of the edges it could not rebuild (measured: cmake 3.22/ninja, the base image's
# t_bad binary from the base-commit build survives a compile error and its test passes).  Their tests would pass with the stale binary, so the outputs of the
# edges that failed (the `FAILED:` lines of the build's own output) and everything that depends on them (`ninja -t query`: the "outputs:" of a node, followed
# transitively) are removed; only after a build that failed, never after a good one.  `ninja -n` is not used: it cannot know restat results, so everything
# downstream of an always-run custom command (the version-header idiom) counts as dirty there and good binaries went with it (reviewer, 2026-11-10).
# The grading run uses this command_test as well, so a test whose target does not build is missing.  POSIX sh and awk only (the images may lack python).
# That case also writes BUILD_GRAPH_FAILED: the after step reads it as "repo-build failed" (no partial results, no relaxed f2p).
NINJA_BUILD_LOG = "/opt/swemera/ninja-build.log"
BUILD_GRAPH_FAILED = "/opt/swemera/build-graph-failed"
# The dependents are followed level by level, one `ninja -t query` per level.
# Only names that `ninja -t targets all` lists are queried: `ninja -t query a b c` aborts at the first unknown target, which would drop the dependents of every name
# after it (an inner FAILED: line of an ExternalProject / nested ninja, a path split at its spaces).  A FAILED: line is one target when it is a known one as a whole
# (a path with spaces), else its space-separated words that are known.  The target list has a first line "#swemera" so that awk never sees an empty first file; with
# no list at all (ninja cannot read build.ninja) the words of the FAILED: lines are used as they are.
# A POST_BUILD copy of a removed binary is no output of any edge: RM_COPY_SWEEP removes the files with the same content.
# After "FAILED: build.ninja" (the regeneration failed, the OLD build.ninja is still the graph) the ELF outputs ninja lists are removed, nothing else: prebuilt
# tools and FetchContent sources in the build directory are not rebuilt by anyone.
# The copies of removed binaries (RM_COPY_SWEEP, shared by the ninja stale removal and the make variant's removal): a POST_BUILD / custom-command copy of a target's
# output (`stage/t`, `bin/t`) is no output of any build edge or link line, so nothing names it, and its test would run the old copy after a failed rebuild.  Every ELF
# file that is removed is recorded as its `cksum` (crc and size, in $H) first; `sweep` then removes every ELF file under $B with the same content.  Files that are
# not copies of a removed one -- an ExternalProject's products, a `file(COPY)` result, a prebuilt tool -- never match and stay.  The cost: one `find -printf` over $B,
# and a checksum only for the files whose size is the size of a removed one (no hashing of the rest).  Directories below a CMakeCache.txt of their own (the inner build of an
# ExternalProject) and CMakeFiles/ (objects) are skipped.  Copies outside $B are not found.  Everything returns 0 (the scripts run under `set -e` in places).
# Needs $B (absolute, no trailing slash) and $H (a scratch file) in the shell; POSIX sh, GNU find / awk / cksum.
RM_COPY_SWEEP = (r"""own() { p=$1; while [ -n "$p" ] && [ "$p" != "$B" ]; do [ -f "$p/CMakeCache.txt" ] && return 1; p=${p%/*}; done; return 0; }; """
                 r"""iself() { [ -f "$1" ] && [ "$(head -c 4 "$1" 2>/dev/null)" = "$(printf '\177ELF')" ]; }; """
                 r"""rec() { if iself "$1"; then cksum < "$1" >> "$H" 2>/dev/null; fi; return 0; }; """
                 r"""rm1() { if iself "$1"; then cksum < "$1" >> "$H" 2>/dev/null; rm -f -- "$1"; fi; return 0; }; """
                 r"""sweep() { [ -s "$H" ] || return 0; awk '{print $2}' "$H" | sort -u > "$H.s"; """
                 r"""find "$B" -type f ! -path '*/CMakeFiles/*' -printf '%s\t%p\n' 2>/dev/null | awk -F'\t' 'NR==FNR{s[$1]=1;next} ($1 in s){print substr($0,length($1)+2)}' "$H.s" - | """
                 r"""while IFS= read -r f; do own "${f%/*}" || continue; iself "$f" || continue; c=$(cksum < "$f" 2>/dev/null); grep -qxF -- "$c" "$H" && rm -f -- "$f"; done; rm -f "$H.s"; return 0; }; """)
NINJA_STALE_FILTER = r"""awk 'NR==FNR{t[$0]=1;c++;next} {sub(/[ \t\r]+$/,"")} $0==""{next} c<2||($0 in t){print;next} {n=split($0,a," ");for(i=1;i<=n;i++)if(a[i] in t)print a[i]}' "$T" -"""
NINJA_STALE_RM = (r"""{ (cd @B || exit 0; set +e; B=$(pwd); B=${B%/}; Q=/tmp/swemera-stale.q; D=/tmp/swemera-stale.d; T=/tmp/swemera-stale.t; H=/tmp/swemera-stale.h; : > "$H"; """ + RM_COPY_SWEEP + r"""{ echo '#swemera'; ninja -t targets all 2>/dev/null | sed 's/: [^ ]*$//'; } > "$T"; """
                  r"""if grep -q '^FAILED: build.ninja' @LOG; then : > @GRAPH; find . -type f -perm /111 ! -path './CMakeFiles/*' | sed 's|^\./||' | { if [ "$(wc -l < "$T")" -gt 1 ]; then grep -xFf "$T"; else cat; fi; } | while IFS= read -r f; do """
                  r"""rm1 "$f"; done; fi; """
                  r"""sed -n 's/^FAILED: //p' @LOG | sed '/^$/d' | """ + NINJA_STALE_FILTER + r""" | grep -vx 'build.ninja' > "$Q"; : > "$D"; """
                  r"""while [ -s "$Q" ]; do grep -vxFf "$D" "$Q" | sort -u > "$Q.n"; [ -s "$Q.n" ] || break; cat "$Q.n" >> "$D"; """
                  r"""while IFS= read -r x; do rec "$x"; rm -f -- "$x"; done < "$Q.n"; """
                  r"""tr '\n' '\0' < "$Q.n" | xargs -0 ninja -t query 2>/dev/null | awk '/^  outputs:/{f=1;next} /^  [a-z]/{f=0} /^[^ ]/{f=0} f{sub(/^    /,"");print}' | """ + NINJA_STALE_FILTER + r""" > "$Q"; done; """
                  r"""sweep; rm -f "$Q" "$Q.n" "$Q.t" "$D" "$T" "$H" "$H.s"); true; }""")


def ninja_keep_going(build_cmd, B):
    """`build_cmd` (a keep-going ninja build) with its output kept in NINJA_BUILD_LOG and printed; after a failed build the stale outputs go (NINJA_STALE_RM)"""
    return ("rm -f " + BUILD_GRAPH_FAILED + chr(10) + build_cmd + " > " + NINJA_BUILD_LOG + " 2>&1 || " +
            NINJA_STALE_RM.replace("@B", shlex.quote(B)).replace("@LOG", NINJA_BUILD_LOG).replace("@GRAPH", BUILD_GRAPH_FAILED) + "; cat " + NINJA_BUILD_LOG)
MAKE_LOG = "/opt/swemera/make-test.log"
# The make-based templates: `make -k` after an error leaves the OLD binary of a target it could not rebuild (a plain `test:` rule or a hand-written runner
# starts it).  After a build that failed, an executable that this build did not touch (not newer than MAKE_MARK) and that `make -q` calls out of date is
# removed -- by its own directory's makefile, else from the top one; `make -q` alone would also call a good binary that depends on a FORCE target out of
# date, hence the mtime test.  libtool wrappers count (their .libs/ binary is unreachable without them).  After a good build nothing runs.
# The image build of the make-based templates: -j2 -k, then -j1 -k, and a build that still fails passes when only test / check / lint / documentation targets failed
# (dialog: the default target runs a test that needs dfrotz; ceems: a lint step in `make all`).  The logs are printed, so the repair loop reads them as before.
MAKE_BUILD_LOG = "/opt/swemera/make-build.log"
# build.sh runs under `set -e`: every command that may fail is in a `||` list (`rc=0; cmd || rc=$?`), so the log is printed, the -j1 retry runs and the tolerance
# check decides.  cctestexes.py tolerates a failure only for the targets that the IMAGE build (SWEMERA_IMAGE_BUILD=1 on its Dockerfile RUN line) recorded in
# /opt/swemera/build_tolerated.txt; a later repo-build (eval steps, the agent) fails for any other failing target, so a gold build that breaks a target that built
# in the image fails as it always did.  (Not "newer than this build's start": an executable that is up to date is not rebuilt, so it is never newer.)
MAKE_BUILD = ("rc=0; make -j2 -k > " + MAKE_BUILD_LOG + " 2>&1 || rc=$?; cat " + MAKE_BUILD_LOG + chr(10) +
              "[ $rc -eq 0 ] || { rc=0; make -j1 -k > " + MAKE_BUILD_LOG + " 2>&1 || rc=$?; cat " + MAKE_BUILD_LOG + "; }" + chr(10) +
              "[ $rc -eq 0 ] || python3 /opt/swemera/cctestexes.py --make-log " + MAKE_BUILD_LOG)


# The "cmake-ctest+make" variant (a project whose build files need the Make generator, see _cmake_needs_make): everything ninja-specific is off -- no `-- -k 0`, no FAILED:
# parsing and tolerance (cctestexes), no ninja dry runs / `ninja -t query` stale removal.  The image build is strict: a failing build fails the image.  A make build
# that fails leaves the old output of the target it could not rebuild, so before each TEST build the output of every target that CMake itself builds is removed
# (MAKE_RM_EXES): what did not build again is missing, and its tests fail.  Not in the image build: its build directory was just configured, nothing in it is stale.
CMAKE_BUILD_LOG = "/opt/swemera/cmake-build.log"
# What is removed (ELF files only, in the directories that are the main build's, see below):
# 1. the `-o <file>` of each CMakeFiles/<target>.dir/link.txt (the Unix Makefiles generator writes the link command of an executable, a shared library or a module there; it
#    runs in the target's binary directory, so a relative path is relative to it).  CMake writes a name with a space quoted (`-o "t sp"`): the line is tokenized with quotes.
# 2. the rule targets of each CMakeFiles/<target>.dir/build.make that are existing ELF files: the OUTPUT of an add_custom_command (`t_cc: <src>` + `cc <src> -o t_cc` is a rule
#    of its target's build.make, measured with cmake 3.22), which has no link.txt.  Relative to the top of the build tree.  Not the objects (`*.o`, `CMakeFiles/...`).
# 3. every ELF file under the build directory with the content of one of those (RM_COPY_SWEEP): a POST_BUILD / custom-command copy (`cmake -E copy`) is no rule target
#    of an executable and has no link line.
# Files that other rules put into the build directory -- an ExternalProject's products (its `$(MAKE)` is a trigger of this variant; BUILD_BYPRODUCTS are no rule targets), a
# `file(COPY)` / `file(DOWNLOAD)` / `configure_file(COPYONLY)` result, a generated +x script -- are no link output and no copy of one, and stay: the main build would not
# recreate them.  A file below a directory that has a CMakeCache.txt of its own inside the build directory (the inner build of an ExternalProject, whose build step does
# not necessarily run again) is not ours either.  (FetchContent's add_subdirectory targets have no cache of their own and are built by the main build: they count.)
# Only the main build's link.txt / build.make files go to awk (one process for all of them); only existing ELF files are read.  Never in the image build.
MAKE_RM_AWK = (r"""function tok(s,  i,c,t,inq,have,q){q=sprintf("%c",39);nt=0;t="";have=0;inq="";for(i=1;i<=length(s);i++){c=substr(s,i,1);"""
               r"""if(inq!=""){if(c==inq)inq="";else if(c=="\\"&&inq=="\""){i++;t=t substr(s,i,1)}else t=t c;continue}"""
               r"""if(c=="\""||c==q){inq=c;have=1;continue}if(c=="\\"){i++;t=t substr(s,i,1);have=1;continue}"""
               r"""if(c==" "||c=="\t"){if(have){a[++nt]=t;t="";have=0}continue}t=t c;have=1}if(have)a[++nt]=t}"""
               r"""FNR==1{m=(FILENAME ~ /link\.txt$/)?1:2;done=0}"""
               r"""m==1&&!done{tok($0);for(i=1;i<nt;i++)if(a[i]=="-o"){d=FILENAME;sub(/\/CMakeFiles\/[^\/]+\/link\.txt$/,"",d);print (a[i+1] ~ /^\//)?a[i+1]:d "/" a[i+1];done=1;break}}"""
               r"""m==2&&/^[^ \t#.%$]/&&/:/{t=$0;sub(/:.*$/,"",t);gsub(/\\ /," ",t);if(t==""||t ~ /[=$]/||t ~ /^CMakeFiles\//||t ~ /\.(o|i|s)$/)next;print (t ~ /^\//)?t:B "/" t}""")
MAKE_RM_EXES = (r"""( set +e; B=@B; B=${B%/}; H=/tmp/swemera-rm.h; : > "$H"; """ + RM_COPY_SWEEP +
                r"""find "$B" \( -path '*/CMakeFiles/*.dir/link.txt' -o -path '*/CMakeFiles/*.dir/build.make' \) 2>/dev/null | while IFS= read -r l; do own "${l%/CMakeFiles/*}" && printf '%s\n' "$l"; done | """
                r"""tr '\n' '\0' | xargs -0 -r awk -v B="$B" '""" + MAKE_RM_AWK + r"""' 2>/dev/null | while IFS= read -r o; do rm1 "$o"; done; sweep; rm -f "$H" "$H.s" ) || true""")


def _cmake_make_scripts(env, stub, args, B, ctest_custom, junit):
    """(build, test) scripts of the "cmake-ctest+make" variant"""
    rm = MAKE_RM_EXES.replace("@B", shlex.quote(B))
    build = stub + "sh /opt/swemera/cmake_conf.sh " + args + chr(10) + "cmake --build " + B + " -j2"
    test = (env + stub + "rm -f " + BUILD_GRAPH_FAILED + chr(10) + "cmake " + args + " || { : > " + BUILD_GRAPH_FAILED + "; }" + chr(10) + rm + chr(10) +
            "cmake --build " + B + " -j2 -- -k > " + CMAKE_BUILD_LOG + " 2>&1 || true; cat " + CMAKE_BUILD_LOG + chr(10) + "rm -f " + CTEST_JUNIT + chr(10) + ctest_custom + chr(10) +
            "SZ=$(ctest --help 2>/dev/null | grep -q -e '--test-output-size-passed' && echo '--test-output-size-passed 0 --test-output-size-failed 0')" + chr(10) +
            "unset CTEST_PARALLEL_LEVEL" + chr(10) +
            "(cd " + B + " && ctest --output-on-failure --timeout 300 --output-junit " + CTEST_JUNIT + " $SZ) || true" + chr(10) +
            junit + " --ctest " + CTEST_JUNIT + " --ctest-build " + B)
    return build, test


def ninja_build_tolerant(build_cmd, B, kind, log=None):
    """image-build lines for a cmake / meson build: `build_cmd` (keep-going) with its output in a log, the plain retry, and the tolerance check of
    cctestexes.py (`--ctest` / `--meson`) on that log; all in `||` lists (build.sh runs under set -e)"""
    log = log or NINJA_BUILD_LOG
    retry = build_cmd.replace(" -- -k 0", "").replace(" --ninja-args=-k0", "")
    return ("rc=0; " + build_cmd + " > " + log + " 2>&1 || rc=$?; cat " + log + chr(10) +
            "[ $rc -eq 0 ] || { rc=0; " + retry + " || rc=$?; }" + chr(10) +
            "[ $rc -eq 0 ] || python3 /opt/swemera/cctestexes.py --" + kind + " " + B + " --ninja-log " + log)
MAKE_MARK = "/opt/swemera/make-start"
# A make that cannot even answer `make -q` (status 2: an automake regeneration failed, a makefile is missing a rule) has no graph left: every executable not touched by
# this build goes and MAKE_GRAPH_FAILED is written (the after step reads it as "repo-build failed").
MAKE_GRAPH_FAILED = BUILD_GRAPH_FAILED
MAKE_STALE_RM = (r"""{ make -q >/dev/null 2>&1; if [ $? -eq 2 ]; then : > @GRAPH; find . -type f -perm /111 ! -newer @MARK ! -path './.git/*' | while IFS= read -r f; do """
                 r"""[ "$(head -c 4 "$f" 2>/dev/null)" = "$(printf '\177ELF')" ] && rm -f -- "$f"; done; else """
                 r"""find . -type f -perm /111 ! -newer @MARK ! -path './.git/*' 2>/dev/null | while IFS= read -r f; do d=$(dirname "$f"); b=$(basename "$f"); """
                 r"""if [ "$(head -c 4 "$f" 2>/dev/null)" = "$(printf '\177ELF')" ] || [ -e "$d/.libs/$b" ]; then make -C "$d" -q "$b" >/dev/null 2>&1; rc=$?; """
                 r"""[ $rc -eq 2 ] && { make -q "$f" >/dev/null 2>&1; rc=$?; }; [ $rc -eq 1 ] && { echo "swemera: stale $f removed"; rm -f -- "$f"; }; fi; done; fi; true; }""")


def make_keep_going(cmd="make -j2 -k"):
    """`cmd` (a keep-going make build) with the removal of the stale executables after a failed build (MAKE_STALE_RM)"""
    return "rm -f " + MAKE_GRAPH_FAILED + chr(10) + "touch " + MAKE_MARK + chr(10) + cmd + " || " + MAKE_STALE_RM.replace("@MARK", MAKE_MARK).replace("@GRAPH", MAKE_GRAPH_FAILED)


def _cc_text(name):
    """Text of a helper file that lives next to langs.py (ccjunit.py, ccsync.py), LF line endings; None if there is none."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name), "rb") as f:
            return f.read().decode("utf-8").replace("\r\n", "\n")
    except OSError:
        return None


# -Werror and the compiler of the image (brainrot: a hard-coded -Werror and gcc 11's -Werror=clobbered): a project that asks for -Werror is built through these
# wrappers, which add -Wno-error at the END of every command line (a makefile's CFLAGS assignment overrides the environment, a flag in front can be overridden
# by a later -Werror).  The compiler behind a wrapper is named in /opt/swemera/ccw-cc.real (-cxx.real), written by the image build from the CC / CXX of that
# shell (the image's ENV CC when the dependency repair switched the compiler), so no later shell needs a variable.  A command line that is a configure probe
# passes through unchanged (autoconf's conftest, CMake's try_compile / compiler id, meson's sanity checks) as does preprocessing and the --version family: a probe
# that relies on a plain -Werror must see it.
# The probe patterns are whole path components or basenames (conftest.c, a CMakeScratch / CMakeTmp / CompilerIdC directory, meson-private), never substrings:
# a source of the project whose path merely contains "conftest" keeps its -Werror.  The file ccw-cc.real holds the whole compiler command (CC="gcc -m32" keeps
# its arguments), which the wrapper runs with its words split.
CC_WRAP_TEXT = ('#!/bin/sh\nreal=$(cat /opt/swemera/@N@.real 2>/dev/null); [ -n "$real" ] || real=@D@\nfor a in "$@"; do case "$a" in\n'
                '  -E|-M|-MM|--version|--help|-dumpmachine|-dumpversion|-dumpfullversion|-print-*) exec $real "$@";;\n'
                '  conftest|conftest.*|*/conftest|*/conftest.*|CMakeScratch/*|*/CMakeScratch/*|CMakeTmp/*|*/CMakeTmp/*|CompilerId[A-Z]*/*|*/CompilerId[A-Z]*/*|meson-private/*|*/meson-private/*) '
                'exec $real "$@";;\nesac; done\nexec $real "$@" -Wno-error\n')
WERROR_ENV = ('case "$CC" in /opt/swemera/ccw-*) ;; *) '
              '[ -s /opt/swemera/ccw-cc.real ] || { set -- ${CC:-gcc}; c=$(command -v "$1") && shift && echo "$c $*" > /opt/swemera/ccw-cc.real; } || true; '
              '[ -s /opt/swemera/ccw-cxx.real ] || { set -- ${CXX:-g++}; c=$(command -v "$1") && shift && echo "$c $*" > /opt/swemera/ccw-cxx.real; } || true; '
              'export CC=/opt/swemera/ccw-cc CXX=/opt/swemera/ccw-cxx;; esac')
_WERROR_USE = re.compile(r"-Werror\b(?!=)|\bwerror\s*[:=]\s*true|\bb_werror\b|-DWERROR")


def _uses_werror(root):
    """True when the project's own build files ask for -Werror (makefiles, CMake files, meson.build, configure.ac / Makefile.am)"""
    texts = list(_make_files(root)[1])
    texts += [_read_bounded(root, n)[:400000] for n in ("meson.build", "configure.ac", "configure.in", "Makefile.am", "meson_options.txt")]
    texts += [_cmake_text(root, rel) for rel, _l in _cmake_reach(root)] if _has(root, "CMakeLists.txt") else []
    return any(_WERROR_USE.search(t) for t in texts)


def cc_opt_files():
    """The C/C++ helpers for /opt/swemera (relative path -> (content, mode)); only the c/cpp images get them, so the build context of
    every other language stays byte-identical."""
    files = {n: (t, 0o755) for n in ("ccjunit.py", "ccsync.py", "cctestexes.py") for t in [_cc_text(n)] if t is not None}
    files["ccw-cc"] = (CC_WRAP_TEXT.replace("@N@", "ccw-cc").replace("@D@", "gcc"), 0o755)
    files["ccw-cxx"] = (CC_WRAP_TEXT.replace("@N@", "ccw-cxx").replace("@D@", "g++"), 0o755)
    files["null-toolchain.cmake"] = (NULL_TOOLCHAIN_TEXT, 0o644)
    files["enable-testing.cmake"] = (ENABLE_TESTING_TEXT, 0o644)
    return files


# The Debian games directory (frotz installs /usr/games/dfrotz, which dialog's tests start by name) -- a PATH extension cannot live in ccjunit.py's TEST_ENV, which
# ccjunit splits into literal KEY=VALUE pairs; the environment assignments (MPI's run-as-root switches included) are in TEST_ENV.
CC_EXTRA_PATH = "export PATH=$PATH:/usr/games:/usr/local/games"


def cc_test_env():
    """The `export ...` line from ccjunit.py's TEST_ENV constant (the variables that make the test frameworks print per-case lines, and mpiexec's run-as-root switches)."""
    m = re.search(r"^TEST_ENV\s*=\s*(\"[^\"\n]*\"|'[^'\n]*')\s*$", _cc_text("ccjunit.py") or "", re.M)
    if m:
        v = m.group(1)[1:-1]
        if v.startswith("export "):
            return v
    return CC_TEST_ENV_DEFAULT


def _make_files(root, limit=20):
    """The makefile that `make` reads (GNUmakefile, makefile, Makefile) and the plain relative files it includes."""
    first = next((n for n in ("GNUmakefile", "makefile", "Makefile") if os.path.isfile(os.path.join(root, n))), None)
    out, todo = [], [first] if first else []
    while todo and len(out) < limit:
        n = todo.pop(0)
        if n in out:
            continue
        t = _read_bounded(root, n)
        if not t and not os.path.isfile(os.path.join(root, n)):
            continue
        out.append(n)
        for m in re.finditer(r"(?m)^-?(?:include|sinclude)[ \t]+([^\n#]+)", t[:400000]):
            todo += [x for x in m.group(1).split() if "$" not in x and "%" not in x and ".." not in x and not x.startswith("/")]
    return out, [_read_bounded(root, n)[:400000] for n in out]


def _make_rules(root):
    """{target: prerequisites and recipe text} of the root makefile and what it includes (the text of every rule that names the target)"""
    rules = {}
    for t in _make_files(root)[1]:
        cur = None
        for line in t.splitlines():
            m = re.match(r"([A-Za-z0-9_.\-/% ]+?)\s*:(?![=:])(.*)", line)
            if m and not line.startswith("\t"):
                cur = m.group(1).split()
                for n in cur:
                    rules[n] = rules.get(n, "") + "\n" + m.group(2)
            elif line.startswith("\t") and cur:
                for n in cur:
                    rules[n] = rules.get(n, "") + "\n" + line
            elif line.strip():
                cur = None
    return rules


def _make_target(root):
    """First of MAKE_TARGETS that the root makefile (or a makefile it includes) defines and whose rule is no linter, else None (a linter-only
    `check` yields to the next target; when nothing else exists it stays the answer)."""
    rules = _make_rules(root)
    found = [t for t in MAKE_TARGETS if t in rules]
    return next((t for t in found if not _LINT_RECIPE.search(rules[t])), found[0] if found else None)


def _autotools(root):
    return _has(root, "configure.ac", "configure.in") or (_has(root, "configure") and _has(root, "Makefile.in"))


_CMAKE_CUSTOM_KEYWORDS = frozenset(("COMMAND", "ARGS", "DEPENDS", "BYPRODUCTS", "MAIN_DEPENDENCY", "WORKING_DIRECTORY", "COMMENT", "VERBATIM", "USES_TERMINAL",
                                    "IMPLICIT_DEPENDS", "DEPFILE", "APPEND", "TARGET", "PRE_BUILD", "PRE_LINK", "POST_BUILD", "COMMAND_EXPAND_LISTS", "JOB_POOL", "DEPENDS_EXPLICIT_ONLY"))


def _cmake_generated_outputs(texts):
    """basenames that the build files produce: the OUTPUT / BYPRODUCTS of add_custom_command, the output of configure_file(), `file(GENERATE OUTPUT x)` and the
    output (and DEFINES_FILE / HEADER) of the BISON / FLEX / RE2C / ANTLR *_TARGET commands, the BYPRODUCTS of add_custom_target and the sources that
    set_source_files_properties marks `GENERATED TRUE`.  Names that are only listed (DEPENDS, other source properties) are not."""
    out = set()
    tok = r"[^\s()\"';]+"
    for text in texts:
        for m in re.finditer(r"(?is)\badd_custom_(?:command|target)\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)", text):
            on = False
            for t in re.findall(tok, m.group(1)):
                if t in ("OUTPUT", "BYPRODUCTS"):
                    on = True
                elif t in _CMAKE_CUSTOM_KEYWORDS:
                    on = False
                elif on:
                    out.add(posixpath.basename(t))
        for m in re.finditer(r"(?is)\bset_source_files_properties\s*\(([^()]*)\)", text):
            t = re.findall(tok, m.group(1))
            if "PROPERTIES" in t:
                props = t[t.index("PROPERTIES") + 1:]
                if any(props[i] == "GENERATED" and i + 1 < len(props) and props[i + 1].upper() in _CMAKE_TRUE for i in range(len(props))):
                    out.update(posixpath.basename(x) for x in t[:t.index("PROPERTIES")] if x not in ("DIRECTORY", "TARGET_DIRECTORY"))
        for m in re.finditer(r"(?is)\bset_property\s*\(\s*SOURCE\b([^()]*)\)", text):
            t = re.findall(tok, m.group(1))
            if "PROPERTY" in t:
                props = t[t.index("PROPERTY") + 1:]
                if len(props) > 1 and props[0] == "GENERATED" and props[1].upper() in _CMAKE_TRUE:
                    srcs, skip = [], False
                    for x in t[:t.index("PROPERTY")]:        # (SOURCE a.c b.c [DIRECTORY d ...] [TARGET_DIRECTORY t ...] PROPERTY GENERATED TRUE)
                        if x in ("APPEND", "APPEND_STRING"):
                            continue
                        if x in ("DIRECTORY", "TARGET_DIRECTORY"):
                            skip = True
                        elif skip:
                            skip = False
                        else:
                            srcs.append(posixpath.basename(x))
                    out.update(srcs)
        for m in re.finditer(r"(?is)\bconfigure_file\s*\(([^()]*)\)", text):
            t = re.findall(tok, m.group(1))
            if len(t) > 1:
                out.add(posixpath.basename(t[1]))
        for m in re.finditer(r"(?is)\bfile\s*\(\s*(?:WRITE|APPEND)\s+\"?([^\s()\"']+)", text):      # (file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/w.c "..."): written at configure time)
            out.add(posixpath.basename(m.group(1)))
        for m in re.finditer(r"(?is)\bfile\s*\(\s*(?:GENERATE|CONFIGURE)\b([^()]*(?:\([^()]*\)[^()]*)*)\)", text):
            t = re.findall(tok, m.group(1))
            if "OUTPUT" in t and t.index("OUTPUT") + 1 < len(t):
                out.add(posixpath.basename(t[t.index("OUTPUT") + 1]))
        for m in re.finditer(r"(?is)\b[a-z_]*(?:bison|flex|re2c|antlr)_target\s*\(([^()]*)\)", text):
            t = re.findall(tok, m.group(1))
            if len(t) > 2:
                out.add(posixpath.basename(t[2]))
            for kw in ("DEFINES_FILE", "HEADER"):
                if kw in t and t.index(kw) + 1 < len(t):
                    out.add(posixpath.basename(t[t.index(kw) + 1]))
    return out


_CMAKE_SRC_EXT = re.compile(r"\.(?:c|cc|cpp|cxx|C)$")
_CMAKE_VAR_REF = re.compile(r"\$\{([A-Za-z0-9_.+-]+)\}")


def _cmake_source_vars(text):
    """{variable: [tokens]} of the `set(<var> ...)` and `list(APPEND <var> ...)` commands of one file (the tokens keep their `${other}` references; a quoted
    `a.c;b.c` is a list of two)"""
    out = {}
    for m in re.finditer(r"(?is)\b(set|list)\s*\(([^()]*)\)", text):
        toks = [t.strip("\"") for t in m.group(2).split()]
        if m.group(1).lower() == "list":
            if len(toks) < 3 or toks[0].upper() != "APPEND":
                continue
            toks = toks[1:]
        if len(toks) >= 2 and re.fullmatch(r"[A-Za-z0-9_.+-]+", toks[0]):
            out.setdefault(toks[0], []).extend(x for t in toks[1:] for x in t.split(";") if x)
    return out


# Sources that the configure step itself fetches into the source tree (a download, an unpacked archive): their absence in the checkout says nothing about the layout
# (a project that downloads sqlite3.c when it is not there).  [invented] the commands: the usual ways of a CMake file to fetch a source file
# (not: a download of a CMake module, `file(DOWNLOAD .../CPM.cmake ...)`; not `curl-config`; `${GIT_EXECUTABLE} clone` is a clone)
_CMAKE_FETCHES = re.compile(r"(?is)\bfile\s*\(\s*DOWNLOAD\b(?![^()]*\.cmake\b)|\bfile\s*\(\s*ARCHIVE_EXTRACT\b|"
                            r"\bexecute_process\s*\([^()]*(?:(?:\bgit|\$\{\w*git\w*\})\s+clone\b|(?<![\w-])(?:curl|wget|unzip)(?![\w-]))")


def _cmake_stale(root):
    """True when the root CMake files name literal C / C++ sources that the checkout does not have (at least two, and half of the literal ones): the CMake
    build is left over from an earlier layout (nostrdb: nostrdb.c, bench.c moved to src/; the repository builds with its Makefile).  Literal sources count when they
    are arguments of add_executable / add_library / target_sources, or are listed by `set(<var> ...)` / `list(APPEND <var> ...)` of a variable that such a command
    uses as `${var}` (nostrdb: `set(src ${src} nostrdb.c)`, `add_library(libnostrdb ${src})`).  A relative source is looked up in the CMAKE_CURRENT_SOURCE_DIR of
    the command: the directory of its CMakeLists.txt, and for a .cmake file the directory of the CMakeLists.txt that include()s it.  Comments are removed
    (`a.c  # was old_a.c`).  A source that the build produces (an OUTPUT named literally or through a variable), one inside a git submodule (the snapshot does not
    carry it) and any source of a project that downloads files at configure time (_CMAKE_FETCHES) are no sign of an old layout."""
    reach = [(rel, _cmake_code(_read_bounded(root, rel)[:400000])) for rel, _l in _cmake_reach(root)]
    if any(_CMAKE_FETCHES.search(text) for _rel, text in reach):
        return False
    generated = set(_cmake_generated_outputs([text for _rel, text in reach]))
    defs_all = {}
    for _rel, text in reach:
        for v, toks in _cmake_source_vars(text).items():
            defs_all.setdefault(v, []).extend(toks)
    todo, done = [g for g in generated if "${" in g], set()
    while todo:                      # (add_custom_command(OUTPUT ${GEN}) with set(GEN gen1.c gen2.c))
        for v in _CMAKE_VAR_REF.findall(todo.pop()):
            if v not in done:
                done.add(v)
                for t in defs_all.get(v, ()):
                    generated.add(posixpath.basename(t))
                    todo.append(t)
    subm = _gitmodule_dirs(root, None)
    # the source directory of each file: its own for a CMakeLists.txt, the includer's for a .cmake file (include() does not change CMAKE_CURRENT_SOURCE_DIR)
    names = [rel for rel, _t in reach]
    srcdirs = {rel: ({posixpath.dirname(rel)} if posixpath.basename(rel) == "CMakeLists.txt" else set()) for rel in names}
    for _ in range(len(names)):
        changed = False
        for rel, text in reach:
            for m in _INCLUDE_CMD.finditer(text):
                arg = m.group(1).strip("\"")
                for var, _kind in _CMAKE_DIR_VARS:
                    if arg.startswith(var):
                        arg = arg[len(var):].lstrip("/")
                        break
                if re.search(r"[$@]", arg) or not arg:
                    continue
                for t in names:
                    if posixpath.basename(t) != "CMakeLists.txt" and (t in (posixpath.normpath(arg), posixpath.normpath(posixpath.join(posixpath.dirname(rel), arg))) or
                                                                       posixpath.basename(t) == arg + ".cmake"):
                        if not srcdirs[rel] <= srcdirs[t]:
                            srcdirs[t] |= srcdirs[rel]
                            changed = True
        if not changed:
            break
    seen = {}                       # (directories, source as written) -> the file exists in one of them

    def count(bases, a):
        a = a.strip("\"")
        if re.search(r"[$<@]", a) or not _CMAKE_SRC_EXT.search(a) or posixpath.basename(a) in generated or posixpath.isabs(a):
            return
        for base in bases:
            p = posixpath.normpath(posixpath.join(base, a))
            if any(p == s or p.startswith(s + "/") for s in subm):
                return
        seen[(tuple(sorted(bases)), a)] = any(os.path.exists(os.path.join(root, base, a)) for base in bases)
    new54 = _cmake_cmp0054_new([text for _rel, text in reach])
    for rel, text in reach:
        bases = srcdirs[rel] or {posixpath.dirname(rel)}
        text = _cmake_live_text(text, new54)      # (a source named only in an arm that _cmake_cond knows cannot run here is no sign of an old layout)
        used = set()
        for m in re.finditer(r"(?is)\b(?:add_(?:executable|library)|target_sources)\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)", text):
            args = [x for a in m.group(1).split() for x in a.strip("\"").split(";") if x]
            for a in args[1:]:
                count(bases, a)
            used.update(v for a in args[1:] for v in _CMAKE_VAR_REF.findall(a))
        defs = _cmake_source_vars(text)
        todo, done = sorted(used), set()
        while todo:                  # (a used variable may list others: set(all ${src} ${extra}))
            v = todo.pop()
            if v in done:
                continue
            done.add(v)
            for t in defs.get(v, ()):
                count(bases, t)
                todo.extend(_CMAKE_VAR_REF.findall(t))
    total, missing = len(seen), sum(1 for ok in seen.values() if not ok)
    return missing >= 2 and missing * 2 >= total


# ---- CMake projects that need the Make generator (fluent/cmetrics, edgetx, starlingmonkey: `ninja: error: build.ninja:N: bad $-escape`)
# CMake's Ninja generator writes `$(MAKE)` of a custom command / ExternalProject step and `$(subst ...)` of a compile flag into build.ninja unescaped, where ninja
# rejects the `$(`.  Such a project is only built by a Makefile generator, so the plan configures it with `-G "Unix Makefiles"` (the variant `cmake-ctest+make`).
# The decision is made once, from the project's files, at plan time: the generator is part of the variant, so the build, the test run, every eval step and the
# agent's repo-build use the same one (a build directory configured with one generator cannot be reconfigured with the other).
# Trigger: in the project's own CMake files (comments removed), a `$(` that starts a make variable (upper case: `$(MAKE)`, `$(CC)`) or a call of a GNU make
# function (`$(subst `, `$(abspath `), inside the arguments of a command that CMake copies into the generated build files: add_custom_command, add_custom_target,
# ExternalProject_Add / _Step, the compile / link option commands, `set(CMAKE_*FLAGS* ...)` and the COMPILE_FLAGS / LINK_FLAGS / *_OPTIONS / *_DEFINITIONS
# properties.  Blocks that cannot run in the plan's build are skipped (see _cmake_cond: cross-compiling, Apple / Xcode, Windows and other-generator arms): parsec's native
# ExternalProject uses `$(MAKE)` in a cross-only arm, and the native build never reads it.  Not: `$(` in a comment, in message() / file(WRITE) / execute_process / any other command, and a shell substitution `$(git describe)`.
_MAKE_FUNCS = ("subst", "patsubst", "strip", "findstring", "filter", "filter-out", "sort", "word", "wordlist", "words", "firstword", "lastword", "dir", "notdir", "suffix",
               "basename", "addsuffix", "addprefix", "join", "wildcard", "realpath", "abspath", "if", "or", "and", "foreach", "call", "value", "eval", "origin", "flavor",
               "shell", "error", "warning", "info", "file", "let")        # (GNU make's text, file-name and conditional functions)
_MAKE_SYNTAX = re.compile(r"\$\((?:[A-Z_][A-Z0-9_]*\)|(?:" + "|".join(re.escape(f) for f in _MAKE_FUNCS) + r")[ \t])")
_GENERATOR_TEXT_CMDS = frozenset(("add_custom_command", "add_custom_target", "externalproject_add", "externalproject_add_step", "add_compile_options", "add_definitions",
                                  "add_link_options", "target_compile_options", "target_compile_definitions", "target_link_options"))   # [invented] subset of the commands whose text reaches the build files
_GENERATOR_PROPS = re.compile(r"(?i)\b(?:COMPILE_FLAGS|LINK_FLAGS|COMPILE_OPTIONS|LINK_OPTIONS|COMPILE_DEFINITIONS)\b")   # [invented] subset, as above


def _cmake_code(text):
    """`text` without CMake comments (`# ...` to the end of the line, `#[[ ... ]]`): a `#` inside a quoted or a bracket argument is no comment"""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\" and i + 1 < n:
            out.append(text[i:i + 2])
            i += 2
        elif c == "\"":
            j = i + 1
            while j < n and text[j] != "\"":
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
        elif c == "#":
            m = re.match(r"#\[(=*)\[", text[i:])
            if m:
                end = text.find("]" + m.group(1) + "]", i + m.end())
                i = n if end < 0 else end + len(m.group(1)) + 2
            else:
                j = text.find("\n", i)
                i = n if j < 0 else j
        elif c == "[" and re.match(r"\[=*\[", text[i:]):
            m = re.match(r"\[(=*)\[", text[i:])
            end = text.find("]" + m.group(1) + "]", i + m.end())
            j = n if end < 0 else end + len(m.group(1)) + 2
            out.append(text[i:j])
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _cmake_calls_pos(code):
    """[(lower-case command name, argument text, start of the name, end of the call)] of the commands of comment-free CMake `code` (parentheses inside quoted /
    bracket arguments do not count)"""
    out = []
    for m in re.finditer(r"(?<![\w.$])([A-Za-z_][A-Za-z0-9_]*)[ \t]*\(", code):
        depth, i, n, q = 1, m.end(), len(code), False
        while i < n and depth:
            ch = code[i]
            if ch == "\\":
                i += 1
            elif ch == "\"":
                q = not q
            elif not q:
                depth += (ch == "(") - (ch == ")")
            i += 1
        out.append((m.group(1).lower(), code[m.end():i - 1 if depth == 0 else i], m.start(), min(i, n)))
    return out


def _cmake_calls(code):
    """[(lower-case command name, argument text)] of the commands of comment-free CMake `code`"""
    return [(name, args) for name, args, _s, _e in _cmake_calls_pos(code)]


def _cmake_live_text(code, cmp0054=False):
    """comment-free CMake `code` with the arms of if() / elseif() / else() blanked that _cmake_cond knows cannot run in the plan's build (only definite answers:
    an unknown condition keeps its arm)"""
    dead, taken, start, cut = [], [], [], []

    def close(at):
        if dead and dead[-1]:
            cut.append((start[-1], at))
    for name, args, s, e in _cmake_calls_pos(code):
        if name == "if":
            v = _cmake_cond(args, cmp0054)
            dead.append(v is False)
            taken.append(v is True)
            start.append(e)
        elif name == "elseif" and dead:
            close(s)
            v = _cmake_cond(args, cmp0054)
            dead[-1] = taken[-1] or v is False
            taken[-1] = taken[-1] or v is True
            start[-1] = e
        elif name == "else" and dead:
            close(s)
            dead[-1] = taken[-1]
            start[-1] = e
        elif name == "endif" and dead:
            close(s)
            dead.pop()
            taken.pop()
            start.pop()
    if not cut:
        return code
    out, i = [], 0
    for a, b in sorted(cut):
        if a >= i:
            out.append(code[i:a])
            out.append(re.sub(r"[^\n]", " ", code[a:b]))
            i = b
    out.append(code[i:])
    return "".join(out)


# The conditions of if() / elseif() are evaluated for the build the plan makes (Linux, gcc or clang, the Ninja generator, native): an arm that cannot run there is skipped.
# Only the simple forms are known (a variable, NOT, AND, OR, parentheses, `<var> MATCHES|STREQUAL <text>` of CMAKE_GENERATOR and CMAKE_SYSTEM_NAME); anything else is
# unknown and its arm counts as live.  So `if(APPLE)` / `if(XCODE)` (Xcode's `$(BUILT_PRODUCTS_DIR)`), `if(WIN32)`, `if(MSVC)`, `if(CMAKE_GENERATOR MATCHES "Make")`
# and the cross-compiling arms are dead, their else() arms live.  (Options that default to OFF are not evaluated: the plan's -D flags may turn them on.)
_CMAKE_FALSE_HERE = frozenset(("CMAKE_CROSSCOMPILING", "APPLE", "XCODE", "WIN32", "MSVC", "MINGW", "MSYS", "CYGWIN", "CMAKE_HOST_WIN32", "CMAKE_HOST_APPLE"))   # [invented] the platform names
_CMAKE_TRUE_HERE = frozenset(("UNIX", "CMAKE_HOST_UNIX"))                                                                                                      # [invented]
# DEFINED .. TEST: the unary tests of if(); IS_READABLE / IS_WRITABLE / IS_EXECUTABLE are CMake 3.29's additions (cmake --help-command if)
# DEFINED .. TEST: the unary tests of if(); IS_READABLE / IS_WRITABLE / IS_EXECUTABLE are CMake 3.29's additions (cmake --help-command if)
_CMAKE_UNARY = frozenset(("DEFINED", "EXISTS", "IS_DIRECTORY", "IS_SYMLINK", "IS_ABSOLUTE", "COMMAND", "TARGET", "POLICY", "TEST", "IS_READABLE", "IS_WRITABLE", "IS_EXECUTABLE"))
_CMAKE_BINARY = frozenset(("MATCHES", "STREQUAL", "STRLESS", "STRGREATER", "STRLESS_EQUAL", "STRGREATER_EQUAL", "EQUAL", "LESS", "GREATER", "LESS_EQUAL", "GREATER_EQUAL",
                           "VERSION_LESS", "VERSION_GREATER", "VERSION_EQUAL", "VERSION_LESS_EQUAL", "VERSION_GREATER_EQUAL", "IN_LIST", "IS_NEWER_THAN", "PATH_EQUAL", "DEFINED"))
# [invented] CMAKE_HOST_SYSTEM_NAME: the native build (the plan never cross-compiles) has the host's system name
_CMAKE_TEXT_VARS = {"CMAKE_GENERATOR": "Ninja", "CMAKE_SYSTEM_NAME": "Linux", "CMAKE_HOST_SYSTEM_NAME": "Linux"}
_CMAKE_KNOWN_NAMES = _CMAKE_FALSE_HERE | _CMAKE_TRUE_HERE | frozenset(_CMAKE_TEXT_VARS)
_CMAKE_TRUE_CONST = frozenset(("1", "ON", "YES", "TRUE", "Y"))
_CMAKE_FALSE_CONST = frozenset(("0", "OFF", "NO", "FALSE", "N", "IGNORE", "NOTFOUND", ""))
_CMAKE_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def _cmake_expand(s):
    """`s` with the `${NAME}` of the variables the evaluator knows replaced by their value in the plan's build; None when another reference is left"""
    def val(m):
        n = m.group(1)
        if n in _CMAKE_TEXT_VARS:
            return _CMAKE_TEXT_VARS[n]
        if n in _CMAKE_TRUE_HERE:
            return "1"
        if n == "CMAKE_CROSSCOMPILING":
            return "FALSE"
        return "" if n in _CMAKE_FALSE_HERE else m.group(0)      # (the other platform names are not defined on Linux)
    s = re.sub(r"\$\{(\w+)\}", val, s)
    return None if re.search(r"\$\w*\{", s) else s         # (a `$` alone is a regex anchor)


def _cmake_cond(args, cmp0054=False):
    """True / False / None (not known) for the condition of an if() / elseif() in the build the plan makes (see the comment above).  `cmp0054`: the project's
    policy CMP0054 is NEW (cmake_minimum_required 3.1 or later), so a quoted argument is a string and never a variable name; under the OLD policy a quoted
    argument that names a variable of the evaluator is not known.  The operands of STREQUAL / MATCHES are strings when they are quoted or spelled like a
    literal word, the value of the variable when they name one of _CMAKE_TEXT_VARS (or `${...}` of one), and not known otherwise (`A STREQUAL MY_VAR`)."""
    toks = re.findall(r"\(|\)|\"(?:[^\"\\]|\\.)*\"|[^\s()]+", args)
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        pos[0] += 1
        return toks[pos[0] - 1]

    def text(tok, regex=False):
        """the string an operand stands for, None when not known"""
        quoted = len(tok) >= 2 and tok[0] == tok[-1] == "\""
        s = tok[1:-1] if quoted else tok
        if quoted:
            s = s.replace("\\\\", "\0").replace("\\\"", "\"").replace("\0", "\\")
        if not regex and ("\\" in s or "@" in s):
            return None
        if not quoted and s in _CMAKE_TEXT_VARS:
            return _CMAKE_TEXT_VARS[s]
        e = _cmake_expand(s)
        if e is None:
            return None
        if e in _CMAKE_KNOWN_NAMES and not (quoted and cmp0054):
            return None                     # (an unquoted word, or an OLD-policy quoted one, that is the name of a variable)
        if not quoted and e == s and not re.fullmatch(r"\d+(?:\.\d+)*|(?=.*[a-z])(?=.*[A-Z])[A-Za-z]+", s):
            return None                     # [invented] an unquoted word spelled like a variable (MY_VAR, enable, UNIX) is not a literal; Linux, Ninja are
        return e

    def truth(tok):
        if len(tok) >= 2 and tok[0] == tok[-1] == "\"":
            s = text(tok)
            if s is None:
                return None
            u = s.upper()
            if u in _CMAKE_TRUE_CONST:
                return True
            if u in _CMAKE_FALSE_CONST or u.endswith("-NOTFOUND"):
                return False
            if _CMAKE_NUMBER.fullmatch(s):
                return float(s) != 0
            return False if cmp0054 else None      # (a quoted string that is no constant is no variable: false.  Under the OLD policy it may name one)
        m = re.fullmatch(r"\$\{(\w+)\}", tok)
        name = m.group(1) if m else tok
        if name in _CMAKE_FALSE_HERE:
            return False
        if name in _CMAKE_TRUE_HERE:
            return True
        return None

    def atom():
        t = take()
        if t == "(":
            v = expr()
            if peek() == ")":
                take()
            return v
        if t == "NOT":
            v = atom()
            return None if v is None else not v
        if peek() in ("MATCHES", "STREQUAL"):
            op = take()
            if peek() is None:
                return None
            rtok = take()
            lhs, rhs = text(t), text(rtok, regex=op == "MATCHES")
            if lhs is None or rhs is None:
                return None
            if op == "STREQUAL":
                return lhs == rhs
            if re.search(r"\\|\(\?|\{|\[:", rhs):
                return None                 # (a regex feature that CMake's engine does not share with Python's)
            try:
                return bool(re.search(rhs, lhs))
            except re.error:
                return None
        if peek() in _CMAKE_BINARY:
            take()                          # (a comparison of something else: unknown)
            if peek() is not None:
                take()
            return None
        if t in _CMAKE_UNARY and peek() is not None:
            take()                          # (`EXISTS <path>`, `TARGET <name>`: unknown, and the operand is consumed)
            return None
        return truth(t)

    def conj():
        v = atom()
        while peek() == "AND":
            take()
            w = atom()
            v = False if (v is False or w is False) else (True if (v is True and w is True) else None)
        return v

    def expr():
        v = conj()
        while peek() == "OR":
            take()
            w = conj()
            v = True if (v is True or w is True) else (False if (v is False and w is False) else None)
        return v
    try:
        return expr() if toks else None
    except IndexError:
        return None


def _cmake_cmp0054_new(codes):
    """True when every cmake_minimum_required(VERSION ...) / cmake_policy(VERSION ...) of the project's CMake files (the comment-free `codes`) asks for 3.1 or
    later, or CMP0054 is set to NEW, and none sets it to OLD: a quoted argument of if() is then never read as a variable name"""
    vers, explicit = [], None
    for code in codes:
        for name, args in _cmake_calls(code):
            if name in ("cmake_minimum_required", "cmake_policy"):
                m = re.search(r"\bCMP0054\s+(OLD|NEW)\b", args)
                if m:
                    explicit = (m.group(1) == "NEW") if explicit is not False else False
                m = re.search(r"\bVERSION\s+\"?(\d+)\.(\d+)", args)
                if m:
                    vers.append((int(m.group(1)), int(m.group(2))))
                elif re.search(r"\bVERSION\b", args):
                    vers.append((0, 0))     # (a version given by a variable)
    if explicit is not None:
        return explicit
    return bool(vers) and all(v >= (3, 1) for v in vers)


def _cmake_needs_make(root, top=None):
    """True when the project's own CMake files hand make syntax (see the comment above _MAKE_FUNCS) to the generator"""
    codes = [_cmake_code(_read_bounded(root, rel)[:400000]) for rel, _lvl in _cmake_reach(root, top)]
    new54 = _cmake_cmp0054_new(codes)
    for code in codes:
        dead = []           # one entry per open if(): True while its current arm cannot run in the plan's build (see _cmake_cond)
        taken = []          # an earlier arm of that if() is known to run, so the later ones do not
        for name, args in _cmake_calls(code):
            if name == "if":
                v = _cmake_cond(args, new54)
                dead.append(v is False)
                taken.append(v is True)
            elif name == "else" and dead:
                dead[-1] = taken[-1]
            elif name == "elseif" and dead:
                v = _cmake_cond(args, new54)
                dead[-1] = taken[-1] or v is False
                taken[-1] = taken[-1] or v is True
            elif name == "endif" and dead:
                dead.pop()
                taken.pop()
            if "$(" not in args or any(dead):         # (a block that cannot run in the plan's build: parsec's cross-only native ExternalProject, Xcode's macros under if(APPLE))
                continue
            if name in _GENERATOR_TEXT_CMDS or \
                    (name == "set" and re.match(r"\s*\"?CMAKE_\w*FLAGS\w*", args)) or \
                    (name in ("set_target_properties", "set_property", "set_source_files_properties") and _GENERATOR_PROPS.search(args)):
                if _MAKE_SYNTAX.search(args):
                    return True
    return False


def _cc_kind(root):
    if _has(root, "CMakeLists.txt"):
        if _make_target(root) and _cmake_stale(root):
            return "make"
        return "cmake"
    if _has(root, "meson.build"):
        return "meson"
    if _autotools(root):
        return "autotools"
    if _make_target(root):
        return "make"
    if _is_py_package(root):
        return "python"          # a Python package with C/C++ extensions: the Python adapter on the C/C++ image
    return None


def _cc_strong(root, d):
    """The directory (relative to root) holds a CMake/meson project() or an autotools project."""
    p = os.path.join(root, d)
    return bool(re.search(r"(?im)^\s*project\s*\(", _read_bounded(p, "CMakeLists.txt")[:400000]) or
                re.search(r"(?m)^\s*project\s*\(", _read_bounded(p, "meson.build")[:400000]) or _autotools(p))


def _cc_weak(root, d):
    p = os.path.join(root, d)
    return bool(_make_target(p)) or _is_py_package(p)


CC_SKIP_DIRS = (".git", "node_modules", "build", "third_party", "thirdparty", "3rdparty", "external", "extern", "vendor", "deps")


def _cc_subroot(root, paths):
    """Project directory when the repository root has no build: the shallowest ancestor of a test-patch path that holds a CMake/meson/autotools
    project (else a Makefile with a test target or a Python package); else the only directory at depth 1 (then 2) whose CMakeLists.txt or
    meson.build calls project().  '' = none (or ambiguous)."""
    for weak in (False, True):
        for f in paths or []:
            parts = os.path.dirname(f).split("/")
            for i in range(1, len(parts) + 1):
                d = "/".join(parts[:i])
                if d and not parts[0] in (".git",) and (_cc_weak(root, d) if weak else _cc_strong(root, d)):
                    return d
    for depth in (1, 2):
        found = []
        for dp, dns, _fns in os.walk(root):
            rel = os.path.relpath(dp, root)
            dep = 0 if rel == "." else rel.count(os.sep) + 1
            dns[:] = sorted(d for d in dns if d not in CC_SKIP_DIRS and dep < depth)
            if dep == depth and (re.search(r"(?im)^\s*project\s*\(", _read_bounded(dp, "CMakeLists.txt")[:400000]) or
                                 re.search(r"(?m)^\s*project\s*\(", _read_bounded(dp, "meson.build")[:400000])):
                found.append(rel.replace(os.sep, "/"))
        if len(found) == 1:
            return found[0]
        if found:
            return ""
    return ""


_AC_ARG = re.compile(r"AC_ARG_(WITH|ENABLE)\(\s*\[?\s*([A-Za-z0-9][\w-]*)")
_CI_CONFIGURE_FLAG = re.compile(r"^--(with|enable)-([A-Za-z0-9][\w-]*)(?:=(.*))?$")
_CI_FLAG_VALUE = re.compile(r"^[A-Za-z0-9_.+/,-]+$")           # a value that is safe in a shell word: no $, quotes, ;, braces, blanks
_YAML_KEY = re.compile(r"^\s*(?:-\s+)?[A-Za-z_][\w.-]*:\s+")


_SAFE_FLAG_WORD = re.compile(r"^--(?:with|enable)-[A-Za-z0-9][\w-]*(?:=[A-Za-z0-9_.+/,-]+)?$")


def _until_separator(words):
    """the words of one shell command: a trailing `;`, `&&`, `||` or `|` of a word (`--enable-tests;`) is dropped and ends the command, as does a word that is one"""
    out = []
    for w in words:
        s = w.rstrip(";&|")
        if s:
            out.append(s)
        if s != w:
            break
    return out


def _is_configure_word(w):
    return posixpath.basename(w) in ("configure", "configure.sh") or w.endswith("/configure")


def _words_after_configure(body, flags_only, depth=0):
    if len(body) > 1 and body[0] in "\"'" and body[-1] == body[0]:
        body = body[1:-1]
    try:
        words = shlex.split(body)
    except ValueError:
        # a line the shell would not parse (an apostrophe in a message): only the whitespace-separated words that are safe flags, after the configure word
        words = body.split()
        start = 0 if flags_only else next((i + 1 for i, w in enumerate(words) if _is_configure_word(w)), len(words))
        return [w for w in words[start:] if _SAFE_FLAG_WORD.match(w)]
    if flags_only:
        return _until_separator(words)
    for i, w in enumerate(words):
        if _is_configure_word(w):
            return _until_separator(words[i + 1:])
    if depth == 0:                                       # sh -c "./configure --with-x": the command is one word
        for w in words:
            if " " in w and "configure" in w:
                r = _words_after_configure(w, False, 1)
                if r:
                    return r
    return []


def _ci_configure_tokens(line):
    """the flags a CI line gives `configure`: the words after the configure command (a YAML `KEY:` prefix and surrounding quotes stripped, the line split like
    a shell would, `sh -c "./configure ..."` looked into), or all of the value of a `configure_flags:`-style key.  A line the shell would not parse yields only its
    safe flag words; [] when the line has no configure word"""
    m = _YAML_KEY.match(line)
    key, body = (m.group(0), line[m.end():].strip()) if m else ("", line.strip())
    return _words_after_configure(body, bool(m and "configure" in key.lower()))
_FLAG_FALSE = frozenset(("no", "false", "0", "off", "none"))


def _ci_lines(text, word):
    """the logical lines (backslash continuations joined) of a CI file that mention `word`"""
    lines = text.replace("\r\n", "\n").split("\n")
    out, k = [], 0
    while k < len(lines):
        joined = lines[k]
        while joined.rstrip().endswith("\\") and k + 1 < len(lines):
            k += 1
            joined = joined.rstrip()[:-1] + " " + lines[k].strip()
        k += 1
        if word in joined.lower():
            out.append(joined)
    return out


def _autotools_test_flags(root, top=None):
    """`--with-X` / `--enable-X` flags that turn tests on: the AC_ARG_WITH / AC_ARG_ENABLE of configure.ac whose name is a test switch (check, tests, unit-tests,
    testing: radvd's AC_ARG_WITH([check]) defaults to no), and the flags the project's CI gives `./configure` that configure.ac declares and whose declaration
    mentions tests.  configure --help filters them at run time (swemera_prep)."""
    ac = _read_bounded(root, "configure.ac") or _read_bounded(root, "configure.in")
    spans = [(m.group(1).lower(), m.group(2), m.start()) for m in _AC_ARG.finditer(ac)]
    declared = {}
    for i, (kind, name, pos) in enumerate(spans):
        end = spans[i + 1][2] if i + 1 < len(spans) else len(ac)
        declared[(kind, name.lower())] = ac[pos:end]
    out = []
    for (kind, name), block in declared.items():
        flag = "--%s-%s" % (kind, name)
        if _is_test_switch(kind + "_" + name.replace("-", "_")) and not _EXTERNAL_SUITE.search(name.upper().replace("-", "_")):
            out.append(flag)
    for _n, t in _ci_files(root, top):
        for line, score in _ci_job_lines(t):
            if not score or "configure" not in line.lower():   # (score 0: a Windows / macOS job)
                continue
            for w in _ci_configure_tokens(line):
                m = _CI_CONFIGURE_FLAG.match(w)
                if not m:
                    continue
                kind, name, val = m.group(1), m.group(2).lower(), m.group(3)
                block = declared.get((kind, name))
                u = name.upper().replace("-", "_")
                if block is None or (val is not None and (not _CI_FLAG_VALUE.match(val) or val.lower() in _FLAG_FALSE)) or _NON_TEST.search(u) or _EXTERNAL_SUITE.search(u):
                    continue
                if re.search(r"(?i)\b(?:unit[- ]?)?(?:tests?|testing|check)\b", block):
                    flag = "--%s-%s" % (kind, name) + ("=" + val if val and val.lower() not in ("yes", "1", "true", "on") else "")
                    if flag not in out and "--%s-%s" % (kind, name) not in out:
                        out.append(flag)
    return out


_PHP_ARG = re.compile(r"(?m)^[ 	]*PHP_ARG_(ENABLE|WITH)\([ 	]*\[?[ 	]*([A-Za-z0-9_-]+)")
EXT_FLAGS_MAX = 8   # [invented] extensions enabled for one test patch: a test patch spanning more is a tree-wide change, not a test of one extension


def _autotools_ext_flags(root, hint):
    """`--enable-<ext>` / `--with-<ext>` for the extensions whose tests the test patch changes (php-src: ext/intl/tests/x.phpt, while configure leaves intl
    out by default and run-tests then skips the test -- every case equal before / after / gold, no fail_to_pass).  For each `ext/<name>/` directory of the hint
    paths, the PHP_ARG_ENABLE / PHP_ARG_WITH of its config.m4 / config0.m4 whose name is the directory's (`-` and `_` alike), or the only one it declares.
    Read from the extension's own build files; swemera_prep keeps a flag only when `configure --help` lists it.  The libraries come from the repair rounds (a
    missing pkg-config module or header maps to its -dev package: icu-uc.pc / unicode/utypes.h -> libicu-dev)."""
    out, seen = [], []
    for p in hint or []:
        m = re.match(r"ext/([A-Za-z0-9_.-]+)/", p or "")
        if not m or m.group(1) in seen:
            continue
        name = m.group(1)
        seen.append(name)
        if len(seen) > EXT_FLAGS_MAX:
            return []                                    # a test patch over that many extensions is a tree-wide change: none is enabled for it
        found = []
        for cfg in ("config.m4", "config0.m4"):
            found += _PHP_ARG.findall(_read_bounded(root, "ext/" + name + "/" + cfg)[:400000])
        norm = lambda x: x.lower().replace("_", "-")
        pick = [f for f in found if norm(f[1]) == norm(name)] or (found if len({norm(f[1]) for f in found}) == 1 else [])
        if pick:
            kind, arg = pick[0]
            out.append((name, "--%s-%s" % (kind.lower(), norm(arg))))
    return [flag for _n, flag in out]


def _autotools_prep(root, sub, top=None, hint=None):
    """POSIX sh function `swemera_prep`: mirror /testbed (ccsync), cd into the project there, and configure it once (a config.status in the mirror
    means configured: a handwritten Makefile that includes configure's output, pgbouncer, must not count; make's own rebuild rules regenerate
    after a configure.ac change)."""
    ac = _read_bounded(root, "configure.ac") or _read_bounded(root, "configure.in")
    dirs = []
    for m in re.finditer(r"AC_CONFIG_MACRO_DIRS?\(\s*\[?([^\])]+)", ac):
        dirs += m.group(1).split()
    scripts = [n for n in ("autogen.sh", "bootstrap", "bootstrap.sh", "buildconf") if _has(root, n)]
    regen = " || ".join(["{ if [ -x ./%s ]; then NOCONFIGURE=1 ./%s; else NOCONFIGURE=1 sh ./%s; fi; }" % (n, n, n) for n in scripts] + ["autoreconf -fi"])
    mk = "mkdir -p " + " ".join(shlex.quote(d) for d in dirs) + chr(10) + "      " if dirs else ""
    gen = "" if _has(root, "configure") else ("if [ ! -x ./configure ]; then" + chr(10) + "      " + mk + regen + " || return 1" + chr(10) + "    fi" + chr(10) + "    ")
    en = "--enable-tests --enable-unit-tests --enable-check --enable-testing --with-tests --with-check --with-unit-tests --with-testing"
    extra = [f for f in _autotools_test_flags(root, top) + _autotools_ext_flags(root, hint) if f.split("=")[0] not in en.split()]
    en += "".join(" " + shlex.quote(f) for f in extra)
    dis = "--disable-doc --disable-docs --disable-man --disable-manpages --disable-gtk-doc"
    return ("swemera_prep() {" + chr(10) +
            # the Makefile.in files the repository ships, noted once by the image build before anything is generated (TOUCH_CHANGED reads them)
            "  [ -e " + SHIPPED_MAKEFILE_IN + " ] || (cd /testbed && find . -name Makefile.in -not -path './.git/*' | sed 's|^\\./||' | sort > " + SHIPPED_MAKEFILE_IN + ")" + chr(10) +
            "  python3 /opt/swemera/ccsync.py /testbed " + CC_MIRROR + " || return 2" + chr(10) +
            "  cd " + CC_MIRROR + ("/" + shlex.quote(sub) if sub else "") + " || return 2" + chr(10) +
            "  if [ ! -f config.status ] && [ -f build/config.status ]; then cd build; fi" + chr(10) +       # (configured out of tree by an earlier run)
            "  if [ ! -f config.status ]; then" + chr(10) +
            "    " + gen + "C=./configure; [ -x $C ] || C=\"sh ./configure\"" + chr(10) +
            "    H=$($C --help 2>&1); OPTS=\"\"" + chr(10) +
            "    for o in " + en + " " + dis + "; do" + chr(10) +
            "      if printf '%s\\n' \"$H\" | grep -Eq -e \"$o\"'([^A-Za-z0-9_-]|$)'; then OPTS=\"$OPTS $o\"; fi" + chr(10) +
            "    done" + chr(10) +
            "    CFLAGS=\"${CFLAGS--O2 -g0}\" CXXFLAGS=\"${CXXFLAGS--O2 -g0}\" $C $OPTS > /tmp/swemera-conf.log 2>&1; rc=$?; cat /tmp/swemera-conf.log" + chr(10) +
            # a configure that refuses an in-tree build (nvc: "in-tree builds are not supported") is run again in a build directory
            "    if [ $rc -ne 0 ]; then" + chr(10) +
            "      grep -qiE 'in-tree builds? (are|is) not supported|out-of-tree|separate build dir' /tmp/swemera-conf.log || return 1" + chr(10) +
            "      mkdir -p build && cd build && C2=../configure; [ -x $C2 ] || C2=\"sh ../configure\"" + chr(10) +
            "      CFLAGS=\"${CFLAGS--O2 -g0}\" CXXFLAGS=\"${CXXFLAGS--O2 -g0}\" $C2 $OPTS || return 1" + chr(10) +
            "    fi" + chr(10) +
            "  fi" + chr(10) + "}")


def _meson_required(root):
    """Lowest meson version the root meson.build asks for in project(..., meson_version: '>=X') ('' = none)."""
    m = re.search(r"meson_version\s*:\s*['\"]([^'\"]*)['\"]", _read_bounded(root, "meson.build")[:400000])
    if not m:
        return ""
    lows = re.findall(r"(?<![<!=])>=?\s*([0-9]+(?:\.[0-9]+){0,2})", m.group(1))
    return max(lows, key=lambda v: [int(x) for x in v.split(".")]) if lows else ""


def _meson_install(req):
    """Build-command lines that make `meson` (>= req) resolve: nothing when the installed one is new enough (the grading run has no
    network and repeats this command), else pip (PIP_BREAK_SYSTEM_PACKAGES: pip >= 23.0.1 honours it, pip 22 on jammy ignores it; the
    apt meson 0.61.2 is not upgraded by a plain `pip install meson`).  pip as root installs to /usr/local/bin, ahead of /usr/bin."""
    spec = "meson>=" + req if req else "meson"
    cmp_ = ("python3 -c 'import re,sys;f=lambda s:([int(x) for x in re.findall(r\"[0-9]+\",s)]+[0,0,0])[:3];sys.exit(f(sys.argv[1])<f(sys.argv[2]))' "
            '"$MV" ' + (req or "0"))
    return ("MV=$(meson --version 2>/dev/null | head -n 1)" + chr(10) +
            'if [ -z "$MV" ] || ! ' + cmp_ + "; then" + chr(10) +
            '  PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install -q -U "' + spec + '" || PIP_BREAK_SYSTEM_PACKAGES=1 pip install -q -U "' + spec + '"' + chr(10) +
            "fi; hash -r" + chr(10))


def _meson_options(root):
    """[(name, type, choices)] of the root project's option() declarations (meson_options.txt, or meson.options from meson 1.1)."""
    text = _read_bounded(root, "meson_options.txt") or _read_bounded(root, "meson.options")
    text = re.sub(r"(?m)^[ \t]*#.*$", "", text[:400000])
    out, pos = [], 0
    for m in re.finditer(r"(?<![\w.])option\s*\(\s*(['\"])([^'\"]+)\1", text):
        if m.start() < pos:
            continue
        depth, i, q = 1, m.end(), ""
        while i < len(text) and depth:        # the call's body up to its closing parenthesis (descriptions may contain parentheses)
            c = text[i]
            if q:
                q = "" if c == q else q
            elif c in "'\"":
                q = c
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            i += 1
        pos = i
        body = text[m.end():i]
        t = re.search(r"\btype\s*:\s*['\"](\w+)['\"]", body)
        ch = re.search(r"\bchoices\s*:\s*\[([^\]]*)\]", body)
        out.append((m.group(2), t.group(1) if t else "string", re.findall(r"['\"]([^'\"]*)['\"]", ch.group(1)) if ch else []))
    return out


def _meson_reads_option_for_tests(root, name):
    """True when a meson.build that reads get_option('name') lives in a test directory or registers tests (test(), subdir('test...'))"""
    pat = re.compile(r"get_option\(\s*['\"]" + re.escape(name) + r"['\"]\s*\)")
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d not in CC_SKIP_DIRS and not d.startswith("."))
        if "meson.build" in fns:
            rel = os.path.relpath(os.path.join(dp, "meson.build"), root).replace(os.sep, "/")
            t = _read_bounded(root, rel)[:400000]
            if pat.search(t) and (re.search(r"(?i)(?:^|/)(?:tests?|testing|unit-?tests?)(?:/|$)", rel) or re.search(r"(?m)^\s*test\s*\(|subdir\(\s*['\"][^'\"]*test", t)):
                return True
    return False


def _meson_ci_flags(root, top=None):
    """{option: value} of the `-Dname=value` flags that the CI gives `meson setup` / `meson configure` / `meson build`, for options the root project declares, that
    are test switches or are read by a meson.build that registers tests, with a true value (boolean true, feature enabled, a combo choice the project offers)"""
    declared = {n: (t, ch) for n, t, ch in _meson_options(root)}
    out = {}
    for _n, text in _ci_files(root, top):
        for line in _ci_lines(text, "meson"):
            for m in re.finditer(r"(?<![\w-])-D\s?([A-Za-z0-9_.-]+)=(\"[^\"]*\"|'[^']*'|[^\s\"']+)", line):
                name, val = m.group(1), m.group(2).strip("\"'")
                if name not in declared or "$" in val or name in out:
                    continue
                typ, choices = declared[name]
                u = name.upper().replace("-", "_")
                if _NON_TEST.search(u) or _EXTERNAL_SUITE.search(u) or _NEGATED.search(u):
                    continue
                if not (_is_test_switch(name) or _meson_reads_option_for_tests(root, name)):
                    continue
                if (typ == "boolean" and val == "true") or (typ == "feature" and val == "enabled") or (typ == "combo" and val in choices and val.lower() not in _FLAG_FALSE):
                    out[name] = val
    return out


def _meson_option_flags(root, top=None):
    """-D flags for the meson setup: test switches on (boolean true / feature enabled), documentation, man pages and SELinux-policy switches
    off (boolean false / feature disabled / a combo that offers false, none, no, off or disabled), then the test flags of the project's CI
    (_meson_ci_flags).  Only options the root project declares."""
    flags = []
    for name, typ, choices in _meson_options(root):
        if not re.match(r"^[A-Za-z0-9_.-]+$", name):
            continue
        val = None
        if _is_test_switch(name):
            val = {"boolean": "true", "feature": "enabled"}.get(typ)
        elif _is_doc_switch(name):
            if typ == "boolean":
                val = "false"
            elif typ == "feature":
                val = "disabled"
            elif typ == "combo":
                val = next((c for c in ("false", "none", "no", "off", "disabled") if c in choices), None)
        if val:
            flags.append("-D%s=%s" % (name, val))
    have = {f[2:].split("=")[0] for f in flags}
    flags += ["-D%s=%s" % (n, v) for n, v in sorted(_meson_ci_flags(root, top).items()) if n not in have]
    return " ".join(flags)


# `meson test` writes no testlog.json for a project that defines no tests ("No tests defined."): create the empty one (-> ccjunit writes the empty
# report, as ctest's does) when the build directory is configured and its introspection lists no tests.  A failed or missing configure leaves no
# meson-info/intro-tests.json, so such a build still yields no report.
_MESON_EMPTY_LOG = ("if [ ! -f @B/meson-logs/testlog.json ] && python3 -c 'import json,sys;sys.exit(0 if json.load(open(sys.argv[1])) == [] else 1)' "
                    "@B/meson-info/intro-tests.json 2>/dev/null; then mkdir -p @B/meson-logs && : > @B/meson-logs/testlog.json; fi")


# DejaGnu leaves *.sum next to its *.log in the build tree; a stale one from an earlier run would be read as a result, so those go before `make check`.
# Only DejaGnu's own output goes: an untracked *.sum whose first lines say `Test run by <user> on <date>` as its first non-empty line (the header runtest writes).  A *.sum that /testbed's
# git tracks is a project file (a fixture, an expected output) and stays, and so does an untracked one without that header: a fixture that the test patch adds
# (it is not in git's index either) is not a result of ours.
_DEJAGNU_SUM_CLEAN = ("find . -name '*.sum' -exec sh -c 'P=$1; shift; for f; do git -C /testbed ls-files --error-unmatch -- \"$P${f#./}\" >/dev/null 2>&1 || "
                      "{ sed -n \"/./{p;q;}\" < \"$f\" | grep -qi \"^test run by \" && rm -f -- \"$f\"; }; done' sh @SUB {} +")


# A test patch that adds a test to an existing file changes no build file, but many projects generate their test lists at configure time from the sources
# (libarchive: DEFINE_TEST in the test .c files -> list.h, regenerated only when CMakeLists.txt is newer): the build files of every directory that holds a
# changed file are touched before the build, so the next configure / regeneration redoes those products.  Makefile.am only when automake is installed (a touched
# one makes `make` regenerate Makefile.in).  A clean tree (the before run) changes nothing.
# Makefile.am: the one that lists the changed file (it may sit in a parent directory: libarchive's is at the root), and only when the repository did not ship the
# Makefile.in beside it (a shipped one was made by the author's automake, which then wins over our touch: "version mismatch").  "Shipped" is read from
# SHIPPED_MAKEFILE_IN, written by the image build from /testbed before anything was generated -- not from git (the organizers' task template re-initialises git
# without -f, so a committed but ignored Makefile.in is untracked there) and not from the file system now (the image itself generated Makefile.in in the mirror).
# The directories of the changed files are listed once; the Makefile.am search uses shell builtins only.
SHIPPED_MAKEFILE_IN = "/opt/swemera/shipped-makefile-in.txt"
# It also sits in the build.sh of the make-based plans (their `env` prefix), which runs under `set -e`: every loop is closed with `|| true` and no loop body ends in
# a failing `[ ] && cmd`, so the last test of a loop can never end the script.
TOUCH_CHANGED = ("git -C /testbed status --porcelain -uall 2>/dev/null | sed 's/^...//; s/.* -> //; s/^\"//; s/\"$//' > /tmp/swemera-changed.txt || true; "
                 "sed 's|[^/]*$||; s|/$||; s|^$|.|' /tmp/swemera-changed.txt | sort -u | while IFS= read -r d; do "
                 "for b in CMakeLists.txt meson.build; do if [ -f \"/testbed/$d/$b\" ]; then touch \"/testbed/$d/$b\"; fi; done; done || true; "
                 "if command -v automake >/dev/null 2>&1 && [ -e " + SHIPPED_MAKEFILE_IN + " ]; then while IFS= read -r f; do dd=\"${f%/*}\"; if [ \"$dd\" = \"$f\" ]; then dd=.; fi; bn=\"${f##*/}\"; while :; do "
                 "if [ -f \"/testbed/$dd/Makefile.am\" ] && grep -qF -- \"$bn\" \"/testbed/$dd/Makefile.am\"; then "
                 "mi=\"$dd/Makefile.in\"; if [ \"$dd\" = . ]; then mi=Makefile.in; fi; grep -qxF -- \"$mi\" " + SHIPPED_MAKEFILE_IN + " || touch \"/testbed/$dd/Makefile.am\"; break; fi; "
                 "if [ \"$dd\" = . ]; then break; fi; case \"$dd\" in */*) dd=\"${dd%/*}\";; *) dd=.;; esac; done; done < /tmp/swemera-changed.txt || true; fi; true")


# Catch2 v3 headers (v2 has `catch2/catch.hpp` and four `catch2/catch_reporter_*.hpp`).  The base image's apt Catch2 is v2 (2.13.10, with a CMake config), so a
# project's `find_package(Catch2 QUIET)` (no version) before its FetchContent / CPM fallback finds that one and its v3 includes fail ("catch2/catch_*.hpp: No such file").
_CATCH2_V3_INCLUDE = re.compile(r"(?m)^[ 	]*#[ 	]*include[ 	]*[<\"]catch2/(?:catch_(?!reporter_(?:automake|sonarqube|tap|teamcity)\.hpp)\w+\.hpp|(?:matchers|generators|benchmark|reporters|interfaces|internal)/)")
_CATCH2_V3_TARGET = re.compile(r"Catch2::Catch2WithMain|(?i:find_package\s*\(\s*Catch2\s+3)")
_CATCH2_FETCH = re.compile(r"(?i)catchorg/Catch2|Catch2\.git")
CATCH2_SCAN_FILES = 4000   # [invented] source files read per project: a bound on the walk of an untrusted tree
CATCH2_SCAN_BYTES = 30000  # [invented] bytes read per source file (includes come first)


def _catch2_v3_flags(root):
    """` -DCMAKE_DISABLE_FIND_PACKAGE_Catch2=ON` when the project's sources use Catch2 v3 (v3 headers or the Catch2::Catch2WithMain target) and its CMake files can
    fetch Catch2 themselves (a catchorg/Catch2 repository URL: FetchContent, CPM, a wrapper macro): the system's v2 must not shadow the fetch.  "" otherwise (a
    v2 project, or a v3 one without a fetch fallback, where the flag would only turn a found package into a configure error)."""
    v3 = fetch = False
    seen = 0
    for d, dirs, names in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in CC_SKIP_DIRS)
        for n in sorted(names):
            is_cmake = n == "CMakeLists.txt" or n.endswith(".cmake")
            if not is_cmake and not n.lower().endswith((".cpp", ".cc", ".cxx", ".hpp", ".h", ".hh", ".hxx", ".inl")):
                continue
            seen += 1
            if seen > CATCH2_SCAN_FILES:
                return ""
            t = _read_bounded(root, os.path.relpath(os.path.join(d, n), root))[:CATCH2_SCAN_BYTES if not is_cmake else 400000]
            if is_cmake:
                fetch = fetch or bool(_CATCH2_FETCH.search(t))
                v3 = v3 or bool(_CATCH2_V3_TARGET.search(t))
            else:
                v3 = v3 or bool(_CATCH2_V3_INCLUDE.search(t))
        if v3 and fetch:
            return " -DCMAKE_DISABLE_FIND_PACKAGE_Catch2=ON"
    return ""


def _native(lang, root, files=None, cutoff=None, sub="", hint=None):
    if files:
        raise Unsupported(lang + ": no scoped mode")
    B = "/opt/swemera/build"  # out of tree: build products must not end up in the task snapshot
    src = shlex.quote("/testbed" + ("/" + sub if sub else ""))   # a project directory with a space or a metacharacter
    kind = _cc_kind(root)
    if kind is None:
        raise Unsupported(NO_CC_ROOT[lang])
    sfx = ("+vcpkg" if _has(root, "vcpkg.json") else "") + ("+conan" if _has(root, "conanfile.txt", "conanfile.py") else "")   # deps: ccdeps.manifest_packages
    env = cc_test_env() + chr(10) + CC_EXTRA_PATH + chr(10) + TOUCH_CHANGED + chr(10)
    junit = "python3 /opt/swemera/ccjunit.py " + JUNIT
    if kind == "cmake":
        top = root[:-(len(sub) + 1)] if sub else None
        flags = (" ".join("-D%s=ON" % n for n in _cmake_test_options(root, top)) +
                 "".join(" -D%s=OFF" % n for n in _cmake_doc_options(root) + _cmake_example_options(root, top) + _cmake_accelerator_options(root)))
        flags += _catch2_v3_flags(root)
        tc_flags, stubs = _cmake_toolchain(root)
        if _cmake_enable_testing_missing(root):
            tc_flags += " -DCMAKE_PROJECT_INCLUDE=" + ENABLE_TESTING
        # FETCHCONTENT_UPDATES_DISCONNECTED in the build command as well: it lands in the image's CMake cache, so the grading run's reconfigure
        # does not try to update (fetch) the populated dependencies; it does not block the first download
        mk = _cmake_needs_make(root, top)      # make syntax in the build files: the Make generator, strict (see _cmake_needs_make)
        args = "-S " + src + " -B " + B + (" -G \"Unix Makefiles\"" if mk else " -G Ninja") + " -DCMAKE_BUILD_TYPE=Debug " + NO_DEBUG_INFO_CMAKE + " " + flags + tc_flags + " -DFETCHCONTENT_UPDATES_DISCONNECTED=ON"
        # stubs: empty toolchain files at the relative paths the project assigns to CMAKE_TOOLCHAIN_FILE (idempotent, inside the build directory)
        stub = OPT_PAST + chr(10) + "".join("mkdir -p " + shlex.quote(B + "/" + posixpath.dirname(x)) + " && cp " + NULL_TOOLCHAIN + " " + shlex.quote(B + "/" + x) + chr(10) for x in stubs)
        # (a build whose failing targets are not needed by the tests -- every registered test command exists -- does not fail the image: cctestexes.py)
        build = stub + "sh /opt/swemera/cmake_conf.sh " + args + chr(10) + ninja_build_tolerant("cmake --build " + B + " -j2 -- -k 0", B, "ctest")
        # ctest keeps only 1 kB of a passing test's output by default (and 300 kB of a failed one) and cuts it, so ccjunit cannot use it.  A size of 0 means
        # no limit in the --test-output-size-* options and in CTEST_CUSTOM_MAXIMUM_*_TEST_OUTPUT_SIZE (verified with the 3.22.1 and 3.25.1 ctest of the base
        # images: a 6.3 MB passing test is kept whole with 0 and cut to the first N bytes + "The rest of the test output was removed since it exceeds the
        # threshold of N bytes." with N > 0).  --test-output-size-* exists in both; CTestCustom.cmake in the build directory (appended once, so it wins
        # over a project's own) does the same for an older ctest.
        ctest_custom = ("grep -qs '# swemera' " + B + "/CTestCustom.cmake || printf '# swemera\\nset(CTEST_CUSTOM_MAXIMUM_PASSED_TEST_OUTPUT_SIZE 0)\\n"
                        "set(CTEST_CUSTOM_MAXIMUM_FAILED_TEST_OUTPUT_SIZE 0)\\n' >> " + B + "/CTestCustom.cmake")
        test = (env + stub + "cmake " + args + " || true" + chr(10) +
                ninja_keep_going("cmake --build " + B + " -j2 -- -k 0", B) + chr(10) + "rm -f " + CTEST_JUNIT + chr(10) + ctest_custom + chr(10) +
                "SZ=$(ctest --help 2>/dev/null | grep -q -e '--test-output-size-passed' && echo '--test-output-size-passed 0 --test-output-size-failed 0')" + chr(10) +
                "unset CTEST_PARALLEL_LEVEL" + chr(10) +
                "(cd " + B + " && ctest --output-on-failure --timeout 300 --output-junit " + CTEST_JUNIT + " $SZ) || true" + chr(10) +
                junit + " --ctest " + CTEST_JUNIT + " --ctest-build " + B)
        if mk:
            return Plan(lang, BASE_IMAGES[lang], *_cmake_make_scripts(env, stub, args, B, ctest_custom, junit), "cmake-ctest+make" + sfx)
        return Plan(lang, BASE_IMAGES[lang], build, test, "cmake-ctest" + sfx)
    if kind == "meson":
        pre = _meson_install(_meson_required(root))
        mo = _meson_option_flags(root, root[:-(len(sub) + 1)] if sub else None)
        opts = " --buildtype=debug" + (" " + mo if mo else "")      # (buildtype debug = -O0, asserts kept; no -Ddebug=false: it flips get_option('debug') on current meson and does nothing on 0.61)
        conf = "meson setup " + B + " " + src + opts + " --reconfigure || meson setup " + B + " " + src + opts
        build = pre + conf + chr(10) + ninja_build_tolerant("meson compile -C " + B + " --ninja-args=-k0", B, "meson")
        test = (env + conf + " || true" + chr(10) + ninja_keep_going("meson compile -C " + B + " --ninja-args=-k0", B) + chr(10) + "rm -f " + B + "/meson-logs/testlog.json" + chr(10) +
                "meson test -C " + B + " --print-errorlogs --no-rebuild --num-processes 1 || true" + chr(10) +
                _MESON_EMPTY_LOG.replace("@B", B) + chr(10) +
                junit + " --meson " + B + "/meson-logs/testlog.json")
        return Plan(lang, BASE_IMAGES[lang], build, test, "meson" + sfx)
    if kind == "autotools":
        prep = _autotools_prep(root, sub, root[:-(len(sub) + 1)] if sub else None, hint)
        build = env + prep + chr(10) + "swemera_prep || exit 1" + chr(10) + MAKE_BUILD     # (env: the default target may run tests, dialog)
        # a failed configure is tolerated (the tests then report what they can), a failed mirror sync / cd (status 2) is not: make and the
        # `find -delete` below would run inside /testbed
        test = (env + prep + chr(10) + "swemera_prep || [ $? -ne 2 ] || exit 1" + chr(10) + make_keep_going() + chr(10) +
                "find . \\( -name '*.trs' -o -name test-suite.log \\) -delete" + chr(10) + ("SUMP=" + shlex.quote(sub + "/" if sub else "") + "; if [ -f ../configure ] && [ ! -f ./configure ]; then SUMP=${SUMP}build/; fi" + chr(10) +
                                                                                   _DEJAGNU_SUM_CLEAN.replace("@SUB", '"$SUMP"')) + chr(10) + "rm -f " + MAKE_LOG + chr(10) +
                "T=check; make -pq 2>/dev/null | grep -q '^check:' || T=test" + chr(10) +
                "make -k $T > " + MAKE_LOG + " 2>&1 || true" + chr(10) + "tail -n 40 " + MAKE_LOG + chr(10) +
                junit + " --automake " + shlex.quote(CC_MIRROR + ("/" + sub if sub else "")) + " --log " + MAKE_LOG)
        return Plan(lang, BASE_IMAGES[lang], build, test, "autotools" + sfx)
    if kind == "make":
        target = _make_target(root)
        sync = "python3 /opt/swemera/ccsync.py /testbed " + CC_MIRROR + " || exit 1" + chr(10) + "cd " + CC_MIRROR + ("/" + shlex.quote(sub) if sub else "") + " || exit 1"
        build = env + sync + chr(10) + MAKE_BUILD
        test = (env + sync + chr(10) + make_keep_going() + chr(10) + "rm -f " + MAKE_LOG + chr(10) +
                "make -k " + target + " > " + MAKE_LOG + " 2>&1 || true" + chr(10) + "tail -n 40 " + MAKE_LOG + chr(10) +
                junit + " --log " + MAKE_LOG)
        return Plan(lang, BASE_IMAGES[lang], build, test, "make" + sfx)
    # a Python package with C/C++ extensions: the Python adapter's commands on the C/C++ image (python3, system-wide installs)
    return _cc_pyext(lang, root, cutoff, sub, sfx)


# ---- tests that need a server, run the way the repository's CI runs them (2026-11-10, ccdiag A2: timescaledb-7271, cloudberry-866, tairstring-17)
#
# PostgreSQL extensions and forks: the regression tests are pg_regress runs that need a PostgreSQL server (or build their own temporary instance, which
# PostgreSQL refuses to start as root).  Redis modules: the tests are Tcl files of the Redis test framework, which only the redis source tree ships.
# Both routes keep the repository's normal build and add the server side to it; the results are read from two files that the test command writes (the
# contract with ccjunit.py, `--pg-regress FILE` and `--redis FILE`):
#   /testbed/.swemera/pg_regress.out    stdout of the regression run: pg_regress's `ok N - name`, `not ok N - name` and `test name ... ok|FAILED` lines
#   /testbed/.swemera/regression.diffs  regression.diffs of the run (when there is one)
#   /testbed/.swemera/redis_tests.out   stdout of `./runtest --clients 1` (one run per .tcl file, each file copied to unit/swemera/<its path in the repository>.tcl
#                                       of the redis checkout, so the `Testing <unit>` lines give ids redis::unit/swemera/<path>::<name>)
SWEMERA_OUT_DIR = "/testbed/.swemera"
PG_OUT = SWEMERA_OUT_DIR + "/pg_regress.out"
PG_DIFFS = SWEMERA_OUT_DIR + "/regression.diffs"
REDIS_OUT = SWEMERA_OUT_DIR + "/redis_tests.out"
PG_USER = "swemera-pg"
PG_APT = ("postgresql", "postgresql-server-dev-all")     # the distro's PostgreSQL (jammy 14, bookworm 15) and its server headers / pgxs
REDIS_APT = ("tcl", "tclx8.4")      # (`tclx` does not exist on jammy or bookworm; the redis 5 / 6 test helpers load Tclx)
REDIS_HOME = "/opt/swemera/redis"
REDIS_LIB = "/opt/swemera/lib"
_PGXS_REGRESS = re.compile(r"(?m)^[ \t]*(?:REGRESS|REGRESS_OPTS)[ \t]*[:+?]?=")
_PG_CI_TARGET = re.compile(r"(?m)\b(?:make|ninja|cmake --build)\b[^\n]*?\b(installcheck(?:-[\w-]+)?|regresscheck(?:-[\w-]+)?|check)\b")


_PG_AT_TARGET = re.compile(r"(?m)^(check|installcheck|regress_check|regresscheck)[ \t]*:(?![=:])")


def _pgxs_autotools_targets(root):
    """The check targets (check, installcheck, regress_check, regresscheck) that the Makefile.in of an autotools project defines when that Makefile includes
    $(PGXS) (a PostgreSQL extension that configure generates its Makefile for: pgactive); [] for any other project.  `make` never reads a Makefile.in,
    which is why _make_files does not see it."""
    if not (_autotools(root) and _has(root, "Makefile.in")):
        return []
    t = _read_bounded(root, "Makefile.in")[:400000]
    if not re.search(r"(?m)^[ \t]*-?include[ \t]+\$\((?:PGXS|pgxs)\)", t):
        return []
    return sorted({m.group(1) for m in _PG_AT_TARGET.finditer(t)})


def _pg_route(root):
    """'pgxs' | 'fork' | 'pgxs-at' | 'cmake' | None: a PostgreSQL extension built with PGXS (a makefile that includes $(PGXS) and sets REGRESS), a PostgreSQL fork
    (autotools with src/test/regress/pg_regress.c), an autotools-configured PGXS extension with its own check target, or a CMake extension whose build
    files run pg_regress."""
    if any("PGXS" in t and _PGXS_REGRESS.search(t) for t in _make_files(root)[1]):
        return "pgxs"
    if _autotools(root) and _has(root, "src/test/regress/pg_regress.c"):
        return "fork"
    if _pgxs_autotools_targets(root):
        return "pgxs-at"
    if _has(root, "CMakeLists.txt"):
        for rel, _lvl in _cmake_reach(root):
            t = _cmake_text(root, rel)
            if re.search(r"(?i)\bpg_regress\b", t) and re.search(r"(?i)pg_config|postgres", t):
                return "cmake"
    return None


def _pg_lines(server):
    """POSIX sh lines: a non-root user, and (server) an initdb'ed cluster started on a unix socket; `as_pg CMD...` runs CMD as that user."""
    out = ["PGU=" + PG_USER, "id $PGU >/dev/null 2>&1 || useradd -m -s /bin/sh $PGU", "mkdir -p " + SWEMERA_OUT_DIR]
    if server:
        out += ['PGBIN=$(pg_config --bindir)',
                'as_pg() { runuser -u $PGU -- env "PATH=$PGBIN:$PATH" "$@"; }',
                "PGD=/tmp/swemera-pg; as_pg pg_ctl -D $PGD/data -m immediate stop >/dev/null 2>&1; rm -rf $PGD; mkdir -p $PGD/sock; chown -R $PGU $PGD",
                "as_pg initdb -D $PGD/data -A trust -U postgres > $PGD/initdb.log 2>&1 || cat $PGD/initdb.log",       # (a `postgres` superuser: harnesses connect as it)
                "(cd /tmp && as_pg pg_ctl -D $PGD/data -o \"-k $PGD/sock -c listen_addresses=localhost\" -l $PGD/server.log -w start) || cat $PGD/server.log",
                "export PGHOST=$PGD/sock PGUSER=postgres"]       # (unix socket for pg_regress, TCP on localhost:5432 for harnesses that connect that way)
    else:
        out.append('as_pg() { runuser -u $PGU -- "$@"; }')
    return out


# What the test output shows when a PostgreSQL test run failed (pg_regress "initdb failed" says nothing about why: the reason is in the log of the initdb it ran, in
# <testdir>/log/initdb.log or tmp_check/log/initdb.log).  Only after a run whose output mentions a failure; at most 6 files, the last 3000 bytes of each.
def _pg_diag(where):
    return ("if grep -qE 'initdb failed|initdb: error|FAILED|not ok|Bail out|Bailout|Error [0-9]|Failed test' " + PG_OUT + " 2>/dev/null; then (cd " + where + " && find . -name .git -prune -o -type f \\( -name initdb.log -o -name regression.diffs -o -name postmaster.log \\) -print 2>/dev/null | "
            "head -n 6 | while IFS= read -r f; do echo \"=== $f\"; tail -c 3000 \"$f\"; echo; done) || true; fi")  # [invented] 6 files / 3000 bytes


def _pg_stop():
    return "as_pg pg_ctl -D $PGD/data -m fast stop >/dev/null 2>&1 || true"


def _pg_ci_target(root, top, defined):
    """The make target the CI runs for the regression tests (installcheck, regresscheck, check); one the build files define when `defined` is given."""
    hits = [m.group(1) for _n, t in _ci_files(root, top) for m in _PG_CI_TARGET.finditer(t) if defined is None or m.group(1) in defined]
    for want in ("installcheck", "regresscheck", "check"):      # (a job that runs one test, `make regresscheck TESTS=telemetry`, is not the suite)
        if want in hits:
            return want
    if hits:
        return hits[0]
    if defined:
        return next((x for x in ("installcheck", "regresscheck", "check") if x in defined), "installcheck")
    return "installcheck"


def _splice_junit(test, extra_lines, flag):
    """`test` with `extra_lines` before its last line (the ccjunit.py call), which gets `flag` appended"""
    lines = test.split(chr(10))
    assert lines[-1].startswith("python3 /opt/swemera/ccjunit.py "), lines[-1]
    return chr(10).join(lines[:-1] + extra_lines + [lines[-1] + flag])


def _pg_plan(lang, root, sub, route, plan, top):
    junit = "python3 /opt/swemera/ccjunit.py " + JUNIT
    env = cc_test_env() + chr(10)
    flag = " --pg-regress " + PG_OUT
    if route == "pgxs":
        d = CC_MIRROR + ("/" + shlex.quote(sub) if sub else "")
        sync = "python3 /opt/swemera/ccsync.py /testbed " + CC_MIRROR + " || exit 1" + chr(10) + "cd " + d + " || exit 1"
        # USE_PGXS=1: a contrib-style Makefile (percona pg_tde, orioledb) wraps its PGXS include in `ifdef USE_PGXS ... else include ../../src/Makefile.global ... endif`; a plain
        # make would take the in-tree branch, which does not exist in an extension checkout.  Exported before the first make of the build and of the test (runuser keeps the
        # environment, so `as_pg make installcheck` sees it too); a Makefile that never tests the variable is unaffected.
        build = sync + chr(10) + "export USE_PGXS=1" + chr(10) + "make -j2 -k || make -j1" + chr(10) + "make install || true"
        run = (_pg_lines(True) + ["chown -R $PGU .", "rm -f " + PG_OUT + " " + PG_DIFFS,
               "as_pg make -k installcheck > " + PG_OUT + " 2>&1 || true", "tail -n 40 " + PG_OUT, _pg_diag("."),
               "[ -f regression.diffs ] && cp regression.diffs " + PG_DIFFS + " || true", _pg_stop()])
        test = env + sync + chr(10) + "export USE_PGXS=1" + chr(10) + make_keep_going() + chr(10) + "make install || true" + chr(10) + chr(10).join(run) + chr(10) + junit + flag
        return Plan(lang, BASE_IMAGES[lang], build, test, "pgxs", plan.notes if plan else [], apt=PG_APT)
    if route == "fork":
        prep = _autotools_prep(root, sub)
        build = prep + chr(10) + "swemera_prep || exit 1" + chr(10) + "make -j2 -k || make -j1"
        run = (_pg_lines(False) + ["chown -R $PGU .", "rm -f " + PG_OUT + " " + PG_DIFFS,
               "as_pg make -k -C src/test/regress check > " + PG_OUT + " 2>&1 || true", "tail -n 40 " + PG_OUT, _pg_diag("."),
               "[ -f src/test/regress/regression.diffs ] && cp src/test/regress/regression.diffs " + PG_DIFFS + " || true"])
        test = (env + prep + chr(10) + "swemera_prep || [ $? -ne 2 ] || exit 1" + chr(10) + make_keep_going() + chr(10) + chr(10).join(run) + chr(10) + junit + flag)
        return Plan(lang, BASE_IMAGES[lang], build, test, "autotools-pg", plan.notes, apt=plan.apt, cmake=plan.cmake, cc=plan.cc)
    if route == "pgxs-at":
        # an autotools-configured extension (configure writes its Makefile, which includes PGXS) with its own check target: its check builds, `make install`s into the PostgreSQL
        # directories (the distro's: root-owned) and then starts temporary instances, which PostgreSQL refuses as root.  So the image installs once as root, the install
        # directories are opened for writing, and the check runs as the non-root user (its `install` prerequisite then rewrites the same files).
        targets = _pgxs_autotools_targets(root)
        want = next(x for x in ("check", "regress_check", "regresscheck", "installcheck") if x in targets)
        prep = _autotools_prep(root, sub)
        build = prep + chr(10) + "swemera_prep || exit 1" + chr(10) + MAKE_BUILD + chr(10) + "make install || true"
        run = (_pg_lines(False) + ["chmod -R a+rwX \"$(pg_config --pkglibdir)\" \"$(pg_config --sharedir)\" 2>/dev/null || true", "chown -R $PGU .", "rm -f " + PG_OUT + " " + PG_DIFFS,
               "as_pg make -k " + want + " > " + PG_OUT + " 2>&1 || true", "tail -n 40 " + PG_OUT, _pg_diag("."),
               "find . -name regression.diffs -exec cat {} + > " + PG_DIFFS + " 2>/dev/null || true"])
        test = (env + prep + chr(10) + "swemera_prep || [ $? -ne 2 ] || exit 1" + chr(10) + make_keep_going() + chr(10) + "make install || true" + chr(10) + chr(10).join(run) + chr(10) + junit + flag)
        return Plan(lang, BASE_IMAGES[lang], build, test, "autotools-pg", plan.notes, apt=tuple(plan.apt) + PG_APT, cmake=plan.cmake, cc=plan.cc)
    # route == "cmake": the repository's CMake build, then install into the PostgreSQL directories, then its own regression target as the CI runs it
    B = "/opt/swemera/build"
    defined = {m.group(1) for rel, _l in _cmake_reach(root, top) for m in re.finditer(r"(?is)\badd_custom_target\s*\(\s*([A-Za-z0-9_.-]+)", _cmake_text(root, rel))}
    target = _pg_ci_target(root, top, defined or None)
    via_ctest = not defined and any(re.search(r"(?i)regress", m.group(1)) for rel, _l in _cmake_reach(root, top) for m in _ADD_TEST_CMD.finditer(_cmake_text(root, rel)))
    cmd = "ctest -R regress --output-on-failure" if via_ctest else "cmake --build . --target " + target
    install = "cmake --install " + B + " || true"
    run = (["cmake --install " + B + " || true"] + _pg_lines(True) + ["chown -R $PGU " + B, "rm -f " + PG_OUT + " " + PG_DIFFS,
           "(cd " + B + " && as_pg " + cmd + " > " + PG_OUT + " 2>&1) || true", "tail -n 40 " + PG_OUT, _pg_diag(B),
           "find " + B + " -name regression.diffs -exec cat {} + > " + PG_DIFFS + " 2>/dev/null || true", _pg_stop()])
    return replace(plan, build=plan.build + chr(10) + install, test=_splice_junit(plan.test, run, flag), variant=plan.variant + "+pg", apt=tuple(plan.apt) + PG_APT)


def _redis_tcl_files(root):
    """Tcl test files of a Redis module (start_server + loading a module) that the Redis test framework would run; none for a redis source tree itself
    (it has its own tests/test_helper.tcl)."""
    if _has(root, "tests/test_helper.tcl") or _has(root, "test/test_helper.tcl"):
        return []
    out = []
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d not in CC_SKIP_DIRS and not d.startswith("."))
        for f in sorted(fns):
            if f.endswith(".tcl"):
                t = _read_bounded(root, os.path.relpath(os.path.join(dp, f), root).replace(os.sep, "/"))[:400000]
                if "start_server" in t and re.search(r"module load|loadmodule", t):
                    out.append(os.path.relpath(os.path.join(dp, f), root).replace(os.sep, "/"))
    return out


def _redis_ci_ref(root, top):
    """The redis release branch / tag the CI clones for its tests (the highest numeric `git checkout X.Y` after a redis clone), '' = none named"""
    refs = []
    for _n, t in _ci_files(root, top):
        for m in re.finditer(r"git clone[^\n]*redis[^\n]*\n(?:[^\n]*\n){0,3}?[^\n]*git checkout\s+(\d+(?:\.\d+)*)\b", t):
            refs.append(m.group(1))
    return max(refs, key=lambda r: tuple(int(x) for x in r.split("."))) if refs else ""


def _redis_ci_timeout(root, top):
    """the `--timeout N` the CI gives `./runtest` ('' = it gives none: the framework's own default)"""
    for _n, t in _ci_files(root, top):
        m = re.search(r"runtest[^\n]*?--timeout[ =](\d+)", t)
        if m:
            return m.group(1)
    return ""


def _redis_clone(ref, merged_at):
    """Shell that builds the redis checkout the module tests run in.  The commit is a function of the candidate: the last commit of `ref` (the release
    branch / tag the CI clones, else the default branch) on or before the PR's mergedAt (`git rev-list -1 --before`), so a rebuild of the image fetches
    exactly the same source (history is append-only).  The commit is also written to /opt/swemera/redis.commit.  Without a mergedAt the tip is taken."""
    R = REDIS_HOME
    rev = ("$(git rev-parse --verify -q origin/" + ref + " || echo " + ref + ")") if ref else "origin/HEAD"
    pick = "git rev-list -1 --before=" + shlex.quote(merged_at) + " " + rev if merged_at else "git rev-parse " + rev
    return ("[ -x " + R + "/src/redis-server ] || { rm -rf " + R + "; git clone -q --filter=blob:none --no-checkout https://github.com/redis/redis " + R +
            " && (cd " + R + " && C=$(" + pick + ") && [ -n \"$C\" ] && git checkout -q $C && echo $C > /opt/swemera/redis.commit) && make -C " + R + " -j2 BUILD_TLS=no MALLOC=libc; }")


def _redis_plan(lang, root, plan, top, merged_at=None):
    ref = _redis_ci_ref(root, top)
    R = REDIS_HOME
    clone = _redis_clone(ref, merged_at)
    tmo = _redis_ci_timeout(root, top)
    run = ["mkdir -p " + REDIS_LIB + " " + SWEMERA_OUT_DIR, "rm -f " + REDIS_OUT, ": > " + REDIS_OUT,
           "find /testbed /opt/swemera/build " + CC_MIRROR + " -name '*.so' -not -path '*/.git/*' 2>/dev/null | while read f; do ln -sf \"$f\" " + REDIS_LIB + "/$(basename \"$f\"); done",
           # the files detection selects: no vendored / build directories, a start_server that loads a module
           "for t in $(grep -rl start_server /testbed --include='*.tcl' --exclude-dir='.*' " + " ".join("--exclude-dir=" + d for d in CC_SKIP_DIRS if not d.startswith(".")) +
           " 2>/dev/null | xargs -r grep -lE 'module load|loadmodule' | sort); do",
           "  n=unit/swemera/${t#/testbed/}; n=${n%.tcl}; mkdir -p " + R + "/tests/$(dirname $n)",
           "  sed -e \"s#your_path#" + REDIS_LIB + "#g\" $t > " + R + "/tests/$n.tcl",
           # --clients 1: the framework names a failing test's unit only in its [err] line; with parallel clients the other lines would get the wrong unit
           "  (cd " + R + " && ./runtest --single $n --clients 1" + (" --timeout " + tmo if tmo else "") + " >> " + REDIS_OUT + " 2>&1) || true",
           "done", "tail -n 40 " + REDIS_OUT]
    return replace(plan, build=plan.build + chr(10) + clone, test=_splice_junit(plan.test, [clone] + run, " --redis-tests " + REDIS_OUT),
                   variant=plan.variant + "+redis", apt=tuple(plan.apt) + REDIS_APT)


# ---- packages the project's CI installs (heimdal: libdb-dev ...; dialog: frotz; astroterm)
_APT_INSTALL = re.compile(r"\bapt(?:-get)?\b((?:\s+-\S+)*)\s+install\b(.*)")
_APT_SKIP = re.compile(r"^(?:gcc|g\+\+|clang|llvm|lld|cmake|ninja-build|meson|ccache|sudo|git|python3-pip|build-essential)(?:-[\d.]+)?$|^(?:gcc|g\+\+|clang|llvm|libclang)-[\d.]+|"
                       r"^(?:lcov|gcovr|valgrind|cppcheck|doxygen|graphviz|shellcheck|clang-format|clang-tidy|clang-tools|iwyu|sphinx\S*|python3-sphinx\S*)$|-docs?$")


def _ci_apt_packages(root, top=None):
    """Package names of the `apt-get install` / `apt install` lines of the project's CI, minus compilers and build tools (the plan chooses those), coverage / lint /
    documentation tools (they would switch such suites on) and anything with a variable, an architecture suffix or an option form."""
    out = []
    for _n, t in _ci_files(root, top):
        for line in _ci_lines(t, "install"):
            m = _APT_INSTALL.search(re.sub(r"\$\{\{[^}$]*\}\}", "$X", line))
            if not m:
                continue
            for tok in re.split(r"\s*(?:&&|\|\||;|\|)\s*", m.group(2))[0].split():
                if re.match(r"^[a-z0-9][a-z0-9+.-]*$", tok) and not _APT_SKIP.search(tok) and not _NON_TEST.search(tok.upper().replace("-", "_")) and tok not in out:
                    out.append(tok)
    return out


def _apt_index(lang):
    """ccdeps' package index of the language's base image (read-only), None when it is not available here"""
    try:
        import ccdeps
        return ccdeps.get_index(lang)
    except Exception:  # noqa: BLE001  (no ccdeps / no index files: then no CI package is added)
        return None


def _finish(plan, lang, root, top):
    """Plan-wide additions for C/C++: the CI's apt packages that exist in the base image's index and are not installed (ccdeps' index; none without it), and the
    -Wno-error compiler wrappers for a project that asks for -Werror (same in the build and the test command)."""
    ci = _ci_apt_packages(root, top)
    if ci:
        ix = _apt_index(lang)
        if ix is not None:
            new = sorted(p for p in ci if ix.has_pkg(p) and p not in ix.installed and p not in plan.apt)
            if new:
                plan = replace(plan, apt=tuple(plan.apt) + tuple(new))
    if _uses_werror(root):
        plan = replace(plan, build=WERROR_ENV + chr(10) + plan.build, test=WERROR_ENV + chr(10) + plan.test)
    return plan


def _server_tests(lang, root, files, cutoff, sub, hint=None):
    """The C/C++ plan of `root` (see _server_tests_plan) with the plan-wide additions of _finish"""
    plan = _server_tests_plan(lang, root, files, cutoff, sub, hint)
    return plan if files else _finish(plan, lang, root, root[:-(len(sub) + 1)] if sub else None)


def _server_tests_plan(lang, root, files, cutoff, sub, hint=None):
    """The C/C++ plan of `root`, with the server side of the tests when the repository needs one (see the comment above PG_OUT)."""
    top = root[:-(len(sub) + 1)] if sub else None
    route = _pg_route(root)
    tcl = [] if route else _redis_tcl_files(root)
    try:
        plan = _native(lang, root, files, cutoff, sub, hint)
    except Unsupported:
        if route == "pgxs" and not files:
            return _pg_plan(lang, root, sub, route, None, top)
        raise
    if files:
        return plan
    if route == "pgxs":
        return _pg_plan(lang, root, sub, route, plan, top)
    if route in ("fork", "cmake", "pgxs-at") and plan.variant.split("+")[0] in ("autotools", "cmake-ctest"):
        return _pg_plan(lang, root, sub, route, plan, top)
    if tcl and plan.variant.split("+")[0] in ("cmake-ctest", "meson", "autotools", "make"):
        return _redis_plan(lang, root, plan, top, cutoff)
    return plan


# Test-patch files that are data next to Python tests (fixtures, expected outputs, images, stubs).  Anything else that is not .py (C/C++
# sources and headers, CMakeLists.txt, Makefile, shell scripts, other languages, files without extension) keeps the C/C++ route.
PYTEST_DATA_EXT = frozenset(".json .jsonl .txt .csv .tsv .npy .npz .yaml .yml .md .rst .xml .toml .cfg .ini .pyi .pkl .pickle .h5 .hdf5 .parquet "
                            ".feather .arrow .png .jpg .jpeg .gif .bmp .tif .tiff .wav .bin .dat .gz .bz2 .xz .zip .tar .npy .mat .pgm .ppm .obj .ply .stl .log".split())


# Extensions of source / build / script files: under a tests directory they keep the C/C++ route (a test patch with a .c next to a .py).  Any other extension
# there (a `.dot` result, `.svg`, `.vtk`, `.mesh`, ...) is data next to the Python tests.  [invented] the list: the C/C++ family, other languages' sources and build scripts,
# the Python / Bazel files (.pyw .bazel .bzl) and the C/C++ harness inputs (last line)
PYTEST_SOURCE_EXT = frozenset(".c .cc .cpp .cxx .c++ .h .hh .hpp .hxx .h++ .inc .inl .ipp .tpp .cu .cuh .cl .m .mm .s .asm .f .f90 .f95 .for .rs .go .java .js .mjs .ts .sh .bash "
                              ".zsh .cmake .mk .in .build .bat .cmd .ps1 .pl .pm .rb .lua .php .cs .swift .kt .scala .pyx .pxd .pxi .i .y .l .ac .am .m4 .gradle .make "
                              ".pyw .bazel .bzl "
                              # test-harness inputs of C/C++ projects (pg_regress .sql/.out, LLVM lit .mlir/.ll/.td, DejaGnu .exp, Tcl / TAP .tcl/.test/.t): tests of the C route, no pytest data
                              ".sql .out .mlir .ll .td .exp .test .tcl .t".split())
PYTEST_TEST_DIR = re.compile(r"(?i)^(?:tests?|testing|testdata|test[-_]data|testsuite|fixtures?|data)$")   # [invented] directory names


def _is_pytest_data(p):
    """A test-patch file next to Python tests that is data: a PYTEST_DATA_EXT extension anywhere, or (under a tests directory) any extension that is no source
    / build file (PYTEST_SOURCE_EXT).  CMakeLists.txt is never data."""
    ext = posixpath.splitext(p)[1].lower()
    if posixpath.basename(p) == "CMakeLists.txt":
        return False
    if ext in PYTEST_DATA_EXT:
        return True
    return bool(ext) and ext not in PYTEST_SOURCE_EXT and any(PYTEST_TEST_DIR.match(c) for c in p.split("/")[:-1])


def _is_py_package(d):
    """The directory `d` can be built as a Python package: a setup.py, a pyproject.toml with a [build-system] or [project] table (one with only [tool.*]
    tables configures black / pytest / ruff and builds nothing), or a setup.cfg with [metadata] or [options]."""
    return (os.path.isfile(os.path.join(d, "setup.py")) or
            bool(re.search(r"(?m)^[ \t]*\[(?:build-system|project)(?:\]|\.)", _read_bounded(d, "pyproject.toml"))) or
            bool(re.search(r"(?m)^[ \t]*\[(?:metadata|options)(?:\]|\.)", _read_bounded(d, "setup.cfg"))))


def _cc_pytest_package(root, paths):
    """Directory (relative to root, '' = the root) of the Python package that a C/C++ PR's tests belong to, or None.

    Applies when the test patch changes Python tests only (at least one .py; every other file is data, PYTEST_DATA_EXT) and the nearest ancestor
    directory of a .py test file, up to the root, is a Python package (_is_py_package: setup.py, pyproject.toml with [build-system] / [project], setup.cfg with [metadata] / [options]): bindings (pybind11, nanobind, cython,
    scikit-build-core, meson-python) tested by pytest.  ctest/meson/make never run such tests, so the CMake route ends in "no fail_to_pass".
    With several packages the shallowest wins.  None for a C/C++ (or mixed, or build-file) test patch: the C/C++ route stays."""
    paths = [p for p in (paths or []) if p and p != "/dev/null"]
    py = [p for p in paths if p.endswith(".py")]
    if not py or any(not p.endswith(".py") and not _is_pytest_data(p) for p in paths):
        return None
    found = []
    for f in py:
        d = posixpath.dirname(f)
        while True:
            if not any(x in CC_SKIP_DIRS for x in d.split("/")) and _is_py_package(os.path.join(root, d) if d else root):
                found.append(d)
                break
            if not d:
                break
            d = posixpath.dirname(d)
    if not found or _cmake_registers_pytest(root):       # (the project's own ctest runs the pytest tests: the native route builds the project they test)
        return None
    return min(found, key=lambda d: (d.count("/") + 1 if d else 0, d))


def _py_backend(root):
    m = re.search(r"(?m)^\s*build-backend\s*=\s*['\"]([^'\"]+)['\"]", _read_bounded(root, "pyproject.toml")[:400000])
    return m.group(1) if m else ""


PYBUILD = "/opt/swemera/pybuild"   # out-of-tree build directory of a scikit-build-core / meson-python package (persists between build and grading runs)
_BUILDREQS_PY = r"""import importlib, os, re, sys
mode = sys.argv[1] if len(sys.argv) > 1 else "static"
t = None
try:
    t = open("pyproject.toml", "rb").read().decode("utf-8", "replace")
except OSError:
    pass
reqs, bs, be, bp = [], False, "", []
if t is not None:
    try:
        try:
            import tomllib as T
        except ImportError:
            import tomli as T
        b = T.loads(t).get("build-system")
        bs = b is not None
        reqs = list((b or {}).get("requires", []))
        be, bp = (b or {}).get("build-backend", ""), list((b or {}).get("backend-path", []))
    except Exception:
        m = re.search(r"(?s)^\[build-system\].*?^requires\s*=\s*\[(.*?)\]", t, re.M)
        bs = "[build-system]" in t
        reqs = re.findall(r"['\"]([^'\"]+)['\"]", m.group(1)) if m else []
        m = re.search(r"(?m)^build-backend\s*=\s*['\"]([^'\"]+)['\"]", t)
        be = m.group(1) if m else ""
if mode == "static":
    if not bs:
        reqs += ["setuptools", "wheel"]
else:
    # requirements the backend adds at run time (scikit-build-core: pyproject-metadata, cmake, ninja; setuptools: wheel); the static ones are installed
    reqs = []
    try:
        sys.path[:0] = [os.path.abspath(p) for p in bp]
        o = importlib.import_module(be.partition(":")[0] or "setuptools.build_meta")
        for part in filter(None, be.partition(":")[2].split(".")):
            o = getattr(o, part)
        for h in ("get_requires_for_build_wheel", "get_requires_for_build_editable"):
            try:
                reqs += list(getattr(o, h)({}))
            except Exception:
                pass
    except Exception:
        pass
print(chr(10).join(dict.fromkeys(reqs)))"""


def _pyext_build(build, root):
    """The Python adapter's build steps, made rebuildable offline.  The grading run repeats the build command without network after the fix is
    applied, and the extension must be rebuilt from the patched sources: (1) the project's [build-system] requires (and setuptools/wheel for
    a legacy setup.py) are installed system-wide, so (2) the project's own editable installs run with --no-build-isolation (fallback: with
    isolation) and need no download once everything is installed; (3) scikit-build-core and meson-python build in PYBUILD, outside /testbed
    (setuptools builds in-tree: git clean between steps deletes that output, the next build recreates it)."""
    backend = _py_backend(root)
    cs = ""
    env = ""
    if backend.startswith("scikit_build_core"):
        env = "SKBUILD_BUILD_DIR=" + PYBUILD + " "
    elif backend.startswith("mesonpy"):
        cs = chr(10) + '  case "$($PIP --help 2>&1)" in *config-setting*) PYE="$PYE -Cbuild-dir=' + PYBUILD + '";; esac'
    nl = chr(10)
    head = ("swemera_buildreqs() {" + nl + "  mkdir -p " + PYBUILD + nl + "  cat > /opt/swemera/pybuild-reqs.py <<'PYEOF'" + nl + _BUILDREQS_PY + nl + "PYEOF" + nl +
            "  for m in static dynamic; do" + nl +
            "    python3 /opt/swemera/pybuild-reqs.py $m > /opt/swemera/pybuild-reqs.txt 2>/dev/null || true" + nl +
            "    if [ -s /opt/swemera/pybuild-reqs.txt ]; then $PIP -r /opt/swemera/pybuild-reqs.txt || { if [ $m = static ]; then return 1; fi; }; fi" + nl +
            "  done" + nl + "}" + nl +
            "pipe_e() {" + nl + '  PYE="--no-build-isolation"' + cs + nl + "  " + env + '$PIP $PYE "$@" || ' + env + '$PIP "$@"' + nl + "}" + nl)
    out = build.replace("  $PIP pytest || return 1" + nl, "  $PIP pytest || return 1" + nl + "  swemera_buildreqs || return 1" + nl, 1).replace("$PIP -e ", "pipe_e -e ")
    return head + out


def _cc_pyext(lang, root, cutoff, sub, sfx=""):
    """Plan for a Python package (rooted at `root`, directory `sub` of the repository) on the C/C++ image: the Python adapter's pytest run
    with the extension built by the package's own backend."""
    py = _python(root, None, cutoff)
    brk = "export PIP_BREAK_SYSTEM_PACKAGES=1 UV_BREAK_SYSTEM_PACKAGES=1" + chr(10)
    cd = "cd /testbed/" + shlex.quote(sub) + chr(10) if sub else ""
    env = cc_test_env() + chr(10)
    return Plan(lang, BASE_IMAGES[lang], cd + brk + _pyext_build(py.build, root), cd + env + brk + py.test.replace("python -m pytest", "python3 -m pytest"),
                py.variant + "+cext" + sfx)


# ------------------------------------------------------------------------------------------- c#
def _tfm_flag(tfms):
    """-f <tfm> for a multi-targeted test project that also targets .NET Framework (net48 cannot run on Linux); the highest
    modern netX.Y; DOTNET_ROLL_FORWARD=Major lets it run on the installed runtime."""
    if len(tfms) < 2:
        return ""
    modern = [t for t in tfms if re.fullmatch(r"net\d+\.\d+", t)]
    if not modern:
        return ""
    best = max(modern, key=lambda t: tuple(int(x) for x in t[3:].split(".")))
    return " -f " + best


# Linux file systems are case-sensitive but MSBuild only auto-imports Directory.Build.props/.targets/Directory.Packages.props
# by that exact spelling (Humanizer has src/Directory.build.props).
CS_CASEFIX = (r"""for f in $(find /testbed -not -path '*/.git/*' -type f \( -iname directory.build.props -o -iname directory.build.targets -o -iname directory.packages.props \) 2>/dev/null); do
  d=$(dirname "$f"); b=$(basename "$f")
  case $(echo "$b" | tr A-Z a-z) in directory.build.props) n=Directory.Build.props;; directory.build.targets) n=Directory.Build.targets;; *) n=Directory.Packages.props;; esac
  [ "$b" = "$n" ] || [ -e "$d/$n" ] || cp "$f" "$d/$n"
done""")


# NuGet audit advisories and TreatWarningsAsErrors turn today's known-vulnerability warnings into errors for old pinned packages;
# EnableWindowsTargeting lets Windows-targeting projects build (not run) on Linux.
CS_PROPS = " -p:NuGetAudit=false -p:TreatWarningsAsErrors=false -p:EnableWindowsTargeting=true"


def _csharp(root, files=None):
    projs = []
    tfms = {}
    for dp, dns, fns in os.walk(root):
        depth = 0 if dp == root else os.path.relpath(dp, root).count(os.sep) + 1
        dns[:] = [d for d in dns if d not in (".git", "node_modules", "bin", "obj", "packages") and depth < 5]
        for fn in fns:
            if fn.endswith(".csproj"):
                rel = os.path.relpath(os.path.join(dp, fn), root).replace(os.sep, "/")
                t = _read(root, rel)
                if re.search(r"Microsoft\.NET\.Test\.Sdk|xunit|NUnit|MSTest|<IsTestProject>\s*true", t):
                    if re.search(r"Microsoft\.Windows\.UI\.Xaml|uap10|TargetPlatformIdentifier>\s*UAP|<UseWPF>|<UseWindowsForms>|-windows|WindowsDesktop", t):
                        continue    # UWP/WPF/WinForms test projects cannot build on Linux
                    projs.append(rel)
                    tfm = {}
                    m = re.search(r"<TargetFrameworks?>([^<]+)<", t)
                    if m:
                        tfm[rel] = [x.strip() for x in m.group(1).split(";") if x.strip()]
                    tfms.update(tfm)
    if not projs:
        raise Unsupported("csharp: no test project")
    projs.sort()
    if files:
        sel = [p for p in projs if any(f.startswith(os.path.dirname(p) + "/") for f in files)]
        projs = sel or projs
    env = "export DOTNET_ROLL_FORWARD=Major DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1"
    build = (env + chr(10) + CS_CASEFIX + chr(10) + "ok=0" + chr(10) +
             "".join("dotnet build " + shlex.quote(p) + " -c Debug" + CS_PROPS + _tfm_flag(tfms.get(p, [])) + " && ok=1" + chr(10) for p in projs) +
             "[ $ok = 1 ] || exit 1")
    flt = ""
    if files:
        names = sorted({re.sub(r"\.cs$", "", os.path.basename(f)) for f in files})
        flt = " --filter " + shlex.quote("|".join("FullyQualifiedName~" + n for n in names))
    lines = [env, "rm -rf /opt/swemera/trx"]
    for i, p in enumerate(projs):
        lines.append("dotnet test " + shlex.quote(p) + " -c Debug" + CS_PROPS + _tfm_flag(tfms.get(p, [])) + flt + " --results-directory /opt/swemera/trx/%d --logger 'trx;LogFileName=r.trx' || true" % i)
    lines.append("python3 /opt/swemera/trx2junit.py " + JUNIT + " $(find /opt/swemera/trx -name '*.trx')")
    return Plan("csharp", BASE_IMAGES["csharp"], build, chr(10).join(lines), "dotnet" + ("+scoped" if files else ""))


# manifests that mark a project root; used when the repository root has none (monorepo whose project lives in a subdirectory)
MANIFESTS = {
    "go": ("go.mod",), "php": ("composer.json",), "rust": ("Cargo.toml",), "typescript": ("package.json",), "javascript": ("package.json",),
    "ruby": ("Gemfile", "*.gemspec"), "python": ("pyproject.toml", "setup.py", "setup.cfg", "requirements.txt"),
    "java": ("pom.xml", "build.gradle", "build.gradle.kts"), "kotlin": ("pom.xml", "build.gradle", "build.gradle.kts"),
    "scala": ("build.sbt", "pom.xml", "build.gradle"),
}
NO_ROOT = ("go: no go.mod", "php: no composer.json", "rust: no Cargo.toml", "node: no package.json", "ruby: no Gemfile/gemspec",
           "ruby: no spec/ or test/ directory",  # aws-sdk-ruby, sentry-ruby: one gem per subdirectory
           "python: no packaging/requirements files", "java: no maven/gradle build", *NO_CC_ROOT.values())


def hint_files(lang, diff):
    """The `hint` of detect(): the test patch's files that pick a subdirectory project.  C/C++ have no scoped mode (scoped_files is
    empty for them), but their sub-project detection needs the test patch's paths."""
    return diff_files(diff) if lang in CC else scoped_files(lang, diff)


def _subroot(lang, root, paths):
    """Deepest directory above the first path (below the repository root) that holds a project manifest, or ''."""
    names = MANIFESTS.get(lang, ())
    for f in paths or []:
        d = os.path.dirname(f)
        while d:
            if any(glob.glob(os.path.join(root, d, n)) for n in names):
                return d
            d = os.path.dirname(d)
    return ""


CLEAN_REPORT = "rm -f " + JUNIT + chr(10)


def detect(lang: str, root: str, files=None, cutoff=None, hint=None) -> Plan:
    """files=None: the full-suite plan; files=[...]: run only those test files (fallback mode; Unsupported if the
    language has no scoped command).  A repository without a manifest at its root but with one above the test files
    (monorepo) is built and tested from that subdirectory.  Every test command starts by removing the report of an earlier
    run (the verifier only checks that the file exists, so a run that dies before writing one would be graded on a stale
    report, e.g. the agent's own)."""
    plan = _detect_in(lang, root, files, cutoff, hint)
    return replace(plan, test=CLEAN_REPORT + plan.test)


def _detect_in(lang: str, root: str, files=None, cutoff=None, hint=None) -> Plan:
    if lang in CC and not files:
        pkg = _cc_pytest_package(root, hint)
        if pkg is not None:     # Python tests of a binding package: the package's own build and pytest, not ctest/meson/make
            root_ = os.path.join(root, pkg) if pkg else root
            sfx = ("+vcpkg" if _has(root_, "vcpkg.json") else "") + ("+conan" if _has(root_, "conanfile.txt", "conanfile.py") else "")
            plan = _cc_pyext(lang, root_, cutoff, pkg, sfx)
            return replace(plan, variant=plan.variant + ("@" + pkg if pkg else ""))
    try:
        return _detect(lang, root, files, cutoff, hint)
    except Unsupported as e:
        if str(e) not in NO_ROOT:
            raise
        if lang in CC:
            sub = _cc_subroot(root, files or hint)
            if not sub:
                raise
            plan = _detect(lang, os.path.join(root, sub), None, cutoff, None, sub=sub)
            return replace(plan, variant=plan.variant + "@" + sub)
        sub = _subroot(lang, root, files or hint)
        if not sub:
            raise

        def rel(fs):
            return [f[len(sub) + 1:] for f in fs if f.startswith(sub + "/")] if fs else fs
        plan = _detect(lang, os.path.join(root, sub), rel(files), cutoff, rel(hint))
        cd = "cd /testbed/" + shlex.quote(sub) + chr(10)
        return Plan(plan.lang, plan.base, cd + plan.build, cd + plan.test, plan.variant + "@" + sub, plan.notes)


def _detect(lang, root, files=None, cutoff=None, hint=None, sub="") -> Plan:
    if lang == "python":
        return _python(root, files, cutoff)
    if lang == "go":
        return _go(root, files)
    if lang == "php":
        return _php(root, files)
    if lang in ("typescript", "javascript"):
        return _node(lang, root, files)
    if lang == "scala" and _has(root, "build.sbt"):
        return _sbt(root, files)
    if lang == "scala" and _has(root, "build.sc") and not _has(root, "pom.xml", "build.gradle", "build.gradle.kts"):
        raise Unsupported("scala: mill build")
    if lang in ("java", "kotlin", "scala"):
        return _java(lang, root, files)
    if lang == "ruby":
        return _ruby(root, files, hint, cutoff)
    if lang in ("c", "cpp"):
        return _server_tests(lang, root, files, cutoff, sub, hint)
    if lang == "csharp":
        return _csharp(root, files)
    if lang == "rust":
        if files:
            raise Unsupported("rust: no scoped mode")
        return _rust(root)
    raise Unsupported("no adapter for " + lang)


# helper scripts baked into every env image under /opt/swemera (outside /task and /tools: the sanitizer keeps them)
MERGE_JUNIT = r'''#!/usr/bin/env python3
"""merge_junit.py OUTPUT FILE... (FILE '-' = read paths from stdin): merge JUnit reports into one <testsuites>.

A report that is not well-formed is repaired when that is unambiguous, otherwise skipped (stderr: "skip").  ScalaTest/sbt
rewrites TEST-<suite>.xml in place without truncating (chipsalliance/chisel: 2..5 of 222 reports per run), so the tail of the
longer first write stays behind the root end tag; the root element up to its end tag is the newer, complete report.  Control
characters in captured output are dropped.  Without this, which suites vanish from the merged report differs from run to run."""
import re
import sys
import xml.etree.ElementTree as ET
import xml.parsers.expat as expat

ILLEGAL = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def root_end(data):
    """Offset just behind the end tag of the root element, or None if the root element never closes."""
    depth, ends = [0], []
    p = expat.ParserCreate()

    def start(name, attrs):
        depth[0] += 1

    def end(name):
        depth[0] -= 1
        if depth[0] == 0 and not ends:
            ends.append(p.CurrentByteIndex)

    p.StartElementHandler, p.EndElementHandler = start, end
    try:
        p.Parse(data, True)
    except expat.ExpatError:
        pass
    gt = data.find(b">", ends[0]) if ends else -1
    return gt + 1 if gt >= 0 else None


def load(path):
    with open(path, "rb") as f:
        data = ILLEGAL.sub(b"", f.read())
    try:
        return ET.fromstring(data)
    except ET.ParseError:
        n = root_end(data)
        if n is None or n >= len(data):
            raise
        return ET.fromstring(data[:n])


out = sys.argv[1]
paths = []
for a in sys.argv[2:]:
    if a == "-":
        paths += [l.strip() for l in sys.stdin if l.strip()]
    else:
        paths.append(a)
root = ET.Element("testsuites")
for p in sorted(set(paths)):
    try:
        r = load(p)
    except Exception as e:
        print("skip", p, e, file=sys.stderr)
        continue
    if r.tag == "testsuites":
        root.extend(list(r))
    else:
        root.append(r)
ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
print("merged", len(paths), "files ->", out)
'''

NEXTEST_TOML = '''[profile.ci.junit]
path = "junit.xml"
store-success-output = false
store-failure-output = false
'''

# Minitest has no JUnit output of its own: a plugin (minitest/*_plugin.rb is found through $LOAD_PATH, i.e. RUBYLIB) adds a reporter.
MINITEST_PLUGIN = r'''require "minitest"

module Minitest
  class SwemeraJUnitReporter < AbstractReporter
    def initialize(path)
      super()
      @path = path
      @results = []
      @mutex = Mutex.new
    end

    def record(result)
      @mutex.synchronize { @results << result }
    end

    def esc(s)
      s.to_s.dup.force_encoding("UTF-8").scrub("?").gsub(/[^\u0009\u000A\u000D\u0020-\uD7FF\uE000-\uFFFD\u{10000}-\u{10FFFF}]/, "").gsub("&", "&amp;").gsub("<", "&lt;").gsub(">", "&gt;").gsub('"', "&quot;")
    end

    def report
      out = ['<?xml version="1.0" encoding="UTF-8"?>', "<testsuites>"]
      @results.group_by { |r| r.klass.to_s }.each do |klass, rs|
        out << "<testsuite name=\"#{esc(klass)}\" tests=\"#{rs.size}\">"
        rs.each do |r|
          out << "<testcase classname=\"#{esc(klass)}\" name=\"#{esc(r.name)}\" time=\"#{format('%.4f', r.time.to_f)}\">"
          f = r.failure
          if r.skipped?
            out << "<skipped/>"
          elsif f.is_a?(Minitest::UnexpectedError)
            out << "<error message=\"#{esc(f.message.to_s[0, 300])}\"/>"
          elsif f
            out << "<failure message=\"#{esc(f.message.to_s[0, 300])}\"/>"
          end
          out << "</testcase>"
        end
        out << "</testsuite>"
      end
      out << "</testsuites>"
      File.write(@path, out.join("\n"))
      warn "swemera: wrote #{@path} (#{@results.size} results)" if ENV["SWEMERA_DEBUG"]
    end
  end

  def self.plugin_swemera_init(options)
    return if reporter.reporters.any? { |r| r.is_a?(SwemeraJUnitReporter) }  # registered twice (hook + minitest 5 autoload)
    reporter << SwemeraJUnitReporter.new(ENV.fetch("SWEMERA_JUNIT", "/testbed/junit.xml"))
  end
end
'''

# minitest 6 no longer autoloads minitest/*_plugin.rb (minitest 5 does).  Loaded with `-r` through RUBYOPT in every ruby process of the run
# (rake test spawns its own ruby).  It wraps `at_exit`: the first at_exit block that runs (minitest's autorun is one, and everything has
# been loaded by then) registers the JUnit plugin when Minitest is present.  Nothing is required while this file loads, so Bundler still
# picks the Gemfile's minitest; wrapping `require` instead broke under zeitwerk and Ruby's bundled_gems (stack overflow).
MINITEST_HOOK = r'''module SwemeraMinitestHook
  DONE = []

  def self.register
    return if !DONE.empty? || !defined?(::Minitest) || !::Minitest.respond_to?(:extensions)
    DONE << true
    warn "swemera: registering the minitest JUnit plugin (pid #{Process.pid}, minitest #{::Minitest::VERSION})" if ENV["SWEMERA_DEBUG"]
    require "/opt/swemera/ruby/minitest/swemera_plugin.rb"
    ::Minitest.extensions << "swemera" unless ::Minitest.extensions.include?("swemera")
  rescue Exception => e
    warn "swemera: minitest hook failed: #{e.class}: #{e.message}"
  end

  def at_exit(&blk)
    super { SwemeraMinitestHook.register; blk.call }
  end
end
Object.prepend(SwemeraMinitestHook)
'''

# Era caps for a repository without a Gemfile.lock: bundler resolves to today's gems, but every candidate was merged on or before
# 2025-05-31.  minitest 5.25.0 (2024-08) removed Minitest::Test#with_info_handler, which suites that override Test#run still call (puma:
# undefined method `with_info_handler'), so minitest is capped below it, and the Rails family below the first minor released after the
# merge (_rails_caps).  Loaded with `-r` for the single `bundle lock` that writes the lockfile; the caps come from SWEMERA_GEM_CAPS.
GEMCAP = r'''require "bundler"
require "bundler/dsl"

# SWEMERA_GEM_CAPS="name=requirement;name=requirement": version caps added to the Gemfile's own requirements for the one `bundle lock`
# that resolves a repository without a committed lockfile (a gem the Gemfile lacks is added).
module SwemeraGemCaps
  def to_definition(*args, **kw)
    ENV.fetch("SWEMERA_GEM_CAPS", "minitest=< 5.25").split(";").each do |entry|
      name, req = entry.split("=", 2)
      next if name.to_s.empty? || req.to_s.empty?
      if (d = @dependencies.find { |x| x.name == name })
        d.instance_variable_set(:@requirement, Gem::Requirement.new(*(d.requirement.as_list + [req])))
      else
        gem name, req
      end
    end
    super
  end
end
Bundler::Dsl.prepend(SwemeraGemCaps)
'''

TESTUNIT_HELPER = r'''# Loaded with `ruby -r`: records every test-unit test and writes a JUnit report at exit (test-unit has no JUnit output of its own).
# The at_exit is registered before test/unit's own autorun hook, so it runs after the tests (at_exit handlers run in reverse order).
module SwemeraTestUnitRecord
  RESULTS = []
  OUT = ENV.fetch("SWEMERA_JUNIT", "/testbed/junit.xml")

  def self.esc(s)
    s.to_s.dup.force_encoding("UTF-8").scrub("?").gsub(/[^\u0009\u000A\u000D\u0020-\uD7FF\uE000-\uFFFD\u{10000}-\u{10FFFF}]/, "").gsub("&", "&amp;").gsub("<", "&lt;").gsub(">", "&gt;").gsub('"', "&quot;")
  end

  def self.write
    out = ['<?xml version="1.0" encoding="UTF-8"?>', "<testsuites>"]
    RESULTS.group_by { |r| r[0] }.each do |klass, rs|
      out << "<testsuite name=\"#{esc(klass)}\" tests=\"#{rs.size}\">"
      rs.each do |_k, name, status, time|
        out << "<testcase classname=\"#{esc(klass)}\" name=\"#{esc(name)}\" time=\"#{format('%.4f', time)}\">"
        out << "<failure message=\"failed\"/>" if status == :failure
        out << "<error message=\"error\"/>" if status == :error
        out << "<skipped/>" if status == :skipped
        out << "</testcase>"
      end
      out << "</testsuite>"
    end
    out << "</testsuites>"
    File.write(OUT, out.join("\n"))
  end

  def run(result)
    before = [result.failure_count, result.error_count, result.omission_count, result.pending_count]
    t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    begin
      super
    ensure
      after = [result.failure_count, result.error_count, result.omission_count, result.pending_count]
      status = :passed
      status = :skipped if after[2] > before[2] || after[3] > before[3]
      status = :failure if after[0] > before[0]
      status = :error if after[1] > before[1]
      name = respond_to?(:local_name) ? local_name : method_name
      RESULTS << [self.class.name.to_s, name.to_s, status, Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0]
    end
  end
end

at_exit { SwemeraTestUnitRecord.write }
require "test/unit"
Test::Unit::TestCase.prepend(SwemeraTestUnitRecord)
'''

# cmake configure that installs missing system libraries named in its errors (the organizers' agent does this by hand)
CMAKE_CONF = r'''#!/bin/sh
# cmake_conf.sh <cmake configure args>: configure; on missing libraries/headers try `apt-get install lib<name>-dev` (10 rounds)
log=/tmp/swemera-cmake.log
n=0
while :; do
  if cmake "$@" > "$log" 2>&1; then cat "$log"; exit 0; fi
  cat "$log"
  n=$((n+1)); [ "$n" -le 10 ] || exit 1
  names=$(sed -n -e 's/.*Could NOT find \([A-Za-z0-9_+.-]*\).*/\1/p' -e 's/.*Could not find \([A-Za-z0-9_+.-]*\)\.h .*/\1/p' \
                 -e 's/.*provided by "\([A-Za-z0-9_+.-]*\)".*/\1/p' -e "s/.*No package '\([A-Za-z0-9_+.-]*\)' found.*/\1/p" \
                 -e "s/.*Package '\([A-Za-z0-9_+.-]*\)', required by.*/\1/p" "$log" | tr 'A-Z' 'a-z' | sort -u)
  [ -n "$names" ] || exit 1
  pk=""
  for p in $names; do
    case $p in
      openssl|ssl|libssl) c="libssl-dev";;
      zlib) c="zlib1g-dev";;
      curl|libcurl) c="libcurl4-openssl-dev";;
      bzip2|bz2) c="libbz2-dev";;
      sqlite3|sqlite) c="libsqlite3-dev";;
      png) c="libpng-dev";;
      jpeg) c="libjpeg-dev";;
      lzma) c="liblzma-dev";;
      libxml2) c="libxml2-dev";;
      pcre2) c="libpcre2-dev";;
      yaml|yaml-0.1) c="libyaml-dev";;
      readline) c="libreadline-dev";;
      ncurses|curses) c="libncurses-dev";;
      protobuf) c="libprotobuf-dev protobuf-compiler";;
      opengl|gl|glu) c="libgl-dev libglu1-mesa-dev";;
      ffmpeg) c="libavcodec-dev libavformat-dev libavutil-dev libswscale-dev libswresample-dev";;
      pcsc) c="libpcsclite-dev";;
      boost) c="libboost-all-dev";;
      eigen3|eigen) c="libeigen3-dev";;
      sdl2) c="libsdl2-dev";;
      glib|glib2) c="libglib2.0-dev";;
      uuid) c="uuid-dev";;
      icu) c="libicu-dev";;
      expat) c="libexpat1-dev";;
      x11) c="libx11-dev";;
      freetype) c="libfreetype-dev";;
      kerberos|krb5|mit-krb5|gssapi) c="libkrb5-dev";;
      pam) c="libpam0g-dev";;
      zstd) c="libzstd-dev";;
      vorbis|ogg) c="libvorbis-dev libogg-dev";;
      alsa) c="libasound2-dev";;
      pulse|pulseaudio) c="libpulse-dev";;
      gnutls) c="libgnutls28-dev";;
      usb|libusb) c="libusb-1.0-0-dev";;
      sdl2_*|sdl2-*) c="libsdl2-$(echo "${p#sdl2?}" | tr _ -)-dev";;
      gtest) c="libgtest-dev";;
      lib*) c="$p-dev $p";;
      *) c="lib$p-dev $p-dev";;
    esac
    pk="$pk $c"
  done
  apt-get update -qq >/dev/null 2>&1
  got=0
  for p in $pk; do apt-get install -y -qq --no-install-recommends "$p" >/dev/null 2>&1 && { echo "swemera: installed $p"; got=1; }; done
  [ "$got" = 1 ] || exit 1
done
'''

# dotnet test --logger trx -> JUnit
TRX2JUNIT = r'''#!/usr/bin/env python3
"""trx2junit.py OUTPUT FILE.trx...: convert Visual Studio TRX reports into one JUnit <testsuites> file."""
import sys
import xml.etree.ElementTree as ET


def local(tag):
    return tag.rsplit("}", 1)[-1]


out = sys.argv[1]
root = ET.Element("testsuites")
n = 0
for p in sys.argv[2:]:
    try:
        tree = ET.parse(p).getroot()
    except Exception as e:
        print("skip", p, e, file=sys.stderr)
        continue
    cls = {}
    for el in tree.iter():
        if local(el.tag) == "UnitTest":
            for m in el.iter():
                if local(m.tag) == "TestMethod":
                    cls[el.get("id")] = m.get("className", "")
    suite = ET.SubElement(root, "testsuite", name=p.rsplit("/", 1)[-1])
    for el in tree.iter():
        if local(el.tag) != "UnitTestResult":
            continue
        tc = ET.SubElement(suite, "testcase", classname=cls.get(el.get("testId"), ""), name=el.get("testName", ""))
        oc = el.get("outcome", "")
        if oc == "Failed":
            msg = ""
            for m in el.iter():
                if local(m.tag) == "Message" and m.text:
                    msg = m.text[:300]
            ET.SubElement(tc, "failure", message=msg)
        elif oc != "Passed":
            ET.SubElement(tc, "skipped")
        n += 1
ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
print("trx2junit:", n, "results ->", out)
'''

# files under /opt/swemera in every env image (relative path -> (content, mode)); the task sanitizer keeps /opt
OPT_FILES = {
    "merge_junit.py": (MERGE_JUNIT, 0o755),
    "nextest.toml": (NEXTEST_TOML, 0o644),
    "trx2junit.py": (TRX2JUNIT, 0o755),
    "cmake_conf.sh": (CMAKE_CONF, 0o755),
    "ruby/minitest/swemera_plugin.rb": (MINITEST_PLUGIN, 0o644),
    "ruby/swemera_minitest.rb": (MINITEST_HOOK, 0o644),
    "ruby/gemcap.rb": (GEMCAP, 0o644),
    "ruby/swemera_testunit.rb": (TESTUNIT_HELPER, 0o644),
    "node/jasmine_junit.cjs": (JASMINE_JUNIT, 0o644),
}
