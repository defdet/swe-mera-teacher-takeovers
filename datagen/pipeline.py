#!/usr/bin/env python3
"""Stages 5-8 of the SWE-MERA replica, as a streaming per-task pipeline.

    candidate (datagen/candidates/<lang>.jsonl)
      -> snapshot of base_commit -> env image (organizer layout) -> E2E before/after/gold(/gold2)
      -> f2p / p2p -> filters -> emitted Harbor task (datagen/tasks/<lang>-NNNNN) + recipe
      -> real Harbor gate (oracle must give 1, nop must give 0) -> REGISTRY.jsonl

Runs inside the orchestrator image (swemera/datagen-e2e:1, see the local orchestrator): the docker CLI talks to the
host daemon through the mounted socket and DG_ROOT is mounted at the same path on host and container.

    pipeline.py work  --workers N [--langs a,b] [--limit M] [--shard i/n]   claim candidates and process them forever
    pipeline.py one   <instance_id>                                         process one candidate in the foreground
    pipeline.py jit   <task-id> [--no-validate] [--keep]                    rebuild the env image of an emitted task
    pipeline.py funnel                                                      per-language funnel from events.jsonl
"""
from __future__ import annotations

import argparse
import calendar
import contextlib
import dataclasses
import datetime as dt
import hashlib
import importlib
import json
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import traceback
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(os.environ.get("DG_ROOT", str(Path(__file__).resolve().parent.parent)))
DG = ROOT / "datagen"
sys.path.insert(0, str(DG))
sys.path.insert(0, str(DG / "verifier"))
# A copy of this file elsewhere (a code directory next to the data one, e.g. dgcc/) uses its own langs.py / ccdeps.py; the data stays under DG.
HERE = Path(__file__).resolve().parent
if HERE != DG.resolve():
    sys.path.insert(0, str(HERE))
import jsonl  # noqa: E402
import langs  # noqa: E402
import parse as vparse  # noqa: E402
import rules  # noqa: E402

HOST = os.environ.get("DG_HOST", "local")
STATE = DG / "dgstate"
CLAIMS = STATE / "claims"
EVENTS = STATE / "events.jsonl"
WORK = DG / "work"
RECIPES = DG / "recipes"
TASKS = DG / "tasks"
REGISTRY = TASKS / "REGISTRY.jsonl"
GATE = DG / "gate"
LOGS = DG / "dglogs"
JITLOGS = DG / "jitlogs"  # failed jit builds and quickchecks: the build log, the verifier output (diagnostics only)
JIT_LOG_TAIL = 200  # [invented] build log lines a failed jit build prints
JIT_LOG_KEEP = 8 << 20  # [invented] bytes kept from the end of a failed jit build's log
# Unique identifier for each local JIT invocation.
JIT_ID = f"{os.getpid()}-{os.urandom(4).hex()}"
# JVM build tools resolve part of a project's dependencies only when its tests run (Gradle's testRuntimeClasspath, Maven
# Surefire's JUnit provider, sbt's test libraries), and a recipe's build stops at compiling them. The agent's commands
# run behind the allowlist (no Maven Central), so in the full1 DS collection (2026-11-07) every trial of all 4 kotlin
# tasks and of java-00001 had the project's own test command fail to resolve. A jit build runs the test command once
# (datagen/jit_warm.sh, in a copy of /testbed; the build's network): the caches it fills are what the image ships.
# The step never fails the docker build; its last "warm-up:" line is the outcome, also kept in the image
# (WARM_OUTCOME_FILE: a build that takes the step from the cache prints none). jit() prints the "warm-up:" lines into the
# JIT log, and an outcome other than "done" (BLOCKED, INCOMPLETE, TAINTED, or none) keeps the build log in JITLOGS and
# fails before the quickcheck: rc 3 with DG_WARM_HOLD=1 (the DS driver builds it again or holds the task for review),
# else rc 2 like a failed quickcheck (the task is excluded from collection). DG_WARM_ACCEPT=<outcome>
# (a reviewed task) takes an image with that outcome as it is. Opus reviews 2026-11-07/08.
WARM_VARIANTS = re.compile(r"(gradle|maven|sbt)\b")
WARM_TIMEOUT = 1800  # [invented] a warm-up run's cap; the verifier allows 3600 s for a whole test run
WARM_TRIES = 3  # [invented] runs per build while one tests nothing on a resolution failure or the host's inotify limit
WARM_SCRIPT = Path(__file__).resolve().with_name("jit_warm.sh")
WARM_STEP = """
# jit warm-up (datagen/pipeline.py WARM_VARIANTS, datagen/jit_warm.sh)
COPY swemera-warm.sh /tmp/swemera-warm.sh
RUN bash /tmp/swemera-warm.sh {timeout} {tries}; rc=$?; rm -f /tmp/swemera-warm.sh; exit $rc
"""
WARM_RESULT = re.compile(r"warm-up: \S.*")
WARM_OUTCOME_FILE = "/opt/swemera/warm-outcome"  # jit_warm.sh's OUTCOME
WARM_OUTCOME = re.compile(r"warm-up: (done|BLOCKED|INCOMPLETE|TAINTED)\b")
WARM_DIAG = "warm-up| "  # jit_warm.sh's diagnostic lines: the build log's, never the JIT log's
BUILD_ATTEMPT = "=== swemera build_env attempt "  # build_env appends every attempt to one log
# test.sh exports these for the verifier's run only, and the agent's commands (`bash -lc` in the task image) get the
# image's ENV: the base image's JDK (JAVA_HOME=/opt/jdk-17, not the JDK 8/17 a +jdkN recipe tests on) and coursier's
# default cache under ~/.cache, which the task Dockerfile deletes (sbt recipes fill COURSIER_CACHE=/opt/swemera/coursier).
# They go in as ENV too, so the agent builds and tests like the verifier. These 4 are all the JVM recipes export
# (2026-11-07); a line with more than plain assignments is skipped.
WARM_ENV = ("JAVA_HOME", "PATH", "COURSIER_CACHE", "SBT_OPTS")


def warm_env(test_sh: str) -> list[str]:
    """Dockerfile ENV lines for test.sh's `export` of WARM_ENV names, in order (Docker expands $PATH as the shell does)."""
    out = []
    for line in test_sh.splitlines():
        s = line.strip()
        if not s.startswith("export ") or re.search(r"[;&|<>`]|\$\(", s):
            continue
        try:
            words = shlex.split(s)[1:]
        except ValueError:
            continue
        for w in words:
            k, eq, v = w.partition("=")
            if eq and k in WARM_ENV:
                out.append(f"ENV {k}={json.dumps(v)}")
    return out
UPSTREAM = Path(os.environ.get("DG_UPSTREAM_TASKS", ROOT / "external/SWE-MERA-CHALLENGE/tasks"))
EXCL_PATH = ROOT / "configs" / "swemera-exclusion.json"
CUTOFF = "2025-05-31T23:59:59Z"
MIN_FREE_GB = float(os.environ.get("DG_MIN_FREE_GB", "20"))  # workers pause when the free disk minus the reservations below is under this (shared host disk)
# c/cpp 10: measured 2026-11-09 on the host with `apt-get install -s` in the cpp base image: the packages' installed sizes of a Qt5 or Qt6 prelude are 0.25-0.4 GB,
# OpenCV 0.9 GB, VTK 1.2 GB, boost1.81-all 0.3 GB (a prelude with several of them 2-3 GB), plus the snapshot with its submodules (<= MAX_SNAPSHOT_MB), a Debug build tree
# in the image (the two finished c images on the host are 0.03 and 0.4 GB over their base, big C++ trees take several GB), and the old image that an E2E repair
# keeps until the new one is built.  An estimate for admission, not a limit.
RESERVE_GB = {"rust": 14.0, "c": 10.0, "cpp": 10.0}   # disk a task that is still to build may take: layers + the commit of the env image (rust: cargo target dirs, 8-12 GB images)
RESERVE_DEFAULT_GB = 5.0
RESERVE_BUILT_GB = 1.0         # a task whose env image exists (E2E containers, gate)
RESERVE_MAX_AGE_S = 4 * 3600   # a start event without an end older than this belongs to a killed pool
EVAL_TIMEOUT = int(os.environ.get("DG_EVAL_TIMEOUT", "900"))  # per eval step (scoped mode / languages without scoped mode)
BUILD_TIMEOUT = int(os.environ.get("DG_BUILD_TIMEOUT", "2700"))
FULL_TIMEOUT = int(os.environ.get("DG_FULL_TIMEOUT", "600"))  # per eval step in full-suite mode; slower suites fall back to scoped mode
MAX_SNAPSHOT_MB = 600

DOCKER_ENV = {**os.environ, "DOCKER_BUILDKIT": "0", "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
_lock = threading.Lock()

# Local CPU admission control limits overlapping builds and grading.
CPU_BUDGET = int(os.environ.get("DG_CPU_BUDGET", str(max(4, (os.cpu_count() or 2) - 1))))
MAX_LOAD = float(os.environ.get("DG_MAX_LOAD", str(os.cpu_count() or 2)))
_cpu_cv = threading.Condition()
_cpu_used = 0
_cpu_queue = []


@contextlib.contextmanager
def cpu_slot(w):
    global _cpu_used
    me = object()
    with _cpu_cv:
        _cpu_queue.append(me)
        while not (_cpu_queue[0] is me and _cpu_used + w <= CPU_BUDGET and (_cpu_used < 8 or os.getloadavg()[0] <= MAX_LOAD)):
            _cpu_cv.wait(5)
        _cpu_queue.pop(0)
        _cpu_used += w
        _cpu_cv.notify_all()
    try:
        yield
    finally:
        with _cpu_cv:
            _cpu_used -= w
            _cpu_cv.notify_all()


# Memory admission.  Coordinator, 2026-10-31: the GRPO trainer needs ~27 GB of pinned weights plus 25-45 GB per long trajectory on the same
# hosts, so everything datagen runs on a host (pool processes, E2E/gate containers, docker build steps; all pools) stays within 60 GB.
# A phase that starts a container waits until the measured memory of our containers + the containers admitted in the last 90 s that may
# not show up yet + its own memory limit (build 8 GB, E2E / gate 4 GB) fits.  This is admission control, not a kernel cap: a running
# container can still grow up to its own --memory limit.  The cap and the language weights are read from dgstate/limits.json (re-read
# every 30 s, no restart needed): {"mem_cap_gb": 60, "lang_weight": {"ruby": 4, "rust": 2}}.
MEM_CAP_GB = float(os.environ.get("DG_MEM_CAP_GB", "60"))
LANG_WEIGHT = {"ruby": 4.0, "rust": 2.0}   # a language is taken next when (its claimed candidates) / weight is the lowest
# Ruby is the held-out eval language (24 tasks from 24 repositories; ~1 in 5 processed candidates validates); rust is a likely hidden language.
_limits_memo = [0.0, {}]


def limits():
    if time.time() - _limits_memo[0] > 30:
        try:
            _limits_memo[1] = json.loads((STATE / "limits.json").read_text())
        except (OSError, ValueError):
            _limits_memo[1] = {}
        _limits_memo[0] = time.time()
    return _limits_memo[1]


def lang_weight(lang):
    try:
        return float(limits().get("lang_weight", LANG_WEIGHT).get(lang, 1.0)) or 1.0
    except (TypeError, ValueError, AttributeError):
        return 1.0


def mem_cap_gb():
    try:
        return float(limits().get("mem_cap_gb", MEM_CAP_GB))
    except (TypeError, ValueError):
        return MEM_CAP_GB


_mem_cv = threading.Lock()
_mem_pending = []   # (time, GB) admitted, container possibly not started yet
_mem_memo = [0.0, 0.0]
_HARBOR_NAME = None


def _gib(s):
    m = re.match(r"\s*([\d.]+)\s*([KkMGT]?)i?B", s)
    if not m:
        return 0.0
    return float(m.group(1)) * {"": 1 / 2**30, "k": 1 / 2**20, "K": 1 / 2**20, "M": 1 / 2**10, "G": 1.0, "T": 1024.0}[m.group(2)]


def _docker_out(*args, timeout=120):
    try:
        p = subprocess.run(["docker", *args], capture_output=True, timeout=timeout, env=DOCKER_ENV)
        return p.stdout.decode(errors="replace") if p.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _is_ours(name, mem, swap, quota, image):
    """Our containers on the shared daemon: pools and E2E containers (dg-*), Harbor gate containers (<lang>-NNNNN...), and the legacy
    builder's step containers (docker build --memory 8g --memory-swap 8g --cpu-quota 400000 runs them from a bare image id)."""
    global _HARBOR_NAME
    if _HARBOR_NAME is None:
        _HARBOR_NAME = re.compile(r"^/(?:%s)-\d{5}" % "|".join(re.escape(l) for l in langs.BASE_IMAGES))
    if name.startswith("/dg-") or _HARBOR_NAME.match(name):
        return True
    return mem == swap == str(8 * 2**30) and quota == "400000" and re.fullmatch(r"(?:sha256:)?[0-9a-f]{12,64}", image) is not None


def host_mem_gb():
    """GiB (docker stats: usage minus inactive page cache) used by all our containers on this host, cached for 10 s."""
    if time.time() - _mem_memo[0] < 10:
        return _mem_memo[1]
    total = 0.0
    ids = _docker_out("ps", "-q").split()
    if ids:
        mine = []
        for line in _docker_out("inspect", "--format",
                                "{{.Id}}|{{.Name}}|{{.HostConfig.Memory}}|{{.HostConfig.MemorySwap}}|{{.HostConfig.CpuQuota}}|{{.Config.Image}}", *ids).splitlines():
            p = line.split("|")
            if len(p) == 6 and _is_ours(*p[1:]):
                mine.append(p[0][:12])
        if mine:
            for line in _docker_out("stats", "--no-stream", "--format", "{{.MemUsage}}", *mine, timeout=180).splitlines():
                total += _gib(line.split("/")[0])
    _mem_memo[:] = [time.time(), total]
    return total


def mem_admit(w):
    """Block until a container with a memory limit of w GB may start (see above)."""
    waited = False
    while True:
        with _mem_cv:
            t = time.time()
            _mem_pending[:] = [(ts, g) for ts, g in _mem_pending if t - ts < 90]
            used = host_mem_gb() + sum(g for _, g in _mem_pending)
            if used + w <= mem_cap_gb():
                _mem_pending.append((t, w))
                return
        if not waited:
            waited = True
            event("-", "-", "mem_wait", "ok", used_gb=round(used, 1), need_gb=w, cap_gb=mem_cap_gb())
        time.sleep(15)


# ------------------------------------------------------------------------------------------------ utils
def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_line(path: Path, obj: dict):
    jsonl.append(path, obj)


def event(key, lang, stage, status, **kw):
    append_line(EVENTS, {"ts": now(), "host": HOST, "key": key, "lang": lang, "stage": stage, "status": status, **kw})


def run(cmd, timeout=None, log=None, env=None, cwd=None, input_=None):
    """-> (rc, output tail).  Kills the whole process group on timeout (rc 124)."""
    f = open(log, "ab") if log else subprocess.PIPE
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.PIPE if input_ else subprocess.DEVNULL,
                         env=env or DOCKER_ENV, cwd=cwd, start_new_session=True)
    try:
        out, _ = p.communicate(input_, timeout=timeout)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        out, _ = p.communicate()
        rc = 124
    finally:
        if log:
            f.close()
    if log:
        try:
            with open(log, "rb") as fh:
                fh.seek(max(0, os.path.getsize(log) - 4000))
                return rc, fh.read().decode(errors="replace")
        except OSError:
            return rc, ""
    return rc, (out or b"").decode(errors="replace")[-4000:]


def docker(*args, timeout=None, log=None):
    return run(["docker", *map(str, args)], timeout=timeout, log=log)


def key_of(cand):
    return re.sub(r"[^a-z0-9_.-]", "-", cand["instance_id"].lower())[:100]


_REF_COMPONENT = re.compile(r"[a-z0-9]+(?:(?:[._]|__|[-]+)[a-z0-9]+)*")      # docker's path-component grammar
_IMAGE_PREFIX = "swemera-dg/"
_IMAGE_MAX = 120                      # the whole reference incl. ":env" (keys are <= 100 chars, so a valid key is never cut)


def image_repo(key: str) -> str:
    """Repository of the per-task env image: `swemera-dg/work-<key>`.  A key that makes an invalid reference (`schollz___core-687`:
    three underscores in a row; `qix-__color-string-69`: `-` then `__`) gets a sanitised form plus `-<sha1(key)[:8]>` so that two keys
    never share a tag.  A valid key gives the same name as before.  The ":env" suffix is never cut by the length cap."""
    comp = "work-" + key
    if _REF_COMPONENT.fullmatch(comp) and len(_IMAGE_PREFIX) + len(comp) + len(":env") <= _IMAGE_MAX:
        return _IMAGE_PREFIX + comp
    h = hashlib.sha1(key.encode()).hexdigest()[:8]
    body = "-".join(re.findall(r"[a-z0-9]+", comp))
    room = _IMAGE_MAX - len(_IMAGE_PREFIX) - len(":env") - len(h) - 1
    return _IMAGE_PREFIX + body[:room].rstrip("-") + "-" + h


def image_tag(key: str) -> str:
    return image_repo(key) + ":env"


def image_is_ours(img: str, key: str) -> bool:
    """`<repo>:<tag>` of `docker images` belongs to key: the exact repository (`x-1` must not match the image of `x-10`)."""
    return img.partition(":")[0] == image_repo(key)


def container_prefix(key: str) -> str:
    """`dg-<key>-`, the name prefix of a key's E2E containers.  A key longer than 40 chars is `k[:31]-sha1(k)[:8]`, so two keys sharing
    their first 40 chars (296 such prefixes among the candidates) never share a prefix.  Keys <= 40 chars keep their old names."""
    if len(key) <= 40:
        return f"dg-{key}-"
    return f"dg-{key[:31]}-{hashlib.sha1(key.encode()).hexdigest()[:8]}-"


def container_is_ours(name: str, key: str) -> bool:
    """Full match of `<container_prefix(key)><pid>-<ts>`: `dg-foo__bar-2-` is also the start of `dg-foo__bar-2-10-<pid>-<ts>` (another key)."""
    return re.fullmatch(re.escape(container_prefix(key)) + r"\d+-\d+", name) is not None


def legacy_container_is_ours(name: str, key: str) -> bool:
    """The names the previous code gave: `dg-<key[:40]>-<pid>-<ts>` (a pool of the old tree may still be running during a swap).  For a key longer than
    40 chars the prefix is shared with every other key that has the same first 40 chars, so callers use this only where a wrong match is harmless
    (release_stale: counts as alive) or where reclaim's contract (no pool of this host is alive) makes every such container a leftover."""
    return re.fullmatch("dg-" + re.escape(key[:40]) + r"-\d+-\d+", name) is not None


def key_in_args(key: str, args: str) -> bool:
    """key occurs in a command line as a whole word (key characters are [a-z0-9_.-]); `x-1` is not found in `x-10` or `x-1-5`."""
    return re.search(r"(?<![a-z0-9_.-])" + re.escape(key) + r"(?![a-z0-9_.-])", args) is not None


def write(path: Path, text: str, mode=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", errors="surrogateescape", newline="\n") as f:   # patches keep non-UTF-8 bytes as lone surrogates (restore_patch_bytes)
        f.write(text)
    if mode:
        os.chmod(path, mode)


def rmtree(p):
    shutil.rmtree(p, ignore_errors=True)
    if Path(p).exists():  # root-owned files from containers
        run(["docker", "run", "--rm", "-v", f"{Path(p).parent}:/p", "--entrypoint", "rm", "alpine:3", "-rf", f"/p/{Path(p).name}"], timeout=600)


class Fail(Exception):
    def __init__(self, stage, why, **kw):
        super().__init__(f"{stage}: {why}")
        self.stage, self.why, self.kw = stage, why, kw


# --------------------------------------------------------------------------------------- candidate flow
_excl = None


def exclusions():
    global _excl
    if _excl is None:
        _excl = rules.Exclusions.load(str(EXCL_PATH))
    return _excl


def prefilter(c):
    """Integrity gates + cheap eligibility.  Returns a reason string if the candidate must not be used."""
    if c.get("lang") not in langs.BASE_IMAGES:
        return "no_adapter"
    ex = exclusions()
    repo = c["repo_name"]
    r = ex.repo(repo) or ex.instance(repo, int(c["pr_number"]))
    if r:
        return "excluded:" + r
    if (c.get("mergedAt") or "9999") > CUTOFF:
        return "merged_after_cutoff"
    if not c.get("test_patch") or not c.get("patch"):
        return "no_patch"
    if c.get("patch_has_binary"):
        return "binary_patch"
    # size_kb is the whole git history; the snapshot is one commit (checked after the fetch against MAX_SNAPSHOT_MB), so
    # only reject repos that are huge even for that
    if int((c.get("repo_meta") or {}).get("size_kb") or 0) > MAX_SNAPSHOT_MB * 1024 * 8:
        return "repo_too_big"
    return None


def load_candidates(lang_list):
    out = []
    for lang in lang_list:
        p = DG / "candidates" / f"{lang}.jsonl"
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


_IDX = {}   # candidates file -> [mtime_ns, size, bytes parsed, time of the last full parse, slim records]
INDEX_FULL_S = 1800
_idx_lock = threading.Lock()


def _slim(c, path, off):
    """What scheduling and prefilter() need from a candidate (the issue text, comments and patches are ~99% of the 1 GB of candidates);
    prefilter() only tests the patches for truthiness.  `_src` = where the full record is."""
    return {"instance_id": c["instance_id"], "lang": c.get("lang"), "repo_name": c.get("repo_name"), "pr_number": c.get("pr_number"),
            "mergedAt": c.get("mergedAt"), "patch": bool(c.get("patch")), "test_patch": bool(c.get("test_patch")),
            "patch_has_binary": c.get("patch_has_binary"), "repo_meta": {"size_kb": (c.get("repo_meta") or {}).get("size_kb")},
            "cap_boost": c.get("cap_boost"), "_src": (str(path), off)}


def _fingerprint(path, end):
    """The first and the last 256 bytes of the part of the file that was parsed: a rewrite that grew the file is not an append."""
    try:
        with open(path, "rb") as f:
            head = f.read(min(256, end))
            f.seek(max(0, end - 256))
            return head, f.read(min(256, end))
    except OSError:
        return None


def load_index(lang_list):
    """Slim candidate records, cached per file.  Loading every full record for each claim cost 15 s of CPU and 2.3 GB per call under
    the claim lock, and left the pools at 10-11 GB RSS each (the host, 2026-10-31).  The miner appends to the files every few minutes: a file
    that only grew is parsed from where the last parse ended (complete lines only); any other change, and every INDEX_FULL_S seconds,
    reparses the whole file."""
    out = []
    for lang in lang_list:
        p = DG / "candidates" / f"{lang}.jsonl"
        try:
            st = p.stat()
        except OSError:
            continue
        with _idx_lock:
            hit = _IDX.get(str(p))   # [mtime_ns, size, bytes parsed, time of the last full parse, slim records, fingerprint]
            if hit is None or hit[1] != st.st_size or hit[0] != st.st_mtime_ns:
                grew = (hit is not None and st.st_size > hit[1] and time.time() - hit[3] < INDEX_FULL_S
                        and _fingerprint(p, hit[2]) == hit[5])
                recs, off = (hit[4], hit[2]) if grew else ([], 0)
                parsed_at = hit[3] if grew else time.time()
                with open(p, "rb") as f:
                    f.seek(off)
                    for line in f:
                        if not line.endswith(b"\n"):
                            break   # still being written
                        s = line.strip()
                        if s:
                            try:
                                recs.append(_slim(json.loads(s), p, off))
                            except (ValueError, KeyError):
                                pass
                        off += len(line)
                hit = _IDX[str(p)] = [st.st_mtime_ns, st.st_size, off, parsed_at, recs, _fingerprint(p, off)]
            out.extend(hit[4])
    return out


def full_candidate(s):
    """The full record of a slim one (None if it is gone)."""
    path, off = s["_src"]
    try:
        with open(path, "rb") as f:
            f.seek(off)
            c = json.loads(f.readline())
        if c.get("instance_id") == s["instance_id"]:
            return c
    except (OSError, ValueError):
        pass
    try:  # the file was rewritten after it was indexed
        with open(path, "rb") as f:
            for line in f:
                if s["instance_id"].encode() in line:
                    try:
                        c = json.loads(line)
                    except ValueError:
                        continue
                    if c.get("instance_id") == s["instance_id"]:
                        return c
    except OSError:
        pass
    return None


def claim(key):
    CLAIMS.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(CLAIMS / key)
    except FileExistsError:
        return False
    write(CLAIMS / key / "owner.json", json.dumps({"host": HOST, "ts": now(), "pid": os.getpid()}))
    return True


def repo_of(key):
    return re.sub(r"-\d+$", "", key)


DOOMED_STAGES = ("adapter", "build", "e2e_before", "e2e_after")


def _repo_state(events):
    """-> ({repo: n tasks done ok}, {repo: n tasks that stopped at adapter/build/e2e}); the last event per key decides."""
    last = {}
    for e in events:
        k = e["key"]
        if e["stage"] == "start":
            last[k] = None
        elif e["stage"] == "retry":
            last.pop(k, None)
        elif k in last and e["stage"] == "done":
            last[k] = "ok"
        elif k in last and e["status"] == "fail" and last[k] != "ok":
            last[k] = "doomed" if e["stage"] in DOOMED_STAGES else "other"
    ok, doomed = {}, {}
    for k, v in last.items():
        if v == "ok":
            ok[repo_of(k)] = ok.get(repo_of(k), 0) + 1
        elif v == "doomed":
            doomed[repo_of(k)] = doomed.get(repo_of(k), 0) + 1
    return ok, doomed


def repo_tiers(events, claimed):
    """repo -> scheduling tier for the candidates that are still unclaimed (lower runs first).
    0: the repository already gave a validated task and fewer than REPO_CAP candidates were claimed (cheap yield);
    1: no candidate of the repository was claimed yet (adapter coverage and diversity);
    2: some were claimed, no success yet;
    3: at least DOOM_AFTER candidates stopped at the adapter/build/e2e stage and none succeeded (build failures are
       repo-correlated: three rubocop, three monogame, three DSpace candidates failed alike).  Deprioritised, not dropped:
       they run when nothing else is left, and `retry` releases them after an adapter fix."""
    ok, doomed = _repo_state(events)
    n_claimed = {}
    for k in claimed:
        n_claimed[repo_of(k)] = n_claimed.get(repo_of(k), 0) + 1
    tiers = {}
    for r in set(n_claimed) | set(ok) | set(doomed):
        if ok.get(r) and n_claimed.get(r, 0) < REPO_CAP:
            tiers[r] = 0
        elif doomed.get(r, 0) >= DOOM_AFTER and not ok.get(r):
            tiers[r] = 3
        else:
            tiers[r] = 2
    return tiers, n_claimed


REPO_CAP = 6
DOOM_AFTER = 3
ONE_PER_REPO = {"ruby"}  # held-out eval language: 24 tasks from 24 different repositories (coordinator, 2026-10-31)


def ranked(lang_list, shard):
    """-> (languages in scheduling order, {lang: unclaimed candidates in scheduling order}, repo tiers)."""
    cands = load_index(lang_list)
    done = {}
    for lang in lang_list:
        done[lang] = 0
    by_lang = {l: [] for l in lang_list}
    for c in cands:
        k = key_of(c)
        if shard and int(hashlib.md5(k.encode()).hexdigest(), 16) % shard[1] != shard[0]:
            continue
        if (CLAIMS / k).exists():
            done[c["lang"]] = done.get(c["lang"], 0) + 1
            continue
        by_lang.setdefault(c["lang"], []).append(c)
    events = jsonl.read(EVENTS)
    tiers, n_claimed = repo_tiers(events, [p.name for p in CLAIMS.iterdir()])
    ok_repos = _repo_state(events)[0]
    # keys that `retry` released (they are unclaimed, so they are here) run before new candidates: the release was asked for after a
    # fix, and behind the cap_boost rows and the tiers they would wait for days (user, 2026-11-10)
    released = {e["key"] for e in events if e["stage"] == "retry"}
    for lang in by_lang:  # stable sort: released keys, then cap_boost rows (more PRs of a repo that already validated), then repositories by tier, then by how many of their candidates ran; file order otherwise
        if lang in ONE_PER_REPO:  # eval language: one task per repository counts, so repositories without a success go first and the others last
            by_lang[lang].sort(key=lambda c: (1 if ok_repos.get(repo_of(key_of(c))) else 0, tiers.get(repo_of(key_of(c)), 1), n_claimed.get(repo_of(key_of(c)), 0)))
        else:
            by_lang[lang].sort(key=lambda c: (0 if key_of(c) in released else 1, 0 if c.get("cap_boost") else 1, tiers.get(repo_of(key_of(c)), 1),
                                              n_claimed.get(repo_of(key_of(c)), 0)))
    # fairness: language with the fewest claimed tasks (weighted by priority order) first
    order = sorted([l for l in by_lang if by_lang[l]], key=lambda l: (done.get(l, 0) / lang_weight(l), lang_list.index(l) if l in lang_list else 99))
    return order, by_lang, tiers


def next_candidate(lang_list, shard, fits=None):
    """The next unclaimed candidate, claimed.  fits(c) -> (verdict, why) (admission by what a past disk kill of the task says): "wait" leaves it
    unclaimed for a later pass, "never" fails it at once with `why`."""
    order, by_lang, _ = ranked(lang_list, shard)
    for lang in order:
        for c in by_lang[lang]:
            k = key_of(c)
            why = prefilter(c)
            if why:
                if claim(k):
                    event(k, lang, "prefilter", "skip", why=why)
                continue
            if fits is not None:
                verdict, why = fits(c)
                if verdict == "wait":
                    continue
                if verdict == "never":
                    if claim(k):
                        event(k, lang, "start", "ok")
                        event(k, lang, "build", "fail", why=why)
                    continue
            if claim(k):
                full = full_candidate(c)
                if full is not None:
                    return full
                event(k, lang, "prefilter", "skip", why="candidate record vanished from the file")
    return None


def peek(lang_list, n):
    """Print what the pool would take next per language (nothing is claimed)."""
    order, by_lang, tiers = ranked(lang_list, None)
    for lang in order:
        print(lang, len(by_lang[lang]), "unclaimed")
        for c in by_lang[lang][:n]:
            print("   tier", tiers.get(repo_of(key_of(c)), 1), "boost" if c.get("cap_boost") else "     ", key_of(c))


# -------------------------------------------------------------------------------------------- snapshot
SUB_DEPTH = 3     # nested submodules followed (c/cpp only)
SUB_MAX = 80      # [invented] submodule fetches per snapshot (a runaway .gitmodules); further ones count as failed
SUB_FETCH_TIMEOUT = 600
# Time budget of all submodule fetches of one snapshot: the superproject's own fetch may take 3 tries x 900 s (snapshot() below), the submodules
# get the same again.  [operational bound, derived from that fetch budget]  Without it the worst case is SUB_MAX x 3 x SUB_FETCH_TIMEOUT = 40 h.
SUB_BUDGET_S = 3 * 900
SUB_PATH = re.compile(r"^submodule\.(.+)\.(path|url)$")


def _git_out(dest, *args, timeout=120):
    try:
        p = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(dest), *args], capture_output=True, timeout=timeout, env=DOCKER_ENV)
        return p.returncode, p.stdout.decode(errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return 124, ""


def sub_url(url, base):
    """A submodule's clone URL: relative URLs are resolved against the superproject's URL like git does, scp-like and git:// / ssh:// forms
    become https://, an http:// URL stays as it is (some hosts serve git over plain http only; sub_fallback gives its https twin).
    None when it is something else (a local path)."""
    url, b = url.strip(), base.rstrip("/")
    if url.startswith(("./", "../")):
        while True:
            if url.startswith("./"):
                url = url[2:]
            elif url.startswith("../"):
                url = url[3:]
                if "/" in b.split("//", 1)[-1]:
                    b = b.rsplit("/", 1)[0]
            else:
                break
        return b + "/" + url
    m = re.match(r"^(?:git|ssh|git\+ssh)://(?:[\w.-]+@)?([\w.-]+)(?::\d+)?/(.+)$", url) or re.match(r"^(?:[\w.-]+@)?([\w.-]+):(?!//)(.+)$", url)
    if m:
        return "https://%s/%s" % (m.group(1), m.group(2).lstrip("/"))
    return url if url.startswith(("https://", "http://")) else None


def sub_fallback(url):
    """the https twin of an http:// submodule URL (tried when the URL as written does not fetch), else None"""
    return "https://" + url[len("http://"):] if url and url.startswith("http://") else None


def _tree_bytes(path, skip_git=True):
    """bytes of the regular files under `path` (a symlink is not followed; `.git` skipped: the snapshot drops it)"""
    n = 0
    for root, dirs, files in os.walk(path):
        if skip_git:
            dirs[:] = [d for d in dirs if d != ".git"]
        for f in files:
            try:
                st = os.lstat(os.path.join(root, f))
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                n += st.st_size
    return n


def populate_submodules(dest, base_url, log, stats, depth=1):
    """Fetch the gitlinks of the checkout at `dest` (c/cpp: their libraries are often vendored as submodules, and a snapshot without them
    does not build): .gitmodules -> gitlink sha (git ls-tree) -> git fetch --depth=1 <url> <sha> into the path, 3 tries, then nested ones
    (depth <= SUB_DEPTH); the submodule's .git is dropped.  A submodule that cannot be fetched is logged and skipped.  `stats`: {ok, failed, failed_paths},
    optionally {bytes: size of the checkout so far, deadline: time.time() after which no more fetches are started}.  The running size is checked after
    every fetch and checkout: over MAX_SNAPSHOT_MB the snapshot fails there, not after all submodules were fetched."""
    if not (Path(dest) / ".gitmodules").is_file():
        return
    rc, out = _git_out(dest, "config", "-f", ".gitmodules", "-z", "--list")
    mods = {}
    for ent in out.split("\0") if rc == 0 else []:
        key, _, val = ent.partition("\n")
        m = SUB_PATH.match(key)
        if m:
            mods.setdefault(m.group(1), {})[m.group(2)] = val.strip()
    for name, kv in sorted(mods.items()):
        path = os.path.normpath(kv.get("path", "")).replace(os.sep, "/")
        if not kv.get("url") or not path or path.startswith(("..", "/", ".git")):
            continue
        rc, ls = _git_out(dest, "ls-tree", "HEAD", "--", path)
        m = re.match(r"160000 commit ([0-9a-f]{40})\t", ls)
        if rc != 0 or not m:
            continue   # not a gitlink at this commit (a stale .gitmodules entry)
        url, sha, sub = sub_url(kv["url"], base_url), m.group(1), Path(dest) / path
        ok = False
        dl = stats.get("deadline")
        if url and dl is not None and time.time() >= dl and not stats.get("timed_out"):
            stats["timed_out"] = True
            with open(log, "a", encoding="utf-8") as fh:
                fh.write("swemera: submodule time budget (%d s) used up: the remaining submodules are not fetched\n" % SUB_BUDGET_S)
        if url and stats["ok"] + stats["failed"] < SUB_MAX and not stats.get("timed_out"):
            sub.mkdir(parents=True, exist_ok=True)
            run(["git", "init", "-q", str(sub)], log=log)
            run(["git", "-c", "safe.directory=*", "-C", str(sub), "remote", "add", "origin", url], log=log)
            for cand_url in [u for u in (url, sub_fallback(url)) if u]:     # as written first, an http:// URL's https twin after it
                if cand_url != url:
                    run(["git", "-c", "safe.directory=*", "-C", str(sub), "remote", "set-url", "origin", cand_url], log=log)
                for attempt in range(3):
                    left = SUB_FETCH_TIMEOUT if dl is None else min(SUB_FETCH_TIMEOUT, dl - time.time())
                    if left < 1:
                        rc = 124
                        break
                    rc, _ = run(["git", "-c", "safe.directory=*", "-C", str(sub), "fetch", "-q", "--depth=1", "--no-tags", "origin", sha], timeout=int(left), log=log)
                    if rc == 0:
                        break
                    time.sleep(3 * (attempt + 1))
                if rc == 0:
                    url = cand_url      # the URL that worked: the base of its own nested submodules, and the one the log line names
                    break
                if dl is not None and dl - time.time() < 1:     # the time budget is gone: no use trying the twin
                    break
            if rc == 0 and "bytes" in stats:    # the objects of the fetch bound the checkout; a multi-GB submodule is not checked out
                if stats["bytes"] + _tree_bytes(sub / ".git", skip_git=False) > MAX_SNAPSHOT_MB * 1024 * 1024:
                    raise Fail("snapshot", f"snapshot too big: submodule {path} passes {MAX_SNAPSHOT_MB} MB")
            if rc == 0:
                rc, _ = run(["git", "-c", "safe.directory=*", "-C", str(sub), "-c", "core.autocrlf=false", "-c", "core.longpaths=true", "checkout", "-q", "--force", "FETCH_HEAD"],
                            timeout=SUB_FETCH_TIMEOUT, log=log)
                ok = rc == 0
            if ok and "bytes" in stats:
                stats["bytes"] += _tree_bytes(sub)
                if stats["bytes"] > MAX_SNAPSHOT_MB * 1024 * 1024:
                    raise Fail("snapshot", f"snapshot too big: {stats['bytes'] >> 20} MB after submodule {path}")
        stats["ok" if ok else "failed"] += 1
        if not ok:
            stats["failed_paths"].append(path)
        with open(log, "a", encoding="utf-8") as fh:
            fh.write("swemera: submodule %s %s %s -> %s\n" % (path, url, sha[:12], "ok" if ok else "FAILED"))
        if ok and depth < SUB_DEPTH:
            populate_submodules(sub, url, log, stats, depth + 1)
        shutil.rmtree(sub / ".git", ignore_errors=True)


def snapshot(c, dest: Path, log, info=None):
    """`info` (optional dict) receives {"submodules": {"ok": n, "failed": m}} for c/cpp repositories that have submodules."""
    rmtree(dest)
    dest.mkdir(parents=True)
    url = c["repo_url"].rstrip("/") + ".git"
    base = c["base_commit"]
    rc, _ = run(["git", "init", "-q", str(dest)], log=log)
    run(["git", "-c", "safe.directory=*", "-C", str(dest), "remote", "add", "origin", url], log=log)
    for attempt in range(3):
        rc, out = run(["git", "-c", "safe.directory=*", "-C", str(dest), "fetch", "-q", "--depth=1", "--no-tags", "origin", base], timeout=900, log=log)
        if rc == 0:
            break
        time.sleep(5 * (attempt + 1))
    if rc != 0:
        raise Fail("snapshot", "fetch failed", tail=out[-300:])
    rc, out = run(["git", "-c", "safe.directory=*", "-C", str(dest), "-c", "core.autocrlf=false", "-c", "core.longpaths=true", "checkout", "-q", "--force", "FETCH_HEAD"], timeout=900, log=log)
    if rc != 0:
        raise Fail("snapshot", "checkout failed", tail=out[-300:])
    rc, head = run(["git", "-c", "safe.directory=*", "-C", str(dest), "rev-parse", "HEAD"])
    if head.strip() != base:
        raise Fail("snapshot", "HEAD mismatch " + head.strip())
    if c.get("lang") in CC_LANGS and (dest / ".gitmodules").is_file():
        stats = {"ok": 0, "failed": 0, "failed_paths": [], "bytes": _tree_bytes(dest), "deadline": time.time() + SUB_BUDGET_S}
        populate_submodules(dest, url, log, stats)
        if info is not None:
            info["submodules"] = {"ok": stats["ok"], "failed": stats["failed"]}
    shutil.rmtree(dest / ".git", ignore_errors=True)
    size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    if size > MAX_SNAPSHOT_MB * 1024 * 1024:
        raise Fail("snapshot", f"snapshot too big {size >> 20} MB")
    return size


# ------------------------------------------------------------------------------------------ env image
FREEZE_SH = r"""#!/bin/sh
out=/opt/swemera/frozen-out; rm -rf "$out"; mkdir -p "$out/files"
if command -v pip >/dev/null 2>&1; then pip freeze 2>/dev/null | grep -v '^-e ' | grep -v ' @ ' > "$out/pip.txt" || true; fi
cd /testbed || exit 0
for f in composer.lock package-lock.json yarn.lock pnpm-lock.yaml Cargo.lock go.sum gradle.lockfile Gemfile.lock packages.lock.json; do
  find . -name "$f" -not -path '*/node_modules/*' -not -path './vendor/*' -not -path './target/*' 2>/dev/null | while read -r p; do
    git ls-files --error-unmatch "$p" >/dev/null 2>&1 || { mkdir -p "$out/files/$(dirname "$p")"; cp "$p" "$out/files/$p"; }
  done
done
exit 0
"""

DOCKERFILE_ENV = """FROM --platform=linux/amd64 {base}
USER root
{prelude}COPY tools/ /tools/
COPY task/build.sh /task/build.sh
COPY opt-swemera/ /opt/swemera/
RUN chmod +x /tools/* /task/build.sh /opt/swemera/* \\
 && ln -sf /tools/apply-patch /usr/local/bin/apply-patch \\
 && ln -sf /tools/eval-before /usr/local/bin/eval-before \\
 && ln -sf /tools/eval-after /usr/local/bin/eval-after \\
 && ln -sf /tools/eval-gold /usr/local/bin/eval-gold \\
 && ln -sf /task/build.sh /usr/local/bin/repo-build \\
 && mkdir -p /patch /results
COPY testbed/ /testbed/
WORKDIR /testbed
RUN find /testbed -not -path '/testbed/.git' -not -path '/testbed/.git/*' -exec touch -h -d '2020-01-01 00:00:00' {{}} + 2>/dev/null || true
RUN git config --global --add safe.directory '*' \\
 && git init -q . && git add -A \\
 && git -c user.email=task@local -c user.name=task commit -q -m 'task snapshot' --no-verify
COPY frozen/ /opt/swemera/frozen/
{depcache}RUN if [ -d /opt/swemera/frozen/files ]; then cp -rn /opt/swemera/frozen/files/. /testbed/ 2>/dev/null || true; fi; \\
    if [ -f /opt/swemera/frozen/pip.txt ]; then export PIP_CONSTRAINT=/opt/swemera/frozen/pip.txt; fi; \\
    timeout -k 30 {build_timeout} /task/build.sh
RUN /opt/swemera/freeze.sh
COPY task/test.sh /task/test.sh
RUN chmod +x /task/test.sh && ln -sf /task/test.sh /usr/local/bin/repo-test
ENTRYPOINT ["/tools/entrypoint"]
"""


CC_LANGS = ("c", "cpp")


def _ccdeps():
    """The C/C++ dependency resolver (ccdeps.py next to this file); imported when a c/cpp task needs it, so the other languages never touch it."""
    import ccdeps
    return ccdeps


def env_prelude(plan) -> str:
    """Dockerfile lines (after `USER root`) that install the packages / CMake release a c/cpp plan asks for; '' for every other plan."""
    apt, cmake = tuple(getattr(plan, "apt", ()) or ()), getattr(plan, "cmake", "") or ""
    if getattr(plan, "lang", None) not in CC_LANGS or not (apt or cmake):
        return ""
    cc = getattr(plan, "cc", "") or ""
    text = _ccdeps().prelude(sorted(apt), cmake, cc) if cc else _ccdeps().prelude(sorted(apt), cmake)
    return text if not text or text.endswith(chr(10)) else text + chr(10)


SNAPSHOT_ADD = " && git init -q . && git add -A \\\n"
SNAPSHOT_ADD_FORCE = " && git init -q . && git add -A -f \\\n"


IMAGE_BUILD_RUN = "timeout -k 30 {build_timeout} /task/build.sh"


def env_template(plan) -> str:
    """DOCKERFILE_ENV for `plan`.  c/cpp: the snapshot commit uses `git add -A -f`.  At that point /testbed holds only the fetched upstream
    files (and fetched submodule contents), so -f tracks exactly what upstream tracks, including files that a .gitignore pattern also
    matches (libinjection: Makefile, install-sh, *.html); untracked ones would be deleted by every eval step's `git clean -fdx`.  Every
    other language keeps DOCKERFILE_ENV unchanged."""
    if getattr(plan, "lang", None) not in CC_LANGS:
        return DOCKERFILE_ENV
    assert SNAPSHOT_ADD in DOCKERFILE_ENV and IMAGE_BUILD_RUN in DOCKERFILE_ENV
    # SWEMERA_IMAGE_BUILD=1 marks the image build: only there cctestexes.py (langs.MAKE_BUILD, ninja_build_tolerant) may tolerate a failing build and record what it
    # tolerated; a later repo-build tolerates exactly that record
    return DOCKERFILE_ENV.replace(SNAPSHOT_ADD, SNAPSHOT_ADD_FORCE).replace(IMAGE_BUILD_RUN, "SWEMERA_IMAGE_BUILD=1 " + IMAGE_BUILD_RUN)


def render_env(base, plan, depcache=""):
    return env_template(plan).format(base=base, build_timeout=BUILD_TIMEOUT, depcache=depcache, prelude=env_prelude(plan))


def write_ctx(ctx: Path, plan, base_ref: str, frozen_src: Path | None = None, depcache: Path | None = None):
    """Everything of the build context except testbed/.  `depcache`: a dependency-cache tar to restore before the build (live
    builds only; the stored recipe never references it)."""
    for sub in ("tools", "task", "opt-swemera", "frozen"):
        rmtree(ctx / sub)
    shutil.copytree(DG / "envtools", ctx / "tools")
    write(ctx / "task" / "build.sh", "#!/usr/bin/env bash\nset -e\ncd /testbed\n" + plan.build + "\n", 0o755)
    # The test command runs exactly like the Harbor verifier runs command_test (tests/run_tests.py: subprocess shell=True, i.e.
    # /bin/sh, no `set -e`), so a bash-only construct fails here and not first at the gate (ruby-00014: bash arrays, E2E passed,
    # oracle reward 0).
    write(ctx / "task" / "test.sh", "#!/bin/sh\ncd /testbed\n" + plan.test + "\n", 0o755)
    for rel, (content, mode) in getattr(langs, "OPT_FILES", {"merge_junit.py": (langs.MERGE_JUNIT, 0o755), "nextest.toml": (langs.NEXTEST_TOML, 0o644)}).items():
        write(ctx / "opt-swemera" / rel, content, mode)
    if getattr(plan, "lang", None) in CC_LANGS:   # ccjunit.py / ccsync.py: only the c/cpp images carry them
        for rel, (content, mode) in getattr(langs, "cc_opt_files", dict)().items():
            write(ctx / "opt-swemera" / rel, content, mode)
    write(ctx / "opt-swemera" / "freeze.sh", FREEZE_SH, 0o755)
    (ctx / "frozen").mkdir()
    if frozen_src and frozen_src.exists():
        shutil.copytree(frozen_src, ctx / "frozen", dirs_exist_ok=True)
    write(ctx / "frozen" / ".keep", "")
    (ctx / DEPCACHE_NAME).unlink(missing_ok=True)
    if depcache:
        try:
            os.link(depcache, ctx / DEPCACHE_NAME)
        except OSError:
            shutil.copyfile(depcache, ctx / DEPCACHE_NAME)
    write(ctx / "Dockerfile.env", render_env(base_ref, plan, ("ADD %s /\n" % DEPCACHE_NAME) if depcache else ""))


DEPCACHE = DG / "depcache"
DEPCACHE_NAME = "depcache.tar"
DEPCACHE_MAX_MB = int(os.environ.get("DG_DEPCACHE_MAX_MB", "2500"))  # per repo; larger caches are not kept (operational cap, disk/IO)
_boost_memo = [0.0, frozenset()]


def boost_repos():
    """Repos with at least one cap_boost candidate (many PRs at nearby base commits): their tasks share one dependency cache."""
    if time.time() - _boost_memo[0] > 600:
        try:
            _boost_memo[:] = [time.time(), frozenset(repo_of(key_of(c)) for c in load_index(langs.PRIORITY) if c.get("cap_boost"))]
        except Exception:  # noqa: BLE001
            _boost_memo[0] = time.time()
    return _boost_memo[1]


def depcache_for(key):
    """The stored dependency cache of this task's repo, or None."""
    repo = repo_of(key)
    p = DEPCACHE / (repo + ".tar")
    return p if repo in boost_repos() and p.exists() else None


DEPCACHE_SH = r'''cd / || exit 3
paths=""
for h in root home/*; do for s in $DC_HOME; do [ -d "$h/$s" ] && paths="$paths $h/$s"; done; done
for s in $DC_ABS; do [ -d "$s" ] && paths="$paths $s"; done
[ -n "$paths" ] || exit 3
kb=$(du -sk $paths 2>/dev/null | awk '{s+=$1} END {print s+0}')
[ "$kb" -le "$DC_MAXKB" ] || { echo "$kb" >&2; exit 4; }
parents=$(for p in $paths; do d=$(dirname "$p"); while [ "$d" != . ] && [ "$d" != / ]; do echo "$d"; d=$(dirname "$d"); done; done | sort -u)
exec tar cf - --no-recursion $parents --recursion $paths
'''


def depcache_save(tag, key):
    """After the first successful build of a cap_boost repo: keep the image's dependency/build caches on the workspace so the repo's next
    tasks skip the downloads.  Best effort.  -> 'off' | 'have' | 'none' | 'toobig' | 'error' | 'saved'"""
    repo = repo_of(key)
    if repo not in boost_repos():
        return "off"
    final, skip = DEPCACHE / (repo + ".tar"), DEPCACHE / (repo + ".skip")
    if final.exists():
        return "have"
    if skip.exists():
        return "toobig"
    DEPCACHE.mkdir(parents=True, exist_ok=True)
    part = DEPCACHE / ("%s.tar.%d.part" % (repo, os.getpid()))
    cmd = ["docker", "run", "--rm", "--user", "0", "--entrypoint", "sh",
           "-e", "DC_HOME=" + " ".join(getattr(langs, "DEPCACHE_HOME_DIRS", ())), "-e", "DC_ABS=" + " ".join(getattr(langs, "DEPCACHE_ABS_DIRS", ())),
           "-e", "DC_MAXKB=%d" % (DEPCACHE_MAX_MB * 1024), tag, "-c", DEPCACHE_SH]
    try:
        with open(part, "wb") as fh:
            p = subprocess.run(cmd, stdout=fh, stderr=subprocess.PIPE, env=DOCKER_ENV, timeout=900)
        if p.returncode == 0 and part.stat().st_size > 0:
            os.replace(part, final)
            return "saved"
        part.unlink(missing_ok=True)
        if p.returncode == 4:
            write(skip, p.stderr.decode(errors="replace").strip() + " KB > %d MB\n" % DEPCACHE_MAX_MB)
            return "toobig"
        return "none" if p.returncode == 3 else "error"
    except Exception:  # noqa: BLE001
        part.unlink(missing_ok=True)
        return "error"


def _drop_failed_build_layers(log, offset=0):
    """The legacy builder keeps the intermediate images of a failed build (the failing step's container is removed by
    --force-rm).  Only the steps of the LAST attempt in the log, from the first task-specific one on, are ours to remove: the
    c/cpp prelude (apt install / CMake download: its package list differs per task and per repair round, ~1-2 GB a layer), or
    else `COPY testbed/`.  Every attempt of the log counts (build_env retries; a later attempt may die before its own COPY while an earlier one left
    its layers).  Remove those, newest first and without pruning parents.  The earlier steps are the build cache shared
    with other tasks' builds, which may be running right now (removing a cached parent under a running build fails it with
    "unknown parent image ID", seen 2026-10-31).  An image with children just fails to remove.
    `offset`: where the failed build_env call starts in the log (an earlier call's layers were dealt with when it failed; process() sweeps what is left)."""
    try:
        size = os.path.getsize(log)
        with open(log, "rb") as fh:
            fh.seek(max(offset, size - 32 * 1024 * 1024))
            data = fh.read()
    except OSError:
        return
    marks = [b": COPY testbed/ /testbed/"]
    try:
        import ccdeps
        marks += [(": " + m).encode() for m in (ccdeps.PRELUDE_APT_RUN, ccdeps.PRELUDE_CMAKE_RUN)]
    except ImportError:
        pass
    head = BUILD_ATTEMPT.encode()
    parts = data.split(head)[1:] if head in data else [data]    # one part per attempt (a log without headers: one)
    doomed = []
    for part in reversed(parts):
        s1 = list(re.finditer(rb"^Step 1/\d+ : ", part, re.M))
        if s1:
            part = part[s1[-1].start():]
        hits = [x for x in (part.find(m) for m in marks) if x >= 0]
        if hits:
            doomed += [i.decode() for i in reversed(re.findall(rb"---> ([0-9a-f]{12})\b", part[min(hits):])) if i.decode() not in doomed]
    for img in doomed:
        rc, tags = docker("image", "inspect", "--format", "{{json .RepoTags}}", img, timeout=60)
        if rc == 0 and tags.strip() in ("null", "[]"):
            docker("rmi", "--no-prune", img, timeout=300)


_STEP = re.compile(rb"^Step \d+/\d+ : (.*)$")
_LAYER = re.compile(rb"^ ---> ([0-9a-f]{12})\s*$")


def _task_marks():
    """instruction prefixes (bytes) of the first task-specific step: the c/cpp prelude's apt / CMake RUN, else `COPY testbed/` (as in _drop_failed_build_layers)"""
    marks = [b"COPY testbed/ /testbed/"]
    try:
        import ccdeps
        marks += [m.encode() for m in (ccdeps.PRELUDE_APT_RUN, ccdeps.PRELUDE_CMAKE_RUN)]
    except ImportError:
        pass
    return marks


def created_layers(data, marks=None):
    """Ids (12 hex), newest last, of the image layers a legacy build log says this build created and that are specific to the task: from the first
    task-specific step of each build on (`marks`), ended by a ` ---> <id>` of a step that ran, not ` ---> Using cache`.  The steps before it
    (`COPY task/build.sh`, `COPY opt-swemera/`, `RUN chmod ...`) are the same for every task of a language: another build may have a cache hit on
    them right now, and nothing (no child, no container) would show it."""
    marks = _task_marks() if marks is None else marks
    out, cur, cached, ins, started = [], None, False, b"", False
    def close():
        if cur and started and not cached and not ins.startswith(b"FROM"):
            out.append(cur.decode())
    for line in data.split(b"\n"):
        m = _STEP.match(line)
        if m:
            close()
            cur, cached, ins = None, False, m.group(1)
            if ins.startswith(b"FROM"):
                started = False
            elif any(ins.startswith(x) for x in marks):
                started = True
        elif line.startswith(b" ---> Using cache"):
            cached = True
        else:
            m = _LAYER.match(line)
            if m:
                cur = m.group(1)
    close()
    return out


def sweep_task_layers(key):
    """Remove every image layer this task's own builds created (build*.log of its log directory), newest first and without pruning parents.  The
    legacy builder keeps the layers of failed attempts, of the rounds of a repair loop that later succeeded and of a rebuilt E2E image: the c/cpp
    apt preludes are up to 1.6 GB each (measured on the host, 2026-11-10: ~25 MB per processed task, 65 GB over a full run).  Kept: anything tagged,
    the layers of other tasks (cache hits are not 'created') and the steps before the first task-specific one (shared by every task of a language: another
    build may be on them this moment).  `rmi` without -f refuses an image with children or one a container was started from, which protects a tagged env
    image's chain and a layer another task's build already sits on."""
    logs = sorted((LOGS / key).glob("build*.log"), key=lambda f: f.stat().st_mtime)
    ids = []
    for f in logs:
        try:
            size = f.stat().st_size
            with open(f, "rb") as fh:
                fh.seek(max(0, size - 32 * 1024 * 1024))
                ids += [i for i in created_layers(fh.read()) if i not in ids]
        except OSError:
            continue
    removed = 0
    for img in reversed(ids):
        rc, tags = docker("image", "inspect", "--format", "{{json .RepoTags}}", img, timeout=60)
        if rc != 0 or tags.strip() not in ("null", "[]"):
            continue                       # gone already, or tagged
        if docker("rmi", "--no-prune", img, timeout=300)[0] == 0:
            removed += 1
    if ids:
        event(key, "", "layers_swept", "ok", created=len(ids), removed=removed)
    return removed




# ---------------------------------------------------------------------------------------------- disk watchdog
# Admission (RESERVE_GB against MIN_FREE_GB) only decides what is started; nothing limited a running step: a legacy-builder RUN step
# container grew to 47 GB in ~16 min (~3 GB/min, matplotplusplus-351) on the shared disk, and E2E containers rebuild in their writable layer.
# The legacy builder commits a finished RUN step by copying its writable layer into a new image layer: that needs as much free disk again, cannot
# be cancelled, and the step container stays (stopped, exit code 0) until the commit is done ("Removed intermediate container" is logged after).
# So a running step can only be stopped BEFORE it ends.  `disk_watchdog` (a thread of `pipeline.py work`, one pass per DISK_CHECK_S) sizes the
# containers this pool started (docker inspect --size, SizeRw) and applies the rules below, one kill per pass, then re-measures.
# After a step's commit its container is removed, so the commit's extra copy is a transient (free drops by the step's size s while the layer is copied
# and comes back when the rw layer is removed).  Killing a running step therefore improves (free - reserved) by about 2p: it frees p now and removes p
# from the future transient.  F = free, p_i = the projected size of our running step i, reserved = sum p_i + the committing steps' last sizes (an
# overestimate: part of it is already copied and we cannot measure how much) + the other pools' reservations.
# F >= MIN_FREE_GB, v = the largest running step, p_v its projected size:
#   R1 (own commit): p_v > F - MIN -> kill v; its own commit cannot fit even if nothing else commits.  Looks at nothing else.
#   R2 (hole): hole = MIN - (F - reserved).  hole > 0 and p_v >= hole -> kill v; hole > 0 and p_v < hole -> kill nothing (`disk_hole_unfixable`
#      once per state): the hole comes from many small steps or other pools, and each of their commits fits on its own.
# F < MIN_FREE_GB (shortfall S = MIN - F): only these.
#   L1 (no commit of ours or another pool's under way): kill the largest of our running containers if all of ours together cover S, else
#      `disk_low_foreign` (another tenant took the space; killing our work would not bring it back).
#   L2 (a commit under way): candidates are our running containers whose growth rate, from at least two samples, is > 0; kill the largest only if
#      the candidates together cover S, else `disk_low_commit`.  (A commit gives its space back by itself; a growing E2E does not.)
# A container whose `rm` timed out stays marked killed and in the reservation; while it is still running on a later pass the rm is issued again in a
# background thread (one at a time per container), without suspending the other rules.
# The task then fails with `build: disk (...)` / `e2e_*: disk (...)` (retry --reason 'disk'); the size is in the `disk_kill` event and admission
# reserves what that task needs next time (reserved_gb / _fits).
# Sizing cost: `inspect --size` walks the layer.  A container is re-measured no sooner than max(DISK_CHECK_S, DISK_DUTY x the time its last
# measurement took), so a slow walk costs at most 1/DISK_DUTY of the time; between two measurements its size is projected from its own last two samples.
# A measurement runs in its own thread; a pass waits at most DISK_CHECK_S for them, so one slow inspect never stalls the pass (its container is judged
# on the earlier samples, and it is not asked again until the slow one answers).
DISK_CHECK_S = 30      # the growth to bound: ~3 GB/min measured -> ~1.5 GB between two passes, under a tenth of MIN_FREE_GB
DISK_DUTY = 10         # [tunable] at most 1/10 of the time spent inside one container's `inspect --size`; the projection covers the longer gap
INSPECT_SIZE_TIMEOUT = 300   # unchanged from the earlier watchdog (a measurement thread, never waited for longer than DISK_CHECK_S)
RM_TIMEOUT = 300             # unchanged: removing a 40+ GB writable layer is the one call a pass must wait for
# another pool's reservation file older than this is ignored.  A pass publishes first, then waits: the cheap inspect (<= DISK_CHECK_S), the measurements
# (<= DISK_CHECK_S) and a kill's `rm` (<= RM_TIMEOUT); the next pass comes DISK_CHECK_S later.  (Derived from those constants.)
RESERVE_STALE_S = 3 * DISK_CHECK_S + RM_TIMEOUT
# E2E and quickcheck containers run on a user-defined network, like Harbor's verifier (its per-trial compose network).  On the default bridge
# a container gets the host's resolv.conf (no options); on a user-defined network docker's embedded DNS: `nameserver 127.0.0.11`,
# `options edns0 trust-ad ndots:0`.  ndots:0 changes search-domain behaviour (c-ares-552's mock SearchDomains tests passed on the bridge and
# failed in the gate).  One network per host, shared by every pool process on it.
E2E_NETWORK = os.environ.get("DG_E2E_NETWORK", "swemera-datagen-e2e")
_net_lock = threading.Lock()
_net_ready = False


def ensure_e2e_network(force=False) -> bool:
    """Make sure E2E_NETWORK exists (once per process; force = re-check after a `network not found`).  Another worker or pool process may
    create it at the same moment: re-inspect after a failed create."""
    global _net_ready
    with _net_lock:
        if _net_ready and not force:
            return True
        rc, _ = docker("network", "inspect", E2E_NETWORK, timeout=60)
        if rc != 0:
            rc, o = docker("network", "create", E2E_NETWORK, timeout=60)
            if rc != 0:
                rc2, _ = docker("network", "inspect", E2E_NETWORK, timeout=60)
                if rc2 != 0:
                    print(f"cannot create docker network {E2E_NETWORK}: {o[-300:]}")
                    return False
        _net_ready = True
        return True


def docker_run_on_e2e_net(*args, timeout=None):
    """Run on the local E2E network, recreating a missing network once."""
    name = args[args.index("--name") + 1] if "--name" in args else None
    ensure_e2e_network()
    for attempt in (0, 1):
        rc, o = docker("run", "--network", E2E_NETWORK, *args, timeout=timeout)
        if rc != 0 and name:
            docker("rm", "-f", name, timeout=120)
        if rc != 0 and attempt == 0 and "network" in o and "not found" in o:
            ensure_e2e_network(force=True)
            continue
        break
    return rc, o


POOL_LABEL = "swemera.dg-pool"       # label of every E2E container of this pool (value JIT_ID, unique per process), re-checked before a kill
RESERVE_DIR = STATE / "disk-reserve"  # one file per live pool: <host>.<JIT_ID>.json, rewritten every pass (two pools overlap during a hand-over)
_RUNNING_IN = re.compile(rb"^ ---> Running in ([0-9a-f]{12})\s*$")
_REMOVED = re.compile(rb"^ ---> Removed intermediate container ([0-9a-f]{12})\s*$")
_live_lock = threading.Lock()
_live_builds: dict = {}
_live_e2e: dict = {}
_meas_lock = threading.Lock()
_meas: dict = {}          # full container id -> Meas
_low_note = [None]        # what the last low-free / hole pass logged (an event on a change only, not every 30 s)
_scan_note = [None]       # the same for a failed scan


class LiveBuild:
    """A `docker build` of this pool that is running: its log and where this attempt starts in it."""
    def __init__(self, key, log):
        self.key, self.log, self.killed = key, str(log), None
        try:
            self.offset = os.path.getsize(self.log)
        except OSError:
            self.offset = 0


class LiveE2E:
    def __init__(self, key, lang, name):
        self.key, self.lang, self.name, self.killed = key, lang, name, None


class Meas:
    """What the watchdog knows about one container of ours: kind ("step" = a legacy-builder step, "e2e"), state ("running" / "committing"),
    the last two (time, SizeRw bytes) samples and what the last `inspect --size` cost."""
    def __init__(self, cid, owner, kind):
        self.cid, self.owner, self.kind = cid, owner, kind
        self.state, self.samples, self.cost = "running", [], 0.0
        self.last_start, self.started, self.thread = 0.0, None, None
        self.rm_thread = None      # a re-issued rm of a container marked killed (see disk_guard)

    def interval(self):
        return max(DISK_CHECK_S, DISK_DUTY * self.cost)

    def rate(self):
        """bytes/s, from the last two samples; with one: its size over the container's age; else 0"""
        if len(self.samples) >= 2:
            (t1, s1), (t2, s2) = self.samples[-2:]
            return max(0.0, (s2 - s1) / (t2 - t1)) if t2 > t1 else 0.0
        if self.samples and self.started and self.samples[-1][0] > self.started:
            return self.samples[-1][1] / (self.samples[-1][0] - self.started)
        return 0.0

    def rate2(self):
        """bytes/s measured between two samples (0 with fewer: size over age is no evidence of growth)"""
        return self.rate() if len(self.samples) >= 2 else 0.0

    def last(self):
        return self.samples[-1][1] if self.samples else 0

    def est(self, now):
        """size now (bytes): the last sample grown at the measured rate; a stopped (committing) container does not grow"""
        if not self.samples:
            return 0.0
        return self.last() + (self.rate() * max(0.0, now - self.samples[-1][0]) if self.state == "running" else 0.0)

    def projected(self, now):
        """size (bytes) at the next pass, the next time anything can be decided: the size now (the last sample plus the growth since its age) plus
        the growth over one pass period"""
        return self.est(now) + (self.rate() * DISK_CHECK_S if self.state == "running" else 0.0)


def live_build_begin(key, log):
    lb = LiveBuild(key, log)
    with _live_lock:
        _live_builds[id(lb)] = lb
    return lb


def live_build_end(lb):
    with _live_lock:
        _live_builds.pop(id(lb), None)


def build_step_containers(log, offset):
    """Ids (12 hex) of the legacy builder step containers that this build's own output announced (`---> Running in <id>`) and has not
    removed yet (they are running, or finished and being committed).  The ids come from the output of a `docker build` this pool started,
    so no other tenant's container can be named."""
    live = {}
    try:
        with open(log, "rb") as fh:
            fh.seek(offset)
            for line in fh:
                if line[:6] != b" ---> ":
                    continue
                m = _RUNNING_IN.match(line)
                if m:
                    live[m.group(1)] = True
                    continue
                m = _REMOVED.match(line)
                if m:
                    live.pop(m.group(1), None)
    except OSError:
        return []
    return [k.decode() for k in live]


def _started_at(s):
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)", s or "")
    if not m or int(m.group(1)) < 2000:
        return None
    return calendar.timegm(tuple(int(x) for x in m.groups()) + (0, 0, 0))


def _measure(m, t_sample):
    t0 = time.time()
    rc, o = docker("inspect", "--size", "--format", "{{.SizeRw}}", m.cid, timeout=INSPECT_SIZE_TIMEOUT)
    cost = time.time() - t0
    with _meas_lock:
        m.cost = cost
        if rc == 0 and o.strip().isdigit():
            m.samples = (m.samples + [(t_sample, int(o.strip()))])[-2:]
        m.thread = None


def disk_scan(now):
    """-> [Meas] of the containers this pool started that exist: running ones (build steps, E2E) and build steps that finished and are being
    committed; None when the listing failed.  Sizes are refreshed here (see the section comment).  One cheap `docker inspect` of a few ids; `docker ps -s` walks every
    container of the host and takes a minute."""
    t_pass = time.time()
    with _live_lock:
        builds, e2es = list(_live_builds.values()), list(_live_e2e.values())
    by_ref = {}
    for lb in builds:
        for cid in build_step_containers(lb.log, lb.offset):
            by_ref[cid] = lb
    for le in e2es:
        by_ref[le.name] = le
    items, seen = [], set()
    if by_ref:
        fmt = ("{{.Id}}|{{.Name}}|{{.State.Running}}|{{.State.ExitCode}}|{{index .Config.Labels \"" + POOL_LABEL + "\"}}|{{.State.StartedAt}}")
        rc, out = docker("inspect", "--format", fmt, *by_ref, timeout=DISK_CHECK_S)     # a missing id/name prints an error line, the others still come
        if rc != 0 and not any(len(ln.split("|")) == 6 for ln in out.splitlines()) and "No such" not in out:
            return None           # the daemon did not answer (timeout, error): know nothing this pass (keep every sample and the reservation, decide nothing)
        for line in out.splitlines():
            f = line.split("|")
            if len(f) != 6:
                continue
            cid, name, running, exit_code, label, started = f[0], f[1].lstrip("/"), f[2], f[3], f[4], f[5]
            owner = by_ref.get(name) or next((o for k, o in by_ref.items() if len(k) == 12 and cid.startswith(k)), None)
            if owner is None:
                continue
            e2e_owner = isinstance(owner, LiveE2E)
            if e2e_owner and label != JIT_ID:
                continue
            if running == "true":
                state = "running"
            elif not e2e_owner and exit_code == "0":
                state = "committing"      # a finished step that is still there: the builder is copying its layer into the image
            else:
                continue
            with _meas_lock:
                m = _meas.get(cid)
                if m is None:
                    m = _meas[cid] = Meas(cid, owner, "e2e" if e2e_owner else "step")
                m.owner, m.state, m.started = owner, state, _started_at(started)
            seen.add(cid)
            items.append(m)
    with _meas_lock:
        for cid in [c for c in _meas if c not in seen]:
            del _meas[cid]
    launched = []
    for m in items:
        with _meas_lock:
            if m.thread is not None:
                continue
            due = not m.samples or (m.state == "running" and now - m.last_start >= m.interval())
            if not due:
                continue
            m.last_start = now
            th = m.thread = threading.Thread(target=_measure, args=(m, now), daemon=True, name="disk-measure")
        th.start()          # (a local: the measurement may finish and clear m.thread before this line ends)
        launched.append(th)
    for th in launched:
        th.join(max(0.0, DISK_CHECK_S - (time.time() - t_pass)))
    return items


def _reservation_path():
    return RESERVE_DIR / f"{HOST}.{JIT_ID}.json"


def publish_reservation(gb, committing, now):
    """this pool's share for the other pools of the host (atomic: a reader never sees half a file)"""
    try:
        RESERVE_DIR.mkdir(parents=True, exist_ok=True)
        p = _reservation_path()
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"ts": now, "host": HOST, "gb": round(gb, 2), "committing": committing}))
        os.replace(tmp, p)
    except OSError:
        pass


def retire_reservation():
    try:
        _reservation_path().unlink()
    except OSError:
        pass


def foreign_reservations(now):
    """-> (GB, number of commits in progress) that other live pools of this host announced"""
    gb, commits = 0.0, 0
    try:
        files = list(RESERVE_DIR.glob(f"{HOST}.*.json"))
    except OSError:
        return 0.0, 0
    for p in files:
        if p == _reservation_path():
            continue
        try:
            d = json.loads(p.read_text())
            if d.get("host") == HOST and now - float(d["ts"]) <= RESERVE_STALE_S:
                gb += float(d["gb"])
                commits += int(d.get("committing", 0))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return gb, commits


def _free_gb():
    return shutil.disk_usage("/").free / 2**30


def _kill(m, free, now, rule, reserved, n_cands):
    gb, owner = m.est(now) / 2**30, m.owner
    t0 = time.time()
    owner.killed = f"disk (writable layer {gb:.1f} GB, free {free:.1f} GB)"
    rc, _ = docker("rm", "-f", m.cid, timeout=RM_TIMEOUT)
    if rc not in (0, 124):
        owner.killed = None       # already gone / not removable: if the step finished meanwhile, its build must not be failed for a kill that did not happen
    # (rc 124 = the rm timed out: the daemon may still be removing it, so the mark stays; build_env only believes it when the build failed)
    event(owner.key, getattr(owner, "lang", ""), "disk_kill", "ok", container=m.cid[:12], writable_gb=round(gb, 1), projected_gb=round(m.projected(now) / 2**30, 1),
          free_gb=round(free, 1), reserved_gb=round(reserved, 1), min_free_gb=MIN_FREE_GB, kind=m.kind if m.kind == "e2e" else "build", rule=rule, rc=rc,
          sec=round(time.time() - t0, 1), candidates=n_cands)
    return rc if rc != 124 else 0, gb


def _reissue(m, free, now, reserved):
    """a container marked killed whose rm timed out and that is still running: remove it again"""
    t0 = time.time()
    rc, _ = docker("rm", "-f", m.cid, timeout=RM_TIMEOUT)
    event(m.owner.key, getattr(m.owner, "lang", ""), "disk_kill", "ok", container=m.cid[:12], writable_gb=round(m.est(now) / 2**30, 1), free_gb=round(free, 1),
          reserved_gb=round(reserved, 1), min_free_gb=MIN_FREE_GB, kind=m.kind if m.kind == "e2e" else "build", rule="reissue", rc=rc, sec=round(time.time() - t0, 1))
    return rc


def _note(kind, event_name, free, running, now, committing):
    if _low_note[0] != kind:
        _low_note[0] = kind
        event("-", "-", event_name, "ok", free_gb=round(free, 1), min_free_gb=MIN_FREE_GB, ours_gb=round(sum(m.est(now) for m in running) / 2**30, 1),
              committing=committing)


def disk_guard(free_gb=_free_gb, clock=time.time):
    """One watchdog pass (see the section comment).  -> [(container id, writable layer GB, owner key)] killed (at most one)."""
    now = clock()
    items = disk_scan(now)
    if items is None:
        if _scan_note[0] != "timeout":
            _scan_note[0] = "timeout"
            event("-", "-", "disk_watchdog", "ok", error="docker inspect timed out; no decision this pass")
        return []
    _scan_note[0] = None
    free = free_gb()
    live = [m for m in items if m.owner.killed is None]
    running = [m for m in live if m.state == "running" and m.samples]
    steps = [m for m in running if m.kind == "step"]
    commits = [m for m in items if m.state == "committing"]
    stuck = [m for m in items if m.owner.killed is not None and m.state == "running"]      # a kill whose rm timed out
    held = steps + [m for m in stuck if m.kind == "step" and m.samples]
    own = sum(m.projected(now) for m in held) / 2**30 + sum(m.last() for m in commits) / 2**30
    publish_reservation(own, len(commits), now)
    other_gb, other_commits = foreign_reservations(now)
    reserved = own + other_gb
    for m in stuck:           # re-issue in the background (at most one rm in flight per container); the other rules go on in this pass
        with _meas_lock:
            if m.rm_thread is not None and m.rm_thread.is_alive():
                continue
            th = m.rm_thread = threading.Thread(target=_reissue, args=(m, free, now, reserved), daemon=True, name="disk-rm")
        th.start()
    if free >= MIN_FREE_GB:
        if not steps:
            _low_note[0] = None
            return []
        v = max(steps, key=lambda m: m.projected(now))
        pv = v.projected(now) / 2**30
        hole = MIN_FREE_GB - (free - reserved)
        rule = "own_commit" if pv > free - MIN_FREE_GB else "commit_hole" if hole > 0 and pv >= hole else None
        if rule:
            rc, gb = _kill(v, free, now, rule, reserved, len(steps))
            return [(v.cid, gb, v.owner.key)] if rc == 0 else []
        if hole > 0:
            _note("hole_small", "disk_hole_unfixable", free, running, now, len(commits) + other_commits)    # many small steps / other pools make it
        else:
            _low_note[0] = None
        return []
    # free < MIN_FREE_GB: the low-free rules only
    shortfall = MIN_FREE_GB - free
    if commits or other_commits:
        cands = [m for m in running if m.rate2() > 0 and m.est(now) > 0]
        if cands and sum(m.est(now) for m in cands) / 2**30 >= shortfall:
            v = max(cands, key=lambda m: m.est(now))
            rc, gb = _kill(v, free, now, "low_free_commit", reserved, len(cands))
            return [(v.cid, gb, v.owner.key)] if rc == 0 else []
        _note("commit", "disk_low_commit", free, running, now, len(commits) + other_commits)
        return []
    killable = [m for m in running if m.est(now) > 0]
    if killable and sum(m.est(now) for m in killable) / 2**30 >= shortfall:
        v = max(killable, key=lambda m: m.est(now))
        rc, gb = _kill(v, free, now, "low_free", reserved, len(killable))
        return [(v.cid, gb, v.owner.key)] if rc == 0 else []
    _note("foreign", "disk_low_foreign", free, running, now, 0)
    return []


def disk_watchdog(stop):
    """Runs until `stop` is set; main() sets it only after the last worker has exited (a draining pool is still protected)."""
    try:
        while not stop.wait(DISK_CHECK_S):
            try:
                disk_guard()
            except Exception as e:  # noqa: BLE001  the watchdog must not die
                event("-", "-", "disk_watchdog", "ok", error=repr(e)[:200])
    finally:
        retire_reservation()


def build_env(ctx: Path, tag: str, log, extra_s: int = 0):
    try:
        start = os.path.getsize(log)       # this call's part of the log (a repair loop calls build_env once per round)
    except OSError:
        start = 0
    for attempt in range(3):
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"{BUILD_ATTEMPT}{attempt + 1}\n")
        with cpu_slot(4):  # --cpu-quota below
            mem_admit(8)       # --memory below
            lb = live_build_begin(ctx.name, log)
            try:
                rc, out = docker("build", "--force-rm", "--memory", "8g", "--memory-swap", "8g", "--cpu-period", "100000", "--cpu-quota", "400000",
                                 "-f", ctx / "Dockerfile.env", "-t", tag, ctx, timeout=BUILD_TIMEOUT + 900 + extra_s, log=log)
            finally:
                live_build_end(lb)
        if lb.killed and rc != 0:       # the disk watchdog removed the step container: not a verdict on the repository, no retry
            _drop_failed_build_layers(log, start)
            raise Fail("build", lb.killed)
        # Separate transient Docker infrastructure errors from test failures.
        tail = "\n".join(x for x in out[-4000:].split("\n") if not x.startswith(WARM_DIAG))
        # "No such image: sha256:<id>" (verified on the host, 2026-11-10, API and CLI): the daemon cannot create the container of a RUN step whose cached parent
        # layer another task's sweep/cleanup removed in between; the COPY steps fail with "unknown parent image ID" instead
        why = next((w for w in ("unknown parent image ID", "No such image: sha256:", "User limit of inotify instances") if w in tail), None)
        if rc == 0 or why is None:
            break
        event(ctx.name, "", "build_retry", "ok", why=why, attempt=attempt + 1)
        if why.startswith("User limit") and attempt < 2:
            time.sleep(90)
    if rc != 0:
        _drop_failed_build_layers(log, start)
        raise Fail("build", "docker build failed rc=%s" % rc, tail=out[-400:])


# ---------------------------------------------------------------------------------------------- E2E
# c/cpp: the after run (test patch only) goes on to repo-test when repo-build fails in a ninja build tree, so the tests whose targets did build run and the rest are
# missing (command_test builds with keep-going and removes the stale outputs of what did not build: langs.NINJA_STALE_RM; the verifier runs the same command_test).
# Then the after run has results and analyse() can use relaxed f2p.  /results/after_build_failed.txt records that the build had errors.  Without results, or in a
# tree that is not ninja's or the CMake Unix Makefiles one of the variant cmake-ctest+make (that variant's command_test removes the outputs of every CMake target
# before its keep-going build, langs.MAKE_RM_EXES; a plain make / autotools tree cannot tell stale binaries apart), it ends as before: after_error.txt "repo-build failed".
# eval-gold and eval-before are NOT changed: a gold build that fails partially is a failed task, never a quiet loss of pass_to_pass tests.
EVAL_AFTER_CC = """#!/usr/bin/env bash
set -x
cd /testbed
mkdir -p /results
rm -f /results/after_build_failed.txt /opt/swemera/build-graph-failed
git reset --hard HEAD
git clean -fdx
if ! apply-patch tests; then
  echo "apply-patch tests failed" > /results/after_error.txt
  exit 1
fi
if ! repo-build; then
  if [ ! -f /opt/swemera/build/build.ninja ] && ! grep -qs '^CMAKE_GENERATOR:INTERNAL=Unix Makefiles$' /opt/swemera/build/CMakeCache.txt; then
    echo "repo-build failed" > /results/after_error.txt
    exit 1
  fi
  echo "repo-build failed" > /results/after_build_failed.txt
fi
repo-test || true
if [ -f /opt/swemera/build-graph-failed ]; then
  # the test patch breaks the CMake / meson configure: there was no after build at all (command_test's stale removal wrote the marker and removed every
  # executable): not a partial result to relax against, but a failed build, as when repo-build itself fails
  rm -f /results/after_build_failed.txt
  echo "repo-build failed: configure" > /results/after_error.txt
  exit 1
fi
if [ -f /testbed/junit.xml ]; then
  cp /testbed/junit.xml /results/after_junit.xml
elif [ -f /results/after_build_failed.txt ]; then
  echo "repo-build failed" > /results/after_error.txt
  exit 1
else
  echo "junit.xml not found" > /results/after_error.txt
  exit 1
fi
"""
AFTER_BUILD_ERRORS = ("repo-build failed", "junit.xml not found")   # eval-after's after_error.txt when the build or the test run produced nothing
EMPTY_JUNIT = '<?xml version="1.0" encoding="UTF-8"?>\n<testsuites tests="0" failures="0"></testsuites>\n'


def _has_tests(junit: Path) -> bool:
    try:
        return bool(vparse.load_cases(str(junit)))
    except Exception:  # noqa: BLE001  (missing or malformed file)
        return False


EVAL_TIMEOUT_RCS = (124, 137)    # `timeout -k 20 N tool`: 124 when the tool ended after the TERM, 137 when it needed the KILL (128 + 9)


def eval_reason(rc_file: Path, timeout: int, exec_rc):
    """why an eval step left no report and no error file: the eval's own status (`echo $? > /results/<step>.rc`, copied to `rc_file`), not the status of the
    `docker exec` that wraps it (always 0).  -> `timeout after N s (rc 124)` | `eval rc=N` | `rc=<exec rc>` when the status file is missing."""
    try:
        erc = int(rc_file.read_text().strip())
    except (OSError, ValueError):
        return f"rc={exec_rc}"
    if erc in EVAL_TIMEOUT_RCS:
        return f"timeout after {timeout} s (rc {erc})"
    return f"eval rc={erc}"


def e2e(*a, **kw):
    with cpu_slot(2):  # the E2E container runs with --cpus 2 --memory 4g
        mem_admit(4)
        return _e2e(*a, **kw)


def _e2e(tag: str, out: Path, tests_diff: str, gold_diff: str, key: str, log, timeout: int = EVAL_TIMEOUT, lang: str = "-"):
    """before, after, gold, gold2 in one container with the organizers' CPU/RAM limits.  -> dict of junit paths."""
    # every attempt starts from nothing: retry / reclaim / release_stale reuse the directory, and a step whose `docker cp` finds no
    # report would otherwise read the previous attempt's {step}_junit.xml
    rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{container_prefix(key)}{os.getpid()}-{int(time.time()) % 100000}"
    write(out / "tests.diff", tests_diff)
    write(out / "gold.diff", gold_diff)
    le = LiveE2E(key, lang, name)
    with _live_lock:
        _live_e2e[name] = le
    rc, o = docker_run_on_e2e_net("-d", "--name", name, "--label", f"{POOL_LABEL}={JIT_ID}", "--cpus", "2", "--memory", "4g", "--entrypoint", "sleep", tag, "infinity",
                                  timeout=300)
    if rc != 0:
        with _live_lock:
            _live_e2e.pop(name, None)
        raise Fail("e2e", "container start failed", tail=o[-300:])
    exec_failed = False
    try:
        docker("exec", name, "mkdir", "-p", "/patch", "/results", timeout=60)
        for f, dst in (("tests.diff", "/patch/tests.diff"), ("gold.diff", "/patch/gold.diff")):
            rc, o = docker("cp", out / f, f"{name}:{dst}", timeout=120)
            if rc != 0:
                raise Fail("e2e", "docker cp failed", tail=o[-300:])
        (out / "frozen-out").mkdir(exist_ok=True)
        docker("cp", f"{name}:/opt/swemera/frozen-out/.", out / "frozen-out", timeout=120)
        res = {}
        exec_failed = False       # an eval exec that exits non-zero = the container died under it (the eval's own status goes to /results/*.rc)
        for step, tool in (("before", "eval-before"), ("after", "eval-after"), ("gold", "eval-gold"), ("gold2", "eval-gold")):
            t0 = time.time()
            if step == "gold2":
                docker("exec", name, "bash", "-c", "mv /results/gold_junit.xml /results/gold_junit.1.xml; rm -f /results/gold_error.txt", timeout=60)
            if step == "after" and lang in CC_LANGS:
                write(out / "eval-after-cc", EVAL_AFTER_CC, 0o755)
                docker("cp", out / "eval-after-cc", f"{name}:/tmp/eval-after-cc", timeout=60)
                tool = "bash /tmp/eval-after-cc"
            rc, o = docker("exec", name, "bash", "-c",
                           f"timeout -k 20 {timeout} {tool} > /results/{step}.log 2>&1; echo $? > /results/{step}.rc",
                           timeout=timeout + 180)
            exec_failed = exec_failed or rc != 0
            src = "gold" if step == "gold2" else step
            docker("cp", f"{name}:/results/{step}.log", out / f"{step}.log", timeout=300)
            docker("cp", f"{name}:/results/{step}.rc", out / f"{step}.rc", timeout=60)
            docker("cp", f"{name}:/results/{src}_junit.xml", out / f"{step}_junit.xml", timeout=300)
            docker("cp", f"{name}:/results/{src}_error.txt", out / f"{step}_error.txt", timeout=60)
            if step == "after" and lang in CC_LANGS:
                docker("cp", f"{name}:/results/after_build_failed.txt", out / "after_build_failed.txt", timeout=60)
            dur = round(time.time() - t0)
            jx = out / f"{step}_junit.xml"
            if jx.exists() and jx.stat().st_size == 0:   # the test run died while the report was open (ruby: sensu-puppet, vim-elixir): same as no report
                jx.unlink()
                if not (out / f"{step}_error.txt").exists() or not (out / f"{step}_error.txt").read_text().strip():
                    write(out / f"{step}_error.txt", "junit.xml empty")
            if step == "after" and (out / "after_build_failed.txt").exists() and jx.exists() and not _has_tests(jx):
                jx.unlink()      # the build failed and no test ran: as before (no after run to relax against)
                write(out / "after_error.txt", "repo-build failed")
            if jx.exists():
                res[step] = out / f"{step}_junit.xml"
                event(key, lang, "e2e_" + step, "ok", sec=dur)
            else:
                err = (out / f"{step}_error.txt").read_text().strip() if (out / f"{step}_error.txt").exists() else eval_reason(out / f"{step}.rc", timeout, rc)
                if step == "after" and (err in AFTER_BUILD_ERRORS or err.startswith("repo-build failed")) and _has_tests(out / "before_junit.xml"):
                    # Deviation (recorded in the row as validation.e2e.after_failed): the base code builds and runs tests, but with only
                    # the test patch applied the build breaks (the new tests use the new API; Rust/C/C++/Java/C#).  Every new test
                    # then fails without the fix, which is exactly a fail_to_pass.  The organizers' eval-after exits 1 here; whether
                    # their pipeline keeps such instances is unknown.  The gold run must still pass and the nop gate scores 0.
                    write(out / "after_junit.xml", EMPTY_JUNIT)
                    res[step] = out / "after_junit.xml"
                    event(key, lang, "e2e_after", "ok", sec=dur, after_failed=err)
                else:
                    raise Fail("e2e_" + step, "no junit: " + err, sec=dur)
            if step == "gold" and not _worth_gold2(out):
                break
        if le.killed and exec_failed:         # (a mark whose rm timed out, on an E2E that completed, is not a verdict)
            raise Fail("e2e_run", le.killed)
        return res
    except Fail as e:
        if le.killed and not e.why.startswith("disk") and exec_failed:      # the kill is why the step found no report
            raise Fail(e.stage, le.killed) from e
        raise
    finally:
        with _live_lock:
            _live_e2e.pop(name, None)
        docker("rm", "-f", name, timeout=120)


def split_lists(b, a, g, relaxed=True):
    """-> (f2p, p2p, mode).  mode "strict" = the organizers' definition (gold-passed tests that did not pass on the base
    code without the test patch).  If that is empty, "relaxed" = SWE-bench's: tests that pass with the fix but do not pass
    with only the test patch applied (tests the PR modified, which pass in their old form before).  Recorded per task."""
    gen = vparse.generate(b, a, g)
    if gen["fail_to_pass"] or not relaxed:
        return gen["fail_to_pass"], gen["pass_to_pass"], "strict"
    ap = {t for t, s in a if s == vparse.PASSED}
    f2p = [t for t, s in g if s == vparse.PASSED and t not in ap]
    if not f2p:
        return [], gen["pass_to_pass"], "strict"
    fs = set(f2p)
    return f2p, [t for t in gen["pass_to_pass"] if t not in fs], "relaxed"


def _worth_gold2(out: Path):
    try:
        f2p, p2p, _ = split_lists(vparse.load_cases(str(out / "before_junit.xml")), vparse.load_cases(str(out / "after_junit.xml")),
                                  vparse.load_cases(str(out / "gold_junit.xml")), relaxed=_has_tests(out / "after_junit.xml"))
    except Exception:
        return False
    return bool(f2p) and bool(p2p)


def analyse(out: Path):
    def ld(n):
        try:
            return vparse.load_cases(str(out / f"{n}_junit.xml"))
        except ET.ParseError as e:   # a report cut off in the middle
            raise Fail("filter", f"malformed {n} junit: {e}")
    b, a, g = ld("before"), ld("after"), ld("gold")
    # after_error.txt next to an empty after run: the test patch alone broke the build (see _e2e); there is no "after" to relax against
    after_failed = (out / "after_error.txt").read_text().strip() if not a and (out / "after_error.txt").exists() else None
    f2p0, p2p0, mode = split_lists(b, a, g, relaxed=not after_failed)
    stats = {"before": len(b), "after": len(a), "gold": len(g), "f2p_mode": mode}
    if after_failed:
        stats["after_failed"] = after_failed
    elif a and (out / "after_build_failed.txt").exists():
        stats["after_build_errors"] = True     # c/cpp: the test patch alone did not build completely; the after run is the targets that did (relaxed mode applies)
    if not f2p0:
        raise Fail("filter", "no fail_to_pass", **stats)
    if not p2p0:
        raise Fail("filter", "no pass_to_pass", **stats)
    if not (out / "gold2_junit.xml").exists():
        raise Fail("filter", "no gold2", **stats)
    g2 = ld("gold2")
    gp, g2p = {t for t, s in g if s == vparse.PASSED}, {t for t, s in g2 if s == vparse.PASSED}
    unstable = (gp ^ g2p) | ({t for t, _ in g} ^ {t for t, _ in g2})
    f2p = [t for t in f2p0 if t not in unstable]
    p2p = [t for t in p2p0 if t not in unstable]
    stats.update(unstable=len(unstable), f2p=len(f2p), p2p=len(p2p))
    if not f2p:
        raise Fail("filter", "no stable fail_to_pass", **stats)
    if not p2p:
        raise Fail("filter", "no stable pass_to_pass", **stats)
    ap = {t for t, s in a if s == vparse.PASSED}
    if all(t in ap for t in f2p):
        raise Fail("filter", "every fail_to_pass passes without the fix", **stats)
    # The verifier matches names loosely (equal, or one extends the other at an identifier boundary, any passing match counts):
    # a failing f2p test is masked by a passing test whose name merely starts with it ("... nested directories" vs "... nested
    # directories containing file", scala-00003: the nop run scored 1).  Keep only the f2p tests that the verifier itself sees
    # failing on the test-patch-only run, and require it to accept the gold run.
    kept = [t for t in f2p if not vparse.validate(a, [t], [])[0]]
    # A new test that already passes on the test patch alone is no fail_to_pass, but it still has to pass with the fix: a
    # pass_to_pass (it is not dropped).  Tests that merely look passing through a longer name stay dropped.
    new_passing = [t for t in f2p if t not in kept and t in ap]
    p2p = p2p + [t for t in new_passing if t not in p2p]
    stats["p2p_new_passing"] = len(new_passing)
    stats["f2p_ambiguous"] = len(f2p) - len(kept) - len(new_passing)
    stats["p2p"] = len(p2p)
    f2p = kept
    stats["f2p"] = len(f2p)
    if not f2p:
        raise Fail("filter", "every fail_to_pass passes without the fix (verifier name matching)", **stats)
    if not vparse.validate(g, f2p, p2p)[0]:
        raise Fail("filter", "the verifier rejects the gold run", **stats)
    stats["f2p_failing_after"] = sum(1 for t in f2p if t not in ap)
    return f2p, p2p, stats


# --------------------------------------------------------------------------------------------- emit
def up_text(rel):
    return (UPSTREAM / rel).read_text(encoding="utf-8")


def issue_text(c):
    body = (c.get("issue_body") or "").replace("\r\n", "\n").replace("\r", "\n").rstrip()
    return f"# {c['issue_title'].strip()}\n\n{body}\n"


def render_instruction(c, kind):
    src = up_text("py-002/instruction.md" if kind == "contest" else "py-001/instruction.md")
    a = src.index("<issue_description>\n") + len("<issue_description>\n")
    b = src.index("</issue_description>")
    head, tail = src[:a], src[b:]
    lang = c["lang"]
    return head.replace("python", lang) + issue_text(c) + tail.replace("python", lang)


def kind_of(c):
    return "demo" if int(hashlib.md5(c["instance_id"].lower().encode()).hexdigest(), 16) % 2 == 0 else "contest"


def alloc_id(lang):
    TASKS.mkdir(parents=True, exist_ok=True)
    (TASKS / ".alloc").mkdir(exist_ok=True)
    n = 1
    while True:
        tid = f"{lang}-{n:05d}"
        try:
            os.mkdir(TASKS / ".alloc" / tid)
            return tid
        except FileExistsError:
            n += 1


def render_task_toml(tid, c, kind, difficulty="medium", score=0.5):
    src = up_text("py-001/task.toml")
    collect = src[src.index("[[verifier.collect]]"):]
    lang = c["lang"]
    return (
        'schema_version = "1.4"\n\n[task]\n'
        f'name = "swemera/{tid}"\n'
        f'description = "SWE Mera Challenge task {tid} ({lang}, {difficulty}): resolve the issue in /testbed so the hidden tests pass."\n'
        f'keywords = ["{lang}", "issue-resolving", "swe-mera", "{difficulty}"]\n\n[metadata]\n'
        f'task_id = "{tid}"\ndifficulty = "{difficulty}"\ndifficulty_score = {score}\ncategory = "software-development"\n'
        f'language = "{lang}"\nkind = "{kind}"\n\n'
        + src[src.index("[environment]"):src.index("[[verifier.collect]]")]
        + collect
    )


def emit(c, plan, f2p, p2p, tests_diff, gold_diff, tid, env_tag):
    kind = kind_of(c)
    d = TASKS / tid
    rmtree(d)
    write(d / "task.toml", render_task_toml(tid, c, kind))
    write(d / "instruction.md", render_instruction(c, kind))
    df = up_text("py-001/environment/Dockerfile")
    df = re.sub(r"^FROM .*$", f"FROM --platform=linux/amd64 {env_tag}", df, count=1, flags=re.M)
    write(d / "environment" / "Dockerfile", df)
    cfg = {"task_id": tid, "instance_id": c["instance_id"], "command_test": plan.test, "command_build": plan.build,
           "fail_to_pass": f2p, "pass_to_pass": p2p, "tests_source": "generated"}
    write(d / "tests" / "config.json", json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    shutil.copyfile(UPSTREAM / "py-001/tests/test.sh", d / "tests" / "test.sh")
    rt = up_text("py-001/tests/run_tests.py")
    assert 'PARSE_BIN = "/tests/parse"' in rt
    write(d / "tests" / "run_tests.py", rt.replace('PARSE_BIN = "/tests/parse"', 'PARSE_BIN = "/tests/parse.py"'))
    shutil.copyfile(DG / "verifier" / "parse.py", d / "tests" / "parse.py")
    write(d / "tests" / "test.patch", tests_diff)
    write(d / "solution" / "fix.patch", gold_diff)
    shutil.copyfile(UPSTREAM / "py-001/solution/solve.sh", d / "solution" / "solve.sh")
    for f in ("tests/test.sh", "tests/run_tests.py", "tests/parse.py", "solution/solve.sh"):
        os.chmod(d / f, 0o755)
    return d


def save_recipe(c, plan, tid, ctx: Path, e2e_dir: Path, base_ref, stats):
    r = RECIPES / tid
    rmtree(r)
    r.mkdir(parents=True)
    for sub in ("tools", "task", "opt-swemera"):
        shutil.copytree(ctx / sub, r / sub)
    fz = e2e_dir / "frozen-out"
    (r / "frozen").mkdir()
    if fz.exists():
        shutil.copytree(fz, r / "frozen", dirs_exist_ok=True)
        if (r / "frozen" / "files").exists() and not any((r / "frozen" / "files").rglob("*")):
            pass
    write(r / "frozen" / ".keep", "")
    shutil.copyfile(e2e_dir / "tests.diff", r / "tests.diff")
    shutil.copyfile(e2e_dir / "gold.diff", r / "gold.diff")
    rc, o = run(["tar", "--zstd", "-cf", str(r / "snapshot.tar.zst"), "-C", str(ctx / "testbed"), "."], timeout=1200)
    if rc != 0:
        raise Fail("recipe", "tar failed " + o[-200:])
    write(r / "Dockerfile.env", render_env(base_ref, plan))   # (the prelude: a jit rebuild reproduces the packages the build needed)
    meta = {"task_id": tid, "instance_id": c["instance_id"], "repo": c["repo_name"], "lang": c["lang"], "base_commit": c["base_commit"],
            "base": plan.base, "base_ref": base_ref, "variant": plan.variant, "build": plan.build, "test": plan.test,
            "env_tag": f"swemera-dg/{tid}:env", "created": now(), "stats": stats}
    if c["lang"] in CC_LANGS:
        meta.update(apt=sorted(getattr(plan, "apt", ()) or ()), cmake=getattr(plan, "cmake", "") or "")
        if getattr(plan, "cc", ""):
            meta["cc"] = plan.cc
    write(r / "recipe.json", json.dumps(meta, indent=2, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------------------- Harbor gate
def harbor_reward(jobs: Path):
    rs = list(jobs.glob("**/verifier/reward.txt"))
    if not rs:
        return None
    try:
        return float(rs[0].read_text().strip())
    except ValueError:
        return None


HARBOR_INFRA_TRIES = 3   # a trial without any verifier reward is an infrastructure error, not a verdict on the task
HARBOR_INFRA_PAUSE_S = 120


def _harbor(tid, agent, log):
    """-> (reward, rc, jobs dir).  A run that produced no reward at all (seen: "all predefined address pools have been fully
    subnetted" when the shared daemon ran out of networks, python-00015) is repeated after a pause."""
    jobs = GATE / tid / agent
    for attempt in range(HARBOR_INFRA_TRIES):
        rmtree(jobs)
        jobs.mkdir(parents=True)
        # Harbor builds the task image FROM our env image with BuildKit, which keeps one "from local" cache record per layer of the env image
        # (see prune_trial_cache.py).  That tool attributes records by the environment-setup windows of finished trials whose <dir 4 levels above
        # result.json>/meta.json names this host: for gate trials (GATE/<tid>/<agent>/<ts>/<trial>/result.json) that directory is GATE/<tid>.
        # The gate dir is on the local workspace; the latest run (this one) is the only one whose trials are still there.
        write(GATE / tid / "meta.json", json.dumps({"host": HOST, "agent": agent}) + chr(10))
        rc, _ = run(["harbor", "run", "--path", str(TASKS / tid), "--agent", agent, "--jobs-dir", str(jobs), "--n-attempts", "1",
                     "--n-concurrent", "1", "--yes"], timeout=4500, log=log)
        reward = harbor_reward(jobs)
        if reward is not None or attempt == HARBOR_INFRA_TRIES - 1:
            break
        time.sleep(HARBOR_INFRA_PAUSE_S)
    return reward, rc, jobs


def refine_lists(tid, jobs):
    """The Harbor oracle run failed.  If only pass_to_pass tests misbehave (failed, skipped or missing in the verifier's
    parse result: environment-dependent tests that passed in the E2E container), drop them from the list.  Never
    touches fail_to_pass.  Returns the removed ids, or None if the failure is not of that kind."""
    pr = next(iter(sorted(jobs.glob("**/verifier/parse_result.json"))), None)
    if pr is None:
        return None
    try:
        r = json.loads(pr.read_text())
    except ValueError:
        return None
    bad = set(r.get("failed_tests") or []) | set(r.get("ignored_tests") or []) | set(r.get("skipped_tests") or [])
    cfg_p = TASKS / tid / "tests" / "config.json"
    cfg = json.loads(cfg_p.read_text())
    f2p, p2p = cfg["fail_to_pass"], cfg["pass_to_pass"]
    if not bad or bad & set(f2p) or not (bad & set(p2p)):
        return None
    if len(bad & set(p2p)) > max(5, len(p2p) // 10):  # that many is an environment problem, not flakiness
        return None
    drop = sorted(bad & set(p2p))
    cfg["pass_to_pass"] = [t for t in p2p if t not in bad]
    if not cfg["pass_to_pass"]:
        return None
    cfg_p.write_text(json.dumps(cfg, indent=2) + chr(10), encoding="utf-8")
    return drop


def gate(tid, log):
    res = {}
    rew, rc, jobs = _harbor(tid, "oracle", log)
    if rew != 1.0:
        dropped = refine_lists(tid, jobs)
        if dropped:
            res["refined_p2p_dropped"] = dropped
            rew, rc, jobs = _harbor(tid, "oracle", log)
    res["oracle"], res["oracle_rc"] = rew, rc
    rew, rc, _ = _harbor(tid, "nop", log)
    res["nop"], res["nop_rc"] = rew, rc
    ok = res.get("oracle") == 1.0 and res.get("nop") == 0.0
    return ok, res


def registry_add(row):
    append_line(REGISTRY, row)


def regate(tid, note="regate"):
    """Refresh tests/parse.py from verifier/parse.py (a verifier fix), rerun the Harbor oracle/nop gate and append a
    registry row that supersedes the previous one (the latest row per task wins); `note` says why."""
    prev = {r["task_id"]: r for r in jsonl.read(REGISTRY)}.get(tid)
    if not prev:
        sys.exit(f"{tid}: not in the registry")
    d = TASKS / tid
    shutil.copyfile(DG / "verifier" / "parse.py", d / "tests" / "parse.py")
    LOGS.mkdir(parents=True, exist_ok=True)
    rc = jit(tid, validate=False)  # the env image is deleted after each task: rebuild it from the recipe (tests the recipe too)
    if rc != 0:
        if rc != 1:  # built, its warm-up not "done": the image goes too
            docker("rmi", f"swemera-dg/{tid}:env", timeout=300)
        sys.exit(f"{tid}: recipe rebuild failed" if rc == 1 else f"{tid}: JVM warm-up not \"done\" (rc={rc}, see above)")
    try:
        ok, g = gate(tid, LOGS / f"regate-{tid}.log")
    finally:
        docker("rmi", f"swemera-dg/{tid}:env", timeout=300)
    row = {}

    def supersede(recs):
        # built from the latest row under the registry lock: the judge's decision (validated <-> judge_failed) written while the
        # gate ran is kept, only the gate result is replaced
        cur = {r["task_id"]: r for r in recs}.get(tid) or prev
        row.clear()
        row.update(cur)
        row["validation"] = {**cur.get("validation", {}), "gate": g}
        row["status"] = (cur["status"] if cur.get("status") in ("validated", "judge_failed") else "validated") if ok else "gate_failed"
        row["note"] = note
        row["ts"], row["host"] = now(), HOST
        return True

    jsonl.append_if(REGISTRY, row, supersede)
    print(tid, "ok" if ok else "FAILED", g)
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------- one task
_langs_mtime = os.stat(langs.__file__).st_mtime
_reload_lock = threading.Lock()


def refresh_adapters():
    """Pick up adapter fixes (langs.py on workspace) without restarting the pool."""
    global _langs_mtime
    with _reload_lock:
        m = os.stat(langs.__file__).st_mtime
        if m != _langs_mtime:
            try:
                importlib.reload(langs)
                _langs_mtime = m
            except Exception:  # noqa: BLE001  (half-written file: try again at the next task)
                pass


REPAIR_ROUNDS = int(os.environ.get("DG_REPAIR_ROUNDS", "6"))   # c/cpp: rebuilds with packages found in a failed build's log (an operational bound)
E2E_REPAIR_ROUNDS = 2                                         # c/cpp: rebuilds after a gold/after run died in repo-build
LOG_READ = 16 << 20


def _log_text(path):
    try:
        with open(path, "rb") as fh:
            fh.seek(max(0, os.path.getsize(path) - LOG_READ))
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _cmake_newer(new, old):
    """is CMake release `new` above `old` ('' = the image's own CMake, below any release)"""
    v = lambda s: tuple(int(x) for x in re.findall(r"\d+", s or "")[:3])    # noqa: E731
    return v(new) > v(old)


_APT_REFUSED = {}    # task key -> packages apt refused to install next to the image's own (ccdeps Repair.conflict); only tasks with a conflict get an entry


def cc_repair(plan, log_text, testbed, key, rnd, where, extra_files=None, tests=False):
    """The plan plus the packages / CMake release that ccdeps.resolve finds for the failure in `log_text`, or None when it finds nothing new
    (or ccdeps cannot run).  A `repair` event with status ok either way: a failed status would end the task for the funnel and the reaper.
    `tests` (E2E repair only): `log_text` is the output of test runs; only their missing-tool / missing-module lines are read (ccdeps.resolve_tests).
    `extra_files` (E2E repair only): the files the test and gold patch add; the checkout is the base commit, so a header they add looks missing.
    Such a header is not mapped to a package, and any other header is mapped only by its exact path or a single package.
    The result drops the plan packages ccdeps says to drop (a parallel boost replaces the default libboost-*, packages apt failed to install).
    The after run (`where == "e2e_after"`: the test patch alone) never switches the compiler: its compile errors are the new tests calling an API that
    only the gold patch adds, which no toolchain explains (`'class Parser' has no member named 'parse_strict'` gave clang-19 and a task that does not
    build with clang); a header or library it names is still resolved.  A build that died because apt could not reach the mirrors raises
    Fail("infra", "apt unavailable"): not a repair failure, and not a verdict on the repository (retry --reason 'apt unavailable').
    Packages apt refused to install next to the image's own (`swemera: apt conflict`) are remembered per task and not proposed again."""
    if where == "build":
        try:
            down = bool(_ccdeps().apt_unavailable(log_text))
        except Exception:  # noqa: BLE001  (no ccdeps, a resolver double without it)
            down = False
        if down:
            event(key, plan.lang, "repair", "ok", round=rnd, where=where, error="apt unavailable")
            raise Fail("infra", "apt unavailable")
    try:
        kw = {} if extra_files is None else dict(extra_files=list(extra_files), exact_headers=True)
        if where == "e2e_after":
            kw["toolchain"] = False
        if _APT_REFUSED.get(key):
            kw["refused"] = sorted(_APT_REFUSED[key])
        have = set(plan.apt) | ({"cc:" + plan.cc} if getattr(plan, "cc", "") else set())   # the marker: the compiler was switched already
        r = (_ccdeps().resolve_tests(log_text, plan.lang, str(testbed), have, **{k: v for k, v in kw.items() if k != "toolchain"}) if tests
             else _ccdeps().resolve(log_text, plan.lang, str(testbed), have, **kw))
        drop = set(getattr(r, "drop", ()) or ())
        retry = set(getattr(r, "retry", ()) or ())
        if getattr(r, "conflict", None):
            _APT_REFUSED.setdefault(key, set()).update(r.conflict)
        new = sorted(set(r.apt) - (set(plan.apt) - retry))
        cmake = r.cmake if r.cmake and _cmake_newer(r.cmake, plan.cmake) else ""    # only up: a 4.0.3 plan is never put back to 3.31.6
        cur_cc = getattr(plan, "cc", "")
        reset_cc = bool(cur_cc) and cur_cc in drop     # the compiler's package is gone from the plan: ENV CC must not name a missing compiler
        cc = getattr(r, "cc", "") or ""
        cc = cc if cc != ("" if reset_cc else cur_cc) else ""
        reasons = [str(x)[:200] for x in list(r.reasons)[:10]]
    except Exception as e:  # noqa: BLE001  (no index, a bug: the build failure stands)
        event(key, plan.lang, "repair", "ok", round=rnd, where=where, error=repr(e)[:200])
        return None
    if not new and not cmake and not cc and not reset_cc:
        return None
    event(key, plan.lang, "repair", "ok", round=rnd, where=where, apt=new, cmake=cmake, reasons=reasons, **({"drop": sorted(drop)} if drop else {}),
          **({"cc": cc} if cc else {}), **({"cc_reset": cur_cc} if reset_cc and not cc else {}))
    return dataclasses.replace(plan, apt=tuple(sorted((set(plan.apt) - drop) | set(new))), cmake=cmake or plan.cmake,
                               cc=cc or ("" if reset_cc else cur_cc))


def cc_initial(plan, testbed, key):
    """c/cpp round 0: the packages the repository's vcpkg/conan manifest names (`manifest` event), then the REQUIRED dependencies its build
    files declare (`declared` event: CMake/meson/autoconf, see ccdeps.declared_packages), so that one build installs what configure would
    otherwise ask for one failed build at a time."""
    try:
        pk = list(_ccdeps().manifest_packages(str(testbed), plan.lang))
    except Exception as e:  # noqa: BLE001
        event(key, plan.lang, "repair", "ok", round=0, where="manifest", error=repr(e)[:200])
        pk = []
    if pk:
        event(key, plan.lang, "repair", "ok", round=0, where="manifest", apt=sorted(pk), cmake="", reasons=["vcpkg/conan manifest"])
        plan = dataclasses.replace(plan, apt=tuple(sorted(set(plan.apt) | set(pk))))
    sub = plan.variant.partition("@")[2]    # a sub-project plan ("cmake-ctest@src/lib")
    try:
        dp, why, unres = _ccdeps().declared_packages(str(testbed), plan.lang, sub, have=set(plan.apt))
    except Exception as e:  # noqa: BLE001
        event(key, plan.lang, "repair", "ok", round=0, where="declared", error=repr(e)[:200])
        return plan
    new = sorted(set(dp) - set(plan.apt))
    if new or unres:
        event(key, plan.lang, "repair", "ok", round=0, where="declared", apt=new, cmake="", reasons=[str(x)[:200] for x in list(why)[:40]],
              unresolved=[str(x)[:200] for x in list(unres)[:20]])
    # a parallel boost (libboost1.81-all-dev) from the build files replaces the default libboost-* a manifest asked for
    drop = set(getattr(_ccdeps(), "boost_conflicts", lambda have, new: [])(plan.apt, new))
    return dataclasses.replace(plan, apt=tuple(sorted((set(plan.apt) - drop) | set(new)))) if new else plan


def build_repairing(plan, wdir, tag, logdir, key, dc, log_name="build.log"):
    """write_ctx + build_env.  c/cpp: a failed docker build is read by ccdeps and rebuilt with what it finds, up to REPAIR_ROUNDS times, and stops
    as soon as nothing new is found (the failure is then raised).  -> the plan that built."""
    rnd = 0
    while True:
        write_ctx(wdir, plan, plan.base, depcache=dc)
        try:
            build_env(wdir, tag, logdir / log_name)
            return plan
        except Fail as e:
            # a build the disk watchdog killed has nothing a package could fix (and its log may hold unrelated errors)
            if plan.lang not in CC_LANGS or e.stage != "build" or rnd >= REPAIR_ROUNDS or str(e.why).startswith("disk"):
                raise
            nxt = cc_repair(plan, _log_text(logdir / log_name), wdir / "testbed", key, rnd + 1, "build")
            if nxt is None:
                raise
            plan, rnd = nxt, rnd + 1


def _test_run_trouble(out):
    """c/cpp E2E: the before or gold run reported no test case at all, or gold has failing cases (a test-time tool or module may be missing)"""
    try:
        b = vparse.load_cases(str(out / "before_junit.xml"))
        g = vparse.load_cases(str(out / "gold_junit.xml"))
    except Exception:  # noqa: BLE001  (missing or malformed report: the E2E analysis reports it)
        return False
    return not b or not g or any(s == vparse.FAILED for _, s in g)


def _env_gb_kw(tag, base):
    """{"image_gb": GB the env image `tag` adds to its base image} for the `build` / `rebuilt` events (docker image inspect .Size of both;
    layers shared with the base are not ours), {} when it cannot be read.  Admission (reserved_gb) uses it for built tasks."""
    def size(ref):
        rc, o = docker("image", "inspect", "--format", "{{.Size}}", ref, timeout=60)
        return int(o.strip()) if rc == 0 and o.strip().isdigit() else None
    try:
        a, b = size(tag), size(base)
    except Exception:  # noqa: BLE001
        return {}
    return {} if a is None else {"image_gb": round(max(0, a - (b or 0)) / 2**30, 2)}


def _drop_repair_backup(prev):
    """the repeated E2E finished: the image and results kept from before the repair are no longer needed.  The backup has its own tag (`<tag>-prev`),
    so it is neither dangling (datagen/clean_orphans.sh only removes untagged leaves) nor lost to a rebuild that moves `tag`."""
    _, bak, saved = prev
    docker("rmi", bak, timeout=120)           # untags it; the image goes unless the new image is the same one
    rmtree(saved)


def _analysis_score(d):
    """(how completely the after run built: 0 none / 1 partial / 2 complete, fail_to_pass, pass_to_pass) of the E2E results in `d` as analyse() would keep them, None when they do not analyse.
    The first element is what an after-build repair fixes: the f2p / p2p lists come from the before and gold runs only, so a repaired after run
    could never score higher on them (analyse reports `after_failed` for an after run that lost its build)."""
    try:
        f2p, p2p, stats = analyse(d)
        # 0 = no after run (after_error.txt), 1 = a partial one (after_build_failed.txt: the test patch alone built only in part), 2 = a complete build.  A repair
        # that completes the after build wins even though whole binaries now run and pass, which leaves it fewer relaxed f2p.
        built = 0 if stats.get("after_failed") else 1 if stats.get("after_build_errors") else 2
        return built, len(f2p), len(p2p)
    except Exception:  # noqa: BLE001  (Fail from a filter, a malformed report, a missing file)
        return None


def _revert_repair(prev, tag, out, key, lang, why):
    """a repair's rebuild or repeated E2E failed (or came out no better): put the earlier plan, image and E2E results back -> that plan.
    The repaired image is removed only after the earlier one is tagged again; when the backup is gone nothing is removed and the task fails."""
    plan, bak, saved = prev
    rc, cur = docker("images", "-q", tag, timeout=60)
    cur = cur.split()[0] if rc == 0 and cur.split() else ""
    rc, old = docker("images", "-q", bak, timeout=60)
    old = old.split()[0] if rc == 0 and old.split() else ""
    rc_t, o_t = docker("tag", bak, tag, timeout=60) if old else (1, "backup image not found")
    if rc_t != 0:
        event(key, lang, "repair_reverted", "fail", why=str(why)[:200], tag_error=o_t[-200:])
        raise Fail("e2e", "repair revert failed: the earlier image is gone (%s)" % str(o_t).strip()[-120:])
    if cur and cur != old:
        docker("rmi", cur, timeout=120)       # the repaired image
    docker("rmi", bak, timeout=120)           # the backup tag (the image stays under `tag`)
    rmtree(out)
    try:
        os.rename(saved, out)
    except OSError:
        pass
    event(key, lang, "repair_reverted", "ok", why=str(why)[:300])
    return plan


_ADDED_SYS_INCLUDE = re.compile(r"^\+\s*#\s*include\s*<([^>\s]+\.(?:h|hh|hpp|hxx))>", re.M)


def _patch_headers(*diffs):
    """the system headers (`#include <x.h>`) that the added lines of the patches use"""
    return list(dict.fromkeys(h for d in diffs for h in _ADDED_SYS_INCLUDE.findall(d or "")))


HEADER_SCAN_TIMEOUT = 180   # s: the same bound the per-header version had; one walk of /testbed and /opt/swemera takes seconds
HEADER_SCAN_MAX = 200       # headers asked at once; more are not asked (an include list that long is not a few missing system headers)
_HEADER_SAFE = re.compile(r"^[\w./+-]+$")


def _headers_in_image(tag, headers, key="", timeout=None):
    """-> the `headers` that the image's own tree provides: a file (or a symlink to one: -xtype f; a dangling link is no header) ending in that path under /testbed (vendored third_party, FetchContent's `_deps/*-src`, ExternalProject) or
    under /opt/swemera (the build tree).  One walk for all headers (a single find on the basenames, the path-suffix match in awk) in one throw-away container without
    network, named `container_prefix(key)<pid>-<ts>` and labelled like the E2E containers so reclaim / release_stale treat it as the key's own.  It prints the indices of the
    headers found (a few bytes: docker()'s output cap cannot truncate it).  When it cannot be asked (a timeout, an error, too many headers, a name that cannot be quoted),
    every header counts as provided: nothing gets installed on a guess.  A container that did not finish is removed."""
    headers = list(headers or ())
    if not headers:
        return set()
    if len(headers) > HEADER_SCAN_MAX or not all(_HEADER_SAFE.match(h) for h in headers):
        return set(headers)
    names = " -o ".join("-name " + h.rsplit("/", 1)[-1] for h in dict.fromkeys(headers))
    script = ("find /testbed /opt/swemera -xtype f \\( " + names + " \\) 2>/dev/null | awk -v H=\"" + " ".join(headers) + "\" "
              "'BEGIN { n = split(H, a, \" \") } { for (i = 1; i <= n; i++) { s = \"/\" a[i]; "
              "if (!(i in f) && length($0) >= length(s) && substr($0, length($0) - length(s) + 1) == s) f[i] = 1 } } "
              "END { for (i in f) printf \"%d \", i }'; exit 0")
    name = f"{container_prefix(key or 'headers')}{os.getpid()}-{int(time.time()) % 100000}"
    try:
        rc, o = docker("run", "--rm", "--name", name, "--label", f"{POOL_LABEL}={JIT_ID}", "--network", "none", "--entrypoint", "sh", tag, "-c", script,
                       timeout=timeout or HEADER_SCAN_TIMEOUT)
    except Exception:  # noqa: BLE001
        rc, o = 1, ""
    if rc != 0:
        try:
            docker("rm", "-f", name, timeout=60)      # a timeout does not stop the container, and --rm only acts when it exits
        except Exception:  # noqa: BLE001
            pass
        return set(headers)
    found = {int(x) for x in o.split() if x.isdigit()}      # indices into `headers` as passed (the awk list is the same list)
    return {headers[i - 1] for i in found if 1 <= i <= len(headers)}


def _patch_include_log(*diffs, skip=()):
    """a fake compiler log for the system headers (`#include <x.h>`) that the added lines of the patches use, except `skip` (what the build provides itself, see
    _headers_in_image): ccdeps maps a header that no installed package ships (collectd-4284: the gold patch adds a plugin that includes <microhttpd.h>, whose package the
    base commit never needed).  gtest/gtest.h from FetchContent must not pull libgtest-dev: it would change what find_package picks."""
    return chr(10).join(f"patch:1:1: fatal error: {h}: No such file or directory" for h in _patch_headers(*diffs) if h not in skip)


def _no_f2p(out):
    """the E2E finished and its analysis says `no fail_to_pass` (which includes a gold run with no test at all): a test that the gold patch adds may not have been built for a
    missing optional dependency (gauxc-80: `HDF5 was not FOUND ... Skipping Tests`).  The other ways to not analyse (every f2p passes without the fix, no pass_to_pass,
    a malformed or unstable report) are not fixed by packages and stay out."""
    try:
        f2p, _p2p, _stats = analyse(out)
    except Fail as e:
        return e.why == "no fail_to_pass"
    except Exception:  # noqa: BLE001  (a malformed report, a missing file)
        return False
    return not f2p


def e2e_repairing(plan, tag, wdir, logdir, tests_diff, gold_diff, key, dc, timeout):
    """c/cpp E2E.  A gold run (or an after run) that dies in repo-build may need a package the base commit did not: the gold patch (or the test
    patch) adds a dependency.  Its log goes through ccdeps; with something new the image is rebuilt and the E2E redone (E2E_REPAIR_ROUNDS at
    most).  -> the plan of the image that ran.
    A repair starts from an E2E that finished (an after run that only lost its build, or test runs that missed a tool): that result is valid
    without the repair.  Its image and results are kept until the repeated E2E has finished too; when the rebuild or the repeated E2E fails
    (a download during the build, newly enabled tests that run too long, a tool installed from a `: not found` line) the previous plan, image
    and results are put back (`repair_reverted` event) instead of losing a task that was fine."""
    rounds = 0
    out = logdir / "e2e"
    prev = None       # (plan, image id, saved results dir) before the repair whose E2E is running
    while True:
        bad, err = None, None
        try:
            e2e(tag, out, tests_diff, gold_diff, key, logdir / "e2e.log", timeout=timeout, lang=plan.lang)
            ae = out / "after_error.txt"
            if (ae.exists() and ae.read_text().strip().startswith("repo-build failed")) or (out / "after_build_failed.txt").exists():
                bad = "after"
        except Fail as e:
            if e.stage in ("e2e_after", "e2e_gold") and "repo-build failed" in e.why:
                bad, err = e.stage[4:], e
            elif prev is not None:
                return _revert_repair(prev, tag, out, key, plan.lang, f"{e.stage}: {e.why}")
            else:
                raise
        except Exception as e:  # noqa: BLE001  (docker or the disk failed under the repeated run)
            if prev is None:
                raise
            return _revert_repair(prev, tag, out, key, plan.lang, repr(e))
        if prev is not None:
            if err is not None:     # the repaired image's gold run died in repo-build: the earlier result stands
                return _revert_repair(prev, tag, out, key, plan.lang, f"e2e_{bad}: {err.why}")
            old_score = _analysis_score(prev[2])
            if old_score is not None and (_analysis_score(out) or (-1, -1, -1)) <= old_score:
                # the earlier E2E analysed fine and the repair did not give more fail_to_pass, then pass_to_pass: keep the earlier result (a tie too)
                return _revert_repair(prev, tag, out, key, plan.lang, f"repeated E2E no better: {_analysis_score(out)} vs {old_score}")
            _drop_repair_backup(prev)
            prev = None
        nxt = None
        if bad and rounds < E2E_REPAIR_ROUNDS:
            nxt = cc_repair(plan, _log_text(out / (bad + ".log")), wdir / "testbed", key, rounds + 1, "e2e_" + bad,
                            extra_files=langs.diff_files((tests_diff or "") + chr(10) + (gold_diff or "")))
        elif not bad and not err and rounds < E2E_REPAIR_ROUNDS and (_test_run_trouble(out) or _no_f2p(out)):
            # the runs finished but the tests did not run (pgbouncer: `No module named pytest`; cowsql: `make check` dies on `fatal error: uv.h`) or failed in gold (polkit:
            # `No module named 'dbusmock'`), or no test of the gold patch shows up (collectd: its plugin test is not built without libmicrohttpd): the missing-tool / compile
            # lines of the before and gold runs, and the system headers the patches' added lines include, go through ccdeps (same rounds, same revert)
            nxt = cc_repair(plan, chr(10).join([_log_text(out / (n + ".log")) for n in ("before", "gold")] + [_patch_include_log(tests_diff, gold_diff, skip=_headers_in_image(tag, _patch_headers(tests_diff, gold_diff), key))]),
                            wdir / "testbed", key, rounds + 1, "e2e_tests", tests=True,
                            extra_files=langs.diff_files((tests_diff or "") + chr(10) + (gold_diff or "")))
        if nxt is None:
            if err:
                raise err
            return plan
        rounds += 1
        rc, old_id = docker("images", "-q", tag, timeout=60)
        old_id = old_id.split()[0] if rc == 0 and old_id.split() else ""
        event(key, plan.lang, "rebuild", "ok", round=rounds)    # reserved_gb: the old image stays until the new one exists, so reserve like a first build
        saved = out.with_name(out.name + ".prev")
        if not err and old_id:
            # the E2E finished, so its image and results can be put back; an E2E that died (err) was no result to keep.  The image gets a tag of
            # its own: the rebuild moves `tag`, and an untagged image is what clean_orphans.sh removes.
            rmtree(saved)
            bak = tag + "-prev"
            if docker("tag", old_id, bak, timeout=60)[0] == 0:
                try:
                    os.rename(out, saved)
                    prev = (plan, bak, saved)
                except OSError:
                    docker("rmi", bak, timeout=60)
                    prev = None
        try:
            plan = build_repairing(nxt, wdir, tag, logdir, key, dc, "build_e2e.log")
        except Exception as e:  # noqa: BLE001  (a failed rebuild: build_env leaves the tag on the old image, but be sure)
            if prev is None:
                raise
            return _revert_repair(prev, tag, out, key, plan.lang, f"rebuild: {e}"[:300])
        event(key, plan.lang, "rebuilt", "ok", round=rounds, **_env_gb_kw(tag, plan.base))
        if prev is None and old_id:
            docker("rmi", old_id, timeout=120)


# ------------------------------------------------------------------------------------ c/cpp candidates: test-patch split and language routing
# The organizers' test regexps (rules.TEST_REGEXPS) are one per repository language and share a directory part that also matches `e2e`, `specs`, `fixtures`,
# `integration_tests` ...  For a C/C++ repository that has two consequences, both seen in the 2026-11 zero-test audit:
#  - zariiii9003/autosar-e2e-11: `src/e2e/p07.c` (the implementation) is in the test patch only because of the directory name `e2e`; a .c file in the test patch
#    keeps the candidate off the Python route (pytest of a C extension) that its remaining test files ask for.
#  - dicedb/dicedb-1400 (labelled cpp, a Go repository) and tursodatabase/libsql-847 (labelled c, a Rust workspace): the test patch is in another language.
CC_SOURCE_EXT = (".c", ".cc", ".cpp", ".cxx", ".c++", ".h", ".hh", ".hpp", ".hxx", ".inl", ".ipp", ".tpp")
# real test directories, matched as whole path segments (not `e2e` / `latest` / `contest`)
TEST_DIR_SEGMENTS = frozenset({"test", "tests", "testing", "unittest", "unittests", "unit_test", "unit_tests", "unit-test", "unit-tests",
                               "integration_test", "integration_tests", "integration-test", "integration-tests", "testdata", "test_data", "test-data",
                               "fixture", "fixtures", "__tests__"})
OTHER_SOURCE_EXT = (".go", ".rs", ".py", ".java", ".kt", ".scala", ".js", ".jsx", ".ts", ".tsx", ".rb", ".php", ".cs")    # a test patch with another language's sources is mixed: not routed
RUST_TEST_ATTR = re.compile(r"^\+\s*#\[(?:cfg\(test\)|test|[A-Za-z_][\w:]*::test(?:\([^\]]*\))?)\]", re.M)


def _in_test_dir(path):
    return any(seg.lower() in TEST_DIR_SEGMENTS for seg in path.split("/")[:-1])


def misfiled_cc_source(path, lang):
    """A C/C++ source (or header) of a C/C++ repository's test patch that is not a test: no test directory among its path segments and none of the
    organizers' test file name patterns (foo_test.cc, test_foo.c, FooTest.cpp ...)."""
    if not path.lower().endswith(CC_SOURCE_EXT) or _in_test_dir(path):
        return False
    return not re.search(rules._FILES.get(lang, rules._FILES["cpp"]), path)


EXACT_DIFF_BUDGET_S = 900   # [invented] the whole re-derivation (fetch attempts + diff) gets one snapshot() fetch timeout; a failed restore only leaves the mined text as it is


def exact_diff(url, base, merge, dest: Path, log=None, budget=None):
    """-> the exact `git diff base merge` of the repository at `url` as str (non-UTF-8 bytes kept as lone surrogates), or None.  Both commits come in one
    shallow fetch into a scratch repository `dest` (the trees need no common history), without blobs when the server supports a filter: the diff
    asks for the few blobs it touches (a server without the filter sends everything, as before).  The whole call, fetch attempts included, is bounded
    by `budget` seconds (EXACT_DIFF_BUDGET_S).  core.quotePath=false: a non-ASCII path is written as it is, the way the mined diff names it."""
    deadline = time.time() + (EXACT_DIFF_BUDGET_S if budget is None else budget)
    rmtree(dest)
    dest.mkdir(parents=True)
    g = ["git", "-c", "safe.directory=*", "-c", "core.quotePath=false", "-C", str(dest)]
    run(["git", "init", "-q", str(dest)], log=log)
    run(g + ["remote", "add", "origin", url], log=log)
    for attempt in range(3):
        left = deadline - time.time()
        if left <= 0:
            return None
        rc, _ = run(g + ["fetch", "-q", "--depth=1", "--no-tags", "--filter=blob:none", "origin", base, merge], timeout=left, log=log)
        if rc == 0:
            break
        if attempt < 2:                                           # no pause after the last failed attempt
            time.sleep(min(3 * (attempt + 1), max(0.0, deadline - time.time())))
    else:
        return None
    left = deadline - time.time()
    if left <= 0:
        return None
    rc, out = _run_bytes(g + ["diff", "--no-color", "--no-ext-diff", "--no-textconv", "-M", base, merge], left)
    return out.decode("utf-8", "surrogateescape") if rc == 0 else None


def _run_bytes(cmd, timeout):
    """-> (rc, stdout bytes); rc None when the command could not start, 124 on timeout.  Like run(), the command leads its own process group and
    the whole group is killed on timeout (a lazy-fetch child that git spawned dies too); unlike run(), stdout is returned whole and undecoded
    (run() keeps a 4000-character tail and merges stderr)."""
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, env=DOCKER_ENV, start_new_session=True)
    except OSError:
        return None, b""
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        p.communicate()
        return 124, b""
    return p.returncode, out


_INDEX_LINE = re.compile(r"^index [^\n]*$", re.M)


def restore_patch_bytes(c, work: Path, log=None):
    """-> (candidate, info).  mine.py decoded the compare API's diff with errors="replace": non-UTF-8 bytes (Latin-1 `mod\\xfcle`) became U+FFFD, and
    `git apply` then fails on the context lines (khiops-475, geany-3837, pcre2-581: "apply-patch tests failed").  For a candidate whose
    test_patch / patch / full_patch holds U+FFFD, re-derive the diff with git (base_commit..merge_commit, the range the mined diff covers) and
    replace exactly the per-file chunks that hold U+FFFD, in the same files and the same split.  A chunk is only replaced when the new text decodes
    (errors="replace") to the mined chunk, apart from its `index` line (GitHub abbreviates differently), so a chunk that differs in anything else
    stays as mined.  The bytes live on as lone surrogates (`write` puts them back).  Nothing re-derivable -> the candidate stays as it is."""
    fields = [k for k in ("test_patch", "patch", "full_patch") if "\ufffd" in (c.get(k) or "")]
    if not fields:
        return c, None
    if not (c.get("merge_commit") and c.get("base_commit") and c.get("repo_url")):
        return c, {"fixed": 0, "why": "no merge commit"}
    full = exact_diff(c["repo_url"].rstrip("/") + ".git", c["base_commit"], c["merge_commit"], work, log)
    shutil.rmtree(work, ignore_errors=True)
    if not full:
        return c, {"fixed": 0, "why": "git diff failed"}
    new_chunks = rules.parse_diff_by_file(full)
    out, fixed, left = dict(c), 0, 0
    for k in fields:
        text = c[k]
        for path, old in rules.parse_diff_by_file(text).items():
            if "\ufffd" not in old:
                continue
            new = new_chunks.get(path)
            if new is not None:
                oi, ni = _INDEX_LINE.search(old), _INDEX_LINE.search(new)
                if oi and ni:
                    new = new[:ni.start()] + oi.group(0) + new[ni.end():]
            if new is None or new == old or new.encode("utf-8", "surrogateescape").decode("utf-8", "replace") != old:
                left += 1
                continue
            text = text.replace(old, new, 1)
            fixed += 1
        out[k] = text
    return out, {"fixed": fixed, "left": left}


def split_misfiled_cc_sources(c):
    """c/cpp only -> (candidate with the misfiled C/C++ sources moved from its test patch to its gold patch, [moved paths]).  Nothing moves when
    that would leave the test patch empty, or when a C/C++ source would stay in it (the candidate stays as mined)."""
    if c.get("lang") not in CC_LANGS or not c.get("test_patch"):
        return c, []
    chunks = rules.parse_diff_by_file(c["test_patch"])
    moved = [p for p in chunks if misfiled_cc_source(p, c["lang"])]
    if not moved or len(moved) == len(chunks):
        return c, []
    # a policy: only when the move changes the route.  The remaining test patch must hold no C/C++ source at all (autosar-e2e: Python tests next to a misfiled .c);
    # otherwise the organizers' split stands (mamba's `specs/conda_url.hpp` reaches the agent through the test patch).
    if any(k.lower().endswith(CC_SOURCE_EXT) for k in chunks if k not in moved):
        return c, []
    keep = [v for k, v in chunks.items() if k not in moved]
    gold = c["patch"] if c["patch"].endswith("\n") or not c["patch"] else c["patch"] + "\n"
    return {**c, "test_patch": "\n".join(keep) + "\n", "patch": gold + "\n".join(chunks[k] for k in moved) + "\n", "moved_to_gold": moved}, moved


def _routable(chunks, lang_, root):
    """the per-file test patch `chunks` {path: diff} is a test patch of `lang_` (see route_language) and its manifest exists in the checkout `root`"""
    ext = ".go" if lang_ == "go" else ".rs"
    src = [p for p in chunks if p.endswith(ext)]
    rest = [p for p in chunks if not p.endswith(ext)]
    if not src or any(p.lower().endswith(CC_SOURCE_EXT + OTHER_SOURCE_EXT) or not rules.is_test_path(p, lang_) for p in rest):
        return False
    if lang_ == "go" and not all(p.endswith("_test.go") for p in src):
        return False
    if lang_ == "rust" and not all(rules.is_test_path(p, "rust") or RUST_TEST_ATTR.search(chunks[p]) for p in src):
        return False
    return bool(langs._has(str(root), *langs.MANIFESTS[lang_]) or langs._subroot(lang_, str(root), src))


def route_language(c, root):
    """c/cpp candidate whose test patch belongs to another supported language's adapter -> that language, else None.  Every test-patch file must be a
    test file of the language (Go: `_test.go`; Rust: the organizers' Rust test patterns or a test attribute in the added lines) or data under a test
    directory, at least one a source file of it, none a C/C++ source; and the language's build manifest must exist at the repository root or above one of
    the test files (monorepo).  `root`: the checkout at the base commit."""
    if c.get("lang") not in CC_LANGS or not c.get("test_patch"):
        return None
    chunks = rules.parse_diff_by_file(c["test_patch"])
    return next((lang_ for lang_ in ("go", "rust") if _routable(chunks, lang_, root)), None)


def resplit_for_language(c, lang_, root):
    """-> (candidate with the patch split again by `lang_`'s test regexp as mine.py does, None), or (None, why) when it does not hold up.  The C/C++ split
    leaves the target language's own test files in the gold patch when they are outside the C/C++ patterns (dicedb-1400: internal/eval/eval_test.go): the
    oracle would run them, the verifier applies only the test patch.  The new split must pass the mining rules (a test and a source patch, fewer than
    rules.MAX_SOURCE_FILES source files) and the routing checks again."""
    full = c.get("full_patch") or (c["test_patch"].rstrip("\n") + "\n" + c["patch"])
    tp, sp = rules.split_test_patch(full, lang_)
    # the split starts again from the full patch, so the C/C++ sources that process() moved to gold (split_misfiled_cc_sources) are back in the test patch
    # (a .c under e2e/ or fixtures/ is a test path for Go / Rust): move them again, and let the result carry the current list
    moved_c, moved = split_misfiled_cc_sources({**c, "test_patch": tp, "patch": sp})
    if moved:
        tp, sp = moved_c["test_patch"], moved_c["patch"]
    ok, why = rules.patch_valid(sp, tp)
    if not ok:
        return None, why
    if not _routable(rules.parse_diff_by_file(tp), lang_, root):
        return None, "the %s split of the full patch is not a test patch of %s only" % (lang_, lang_)
    out = {**c, "test_patch": tp, "patch": sp, "test_patch_stats": rules.patch_stats(tp), "patch_stats": rules.patch_stats(sp)}
    out.pop("moved_to_gold", None)
    if moved:
        out["moved_to_gold"] = moved
    return out, None


def process(c, started=False):
    refresh_adapters()
    key, lang = key_of(c), c["lang"]
    _APT_REFUSED.pop(key, None)       # the refused packages belong to one attempt of one task
    logdir = LOGS / key
    logdir.mkdir(parents=True, exist_ok=True)
    wdir = WORK / key
    tag = image_tag(key)
    t0 = time.time()
    tid = None
    try:
        if not started:
            event(key, lang, "start", "ok")
        c, fx = restore_patch_bytes(c, wdir / "patchgit", logdir / "snapshot.log")
        if fx:
            event(key, lang, "patch_bytes", "ok" if fx["fixed"] and not fx.get("left") else "warn", **fx)
        c, moved = split_misfiled_cc_sources(c)
        if moved:
            event(key, lang, "moved_to_gold", "ok", files=moved[:20], n=len(moved))
        snap = {}
        size = snapshot(c, wdir / "testbed", logdir / "snapshot.log", snap)
        routed = route_language(c, wdir / "testbed")
        if routed:       # the task becomes a task of the adapter's language (id prefix, base image, registry row, pools of that language downstream)
            c2, why = resplit_for_language(c, routed, wdir / "testbed")
            if c2 is None:
                raise Fail("adapter", "routed to %s but its split does not hold: %s" % (routed, why))
            c = {**c2, "lang": routed, "routed_from": lang}
            event(key, routed, "routed", "ok", routed_from=lang)
            if c.get("moved_to_gold") != (moved or None):
                event(key, routed, "moved_to_gold", "ok", files=(c.get("moved_to_gold") or [])[:20], n=len(c.get("moved_to_gold") or []))
            lang = routed
        tests_diff = c["test_patch"] if c["test_patch"].endswith("\n") else c["test_patch"] + "\n"
        plan = langs.detect(lang, str(wdir / "testbed"), cutoff=c.get("mergedAt"), hint=langs.hint_files(lang, tests_diff))
        gold_diff = c["patch"] if c["patch"].endswith("\n") else c["patch"] + "\n"
        # base image digest for the recipe (pulled already; best effort)
        rc, dig = docker("image", "inspect", "--format", "{{index .RepoDigests 0}}", plan.base, timeout=60)
        base_ref = dig.strip() if rc == 0 and "@sha256:" in dig else plan.base
        dc = depcache_for(key)
        if lang in CC_LANGS:
            plan = cc_initial(plan, wdir / "testbed", key)
            t1 = time.time()
            plan = build_repairing(plan, wdir, tag, logdir, key, dc)
        else:
            write_ctx(wdir, plan, plan.base, depcache=dc)
            t1 = time.time()
            build_env(wdir, tag, logdir / "build.log")
        t_build = round(time.time() - t1)
        cache = "hit" if dc else depcache_save(tag, key)
        event(key, lang, "build", "ok", sec=t_build, mb=size >> 20, variant=plan.variant, cache=cache, **_env_gb_kw(tag, plan.base),
              **({"cache_mb": dc.stat().st_size >> 20} if dc else {}),
              **({"apt": len(plan.apt), "cmake": plan.cmake, **snap, **({"cc": plan.cc} if plan.cc else {})} if lang in CC_LANGS else {}))
        files = langs.scoped_files(lang, tests_diff)
        try:
            if lang in CC_LANGS:
                plan = e2e_repairing(plan, tag, wdir, logdir, tests_diff, gold_diff, key, dc, FULL_TIMEOUT if files else EVAL_TIMEOUT)
            else:
                e2e(tag, logdir / "e2e", tests_diff, gold_diff, key, logdir / "e2e.log", timeout=FULL_TIMEOUT if files else EVAL_TIMEOUT, lang=lang)
            f2p, p2p, stats = analyse(logdir / "e2e")
            stats["mode"] = "full"
        except Fail as e:
            # a disk kill is neither a verdict on the tests nor fixed by a rebuild in scoped mode (which would also drop the reason)
            if str(e.why).startswith("disk") or not (files and (e.stage.startswith("e2e_") or e.why in ("no fail_to_pass", "no stable fail_to_pass"))):
                raise
            event(key, lang, "fallback", "ok", why=f"{e.stage}: {e.why}"[:120])
            plan = langs.detect(lang, str(wdir / "testbed"), files, cutoff=c.get("mergedAt"))  # raises Unsupported: no scoped mode for this language
            write(logdir / "e2e_full_fail.txt", f"{e.stage}: {e.why}\n")
            rc, old_id = docker("images", "-q", tag, timeout=60)
            write_ctx(wdir, plan, plan.base, depcache=dc)
            build_env(wdir, tag, logdir / "build_scoped.log")  # layer cache: only the final test.sh layer is new
            if old_id.strip():
                docker("rmi", old_id.strip(), timeout=120)
            rmtree(logdir / "e2e")
            e2e(tag, logdir / "e2e", tests_diff, gold_diff, key, logdir / "e2e_scoped.log", timeout=EVAL_TIMEOUT, lang=lang)
            f2p, p2p, stats = analyse(logdir / "e2e")
            stats["mode"] = "scoped"
            stats["scoped_files"] = len(files)
        event(key, lang, "filter", "ok", **stats)
        tid = alloc_id(lang)
        # from here to `gate` the key has no named container and a Harbor gate's command line names only the task id: release_stale
        # skips a key whose last event is emit / gate (before this event it looked idle, last = filter)
        event(key, lang, "emit", "ok", task=tid)
        write_ctx(wdir, plan, base_ref)  # recipe Dockerfile pins the digest
        env_tag = f"swemera-dg/{tid}:env"
        docker("tag", tag, env_tag)
        d = emit(c, plan, f2p, p2p, tests_diff, gold_diff, tid, env_tag)
        save_recipe(c, plan, tid, wdir, logdir / "e2e", base_ref, stats)
        row = {"task_id": tid, "language": lang, "repo": c["repo_name"], "instance_id": c["instance_id"], "merged_at": c.get("mergedAt"),
               "path": str(d), "validation": {"e2e": stats, "gate": None, "variant": plan.variant, "mode": stats["mode"]}, "judge": None,
               "status": "emitted", "ts": now(), "host": HOST, **({"routed_from": c["routed_from"]} if c.get("routed_from") else {})}
        with cpu_slot(2):  # Harbor's task container (2 CPUs, 4096 MB per task.toml) plus the verifier
            mem_admit(4)
            ok, g = gate(tid, logdir / "gate.log")
        row["validation"]["gate"] = g
        row["status"] = "validated" if ok else "gate_failed"
        row["ts"] = now()
        registry_add(row)
        event(key, lang, "gate", "ok" if ok else "fail", task=tid, **g)
        if not ok:
            raise Fail("gate", "oracle/nop mismatch", **g)
        event(key, lang, "done", "ok", task=tid, sec=round(time.time() - t0), **({"routed_from": c["routed_from"]} if c.get("routed_from") else {}))
    except Fail as e:
        ev = {"sec": round(time.time() - t0)}
        ev.update({k: v for k, v in e.kw.items() if k != "tail"})  # a Fail may carry its own sec (the step's duration)
        event(key, lang, e.stage, "fail", why=e.why, **ev)
        if e.kw.get("tail"):
            write(logdir / "fail_tail.txt", e.kw["tail"])
    except langs.Unsupported as e:
        event(key, lang, "adapter", "fail", why=str(e))
    except Exception as e:  # noqa: BLE001
        event(key, lang, "crash", "fail", why=repr(e)[:300])
        write(logdir / "crash.txt", traceback.format_exc())
    finally:
        try:
            docker("rmi", tag, timeout=300)
            docker("rmi", tag + "-prev", timeout=300)      # an E2E repair's backup (normally gone already; the error is ignored)
            if tid:
                docker("rmi", f"swemera-dg/{tid}:env", timeout=300)
        except Exception:  # noqa: BLE001
            pass
        try:
            sweep_task_layers(key)         # whatever the outcome: the layers of failed attempts / repair rounds / the E2E rebuild
        except Exception as e:  # noqa: BLE001
            event(key, lang, "layers_swept", "ok", error=repr(e)[:200])
        rmtree(wdir)


# ------------------------------------------------------------------------------------------------ jit
def jit(tid, validate=True, keep=False, env_tag=None, task_tag=None):
    r = RECIPES / tid
    meta = json.loads((r / "recipe.json").read_text())
    tmp = ROOT / "tmp" / f"jit-{tid}-{JIT_ID}"
    rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        for sub in ("tools", "task", "opt-swemera", "frozen"):
            shutil.copytree(r / sub, tmp / sub)
        shutil.copyfile(r / "Dockerfile.env", tmp / "Dockerfile.env")
        warm = bool(WARM_VARIANTS.match(meta.get("variant") or ""))
        if warm:
            shutil.copyfile(WARM_SCRIPT, tmp / "swemera-warm.sh")
            env = warm_env((tmp / "task" / "test.sh").read_text(encoding="utf-8", errors="replace"))
            with open(tmp / "Dockerfile.env", "a", encoding="utf-8") as fh:
                fh.write(WARM_STEP.format(timeout=WARM_TIMEOUT, tries=WARM_TRIES))
                fh.write("".join(e + "\n" for e in env))
            print("warm-up step added for variant", meta["variant"], "| ENV from test.sh:", "; ".join(env) or "none")
        (tmp / "testbed").mkdir()
        rc, o = run(["tar", "--zstd", "-xf", str(r / "snapshot.tar.zst"), "-C", str(tmp / "testbed")], timeout=1200)
        if rc != 0:
            print("snapshot extract failed", o)
            return 1
        tag = env_tag or meta["env_tag"]
        build_env(tmp, tag, tmp / "build.log", extra_s=WARM_TRIES * (WARM_TIMEOUT + 30 + 90) + 600 if warm else 0)
        print("built", tag)
        if warm:
            outcome = warm_outcome(tmp / "build.log", tag)
            if outcome != "done":
                keep_build_log(tid, tmp / "build.log", tail=False)
                if os.environ.get("DG_WARM_ACCEPT") != outcome:
                    print("FAIL warm-up", outcome, "(the image is built, not checked; datagen/jit_warm.sh)")
                    return 3 if os.environ.get("DG_WARM_HOLD") == "1" else 2
                print("warm-up", outcome, "accepted (DG_WARM_ACCEPT)")
        if validate:
            ok = quickcheck(tid, env_tag=tag if env_tag else None, task_tag=task_tag)
            print("quickcheck", "OK" if ok else "FAILED")
            return 0 if ok else 2
        return 0
    except Fail as e:
        # The build log's tail goes to stdout too: distill-collect.sh runs `distill_collect.py neterr` on this output to
        # tell a download failure (a free try) from the task's own, and logs its last 2 lines (where the log was kept).
        keep_build_log(tid, tmp / "build.log", tail=True)
        print("FAIL", e)  # the last line: the driver logs it
        return 1
    finally:
        rmtree(tmp)


def warm_outcome(log: Path, tag: str) -> str:
    """Prints the warm-up's "warm-up:" lines of the last build attempt that ran the step (a later attempt that took it
    from the cache has none), else the outcome the image keeps (every attempt took it from the cache) -> its outcome
    word, or "none"."""
    try:
        with open(log, encoding="utf-8", errors="replace") as fh:
            attempts = [[]]
            for line in fh:
                if line.startswith(BUILD_ATTEMPT):
                    attempts.append([])
                elif m := WARM_RESULT.search(line):
                    attempts[-1].append(m.group(0))
    except OSError as x:
        print("reading the build log failed:", repr(x)[:300])
        attempts = [[]]
    res = next((a for a in reversed(attempts) if a), [])
    if not res:
        rc, o = docker("run", "--rm", "--network", "none", "--entrypoint", "cat", tag, WARM_OUTCOME_FILE, timeout=300)
        kept = WARM_RESULT.search(o) if rc == 0 else None
        res = [f"{kept.group(0)} (kept in the image: the step came from the cache)" if kept
               else f"warm-up: no result in the build log or the image (rc={rc}: {o.strip()[-200:]})"]
    print(*res, sep="\n")
    m = WARM_OUTCOME.match(res[-1])
    return m[1] if m else "none"


def keep_build_log(tid, log: Path, tail: bool):
    """Up to JIT_LOG_KEEP bytes of the build log's end into JITLOGS (diagnostics only), and with tail its last
    JIT_LOG_TAIL lines to stdout."""
    data = b""
    try:
        if log.exists():
            with open(log, "rb") as fh:
                fh.seek(max(0, log.stat().st_size - JIT_LOG_KEEP))
                data = fh.read()
    except Exception as x:  # noqa: BLE001  (diagnostics only)
        print("reading the build log failed:", repr(x)[:300])
    if not data:
        return
    if tail:  # without the warm-up's diagnostics: they quote its test run, and neterr reads this output
        lines = [x for x in data.decode(errors="replace").rstrip("\n").split("\n")  # not splitlines: a \r progress bar
                 if not x.startswith(WARM_DIAG)]
        print("build log tail:", *lines[-JIT_LOG_TAIL:], sep="\n")
    try:
        kept = jit_logdir(tid)
        (kept / "build.log").write_bytes(data)
        print("logs kept in", kept)
    except Exception as x:  # noqa: BLE001  (diagnostics only)
        print("keeping the build log failed:", repr(x)[:300])


def jit_logdir(tid) -> Path:
    d = JITLOGS / f"{tid}-{time.strftime('%Y%m%d-%H%M%S')}-{JIT_ID}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def quickcheck(tid, env_tag=None, task_tag=None):
    """gold -> reward 1, no patch -> reward 0, using the task's own environment/Dockerfile, tests/ and solution/ (no Harbor).
    A mode with the wrong reward keeps its /logs/verifier and command outputs under JITLOGS."""
    d = TASKS / tid
    img = task_tag or f"swemera-dg/{tid}:task"
    dockerfile = d / "environment" / "Dockerfile"
    if env_tag:
        # Keep the source task immutable while building against the isolated image.
        import tempfile
        source = dockerfile.read_text(encoding="utf-8")
        original = f"swemera-dg/{tid}:env"
        lines = source.splitlines(keepends=True)
        matches = [i for i, line in enumerate(lines) if re.match(r"^FROM\s+", line, re.I)]
        if len(matches) != 1 or original not in lines[matches[0]]:
            raise Fail("quickcheck", "unexpected task Dockerfile FROM")
        lines[matches[0]] = lines[matches[0]].replace(original, env_tag)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False, dir=ROOT / "tmp") as f:
            f.writelines(lines)
            isolated_dockerfile = Path(f.name)
        dockerfile = isolated_dockerfile
    try:
        rc, o = docker("build", "-f", dockerfile, "-t", img, d / "environment", timeout=1800)
    finally:
        if env_tag:
            isolated_dockerfile.unlink(missing_ok=True)
    if rc != 0:
        print("task image build failed", o[-300:])
        return False
    out = {}
    kept = None
    try:
        for mode in ("gold", "nop"):
            name = f"dg-qc-{tid}-{mode}-{JIT_ID}"
            rc, o = docker_run_on_e2e_net("-d", "--name", name, "--cpus", "2", "--memory", "4g", "--entrypoint", "sleep", img, "infinity",
                                          timeout=300)
            if rc != 0:
                print("quickcheck container start failed:", o[-300:])
                return False
            try:
                docker("exec", name, "mkdir", "-p", "/logs/verifier", "/logs/agent", "/logs/artifacts")
                docker("cp", d / "tests", f"{name}:/tests")
                notes = []
                if mode == "gold":
                    docker("cp", d / "solution", f"{name}:/solution")
                    src, so = docker("exec", name, "bash", "/solution/solve.sh", timeout=600)
                    notes.append(f"solve.sh rc={src}\n{so}")
                trc, to = docker("exec", name, "bash", "-c",
                                 "chmod +x /tests/test.sh; /tests/test.sh > /logs/verifier/test-stdout.txt 2>&1", timeout=4000)
                notes.append(f"test.sh rc={trc}\n{to}")
                rc, rw = docker("exec", name, "cat", "/logs/verifier/reward.txt", timeout=60)
                out[mode] = rw.strip()
                if out[mode] != ("1" if mode == "gold" else "0"):
                    try:
                        kept = kept or jit_logdir(tid)
                        (kept / mode).mkdir(exist_ok=True)
                        crc, co = docker("cp", f"{name}:/logs/verifier/.", kept / mode, timeout=600)
                        notes.append(f"docker cp /logs/verifier rc={crc}\n{co}")
                        write(kept / mode / "commands.txt", "\n\n".join(notes) + "\n")
                        print(f"quickcheck {mode}: logs kept in {kept / mode}")
                    except Exception as x:  # noqa: BLE001  (diagnostics only)
                        print(f"quickcheck {mode}: keeping the logs failed: {repr(x)[:300]}")
            finally:
                docker("rm", "-f", name, timeout=120)
    finally:
        docker("rmi", img, timeout=300)
    print("quickcheck rewards", out)
    return out.get("gold") == "1" and out.get("nop") == "0"


# ------------------------------------------------------------------------------------------- funnel
def funnel():
    rows = jsonl.read(EVENTS)
    last = {}
    routed = {r["key"]: r["lang"] for r in rows if r["stage"] == "routed"}      # c/cpp candidates processed by another language's adapter
    for r in rows:
        if r["stage"] in ("start",):
            last[r["key"]] = {"lang": r["lang"], "end": None}
        elif r["key"] in last and r["status"] != "ok" or r["stage"] == "done":
            last.setdefault(r["key"], {"lang": r["lang"]})["end"] = r["stage"] + ("" if r["stage"] == "done" else ":" + str(r.get("why", ""))[:40])
    by = {}
    for k, v in last.items():
        by.setdefault(v["lang"], {}).setdefault(v.get("end") or "running", 0)
        by[v["lang"]][v.get("end") or "running"] += 1
    rt = {}
    for k, v in last.items():
        if k in routed:
            rt.setdefault(v["lang"], {}).setdefault(routed[k], 0)
            rt[v["lang"]][routed[k]] += 1
    for lang, d in sorted(by.items()):
        print(lang, sum(d.values()), dict(sorted(d.items(), key=lambda x: -x[1])), *(["(routed to %s)" % ", ".join("%s %d" % x for x in sorted(rt[lang].items()))] if lang in rt else []))
    reg = list({r["task_id"]: r for r in jsonl.read(REGISTRY)}.values())  # latest row per task
    cnt = {}
    for r in reg:
        cnt[(r["language"], r["status"])] = cnt.get((r["language"], r["status"]), 0) + 1
    print("registry:", dict(sorted(cnt.items())))
    boost = {key_of(c) for c in load_index(langs.PRIORITY) if c.get("cap_boost")}  # extra candidates of repos that already validated
    for name, flag in (("cap_boost", True), ("other", False)):
        ks = [k for k in last if (k in boost) == flag]
        rs = [r for r in reg if (key_of({"instance_id": r["instance_id"]}) in boost) == flag]
        val = [r for r in rs if r["status"] == "validated"]
        print("%-9s started %3d  done %3d  registry %3d  validated %3d  judge passed %3d  strict %3d" % (
            name, len(ks), sum(1 for k in ks if last[k].get("end") == "done"), len(rs), len(val),
            sum(1 for r in val if (r.get("judge") or {}).get("passed")),
            sum(1 for r in val if ((r.get("validation") or {}).get("e2e") or {}).get("f2p_mode") == "strict")))
    skips = {}
    for r in rows:
        if r["stage"] == "prefilter":
            skips[r.get("why")] = skips.get(r.get("why"), 0) + 1
    print("prefilter skips:", skips)


def retry(lang_list, reason_re, before, dry, keys=None, include_filter=False):
    """Release the claims of candidates whose last event is a build/adapter-type failure matching reason_re (an adapter
    was improved since), so the pool picks them up again.  before: only failures older than this UTC timestamp.  include_filter: also
    release `filter`-stage failures (a change of how results are collected changes their outcome); done and prefilter never."""
    rx = re.compile(reason_re)
    last, routed = {}, {}
    for e in jsonl.read(EVENTS):
        k = e["key"]
        if e["stage"] == "routed":
            routed[k] = e["lang"]
        if e["stage"] == "start":
            last[k] = {"lang": e["lang"], "end": None}
        elif k in last and (e["status"] == "fail" or e["stage"] in ("done", "prefilter")):
            last[k]["end"] = e
    n = 0
    for k, v in sorted(last.items()):
        e = v["end"]
        if not e or v["lang"] not in lang_list or e["stage"] in ("done", "prefilter") or (e["stage"] == "filter" and not include_filter) or (e["stage"] == "gate" and not keys):
            continue   # a gate failure is only released by name (an adapter fix that changes the verifier environment)
        if before and e["ts"] >= before:
            continue
        if keys and k not in keys:
            continue
        text = e["stage"] + ":" + str(e.get("why", ""))
        if not rx.search(text):
            continue
        n += 1
        print(("would retry " if dry else "retry ") + k, text[:80], *(["(routed to %s; select it with --langs %s)" % (routed[k], v["lang"])] if k in routed else []))
        if not dry:
            shutil.rmtree(CLAIMS / k, ignore_errors=True)
            event(k, v["lang"], "retry", "ok", was=text[:120])
    print(n, "candidates released" if not dry else "candidates would be released")


def reclaim():
    """After a pool was killed: release the claims of this host's unfinished tasks and remove their leftovers.
    Run only while no other pipeline process works on this host."""
    state = {}
    for e in jsonl.read(EVENTS):
        k = e["key"]
        if e["stage"] == "start":
            state[k] = (e["host"], e["lang"])
        elif e["stage"] in ("done", "prefilter", "reclaimed") or e["status"] == "fail":
            state.pop(k, None)
    for k, (h, lang) in sorted(state.items()):
        if h != HOST:
            continue
        rc, names = docker("ps", "-a", "--format", "{{.Names}}", "--filter", f"name=^{container_prefix(k)}")
        legacy = ""
        if len(k) > 40:      # a pool of the previous code named its containers dg-<key[:40]>-<pid>-<ts>
            rc, legacy = docker("ps", "-a", "--format", "{{.Names}}", "--filter", f"name=^dg-{re.escape(k[:40])}-")
        for n in names.split() + legacy.split():
            # reclaim runs only while no pool of this host is alive (see above), so a container named like this one, whichever key it was started for, is a leftover
            if container_is_ours(n, k) or legacy_container_is_ours(n, k):
                docker("rm", "-f", n, timeout=120)
        rc, imgs = docker("images", "--format", "{{.Repository}}:{{.Tag}}", timeout=60)
        for img in imgs.split():
            if image_is_ours(img, k):
                docker("rmi", img, timeout=300)
        rmtree(WORK / k)
        rmtree(CLAIMS / k)
        event(k, lang, "reclaimed", "ok")
        print("reclaimed", k)


def release_stale(min_age_min, dry):
    """Release the tasks of this host whose worker is gone: a `start` event older than min_age_min without an end event, no
    container `dg-<key>-*` and no command of a running pool that mentions the key (a build has no named container).  Unlike
    `reclaim` it is safe while pools run.  Pools killed in the disk emergency of 2026-10-31 left such tasks; their claims kept the
    candidates (rust: moonlink, facet, servo) out of the queue and their `start` events kept disk reserved for 4 h."""
    state = {}
    for e in jsonl.read(EVENTS):
        k, st = e["key"], e["stage"]
        if st == "start":
            state[k] = [e["host"], e["lang"], e["ts"], "start"]
        elif st in ("done", "prefilter", "reclaimed") or e["status"] == "fail":
            state.pop(k, None)
        elif k in state:
            state[k][3] = st
    rc, names = docker("ps", "-a", "--format", "{{.Names}}", timeout=120)
    rc2, live = docker("ps", "--format", "{{.Names}}", timeout=120)
    if rc or rc2:      # an empty list from a failed call would read as "nothing is running"
        print("release-stale: `docker ps` failed; refusing to release anything")
        return 2
    running = []
    for p in live.split():
        if p.startswith("dg-pool"):
            # `-eo args` fails on this daemon ("Couldn't find PID field in ps output"); `-eo pid,args` works
            rc, o = docker("top", p, "-eo", "pid,args", timeout=60)
            if rc != 0:
                print(f"release-stale: `docker top {p}` failed (rc {rc}): {o[-200:]}; refusing to release anything without knowing what builds")
                return 2
            running.append(o)
    running = "\n".join(running)
    now_ts = time.time()
    for k, (h, lang, ts, last) in sorted(state.items()):
        if h != HOST or last in ("emit", "gate", "judge"):
            continue
        try:
            age = now_ts - calendar.timegm(time.strptime(ts, "%Y-%m-%dT%H:%M:%SZ"))
        except ValueError:
            continue
        if age < min_age_min * 60 or any(container_is_ours(n, k) or legacy_container_is_ours(n, k) for n in names.split()) or key_in_args(k, running):
            continue
        print(("would release" if dry else "released"), k, lang, "last=" + last, "age=%d min" % (age / 60))
        if dry:
            continue
        for n in names.split():
            if container_is_ours(n, k):
                docker("rm", "-f", n, timeout=120)
        for img in docker("images", "--format", "{{.Repository}}:{{.Tag}}", timeout=60)[1].split():
            if image_is_ours(img, k):
                docker("rmi", img, timeout=300)
        rmtree(WORK / k)
        rmtree(CLAIMS / k)
        event(k, lang, "reclaimed", "ok", why="stale")


# ---------------------------------------------------------------------------------------------- main
def _scan_events(host=None, now_ts=None):
    """-> (GB that the tasks in flight on this host (all pools) may still take, {key: GB a past disk kill of the task on this host says it needs}).
    A task that is still to build its env image reserves RESERVE_GB[lang], or what a past disk kill says (kill_need_gb); a built one the image
    it holds (RESERVE_BUILT_GB at least): the E2E container rebuilds the repository in its writable layer, which grows with the build tree
    the image already carries (a proxy, not measured per task), and the gate builds on the image."""
    host = host or HOST
    now_ts = now_ts or time.time()
    state, kills, langs_of = {}, {}, {}
    for e in jsonl.read(EVENTS):
        k, st = e["key"], e["stage"]
        if st == "start":
            langs_of[k] = e["lang"]          # also of tasks that are over: an E2E kill's need uses its language
        if st == "disk_kill" and e.get("host") == host and k != "-":
            kills[k] = max(kills.get(k, (0.0, "")), (float(e.get("writable_gb") or 0.0), e.get("kind", "build")))
        if st == "start":
            state[k] = [e["host"], e["lang"], False, e["ts"], 0.0]
        elif st in ("done", "prefilter", "reclaimed") or e["status"] == "fail":
            state.pop(k, None)
        elif st in ("build", "rebuilt") and k in state:
            state[k][2], state[k][4] = True, float(e.get("image_gb") or 0.0)
        elif st == "rebuild" and k in state:    # an E2E repair rebuilds the image: the full reservation again until it is built
            state[k][2] = False
    needs = {k: kill_need_gb(langs_of.get(k, ""), gb, kind) for k, (gb, kind) in kills.items()}
    total, in_flight = 0.0, 0
    for k, (h, lang, built, ts, image_gb) in state.items():
        try:
            age = now_ts - calendar.timegm(time.strptime(ts, "%Y-%m-%dT%H:%M:%SZ"))
        except ValueError:
            age = 0
        if h == host and age < RESERVE_MAX_AGE_S:
            in_flight += 1
            total += max(RESERVE_BUILT_GB, image_gb if lang in CC_LANGS else 0.0) if built else max(RESERVE_GB.get(lang, RESERVE_DEFAULT_GB), needs.get(k, 0.0))
    return total, needs, in_flight


def kill_need_gb(lang, killed_gb, kind):
    """GB a task whose container the disk watchdog killed at `killed_gb` needs on a retry.  A build step: the step grows to at least that and the
    legacy builder's commit copies it once more (it needs as much free disk again), so twice.  An E2E container: its layer again plus the env
    image that is built first (RESERVE_GB)."""
    if kind == "e2e":
        return killed_gb + RESERVE_GB.get(lang, RESERVE_DEFAULT_GB)
    return 2 * killed_gb


def reserved_gb(host=None, now_ts=None):
    """Disk the tasks in flight on this host (all pools) may still take, from the event log (see _scan_events).  Fourteen workers per pool all
    looked at the free space at once and started builds together: the host went from 43 GB to 3 GB free in 15 minutes (2026-10-31), on a disk that
    other users share."""
    return _scan_events(host, now_ts)[0]


def admit_gb():
    """Free disk (GB) minus what the tasks in flight may still take."""
    return shutil.disk_usage("/").free / 2**30 - reserved_gb()   # docker root shares the host's / with other users


_waiting_keys = set()      # keys that already logged `disk_key_wait`


def _fits_factory(head, needs, capacity, idle=False):
    """next_candidate's `fits(c) -> (verdict, why)`: a task with a past disk kill needs what that kill says (kill_need_gb) in addition to the
    MIN_FREE_GB margin.  "wait" (one `disk_key_wait` event; the key stays unclaimed and the worker takes the next candidate) while the room is
    short.  "never" only when `idle`: nothing is in flight on this host (all pools), so `capacity` = the free disk is exact and stable, and
    need + MIN is more than it; the key then fails at admission with a `disk` reason (the funnel shows it, `retry --reason disk` finds it).
    A busy moment's free disk is not a bound: running tasks give their space back."""
    def fits(c):
        k = key_of(c)
        if k not in needs:
            return "ok", ""
        need = max(needs[k], RESERVE_GB.get(c["lang"], RESERVE_DEFAULT_GB))
        if idle and need + MIN_FREE_GB > capacity:
            _waiting_keys.discard(k)
            return "never", f"disk (needs {need:.0f} GB, at most {max(capacity - MIN_FREE_GB, 0):.0f} GB on this host)"
        if head - need >= MIN_FREE_GB:
            _waiting_keys.discard(k)
            return "ok", ""
        if k not in _waiting_keys:
            _waiting_keys.add(k)
            event(k, c["lang"], "disk_key_wait", "ok", need_gb=round(need, 1), headroom_gb=round(head, 1), idle=idle)
        return "wait", ""
    return fits


def worker_loop(lang_list, shard, stop, limit):
    n = 0
    while not stop.is_set():
        with _lock:  # check, claim and announce atomically: the next worker's check must see this task's reservation
            reserved, needs, in_flight = _scan_events()
            free = shutil.disk_usage("/").free / 2**30
            head = free - reserved
            c = next_candidate(lang_list, shard, fits=_fits_factory(head, needs, free, idle=in_flight == 0)) if head >= MIN_FREE_GB else None
            if c is not None:
                event(key_of(c), c["lang"], "start", "ok")
        if c is None:
            if head < MIN_FREE_GB:
                event("-", "-", "disk_wait", "ok", free_gb=round(shutil.disk_usage("/").free / 2**30, 1), headroom_gb=round(head, 1))
                stop.wait(120)
            else:
                stop.wait(60)
            continue
        try:
            process(c, started=True)
        except Exception as e:  # noqa: BLE001  one bad task must not end the worker
            event(key_of(c), c.get("lang", "-"), "crash", "fail", why="worker: " + repr(e)[:250])
        n += 1
        if limit and n >= limit:
            return


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("work")
    w.add_argument("--workers", type=int, default=8)
    w.add_argument("--langs", default=",".join(langs.PRIORITY))
    w.add_argument("--limit", type=int, default=0, help="tasks per worker, 0 = forever")
    w.add_argument("--shard", default="", help="i/n")
    o = sub.add_parser("one")
    o.add_argument("instance_id")
    j = sub.add_parser("jit")
    j.add_argument("task")
    j.add_argument("--no-validate", action="store_true")
    j.add_argument("--keep", action="store_true")
    sub.add_parser("funnel")
    pk = sub.add_parser("peek")
    pk.add_argument("--langs", default=",".join(langs.PRIORITY))
    pk.add_argument("-n", type=int, default=5)
    sub.add_parser("reclaim")
    rs_ = sub.add_parser("release-stale")
    rs_.add_argument("--min-age", type=int, default=100, help="minutes since the start event")
    rs_.add_argument("--dry", action="store_true")
    g_ = sub.add_parser("regate")
    g_.add_argument("task", nargs="+", help="one or more task ids, run one after the other")
    g_.add_argument("--note", default="regate", help="the reason, stored in the superseding registry row")
    r_ = sub.add_parser("retry")
    r_.add_argument("--langs", required=True)
    r_.add_argument("--reason", default=".", help="regex on '<stage>:<why>' of the last failure")
    r_.add_argument("--before", default="", help="only failures older than this UTC timestamp (ISO)")
    r_.add_argument("--keys", default="", help="comma-separated candidate keys (default: all matching)")
    r_.add_argument("--include-filter", action="store_true", help="also release candidates that failed the f2p/p2p filters")
    r_.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    for d in (STATE, CLAIMS, WORK, RECIPES, TASKS, GATE, LOGS):
        d.mkdir(parents=True, exist_ok=True)
    if a.cmd == "funnel":
        return funnel()
    if a.cmd == "reclaim":
        return reclaim()
    if a.cmd == "release-stale":
        sys.exit(release_stale(a.min_age, a.dry) or 0)      # 2: docker could not list what runs
    if a.cmd == "peek":
        return peek(a.langs.split(","), a.n)
    if a.cmd == "regate":
        rcs = []
        for t in a.task:
            try:
                rcs.append(regate(t, a.note))
            except SystemExit as e:  # one task's recipe/registry problem must not stop the rest of the batch
                print(e.code if isinstance(e.code, str) else f"{t}: exit {e.code}", file=sys.stderr, flush=True)
                rcs.append(1)
        sys.exit(max(rcs))
    if a.cmd == "retry":
        return retry(a.langs.split(","), a.reason, a.before, a.dry, set(a.keys.split(",")) if a.keys else None, a.include_filter)
    if a.cmd == "jit":
        sys.exit(jit(a.task, not a.no_validate, a.keep))
    if a.cmd == "one":
        for c in load_candidates(langs.PRIORITY):
            if c["instance_id"].lower() == a.instance_id.lower():
                why = prefilter(c)
                if why:
                    print("prefilter:", why)
                    return
                CLAIMS.mkdir(parents=True, exist_ok=True)
                claim(key_of(c))
                process(c)
                return
        print("not found")
        return
    shard = None
    if a.shard:
        i, n = a.shard.split("/")
        shard = (int(i), int(n))
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    lang_list = a.langs.split(",")
    # SIGTERM only stops the workers taking new tasks; they finish the current ones, and the watchdog guards those until the last has exited
    wd_stop = threading.Event()
    wd = threading.Thread(target=disk_watchdog, args=(wd_stop,), daemon=True, name="disk-watchdog")
    wd.start()
    try:
        with ThreadPoolExecutor(a.workers) as ex:
            futs = [ex.submit(worker_loop, lang_list, shard, stop, a.limit) for _ in range(a.workers)]
            for f in futs:
                f.result()
    finally:
        wd_stop.set()
        wd.join(DISK_CHECK_S + 60)


if __name__ == "__main__":
    main()
