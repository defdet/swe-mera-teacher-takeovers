"""Bookkeeping of a teacher distillation collection run.

    distill_collect.py scan <run-dir>      classify every trial, rewrite <run-dir>/manifest.jsonl and status.md
                                           (--todo <file>: also write todo's lines there, from the same scan)
    distill_collect.py todo <run-dir>      tasks that still need attempts, one "<task> <attempts> <launches>" per line
    distill_collect.py traces <run-dir>    trace_check of every trial, read fresh; exit 1 if any is incomplete
    distill_collect.py neterr <log>        exit 0 if a JIT build log (or the logs it kept) shows a download failure or
                                           the host's inotify limit: the route's or the host's, not the task's

Run layout (made by the driver): config.env (K, MAX_LAUNCHES, ...), tasks.txt (the approved pool), experiments/<id>/
(one remote/experiment.sh run per launch of a task, named <run>-<task>-l<n>: meta.json, jobs/, llm-logs/),
state/gaveup.txt ("<task> <reason>" lines), state/launches/<task> (launches the driver started, also those that left
no experiment dir).

Trial classes:
  valid  the agent ended on its own (submitted, time_budget, context_overflow, step_limit) and the verifier graded it,
         or the verifier timed out on its patch (a hang the patch caused; flagged verifier_timeout). Counts towards the
         K attempts of its task; the SFT export later takes the solved ones.
  infra  not the agent's doing, so not counted, and the driver launches the task again (at most MAX_LAUNCHES launches):
         an llm_real_timeout / llm_error / llm_bad_request / Harbor timeout or exception, no verifier reward, a failed
         grading whose verifier build/test output shows a dependency download that failed for a network reason
         (net_error: a repository or network route was down), a failed grading
         whose verifier ran out of the host's inotify instances and ran no graded test that failed (host_limit; the
         rows cached before it got only that field added), a failed grading
         whose every failed graded test failed on the verifier's network (offline: DNS, no route), more than RETRY_CHARGED_S of LLM retry waits charged to the virtual clock (OpenRouter
         errors, not the agent; the time notes told it to hurry), a verifier timeout after the test runner had finished
         its run (verifier_hang, HANG_AFTER_RUN), a trial whose files could not be read (scan_error),
         or an otherwise valid trial whose saved trace does not match its proxy log (trace_incomplete, trace_check).
Rows of an experiment that has ended (meta.json "finished", or an ABORTED marker the driver writes when experiment.sh
died) are cached in <experiment>/collect.json: the llm-logs are ~12 MB per trial and are read once (not cached while a
trial has a scan_error).
"""

import argparse
import bisect
import collections
import datetime
import ipaddress
import json
import os
import pathlib
import re
import socket
import sys
import threading
import time
import uuid

from summarize_run import job_dirs, load_json, summarize_trial

ROOT = pathlib.Path(os.environ.get("SWE_ROOT", str(pathlib.Path(__file__).resolve().parent.parent)))
TASKS_DIR = ROOT / "datagen" / "tasks"
VALID_EXITS = {"submitted", "time_budget", "context_overflow", "step_limit"}
JVM_LANGS = {"java", "kotlin", "scala"}
RETRY_CHARGED_S = 120  # [invented] retry waits a trial may carry and still count as the agent's own
NAME = re.compile(r"-(?P<task>[a-z0-9]+-\d+)-l(?P<n>\d+)$")
# Dependency downloads that failed in the verifier for a network reason. A missing artifact (a wrong dependency the
# agent added) reads "Could not find" / "not found", so the generic "Could not resolve dependencies" lines are not
# Require a transport error on the matching line.
NET_TRANSFER = re.compile(r"Could not (GET|HEAD) 'https?://|Could not transfer (artifact|metadata) ")
NET_HOSTS = re.compile(r"repo1?\.maven\.(apache\.)?org|plugins(-artifacts)?\.gradle\.org|(services|downloads)\.gradle\.org|"
                       r"repo\.scala-sbt\.org|repo\.typesafe\.com")
NET_CAUSE = re.compile(r"Could not transfer|status code:? ?(429|5\d\d)|Received status code (429|5\d\d)|Too Many Requests|"
                       r"Connection (refused|reset|timed out|closed)|Read timed out|[Cc]onnect timed out|SocketTimeoutException|"
                       r"ConnectException|SocketException|UnknownHostException|SSLException|SSLHandshakeException|"
                       r"Remote host terminated the handshake|handshake_failure|No route to host|Network is unreachable|"
                       r"download error|Premature end of Content-Length|Failed to transfer")


def net_error_line(line: str) -> bool:
    return bool(NET_TRANSFER.search(line) or (NET_HOSTS.search(line) and NET_CAUSE.search(line)))


# The host ran out of a kernel resource that root in every container shares (fs.inotify.max_user_instances is 128 on
# the host): sbt file watchers of JVM trials and builds running at once used it up, and 3 of the 4 scala-00006 verifiers had
# every test "ignored" (2026-11-07; the fourth, graded after them, ran the tests). Java (whose wording also covers a
# process out of fds), Node, Python watchdog and .NET wordings; not a bare EMFILE (a patch can leak fds).
HOST_LIMIT = re.compile(r"User limit of inotify (instances|watches) reached|inotify (instance|watch) limit reached|"
                        r"System limit for number of file watchers reached|inotify_init1? failed|"
                        r"configured user limit \(\d+\) on the number of inotify (instances|watches) has been reached|"
                        r"system limit on the number of inotify instances has been reached")
# A JIT build's own network failures, as the package managers word them (npm, yarn, pip, Go, cargo, curl, HTTP), not
# on a warning of a retry (NOT_FINAL): a recovered one is no failure. Builds only (neterr; its log is the build's
# output, the quickcheck's tests are kept apart). A recipe's build once passed, so its failure with one of these is the
# route's; at worst a failed build gets one of its JIT_FREE_TRIES (typescript-00111, 2026-11-07: "npm error network
# read ETIMEDOUT" three times, counted as a try). Opus review 2026-11-07.
BUILD_NET_ERROR = re.compile(r"npm (ERR!|error) (network |code (ETIMEDOUT|ECONNRESET|ECONNREFUSED|EAI_AGAIN|ENOTFOUND|"
                             r"ESOCKETTIMEDOUT|EPIPE|ERR_SOCKET_TIMEOUT|E429|E5\d\d)\b)|"
                             r"\b(read|connect|write) E(TIMEDOUT|CONNRESET|CONNREFUSED|PIPE)\b|"
                             r"code: '(ETIMEDOUT|ECONNRESET|ESOCKETTIMEDOUT|EAI_AGAIN)'|"
                             r"unexpected error occurred: \"[^\"\n]*(ETIMEDOUT|ESOCKETTIMEDOUT|ECONNRESET|EAI_AGAIN|ENOTFOUND)|"
                             r"trouble with your network connection|ReadTimeoutError|ConnectTimeoutError|Read timed out|"
                             r"[Cc]onnection (timed out|reset by peer)|TLS handshake timeout|i/o timeout|"
                             r"Timeout was reached|^\s*\[(6|7|35|52|56)\] |"
                             r"curl: \((6|7|28|35|52|56)\)|RPC failed; curl (6|7|28|35|52|56)\b|"
                             r"\b(429 Too Many Requests|50[234] (Bad Gateway|Service Unavailable|Gateway Time-?out))")
# "retry" as a word, not in an artifact or package name (org.springframework.retry:spring-retry:jar:2.0.0, Opus re-check
# 2026-11-08); a sentence may end on it (", will retry.")
NOT_FINAL = re.compile(r"[Ww]arn|WARN|Retrying|(?<![-.:/])\bretry\b(?![-:/]|\.\w)|tries remaining|Will retry")
VERIFIER_LOGS = ("command_build.log", "command_test.log", "test-stdout.txt")
# pipeline.quickcheck names the dir where it kept a mode's /logs/verifier; the JIT log itself has none of its output.
# scala-00013 (2026-11-07): both gold quickchecks had sbt fail on the host's inotify limit, and both were counted as
# tries. The dir is <JITLOGS>/<task>-<YYYYmmdd-HHMMSS>-<pid>[/<mode>].
KEPT_LOGS = re.compile(r"logs kept in (\S+)\s*$", re.M)
KEPT_TASK = re.compile(r"^(?P<task>.+)-\d{8}-\d{6}-\d+$")


def build_net_line(line: str) -> bool:
    return bool(net_error_line(line) or OFFLINE_ERROR.search(line) or HOST_LIMIT.search(line)
                or (BUILD_NET_ERROR.search(line) and not NOT_FINAL.search(line)))


def neterr(log: pathlib.Path) -> str | None:
    """The first line of a failed JIT build that is the route's or the host's, not the task's: in the JIT log (the
    build's output and its tail), any download failure, DNS failure or the host's inotify limit; else in a kept
    quickcheck mode's verifier output (kept_quickcheck_line)."""
    text = log.read_text(encoding="utf-8", errors="replace")
    hit = next((x for x in text.splitlines() if build_net_line(x)), None)
    for m in KEPT_LOGS.finditer(text):
        if hit:
            break
        d = pathlib.Path(m.group(1))
        task = next((t.group("task") for t in map(KEPT_TASK.match, (d.name, d.parent.name)) if t), None)
        try:
            dirs = [d, *sorted(p for p in d.iterdir() if p.is_dir())] if d.is_dir() else []
        except OSError:
            dirs = []
        hit = next((h for h in (kept_quickcheck_line(s, task) for s in dirs) if h), None)
    return hit


def kept_quickcheck_line(mode_dir: pathlib.Path, task: str | None) -> str | None:
    """A quickcheck mode's verifier output (no agent patch in it). A HOST_LIMIT line as host_limit counts it: when no
    graded test ran and failed (a watchdog task's gold failing on its own, its test ids naming the limit). A network
    failure, not on a warning of a retry (NOT_FINAL): in the build phase (command_build.log) as a build's
    (build_phase_net_line); in the tests' output as a trial verifier's (net_error_line), since a test may word the rest
    itself (a client's timeout handling). Never a nop mode that scored 1: a network or host failure only lowers a
    reward, so the tests passing without the fix is the task's own drift. Two Opus reviews, 2026-11-07."""
    try:
        if mode_dir.name == "nop" and (mode_dir / "reward.txt").read_text(encoding="utf-8").strip() == "1":
            return None
    except (OSError, ValueError):  # no reward or an unreadable one: the logs decide
        pass
    blocked = None  # graded_test_failed, read once
    for name in VERIFIER_LOGS:
        net = build_phase_net_line if name == "command_build.log" else net_error_line
        try:  # line by line: a kept test-stdout.txt of a big suite runs to many MB
            with open(mode_dir / name, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if HOST_LIMIT.search(line):  # however the line goes on (a watched path may hold "warn")
                        if blocked is None:
                            blocked = graded_test_failed(mode_dir / "parse_result.json", task)
                        if not blocked:
                            return line.rstrip("\n")
                    elif net(line) and not NOT_FINAL.search(line):
                        return line.rstrip("\n")
        except OSError:  # not kept, or unreadable
            continue
    return None


def build_phase_net_line(line: str) -> bool:
    """build_net_line without HOST_LIMIT (the caller's) and without a bare UnknownHostException, which a compile error
    names too ("unreported exception UnknownHostException"); Java's own failure reads "UnknownHostException: <host>"."""
    if net_error_line(line) or (BUILD_NET_ERROR.search(line) and not NOT_FINAL.search(line)):
        return True
    return (any(m.group(0) != "UnknownHostException" for m in OFFLINE_ERROR.finditer(line))
            or bool(re.search(r"UnknownHostException: [\w.-]+", line)))


def retry_charged_s(trial: pathlib.Path, end: dict) -> tuple[int, float]:
    """LLM retries of the trial and the seconds they cost the virtual clock: gated >= 0.3.2 logs them (end event
    retry_s). Older events: the k-th retry of a call slept min(5 * 2**(k-1), 60), except the last retry of the final
    step of a trial that did not submit, which may have raised instead (gated.call_llm_retrying)."""
    path = trial / "agent" / "events.jsonl"
    if not path.exists():
        return 0, 0.0
    per_step = collections.Counter()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("event") == "llm_retry":
            per_step[event.get("step")] += 1
    if "retry_s" in end:
        return sum(per_step.values()), float(end["retry_s"])
    last = max((s for s in per_step if isinstance(s, int)), default=None)
    slept = {s: n - (s == last and end.get("reason") != "submitted") for s, n in per_step.items()}
    return sum(per_step.values()), float(sum(min(5 * 2 ** k, 60) for n in slept.values() for k in range(n)))


def end_event(trial: pathlib.Path) -> dict:
    path = trial / "agent" / "events.jsonl"
    if path.exists():
        for line in reversed(path.read_text(encoding="utf-8", errors="replace").splitlines()):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("event") == "end":
                return event
    return {}


def verifier_line(trial: pathlib.Path, match) -> str | None:
    """The first line of the verifier's build and test output for which match(line) is true (test-stdout.txt only says
    PASS/FAIL; the tools' output is in command_build.log and command_test.log)."""
    for name in VERIFIER_LOGS:
        path = trial / "verifier" / name
        if path.exists():
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                if match(line):
                    return f"{name}: {line.strip()[:200]}"
    return None


def net_error(trial: pathlib.Path) -> str | None:
    """The first network-caused dependency download failure (net_error_line) in the verifier's output."""
    return verifier_line(trial, net_error_line)


def host_limit_seen(trial: pathlib.Path) -> str | None:
    """The first HOST_LIMIT line in the verifier's output."""
    return verifier_line(trial, HOST_LIMIT.search)


def host_limit(trial: pathlib.Path, task: str, hit: str | None) -> str | None:
    """hit (host_limit_seen's line), if no graded test ran and failed: those not passed never ran (scala-00006: 0
    passed, 1470 "ignored"). A graded test that failed is the patch's doing, and a task about the watcher limit names it
    in its tests' ids (watchdog's test_raise_error[28-inotify watch limit reached]). So a watcher that failed inside a
    test (a .NET FileSystemWatcher in a fixture) is not caught: host_limit_seen is kept in the row, and status.md
    counts both, to see how often that happens (Opus review 2026-11-07)."""
    if not hit:
        return None
    return None if graded_test_failed(trial / "verifier" / "parse_result.json", task) else hit


def graded_test_failed(parse_result: pathlib.Path, task: str | None) -> bool:
    """A graded test (the task's fail_to_pass + pass_to_pass) is among parse_result's failed tests; without the task's
    config, any failed test."""
    def strs(x) -> list[str]:
        return [v for v in x if isinstance(v, str)] if isinstance(x, list) else []

    def read(path: pathlib.Path):
        try:
            return load_json(path)
        except ValueError:  # not UTF-8 (load_json catches only OSError and bad JSON): unknown, as a missing file
            return None

    parsed = read(parse_result)
    config = read(TASKS_DIR / task / "tests" / "config.json") if task else None
    failed = set(strs(parsed.get("failed_tests"))) if isinstance(parsed, dict) else set()
    graded = set(strs(config.get("fail_to_pass")) + strs(config.get("pass_to_pass"))) if isinstance(config, dict) else set()
    return bool(failed & graded if graded else failed)


# A test runner that finished its run and then never exited, so the verifier timed out after the results were in: no
# verdict on the patch. typescript-00124 (full1, 2026-11-08): an ungraded suite's Kafka clients kept retrying a broker the
# image lacks; jest ran its 2 suites in band (it does when its cache, here from the agent's own jest runs, has them all
# fast), so their handles kept the main process alive, and every trial hit the 3600 s verifier timeout.
HANG_AFTER_RUN = re.compile(r"Jest did not exit one second after the test run has completed")


def verifier_hang(trial: pathlib.Path) -> str | None:
    """On a VerifierTimeoutError: the HANG_AFTER_RUN line of the test log, if there is one."""
    try:
        with open(trial / "verifier" / "command_test.log", "rb") as fh:
            for raw in fh:
                line = raw.decode("utf-8", "replace")
                if HANG_AFTER_RUN.search(line):
                    return line.strip()[:300]
    except OSError:
        pass
    return None


def agent_host_limit(trial: pathlib.Path) -> int:
    """The agent's command outputs that hit a HOST_LIMIT: not infra (it graded fine or not on its own), but the agent
    saw failures the competition's machine may not give, for the SFT export to weigh."""
    outputs = trial / "agent" / "outputs"
    return sum(bool(HOST_LIMIT.search(p.read_text(encoding="utf-8", errors="replace")))
               for p in (outputs.iterdir() if outputs.is_dir() else []) if p.is_file())


def with_host_limit(rd: pathlib.Path, row: dict) -> dict:
    """A row cached before host_limit (2026-11-07) with it added and the row classified again. Only that: reading the
    trial afresh would repeat DNS lookups."""
    trial = rd / row["path"]
    if not trial.is_dir():
        print(f"{row['path']}: no trial dir, host_limit not checked", file=sys.stderr)
    seen = host_limit_seen(trial) if row["reward"] != 1 else None
    row = {**row, "host_limit": host_limit(trial, row["task"], seen), "host_limit_seen": seen,
           "agent_host_limit": agent_host_limit(trial)}
    row["infra"] = classify(row)
    row["class"] = "infra" if row["infra"] else "valid"
    return row


# The verifier's network failed a test: a host name that did not resolve, or no route to a host, as the common runtimes
# word it (glibc, Java, curl, Go, Node, musl, .NET). Not "connection refused/reset": a patch can break a local server.
OFFLINE_ERROR = re.compile(r"Name or service not known|Temporary failure in name resolution|No address associated with "
                           r"hostname|nodename nor servname|UnknownHostException|Could not resolve host|no such host|"
                           r"lookup \S+ on \S+: (server misbehaving|[^\n]{0,200}?i/o timeout)|"
                           r"getaddrinfo (ENOTFOUND|EAI_AGAIN)|Name does not resolve|(getaddrinfo|\[Errno -3\]).{0,40}Try "
                           r"again|Resource temporarily unavailable \([\w.-]+:\d+\)|[Nn]etwork is unreachable|"
                           r"[Nn]o route to host|ENETUNREACH|EHOSTUNREACH|NoRouteToHostException")
# Not the test failing on the network: an assertion that compares such an error with the one a test expected (a task
# about error handling makes one on purpose), unless what it expected was no error; a warning (the test went on
# without it); the test's own mock of one; a bare UnknownHostException (Java's own always names the host). "expected
# no error, got <DNS error>", assertDoesNotThrow's "Unexpected exception thrown" and AssertJ's "Expecting code not to
# raise a throwable but caught" are the network's.
COMPARISON = re.compile(r"\bbut (was|got)\b|\bbut: |to be thrown")
# The assertion's own words, outside the "quoted" or <bracketed> values it compares and before its "but was" (an
# application's "Unexpected error: ..." message is a value; JUnit's assertThrows says "Unexpected exception type
# thrown, expected: <A> but was: <B>": a comparison) (no_error_expected)
NO_ERROR_EXPECTED = re.compile(r"\b[Ee]xpected (no error|nil|<nil>|success)|Unexpected exception thrown|"
                               r"not to (raise|throw)|but caught")
QUOTED = re.compile(r"\"[^\"\n]*\"|(?<!\w)'[^'\n]*'(?!\w)|<(?!nil>)[^<>\n]*>")  # not the apostrophe of "can't"
MOCK = r"side_effect|thenThrow|MagicMock|mock\.patch|monkeypatch|mockRejectedValue|mockImplementation"
NOT_A_FAILURE = re.compile(r"[Ww]arning\b|WARN|\bwarn\b|\braise\b|" + MOCK + r"|UnknownHostException(: null)?\s*$")
# the 3 lines above: unittest.mock's frame ("raise effect", "> raise effect" in pytest's long traceback) right before
# the error, a stub; not a plain "raise" (urllib re-raises a real DNS error as URLError)
NOT_A_FAILURE_ABOVE = re.compile(r"^[>\s]*raise effect\s*$|" + MOCK)
COMPARISON_ABOVE = re.compile(r"^\s*but (was|got)\b|^\s*Expecting\b|to be thrown")  # AssertJ: "but was:" a line up
# The host a failed lookup or connection named, where the runtime prints one: urllib3, curl, Netty, Node, a URL (minus
# user info); Java's and Go's "lookup <host>" only when a colon or " on " follows (Rust's "failed to lookup address
# information", Go's "DNS lookup failed for" are words) and in lower case, or in upper case with a dot ("lookup
# ERROR:" is a word), never mixed (Netty's "...UnknownHostException: java.net.UnknownHostException: <host>" names a
# class first: it does not match, so the host after it is read); .NET "(host:port)"; Go's "dial tcp <ip>:<port>",
# Node's "EHOSTUNREACH <ip>:<port>" (its IPv6 form has no brackets). An IPv6 target is never the network's: the
# containers have no IPv6, so every connect to a dual-stack host lists one (Node's AggregateError beside the IPv4
# address's own error, ECONNREFUSED by a patch's doing too)
FAILED_HOST = re.compile(r"(?:host='|resolve '|resolve host:? |ENOTFOUND |EAI_AGAIN |https?://(?:[^/\s]*@)?)"
                         r"([A-Za-z0-9][A-Za-z0-9.-]*)|(?:UnknownHostException: |lookup )([a-z0-9][a-z0-9.-]*|"
                         r"[A-Z0-9][A-Z0-9-]*(?:\.[A-Z0-9-]+)+)(?=:| on |\s*$)|\(([A-Za-z0-9][A-Za-z0-9.-]*):\d+\)|"
                         r"dial (?:tcp|udp)[46]? (?:\[([0-9A-Fa-f:.]+)\]|(\d{1,3}(?:\.\d{1,3}){3})):\d|"
                         r"E(?:HOST|NET)UNREACH (\d{1,3}(?:\.\d{1,3}){3}|[0-9A-Fa-f]*:[0-9A-Fa-f:]+):\d")
# names that are never a real host: a test's own fake (RFC 2606/6761, mDNS, compose service names have no dot)
RESERVED_HOST = re.compile(r"\.(invalid|test|example|local|localhost|internal|lan|home\.arpa)$|(^|\.)example\.(com|net|"
                           r"org)$|^[^.]*$")
# pytest's warnings summary (also the "(final)" one of teardown warnings), up to its next "=== ... ===" or "-- Docs:"
WARNINGS_START = re.compile(r"=+ warnings summary( \(final\))? =+\s*$")
WARNINGS_END = re.compile(r"=+ .+ =+\s*$|-- Docs: ")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")  # --color=yes
CONTROL_HOSTS = ("github.com", "pypi.org", "repo.maven.apache.org")  # resolve whenever this host's DNS works
SECTION_LINES = 400  # [invented] the most lines after a mention of a failed test that still count as its output
BOUNDARY_MIN = 5  # [invented] shorter names of other tests (Go subtests "ok", "nil") are words a log uses anyway
OFFLINE_BUDGET_S = 60  # [invented] a log that takes longer keeps the trial valid (the scan runs in the driver's loop)
RESOLVE_TIMEOUT_S = 10  # [invented] a lookup that takes longer means this host's DNS is not answering
LONG_LINE = 100_000  # [invented] chars: on longer lines (a minified bundle) the budget is checked per candidate name
PARAMS_MAX = 300  # [invented] chars: the longest parameter list of a test case read from a log line
_resolved: dict[str, bool | None] = {}
_dns: dict[str, bool] = {}  # "control": dns_works(); "down": it did not, so no more lookups in this process


def test_key(name: str) -> str:
    """How a test log names the test: the last part of its id, without parameters (tests.test_images::test_x[a] ->
    test_x, pkg.FooTest.testBar() -> testBar, TestFoo/case -> case, "Suite > renders it" -> renders it)."""
    name = re.sub(r"[\[(].*$", "", name).strip()
    return re.split(r"::|[.#/]| > | вЂє ", name)[-1].strip()


def test_form(name: str) -> str:
    """The key with its parameters, how pytest and JUnit print one case of a parametrized test: t.py::test_x[a] ->
    test_x[a]; the key alone when there are none."""
    m = re.search(r"[\[(]", name)
    return test_key(name) + (name[m.start():].strip() if m else "")


def _lookup(host: str) -> bool | None:
    """getaddrinfo with a timeout: True, False when the name does not exist (EAI_NONAME, EAI_NODATA, or it is no valid
    name: an empty or overlong label, "api..github.com" of a URL join bug), None when the resolver could not tell
    (EAI_AGAIN, a failure, no answer within RESOLVE_TIMEOUT_S: the thread is left behind)."""
    out = []
    no_name = {getattr(socket, n) for n in ("EAI_NONAME", "EAI_NODATA") if hasattr(socket, n)}

    def run():
        try:
            socket.getaddrinfo(host, None)
            out.append(True)
        except socket.gaierror as e:
            out.append(False if e.errno in no_name else None)
        except UnicodeError:  # the IDNA codec, before any query
            out.append(False)
        except OSError:
            out.append(None)
    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(RESOLVE_TIMEOUT_S)
    return out[0] if out else None


def dns_works() -> bool:
    """One of CONTROL_HOSTS resolves (asked once per process; a control that cannot be told ends the asking)."""
    if "control" not in _dns:
        _dns["control"] = False
        for c in CONTROL_HOSTS:
            ok = _lookup(c)
            if ok is not False:
                _dns["control"] = bool(ok)
                break
    return _dns["control"]


def resolves(host: str) -> bool | None:
    """Whether the name resolves from here, now (the scan runs on the host's network): a graded test's host resolved
    when the task was validated, so one that does not exist now is a name the patch or the test made up (a URL join
    bug, a missing mock). None when nothing can be told: this host's DNS does not work now (none of CONTROL_HOSTS
    resolves; an outage that outlasts the experiment cannot be told from a made-up name, and the outage is likelier:
    time out control lookups once per process), or the
    name's own DNS is in trouble (EAI_AGAIN, no answer) while the rest works."""
    if _dns.get("down"):
        return None
    if host not in _resolved:
        r = _lookup(host)
        if r is not True and not dns_works():
            r = None
            _dns["down"] = True
        _resolved[host] = r
    return _resolved[host]


def no_error_expected(line: str) -> bool:
    """The line's assertion says no error was expected (NO_ERROR_EXPECTED in its own words)."""
    bare = QUOTED.sub("", line)
    m, c = NO_ERROR_EXPECTED.search(bare), COMPARISON.search(bare)
    return bool(m) and (not c or m.start() < c.start())


def network_failure(line: str, above: list[str]) -> bool:
    """An OFFLINE_ERROR line that is the verifier's network failing: not NOT_A_FAILURE (nor NOT_A_FAILURE_ABOVE in the
    3 lines above), not a COMPARISON (in it, or COMPARISON_ABOVE) unless that line says no error was expected, and
    every host it names may be real (not reserved, not a local IP, not a name that does not exist while this host's
    DNS works)."""
    if not OFFLINE_ERROR.search(line) or NOT_A_FAILURE.search(line) or any(NOT_A_FAILURE_ABOVE.search(x) for x in above):
        return False
    if COMPARISON.search(line) and not no_error_expected(line):
        return False
    if any(COMPARISON_ABOVE.search(x) and not no_error_expected(x) for x in above):
        return False
    for m in FAILED_HOST.finditer(line):
        host = next(g for g in m.groups() if g).rstrip(".-").lower()
        try:
            ip = ipaddress.ip_address(host)
            if ip.version == 6 or not ip.is_global:
                return False
            continue
        except ValueError:
            pass
        if RESERVED_HOST.search(host) or resolves(host) is False:
            return False
    return True


def spans_of(line: str, name: str) -> list[tuple[int, int]]:
    """Where name occurs in line, not as a part of a longer word (regex (?<!\\w)name(?!\\w) without compiling one per
    name)."""
    def word(c: str) -> bool:
        return c.isalnum() or c == "_"
    out = []
    i = line.find(name)
    while i >= 0:
        j = i + len(name)
        if (i == 0 or not word(line[i - 1])) and (j == len(line) or not word(line[j])):
            out.append((i, j))
        i = line.find(name, i + 1)
    return out


def outermost(found: dict[str, list[tuple[int, int]]]) -> set[str]:
    """The names (-> their spans_of) of which some occurrence is not inside an occurrence of a longer one: "renders it
    twice" names the test "renders it twice", not "renders it" (the old regex alternation, longest first, read it so
    too), nor the plain-word test "renders"."""
    spans = sorted(((i, -j, n) for n, s in found.items() for i, j in s))
    out, reach = set(), -1
    for i, j, n in spans:
        if -j > reach:
            out.add(n)
            reach = -j
    return out


class _OverBudget(Exception):
    pass


def offline(trial: pathlib.Path, task: str) -> str | None:
    """A failed grading that is the verifier's network, not the patch: every failed graded test (fail_to_pass or
    pass_to_pass, not in the parser's passed list) failed on the network (network_failure). Tests that fetch their
    fixtures at test time are graded when the fetch worked at validation. smoke4 2026-11-07: python-00011's pypdf
    test_devicen_cmyk_black_only lost the DNS of GitHub's S3 asset host for one run and failed a correct patch; GRPO
    run1 python-00010 lost github.com's DNS and a route to user-images.githubusercontent.com. The output of a test is
    what follows a mention of it in the test log, up to a mention of another test the parser saw, passed ones too (Go
    -v and verbose JUnit print theirs), SECTION_LINES at most; a pytest warnings summary is no test's output. Cases of
    a parametrized test share its key, so one is told apart from the others by its parameters (test_form). Anything
    it cannot tell keeps the trial valid: a graded test that did not run (an import-time download, a failed
    @BeforeAll), one whose name is too short to find (Go #NN subtests) or that has no parameters to tell it from
    another test of the same key (Go subtests of one name under different parents, too), an error line that names
    another test, a log that takes over OFFLINE_BUDGET_S, an unreadable config or parse result. Two Opus reviews
    (2026-11-07): the cases are in test_offline_review_cases."""
    try:
        return _offline(trial, task, time.monotonic() + OFFLINE_BUDGET_S)
    except Exception as e:  # _OverBudget, or input of a shape nobody expected: the trial stays what it was before
        print(f"offline {trial}: {type(e).__name__} {e}"[:300], file=sys.stderr)
        return None


def _offline(trial: pathlib.Path, task: str, deadline: float) -> str | None:
    def strs(x) -> list[str]:
        return [v for v in x if isinstance(v, str)] if isinstance(x, list) else []

    def check_time():
        if time.monotonic() > deadline:
            raise _OverBudget(f"over {OFFLINE_BUDGET_S} s")

    path = trial / "verifier" / "command_test.log"
    parsed = load_json(trial / "verifier" / "parse_result.json") or {}
    config = load_json(TASKS_DIR / task / "tests" / "config.json") or {}
    if not isinstance(parsed, dict) or not isinstance(config, dict) or not parsed or not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    if not OFFLINE_ERROR.search(text):
        return None
    passed = set(strs(parsed.get("passed_tests")))
    graded = sorted({t for t in strs(config.get("fail_to_pass")) + strs(config.get("pass_to_pass")) if t not in passed})
    if not graded or any(len(test_key(t)) < 4 for t in graded):
        return None
    ids = passed | set(strs(parsed.get("failed_tests"))) | set(graded)
    by_key = collections.defaultdict(set)
    for t in ids:
        by_key[test_key(t)].add(t)
    keys = {k for k in by_key if len(k) >= BOUNDARY_MIN} | {test_key(t) for t in graded}
    # Names are found by their words: a plain-word name by a set lookup, any other ("renders it", PHPUnit's 'testX
    # with data set "y"') under its rarest word, then confirmed in the line. One regex alternation of 10^4 names
    # costs ~100 s per MB of log (Opus review 2026-11-07).
    words = {k for k in keys if re.fullmatch(r"\w+", k)}
    freq = collections.Counter(w for k in keys - words for w in set(re.findall(r"\w+", k)))
    by_word = collections.defaultdict(list)
    for k in keys - words:
        ws = re.findall(r"\w+", k)
        if ws:
            by_word[min(ws, key=lambda w: (freq[w], -len(w)))].append(k)
    lines = text.splitlines()
    named = []  # (line number, the test names on it), in line order
    mentions = collections.defaultdict(list)  # key of a graded test -> its indices in named
    hits = []  # line numbers of the OFFLINE_ERROR lines, not in a pytest warnings summary
    graded_keys = {test_key(t) for t in graded}
    in_warnings = False
    for i, line in enumerate(lines):
        if i % 4096 == 0:
            check_time()
        tokens = set(re.findall(r"\w+", line))
        ks = tokens & words
        other = {}
        for w in tokens & by_word.keys():
            for k in by_word[w]:
                if len(line) > LONG_LINE:
                    check_time()  # one find loop over a minified bundle per candidate
                s = spans_of(line, k)
                if s:
                    other[k] = s
        if other:
            inner = ks & {w for k in other for w in re.findall(r"\w+", k)}  # only these can lie inside one of them
            for k in inner:
                if len(line) > LONG_LINE:
                    check_time()
                other[k] = spans_of(line, k)
            ks = (ks - inner) | outermost(other)
        if ks:
            for k in ks & graded_keys:
                mentions[k].append(len(named))
            named.append((i, ks))
        plain = ANSI.sub("", line) if "\x1b" in line[:16] else line
        if plain[:1] in "=-":
            in_warnings = bool(WARNINGS_START.match(plain)) or (in_warnings and not WARNINGS_END.match(plain))
        if not in_warnings and OFFLINE_ERROR.search(line):
            hits.append(i)
    good = {}  # line number -> network_failure, each line checked at most once (it may look a host up)

    def first_hit(a: int, b: int) -> str | None:
        for i in hits[bisect.bisect_left(hits, a):bisect.bisect_left(hits, b)]:
            if i not in good:
                check_time()  # a lookup may take RESOLVE_TIMEOUT_S
                good[i] = network_failure(lines[i], lines[max(0, i - 3):i])
            if good[i]:
                return lines[i]
        return None

    # key shared by several tests -> how many tests have each form, the forms each mention line names, the mention lines
    # of each form (built once per key: a parametrized test with 10^3 failed cases is not walked 10^3 times)
    groups = {}

    def group(k: str) -> tuple[collections.Counter, dict[int, set[str]], dict[str, list[int]]]:
        if k not in groups:
            # parameters as test_form reads them, at most PARAMS_MAX long (an unclosed "[" on a long line would make
            # every occurrence scan to its end); a longer "[..." or "(..." is a case of unknown form: a boundary
            forms_of = re.compile(r"(?<!\w)" + re.escape(k) + r"(\[[^\]\n]{0,%d}\]|\([^)\n]{0,%d}\)|\[(?=[^\]\n]{%d})|"
                                  r"\((?=[^)\n]{%d}))?" % (PARAMS_MAX, PARAMS_MAX, PARAMS_MAX, PARAMS_MAX))
            forms = {}
            for n in mentions[k]:
                check_time()
                forms[n] = {k + (m[1] or "") for m in forms_of.finditer(lines[named[n][0]])}
            by_form = collections.defaultdict(list)
            for n in mentions[k]:
                for f in forms[n]:
                    by_form[f].append(n)
            groups[k] = (collections.Counter(test_form(s) for s in by_key[k]), forms, by_form)
        return groups[k]

    found = []
    for t in graded:
        check_time()
        k, form = test_key(t), test_form(t)
        counts, forms, by_form = group(k) if len(by_key[k]) > 1 else (None, {}, {})
        if counts and (form == k or counts[form] > 1):
            return None  # nothing in the log tells this test's output from that of the others of its key

        def boundary(n: int) -> bool:  # a line that names another test (another case of this one, too)
            return bool(named[n][1] - {k}) or bool(counts and n in forms and (
                (forms[n] & counts.keys()) - {form} or {k + "[", k + "("} & forms[n]))

        hit, m = None, 0
        for n in (by_form.get(form, []) if counts else mentions[k]):
            i = named[n][0]
            m = max(m, n + 1)  # moves forward only, at most to the end of the section: linear in the log
            while m < len(named) and named[m][0] < i + SECTION_LINES and not boundary(m):
                m += 1
            hit = first_hit(i, min(i + SECTION_LINES, named[m][0] if m < len(named) else len(lines)))
            if hit:
                break
        if not hit:
            return None
        found.append(f"{t}: {hit.strip()[:120]}")
    return f"{len(found)} failed graded tests, all on the network: " + "; ".join(found[:3])




def llm_calls(exp: pathlib.Path) -> tuple[dict, list[str]]:
    """(job, trial) -> the experiment's proxy log records of that trial (tag <job>/<trial>/step-N) in log order, and
    the problems of the logs themselves (unparsable lines, records without a trial tag)."""
    out, problems = collections.defaultdict(list), []
    for path in sorted((exp / "llm-logs").glob("20*.jsonl")):
        with path.open(encoding="utf-8", errors="replace") as f:
            for n, line in enumerate(f, 1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    problems.append(f"{path.name}:{n}: unparsable log line")
                    continue
                parts = (record.get("tag") or "").split("/") if isinstance(record, dict) else []
                if len(parts) < 3:
                    problems.append(f"{path.name}:{n}: record without a trial tag")
                    continue
                out[(parts[0], parts[1])].append(record)
    return out, problems


def usage_of(records: list[dict]) -> dict:
    row = {"calls": 0, "cost_usd": 0.0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}
    for record in records:
        response = record.get("response")
        usage = (response.get("usage") or {}) if isinstance(response, dict) else {}  # an HTML error page is a str
        row["calls"] += 1
        row["cost_usd"] += usage.get("cost") or 0.0
        row["prompt_tokens"] += usage.get("prompt_tokens") or 0
        row["cached_tokens"] += (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        row["completion_tokens"] += usage.get("completion_tokens") or 0
    return row


def answered(record: dict) -> dict | None:
    """The assistant message of a call the upstream answered, else None."""
    response = record.get("response")
    if record.get("status") != 200 or not isinstance(response, dict) or record.get("error"):
        return None
    choices = response.get("choices") or []
    return choices[0].get("message") if choices and isinstance(choices[0], dict) else None


def same_turn(sent: dict, got: dict) -> bool:
    """The assistant message the agent sent back is the one the model returned: content, reasoning, tool calls."""
    def calls(m):
        return [(c.get("id"), (c.get("function") or {}).get("name"), (c.get("function") or {}).get("arguments"))
                for c in m.get("tool_calls") or []]
    return ((sent.get("content") or "") == (got.get("content") or "")
            and (sent.get("reasoning") or "") == (got.get("reasoning") or got.get("reasoning_content") or "")
            and calls(sent) == calls(got))


def trace_check(trial: pathlib.Path, records: list[dict]) -> tuple[list[str], dict]:
    """Is the trial's trace complete enough to train on? -> (problems, counts). The proxy log must hold every call the
    agent made (one answered record per llm_call event, plus the one a llm_deadline_virtual event dropped: the vclock
    charged it past the budget, as the deployed cancellation would have cut it), each answered call's request must be
    the previous request + the previous answer verbatim (content, reasoning, tool calls) + new tool or user messages,
    the agent's messages.json must be the last request + its answer (+ the last tool results; only the request when
    the answer was dropped), and every command must have its full output file. Failed calls are only counted: they
    never enter the trace, and they are not 1:1 with llm_retry events (the OpenAI client retries twice on its own
    before the agent sees an error; a context overflow or a call cut by wait_for logs one without a retry; Opus review
    2026-11-07). Solver-only: reviewed.py's reviewer calls share the trial tag."""
    problems, a = [], trial / "agent"
    for rel in ("agent/trajectory.json", "agent/messages.json", "agent/events.jsonl", "result.json"):
        if not (trial / rel).is_file():
            problems.append(f"missing {rel}")
    events = []
    if (a / "events.jsonl").is_file():
        for line in (a / "events.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                problems.append("unparsable events.jsonl line")
    kinds = collections.Counter(e.get("event") for e in events)
    ok = [(r, m) for r in records for m in [answered(r)] if m is not None]
    dropped = kinds["llm_deadline_virtual"]
    counts = {"calls": len(ok), "failed_calls": len(records) - len(ok), "llm_call_events": kinds["llm_call"],
              "llm_retry_events": kinds["llm_retry"], "deadline_dropped": dropped, "length_stops": 0, "no_reasoning": 0}
    if len(ok) != kinds["llm_call"] + dropped:
        problems.append(f"{len(ok)} answered calls in the proxy log, {kinds['llm_call']} llm_call events"
                        + (f" + {dropped} dropped at the deadline" if dropped else ""))
    prev = None
    for i, (r, m) in enumerate(ok):
        req = (r.get("request") or {}).get("messages")
        if not isinstance(req, list):
            problems.append(f"call {i + 1}: no request messages logged")
            prev = None
            continue
        usage = (r.get("response") or {}).get("usage") or {}
        if usage.get("completion_tokens") is None:  # 0 is an answer (an empty turn), not a missing record
            problems.append(f"call {i + 1}: no usage")
        finish = ((r.get("response") or {}).get("choices") or [{}])[0].get("finish_reason")
        counts["length_stops"] += finish == "length"
        counts["no_reasoning"] += not (m.get("reasoning") or m.get("reasoning_content"))
        if prev is not None:
            p_req, p_msg = prev
            if req[:len(p_req)] != p_req:
                problems.append(f"call {i + 1}: request does not extend the previous one")
            elif len(req) <= len(p_req) or not same_turn(req[len(p_req)], p_msg):
                problems.append(f"call {i + 1}: previous answer not sent back verbatim")
            elif any(x.get("role") not in ("tool", "user") for x in req[len(p_req) + 1:]):
                problems.append(f"call {i + 1}: unexpected new roles after the previous answer")
        prev = (req, m)
    if prev is not None and (a / "messages.json").is_file():
        msgs = load_json(a / "messages.json")
        p_req, p_msg = prev
        if dropped:
            if msgs != p_req:
                problems.append("messages.json is not the last request (its answer was dropped at the deadline)")
        elif not isinstance(msgs, list) or msgs[:len(p_req)] != p_req or len(msgs) <= len(p_req) \
                or not same_turn(msgs[len(p_req)], p_msg):
            problems.append("messages.json is not the last request + its answer")
    execs = [e for e in events if e.get("event") == "exec"]
    missing, short = [], []
    for e in execs:  # gated < 0.3.3 logged no output_file and kept only a step's last output
        path = a / "outputs" / (e.get("output_file") or f"step_{e.get('step', 0):03d}.txt")
        if not path.is_file():
            missing.append(e.get("step"))
        elif len(path.read_bytes().decode("utf-8", errors="replace")) != e.get("output_chars"):
            short.append(e.get("step"))
    if missing:
        problems.append(f"{len(missing)} commands without an output file, e.g. step {missing[0]}")
    if short:
        problems.append(f"{len(short)} output files differ from the logged output size, e.g. step {short[0]}")
    counts["execs"] = len(execs)
    if not kinds["end"]:
        problems.append("no end event")
    return problems, counts


def llm_usage(exp: pathlib.Path) -> dict:
    """(job, trial) -> calls, cost and tokens, from the experiment's proxy logs (tag <job>/<trial>/step-N)."""
    calls, _ = llm_calls(exp)
    out = collections.defaultdict(lambda: usage_of([]))
    out.update({k: usage_of(v) for k, v in calls.items()})
    return out


def classify(row: dict) -> str | None:
    """The infra reason of a trial, None for a valid one."""
    if row.get("scan_error"):
        return "scan_error"
    if row["exit"] not in VALID_EXITS:
        return f"exit:{row['exit']}"
    # before the verifier's own network reasons: an outage that starved the LLM calls too is the LLM route's loss,
    # which the driver's breaker counts (Opus review 2026-11-07)
    if row["retry_charged_s"] > RETRY_CHARGED_S:
        return "retry_starved"
    if row["net_error"]:
        return "net_error"
    if row.get("host_limit"):
        return "host_limit"
    if row.get("offline"):  # rows cached before 2026-11-07 have none
        return "offline"

    # a VerifierTimeoutError: the patch made the tests hang (or crawl), the agent's own result, flagged verifier_timeout;
    # unless the runner had finished and only did not exit (rows cached before 2026-11-08 have no verifier_hang)
    if row.get("verifier_hang"):
        return "verifier_hang"
    if row["outcome"] != "exception:VerifierTimeoutError":
        if row["outcome"].startswith("exception:"):
            return row["outcome"]
        if row["reward"] is None:
            return "no_reward"
    # last, so a trial lost to the LLM route keeps its exit:llm_* reason (the breaker reads it; Opus review 2026-11-07)
    if row.get("trace_problems"):
        return "trace_incomplete"
    return None


def trial_row(exp: pathlib.Path, run: str, launch: int, job: pathlib.Path, trial: pathlib.Path, calls: dict,
              failures: list) -> dict:
    s = summarize_trial(trial, TASKS_DIR)
    result = load_json(trial / "result.json") or {}
    end = end_event(trial)
    retries, charged = retry_charged_s(trial, end)
    lang = s["task"].rsplit("-", 1)[0]
    seen = host_limit_seen(trial) if s["reward"] != 1 else None
    records = calls.get((job.name, trial.name), [])
    problems, counts = trace_check(trial, records)
    usage = usage_of(records)
    return {"run": run, "experiment": exp.name, "launch": launch, "task": s["task"], "lang": lang, "job": job.name,
            "trial": trial.name, "path": str(trial.relative_to(exp.parent.parent)), "reward": s["reward"],
            "outcome": s["outcome"], "exit": s["exit"], "steps": s["steps"], "f2p": s["f2p"], "gates": end.get("gates"),
            "rejections": end.get("rejections"), "elapsed_s": end.get("elapsed_s"), "real_s": end.get("real_s"),
            "t_agent": s["t_agent"], "t_verify": s["t_verify"], "patch_bytes": s["patch_bytes"],
            "retries": retries, "retry_charged_s": charged,
            "verifier_timeout": s["outcome"] == "exception:VerifierTimeoutError",
            "verifier_hang": verifier_hang(trial) if s["outcome"] == "exception:VerifierTimeoutError" else None,
            "net_error": net_error(trial) if s["reward"] != 1 else None,
            "host_limit": host_limit(trial, s["task"], seen), "host_limit_seen": seen,
            "agent_host_limit": agent_host_limit(trial),
            "offline": offline(trial, s["task"]) if s["reward"] == 0 else None,
            "relay_failure": None,
            "trace_problems": problems, "trace": counts,
            **{k: round(v, 6) if isinstance(v, float) else v for k, v in usage.items()}}


def experiment_rows(exp: pathlib.Path, run: str) -> list[dict]:
    meta = load_json(exp / "meta.json") or {}
    m = NAME.search(meta.get("name") or "")
    if not m:
        return []
    calls, log_problems = llm_calls(exp)
    if log_problems:
        print(f"{exp.name}: {len(log_problems)} proxy log problems, e.g. {log_problems[0]}", file=sys.stderr)
    failures = []
    rows = []
    jobs = exp / "jobs"
    for job in (job_dirs(jobs) if jobs.is_dir() else []):
        for trial in sorted(p for p in job.iterdir() if p.is_dir() and "__" in p.name):
            try:
                row = trial_row(exp, run, int(m["n"]), job, trial, calls, failures)
            except Exception as e:  # a half-written file after a crash: counted as infra, the task is run again
                task = trial.name.split("__")[0]
                row = {"run": run, "experiment": exp.name, "launch": int(m["n"]), "task": task,
                       "lang": task.rsplit("-", 1)[0], "job": job.name, "trial": trial.name,
                       "path": str(trial.relative_to(exp.parent.parent)), "reward": None,
                       "scan_error": f"{type(e).__name__}: {e}"[:300]}
            row["infra"] = classify(row)
            row["class"] = "infra" if row["infra"] else "valid"
            rows.append(row)
    return rows


def ended_ago_s(exp: pathlib.Path, meta: dict) -> float:
    """Seconds since the experiment ended: meta.json finished, falling back to the ABORTED marker timestamp."""
    try:
        return time.time() - datetime.datetime.fromisoformat(meta["finished"]).timestamp()
    except (KeyError, TypeError, ValueError):
        pass
    try:
        return max(0.0, time.time() - (exp / "ABORTED").stat().st_mtime)
    except OSError:
        return 0.0


def scan(rd: pathlib.Path) -> list[dict]:
    rows = []
    for exp in sorted((rd / "experiments").iterdir() if (rd / "experiments").is_dir() else []):
        if not exp.is_dir():
            continue
        meta = load_json(exp / "meta.json")
        if not meta:
            continue
        ended = bool(meta.get("finished")) or (exp / "ABORTED").exists()
        if not ended:
            continue  # still running: the driver does not ask about tasks in flight
        cache = exp / "collect.json"
        cached = load_json(cache)
        if cached is not None and any("host_limit" not in r for r in cached):
            migrated = []
            for r in cached:
                try:
                    migrated.append(r if "host_limit" in r else with_host_limit(rd, r))
                except Exception as e:  # e.g. a transient filesystem error: the row stays as cached, the next scan tries again
                    print(f"{exp.name}/{r.get('trial')}: host_limit: {type(e).__name__}: {e}"[:300], file=sys.stderr)
                    migrated.append(r)
            cached = migrated
            if all("host_limit" in r for r in cached):
                write_atomic(cache, json.dumps(cached, ensure_ascii=False))
        if cached is None:
            try:
                cached = experiment_rows(exp, rd.name)
            except Exception as e:  # e.g. unreadable llm-logs: report it, keep the rest of the run going
                print(f"{exp.name}: {type(e).__name__}: {e}", file=sys.stderr)
                continue
            # Re-read unreadable trials on the next scan.
            if not any(r.get("scan_error") for r in cached):
                write_atomic(cache, json.dumps(cached, ensure_ascii=False))
        rows.extend(cached)
    return rows


def config(rd: pathlib.Path) -> dict:
    """config.env; DC_K / DC_MAX_LAUNCHES in the environment win (the driver passes the values it validated, so a
    typo in the file being edited cannot make the two disagree)."""
    out = {}
    for line in (rd / "config.env").read_text().splitlines():
        m = re.match(r"\s*([A-Z_]+)=\"?([^\"#]*)\"?", line)
        if m:
            out[m[1]] = m[2].strip()
    out.update({k: os.environ[f"DC_{k}"] for k in ("K", "MAX_LAUNCHES") if os.environ.get(f"DC_{k}")})
    return out


def gaveup(rd: pathlib.Path) -> dict:
    path = rd / "state" / "gaveup.txt"
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                task, _, why = line.partition(" ")
                out[task] = why
    return out


def launches(rd: pathlib.Path) -> collections.Counter:
    """Launches per task: the driver's counter (state/launches/<task>, also counts a launch that died before writing
    meta.json) or the highest -l<n> among the experiment dirs, whichever is larger."""
    out = collections.Counter()
    for exp in (rd / "experiments").iterdir() if (rd / "experiments").is_dir() else []:
        m = NAME.search((load_json(exp / "meta.json") or {}).get("name") or "") if exp.is_dir() else None
        if m:
            out[m["task"]] = max(out[m["task"]], int(m["n"]))
    for f in (rd / "state" / "launches").glob("*") if (rd / "state" / "launches").is_dir() else []:
        try:
            out[f.name] = max(out[f.name], int(f.read_text().strip() or 0))
        except ValueError:
            pass
    return out


def todo(rd: pathlib.Path, rows: list[dict]) -> list[tuple[str, int, int]]:
    cfg = config(rd)
    k, max_launches = int(cfg["K"]), int(cfg["MAX_LAUNCHES"])
    tasks = [t.strip() for t in (rd / "tasks.txt").read_text().split() if t.strip()]
    valid = collections.Counter(r["task"] for r in rows if r["class"] == "valid")
    n, out, skip = launches(rd), [], gaveup(rd)
    for t in tasks:
        need = k - valid[t]
        if need > 0 and n[t] < max_launches and t not in skip:
            out.append((t, need, n[t]))
    return out


def report(rd: pathlib.Path, rows: list[dict]) -> str:
    cfg = config(rd)
    k = int(cfg["K"])
    tasks = [t.strip() for t in (rd / "tasks.txt").read_text().split() if t.strip()]
    by_lang = collections.defaultdict(lambda: collections.Counter())
    for t in tasks:
        by_lang[t.rsplit("-", 1)[0]]["tasks"] += 1
    valid_per_task = collections.Counter(r["task"] for r in rows if r["class"] == "valid")
    solved_tasks = {r["task"] for r in rows if r["class"] == "valid" and r["reward"] == 1}
    for t in tasks:
        c = by_lang[t.rsplit("-", 1)[0]]
        c["complete"] += valid_per_task[t] >= k
        c["any_solved"] += t in solved_tasks
    for r in rows:
        c = by_lang[r["lang"]]
        c[r["class"]] += 1
        c["solved"] += r["class"] == "valid" and r["reward"] == 1
        c["cost_mc"] += round((r.get("cost_usd") or 0) * 1e5)  # Counter of ints: 1e-5 USD
    infra = collections.Counter(r["infra"] for r in rows if r["infra"])
    skip = gaveup(rd)
    n = launches(rd)
    exhausted = [t for t in tasks if valid_per_task[t] < k and n[t] >= int(cfg["MAX_LAUNCHES"]) and t not in skip]
    lines = [f"# {rd.name}", "", f"K = {k}, tasks {len(tasks)}, trials {len(rows)}, gave up {len(skip)}, "
             f"out of launches {len(exhausted)}, verifier timeouts {sum(1 for r in rows if r.get('verifier_timeout'))}",
             "",
             "| lang | tasks | complete | valid | solved | solve rate | tasks with a solve | infra | cost $ |",
             "|---|---|---|---|---|---|---|---|---|"]
    total = collections.Counter()
    for lang in sorted(by_lang):
        c = by_lang[lang]
        total.update(c)
        lines.append(f"| {lang} | {c['tasks']} | {c['complete']} | {c['valid']} | {c['solved']} | "
                     f"{c['solved'] / c['valid']:.2f} | {c['any_solved']} | {c['infra']} | {c['cost_mc'] / 1e5:.2f} |"
                     if c["valid"] else
                     f"| {lang} | {c['tasks']} | {c['complete']} | 0 | 0 | - | 0 | {c['infra']} | {c['cost_mc'] / 1e5:.2f} |")
    lines.append(f"| all | {total['tasks']} | {total['complete']} | {total['valid']} | {total['solved']} | "
                 f"{total['solved'] / max(total['valid'], 1):.2f} | {total['any_solved']} | {total['infra']} | "
                 f"{total['cost_mc'] / 1e5:.2f} |")
    lines += ["", "infra reasons: " + json.dumps(dict(infra.most_common())),
              f"host inotify limit: in {sum(1 for r in rows if r.get('host_limit_seen'))} failed verifiers (infra: "
              f"{infra['host_limit']}; the rest ran a graded test that failed), in the agent's outputs of "
              f"{sum(1 for r in rows if r.get('agent_host_limit'))} trials",
              "gave up: " + json.dumps(collections.Counter(w.split(":")[0] for w in skip.values())),
              "out of launches (fewer than K valid attempts after MAX_LAUNCHES): " + " ".join(exhausted)]
    return "\n".join(lines) + "\n"


def write_atomic(path: pathlib.Path, text: str) -> None:
    # a status rescan may run next to the driver's scan, each as pid 1 of its own container: a random name
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:12]}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def traces(rd: pathlib.Path) -> int:
    """trace_check of every trial of every experiment, read fresh (not from collect.json): one line per trial."""
    bad = 0
    for exp in sorted((rd / "experiments").iterdir() if (rd / "experiments").is_dir() else []):
        if not (exp / "jobs").is_dir():
            continue
        calls, log_problems = llm_calls(exp)
        for p in log_problems:
            print(f"{exp.name}: {p}")
        bad += bool(log_problems)
        seen = set()
        for job in job_dirs(exp / "jobs"):
            for trial in sorted(p for p in job.iterdir() if p.is_dir() and "__" in p.name):
                seen.add((job.name, trial.name))
                problems, counts = trace_check(trial, calls.get((job.name, trial.name), []))
                bad += bool(problems)
                print(f"{exp.name}/{trial.name}: {'OK' if not problems else 'INCOMPLETE'} {json.dumps(counts)}"
                      + "".join(f"\n    {p}" for p in problems))
        for key in sorted(set(calls) - seen):
            print(f"{exp.name}: {len(calls[key])} logged calls of {'/'.join(key)}, which has no trial dir")
            bad += 1
    return bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cmd", choices=["scan", "todo", "traces", "neterr"])
    parser.add_argument("run_dir", type=pathlib.Path, help="the run dir; for neterr a build log")
    parser.add_argument("--todo", type=pathlib.Path, help="scan: also write todo's lines to this file (the driver: one "
                                                          "scan per loop, not one for scan and another for todo)")
    a = parser.parse_args()
    rd = a.run_dir.resolve()
    if a.cmd == "neterr":  # exit 0 = the log shows a download failure (the route's, not the task's)
        # a build's DNS or route failing (pip, npm, go mod, cargo) is the route's too, and so is the
        # host running out of inotify instances
        hit = neterr(rd)
        print(hit[:300] if hit else "")
        sys.exit(0 if hit else 1)
    if a.cmd == "traces":
        sys.exit(1 if traces(rd) else 0)
    rows = scan(rd)
    if a.cmd == "scan":
        write_atomic(rd / "manifest.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        text = report(rd, rows)
        write_atomic(rd / "status.md", text)
        write_atomic(rd / "state" / "cost_usd", f"{sum(r.get('cost_usd') or 0 for r in rows):.4f}\n")
        if a.todo:
            write_atomic(a.todo, "".join(f"{t} {need} {launches}\n" for t, need, launches in todo(rd, rows)))
        sys.stdout.write(text)
    else:
        for t, need, launches in todo(rd, rows):
            print(t, need, launches)


if __name__ == "__main__":
    main()
