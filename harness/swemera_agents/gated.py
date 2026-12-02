"""Gated agent (v0.3.2): bash + str_replace_editor + a submit gate the harness enforces, with a time budget.

    harbor run --path tasks --agent swemera_agents.gated:GatedAgent --model openai/<served-name> \
        --ak api_base=http://localhost:<proxy-port>/v1 [--ak time_budget_s=<s>] ...

Design and evidence: docs/harness-research.md. Intended path (SYSTEM_PROMPT): understand and survey the
interface the issue names -> locate -> reproduce in the project's own tests -> fix -> verify ->
submit(test_files, repro_command, regression_command).

Working-tree states are built from git objects, never by applying patches: BASE is the commit checked
out when the agent starts; on submit the whole working tree (tracked, deleted and new files, minus
gitignored ones) is written to a tree object FULL through a copy of the index. "Test side" = changed
files that look like tests (looks_like_test) + declared test files under a test-like directory
(test_marked) + new root scratch files/directories (is_scratch); every other change is the fix. Declared
files with no test marker are refused, since reverting them could drop part of the fix (e.g. Rust inline
tests).
Submit gate, run by the harness:
  0. advisory checks (not counted as rejections; resubmitting unchanged skips them; 3 at most): fix-side
     lines that name a new test file (it is deleted, so the final code would not build), a repro_command
     that runs a new non-test file (missing on the original code, so check 1 would pass vacuously), and
     declared existing files accepted only for their directory (they are reverted whole);
  1. original code + test side: repro_command must FAIL;
  2. fix + test side (= FULL): repro_command must PASS, then regression_command must pass (the model's
     edits to existing tests stand in for the maintainers'); if it fails, it also runs on the original
     code, and failures there too are accepted only with accept_preexisting_failures=true;
  3. pass: the tree becomes FULL minus the test side (test files back to BASE, new ones and scratch
     deleted), i.e. the fix alone; reject: the tree is restored to FULL and the report is the submit
     call's result. After max_rejections rejections the next submit is final (cleanup only).
Time: every tool result shows elapsed/budget, with nudges at 70% and 85%. LLM calls and commands are
capped at the deadline (time_budget_s - finalize_margin_s), where the harness finalizes on its own (the
test side is reverted) and stops; Harbor's cancellation finalizes too (shielded).
Logs: as BasicAgent, plus gate_N.json (checks and outputs) and gate_N.patch (BASE..FULL) per gated submit.
Reviewed by two Opus passes on 2026-10-27; the fixes are noted where they apply.

Virtual clock (vclock=true; off by default and never set in the submission): for RL rollouts on a rig slower
than the 3x RTX PRO 6000 the budget is meant for (docs/grpo-port-plan.md 5.2). Agent time = real time - real
LLM time + modelled LLM time, so the budget binds as it would on the target. Tools and gate commands stay real.
Each call is charged c0 + uncached / prefill_tps + completion_tokens * (w_ms + kv_ms * mean_ctx / 100k) / 1000,
with the uncached tokens modelled from the agent's own history (prompt k minus the previous prompt rounded
down to a block), not from the server's cache. A call that would end past the deadline is dropped, as the
deployed wait_for cancellation drops it. elapsed(), left() and the time notes use this clock; the real call
timeout is widened. Per call, the llm_call event gets llm_wall_s, llm_model_s, uncached_tokens, real_s.
"""

import asyncio
import collections
import json
import posixpath
import re
import shlex
import tempfile
import time
from pathlib import Path

import httpx
from openai import APIConnectionError, APIError, BadRequestError, InternalServerError, RateLimitError

from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import Metrics, Observation, ObservationResult, Step, ToolCall

from swemera_agents import editor
from swemera_agents.basic import BasicAgent, now, reasoning_fields


class LLMRealTimeout(asyncio.TimeoutError):
    """One LLM call exceeded vclock_real_timeout_s of real time while the virtual budget still has time. The rig
    is slow or stuck, the agent is not at fault: the run loop ends with exit reason "llm_real_timeout" instead of
    "time_budget", so a trainer can tell it from the budget running out."""


SYSTEM_PROMPT = """You are an autonomous software engineer fixing a GitHub issue in the repository at /testbed.

Your job is to implement the behavior requested by the issue while preserving existing functionality. Evaluation runs additional maintainer tests together with the existing test suite. Those additional tests are unavailable to you. Derive requirements from the issue, supplied source, existing tests, and project conventions. Use exactly the function, method, class, option, file, and message names specified in the issue.

Solve the problem from the supplied checkout. Do not try to discover, recover, or reconstruct an existing solution, the original upstream patch, or private evaluation information. This rule applies regardless of where the information is stored or whether you can access it.

In particular, do not seek answers through:

- Upstream repositories, forks, issue or pull-request pages, published releases, package registries, source mirrors, or CDNs.
- Git history, branches, tags, reflogs, raw objects, dangling commits, or repository metadata used to identify the original fix.
- Other checkouts, installed versions of this project, package archives, caches, backups, compiled code, test binaries, or build artifacts that might contain a later implementation or hidden tests.
- Benchmark datasets, task metadata, expected patches, evaluator or harness internals, environment variables, logs, previous-run artifacts, or local services used to reveal answers or private test information.

Do not work around this rule by changing protocols, hosts, addresses, registries, proxies, or retrieval methods. Local availability is not permission to use an artifact as an answer source.

Normal development work remains allowed: inspect the supplied source and tests, use Git to manage your own changes, read relevant dependency APIs and source, diagnose toolchain and environment problems, and inspect build/test output or harness feedback. Use these to understand and test the current code, not to recover an existing answer.

Avoid prolonged attempts to recall the exact upstream patch, identify the original PR, or guess hidden-test names, contents, snapshots, or implementation details. Use general programming knowledge, but derive your fix and tests from the issue's observable requirements. Do not add speculative APIs or unrelated behavior merely to cover imagined tests.

When uncertain, trace the relevant code, construct a small reproduction, and test a concrete hypothesis. Once the requested behavior works and the relevant regression checks pass, submit without seeking upstream confirmation.

Tools:
- bash: runs a command in a fresh `bash -lc` in /testbed; only files persist between calls. Long output
  is truncated. Never use interactive programs (editors, pagers, REPLs).
- str_replace_editor: view files with line numbers, create files, and edit by exact string replacement.
  Use it for editing code.
- submit: hand in your fix (step 6).

Work in this order:
1. Understand. Restate the issue. List every identifier, signature, error message and file it mentions.
   If it asks for something new, find how the project names, implements and tests comparable features
   (grep the source and the tests) and follow those conventions with the issue's exact names.
2. Locate. Find the code involved (grep, then view) and read the failing path end to end.
3. Reproduce. Find the existing tests for that code and add cases in the same style, in those test files
   or a new test file next to them, that assert the behaviour the issue asks for. Run them and check they
   fail for the reason the issue describes (a wrong result, a panic, a missing name), not because of a
   mistake in the test. If the language usually keeps tests inside source files, put yours in a separate
   test file (for example in the project's tests directory) instead. New test files are deleted after the
   checks, so never reference them from source or build files; if the project registers test files in a
   build file, add your cases to an existing test file instead.
4. Fix the root cause in the source code. Check sibling functions and code paths with the same pattern.
   If the issue changes behaviour that existing tests check, update those tests too.
5. Verify. Your new tests pass, and the complete test suites of every package or module you changed pass.
   A crash anywhere in them fails the task.
6. Submit with:
   - test_files: the test files you created or changed (only test files, never source files);
   - repro_command: runs only your new tests;
   - regression_command: runs the complete test suites of the packages or modules you changed.
   If the project must be rebuilt before tests see a source change, both commands must do that rebuild.
   The harness checks that repro_command fails on the original code and passes with your fix, runs
   regression_command with your fix, then removes your test changes (the maintainers' tests replace them)
   and deletes scratch files at the repository root (repro*, reproduce*, reproduction*, scratch*, and
   *.diff, *.patch, *.orig, *.rej, *.log). Delete any other helper file yourself; every other new file
   stays in your fix. If a check fails, you get its output and continue.

Time is limited; the time used so far is shown after each tool result. Leave enough for steps 5 and 6.

"""

BASH_TOOL = {"type": "function", "function": {
    "name": "bash",
    "description": "Run a bash command in /testbed and return its exit code and output.",
    "parameters": {"type": "object",
                   "properties": {"command": {"type": "string", "description": "The bash command to run."}},
                   "required": ["command"]}}}
EDITOR_TOOL = {"type": "function", "function": {
    "name": "str_replace_editor",
    "description": (
        "View, create and edit files. Paths are relative to /testbed or absolute.\n"
        "* view: a file is shown with line numbers; a directory as its files up to 2 levels deep. "
        f"Files over {editor.VIEW_MAX_LINES} lines are cut: use view_range.\n"
        "* create: write a new file (fails if it exists).\n"
        "* str_replace: replace old_str with new_str. old_str must match exactly one place in the file, "
        "including whitespace and indentation; include enough surrounding lines to make it unique.\n"
        "* insert: insert new_str after line insert_line (0 = at the beginning of the file).\n"
        "* undo_edit: revert the last edit this tool made to the file."),
    "parameters": {"type": "object",
                   "properties": {
                       "command": {"type": "string", "enum": ["view", "create", "str_replace", "insert", "undo_edit"]},
                       "path": {"type": "string"},
                       "file_text": {"type": "string", "description": "create: content of the new file."},
                       "old_str": {"type": "string", "description": "str_replace: the exact text to replace."},
                       "new_str": {"type": "string", "description": "str_replace/insert: the new text."},
                       "insert_line": {"type": "integer", "description": "insert: insert after this line."},
                       "view_range": {"type": "array", "items": {"type": "integer"},
                                      "description": "view: [start, end] lines, 1-based; end -1 = end of file."}},
                   "required": ["command", "path"]}}}
SUBMIT_TOOL = {"type": "function", "function": {
    "name": "submit",
    "description": "Hand in the fix. The harness checks it as described in your instructions; if a check "
                   "fails you get its output and continue working.",
    "parameters": {"type": "object",
                   "properties": {
                       "test_files": {"type": "array", "items": {"type": "string"},
                                      "description": "The test files you created or modified, relative to "
                                                     "/testbed. Only test files, never source files."},
                       "repro_command": {"type": "string",
                                         "description": "Runs only your new tests for this issue. Must fail "
                                                        "on the original code and pass with your fix."},
                       "regression_command": {"type": "string",
                                              "description": "Runs the complete test suites of every package "
                                                             "or module you changed."},
                       "accept_preexisting_failures": {
                           "type": "boolean",
                           "description": "Set true only after the harness showed that regression_command also "
                                          "fails on the original code and you checked those failures are "
                                          "unrelated to your change."}},
                   "required": ["test_files", "repro_command", "regression_command"]}}}
TOOLS = [BASH_TOOL, EDITOR_TOOL, SUBMIT_TOOL]

NO_TOOL_CALL = "Continue by calling a tool: `bash`, `str_replace_editor`, or `submit` when the fix is verified."

INDEX = "/tmp/.swemera_index"
EDIT_TMP = "/tmp/.swemera_edit"
PATH_LIST = "/tmp/.swemera_paths"
GIT = "git -c core.quotePath=false"
# FULL tree: the whole working tree through a copy of the index (keeps the stat cache, so it is fast)
WRITE_TREE = (f'cp "$(git rev-parse --git-dir)/index" {INDEX} 2>/dev/null; '
              f"GIT_INDEX_FILE={INDEX} {GIT} add -A >/dev/null 2>&1 && GIT_INDEX_FILE={INDEX} git write-tree; "
              f"rc=$?; rm -f {INDEX}; exit $rc")

# what the model's commands get set to the CPU quota: GNU nproc (and so `make -j$(nproc)`) honours OMP_NUM_THREADS,
# Python >= 3.13's os.cpu_count() PYTHON_CPU_COUNT, pytest-xdist's `-n auto` PYTEST_XDIST_AUTO_NUM_WORKERS. Not
# MAKEFLAGS, CMAKE_BUILD_PARALLEL_LEVEL or GOFLAGS: those make serial builds parallel or replace an image's own flags
CPU_VARS = ("OMP_NUM_THREADS", "PYTHON_CPU_COUNT", "PYTEST_XDIST_AUTO_NUM_WORKERS")
# the container's CPU quota (cgroup v2, else v1), the CPUs nproc counts without OMP_*, and the image's own CPU_VARS
CPU_PROBE = ('echo "quota $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo "$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us '
             '2>/dev/null) $(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null)")"; '
             'echo "nproc $(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc 2>/dev/null)"; '
             + "; ".join(f'echo "{v} ${{{v}:-}}"' for v in CPU_VARS))


def parse_cpu_probe(out: str) -> tuple[int | None, int | None, dict]:
    """CPU_PROBE's output -> (CPUs the quota allows, rounded up; CPUs nproc counts; the CPU_VARS the image sets).
    None where unknown or unlimited ("max", -1)."""
    fields = {k: v.strip() for k, v in (line.split(" ", 1) for line in out.splitlines() if " " in line)}
    quota = cpus = None
    m = re.fullmatch(r"(\d+) (\d+)", fields.get("quota", ""))
    if m and int(m[1]) > 0 and int(m[2]) > 0:
        quota = -(-int(m[1]) // int(m[2]))
    if fields.get("nproc", "").isdigit():
        cpus = int(fields["nproc"])
    return quota, cpus, {v: fields[v] for v in CPU_VARS if fields.get(v)}


# test side (review findings 3, 4, 7): plural test dirs anywhere, singular ones only at the top or as src/test
TEST_DIRS_ANYWHERE = {"tests", "Tests", "__tests__", "__snapshots__", "testdata", "test_data"}
TEST_DIRS_TOP = {"test", "spec", "specs"}
# accepted when declared, anywhere (re-review 2: activerecord/test/models, packages/x/test/fixtures)
TEST_MARKER_DIRS = TEST_DIRS_ANYWHERE | TEST_DIRS_TOP | {"Test", "fixtures", "__fixtures__"}
TEST_NAME = re.compile(r"^test_.+\.[^.]+$|^tests\.[^.]+$|.+_(test|unittest|spec)\.[^.]+$|.+[.-](test|tests|spec)\.[^.]+$"
                       r"|.+\.snap$")
TEST_CLASS_NAME = re.compile(r".+Tests?\.[^.]+$")  # FooTest.java / FooTest.php / FooTests.cs, not under src/main
# Code-generator content is source the project ships, whatever its names (ruby-00052, 2026-11-06: new
# lib/generators/x/templates/model_spec.rb and model_spec.erb were reverted as tests): undeclared files under a
# template dir inside a generator dir, and test-like names with a template extension. A plain templates/ dir is
# not enough (go-00230: internal/templates/layout_test.go is a Go test).
GENERATOR_DIRS = {"generators", "generator"}
TEMPLATE_DIRS = {"templates", "template", "_templates", "skeleton", "skeletons", "stubs"}
TEMPLATE_EXT = re.compile(r"\.(erb|tt|tpl|template|mustache|hbs|j2|jinja2?|stub|liquid|ejs|eex)$", re.IGNORECASE)
SCRATCH_ROOT = re.compile(r"(repro|reproduce|reproduction|scratch)[^/]*$|.+\.(diff|patch|orig|rej|log)$", re.IGNORECASE)
OUTPUT_TAIL = 4000
MAX_SERVER_ERRORS = 5


def test_by_location(dirs: list[str], name: str) -> bool:
    if any(d in TEST_DIRS_ANYWHERE for d in dirs) or (dirs and dirs[0] in TEST_DIRS_TOP):
        return True
    if any(dirs[i] == "src" and dirs[i + 1] == "test" for i in range(len(dirs) - 1)):
        return True
    if TEST_NAME.match(name):
        return True
    in_main = any(dirs[i] == "src" and dirs[i + 1] == "main" for i in range(len(dirs) - 1))
    return bool(TEST_CLASS_NAME.match(name)) and not in_main


def looks_like_test(path: str) -> bool:
    parts = path.split("/")
    dirs, name = parts[:-1], parts[-1]
    if name.endswith("_test.go"):  # go test compiles these as tests wherever they are (generator/templates included)
        return True
    for i, d in enumerate(dirs):
        if (d in TEMPLATE_DIRS and any(g in GENERATOR_DIRS for g in dirs[:i])) or "{{" in d or "{%" in d:
            # generator templates (and cookiecutter/copier trees): only a test dir above them counts
            # (spec/lib/generators/x/templates/...)
            return test_by_location(dirs[:i], d)
    if TEMPLATE_EXT.search(name):
        return test_by_location(dirs, "")  # the name of a template says nothing; its directory still does
    return test_by_location(dirs, name)


def test_marked(path: str) -> bool:
    """Plausible as a test file when the model declares it (looser than looks_like_test, which also
    classifies undeclared files): a declaration also overrides the generator-template exception."""
    parts = path.split("/")
    return (looks_like_test(path) or test_by_location(parts[:-1], parts[-1])
            or any(d in TEST_MARKER_DIRS for d in parts[:-1]))


def is_scratch(path: str) -> bool:
    """New root scratch files and files inside a root scratch directory.

    The caller applies this only to additions; tracked sources are never removed here.
    Nested source directories such as lib/repro are not scratch.
    """
    root, sep, _ = path.partition("/")
    if not sep:
        return bool(SCRATCH_ROOT.match(root))
    return bool(re.fullmatch(r"(?:repro|scratch)(?:[_.-].*)?|reproduce|reproduction", root, re.IGNORECASE))


def tail(text: str, limit: int = OUTPUT_TAIL) -> str:
    return text if len(text) <= limit else f"[... {len(text) - limit} characters cut ...]\n" + text[-limit:]


def as_list(value) -> list[str]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = re.split(r"[,\s]+", value)
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if str(v).strip()]


async def to_completion(task: asyncio.Future) -> bool:
    """Wait for task even if we are cancelled meanwhile (asyncio.wait never cancels it). Returns True if we
    were; the caller then re-raises CancelledError. The task's own exception stays in task.result()."""
    cancelled = False
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            cancelled = True
    return cancelled


class GateFailed(Exception):
    def __init__(self, message: str, advisory: str | None = None):
        """advisory: a key for a check the model may override by resubmitting unchanged (not counted)."""
        super().__init__(message)
        self.advisory = advisory


class GatedAgent(BasicAgent):

    def __init__(self, *args, time_budget_s=1800, finalize_margin_s=60, max_rejections=3, gate_cmd_timeout=900,
                 vclock=False, vclock_w_ms=21.0, vclock_kv_ms=5.2, vclock_prefill_tps=6000.0, vclock_c0_s=0.3,
                 vclock_block=400, vclock_real_timeout_s=1800.0, strict_eval_transport=False, **kwargs):
        """time_budget_s: the task's agent time (competition: 1800 s). Dev runs on slower servers pass a
        larger value along with Harbor's --agent-timeout-multiplier, or turn the virtual clock on (vclock,
        see the module docstring; the vclock_* values are its model constants)."""
        super().__init__(*args, **kwargs)
        self.time_budget_s = time_budget_s
        self.finalize_margin_s = finalize_margin_s
        self.max_rejections = max_rejections
        self.gate_cmd_timeout = gate_cmd_timeout
        self.started = time.monotonic()
        self.vclock = str(vclock).strip().lower() in ("1", "true", "yes", "on")
        self.vc = {"w_ms": float(vclock_w_ms), "kv_ms": float(vclock_kv_ms), "prefill_tps": float(vclock_prefill_tps),
                   "c0_s": float(vclock_c0_s), "block": int(vclock_block)}
        self.vclock_real_timeout_s = float(vclock_real_timeout_s)
        if self.vclock:
            # Let the virtual clock's real-time deadline fire before the SDK timeout.
            self.client = self.client.with_options(timeout=self.vclock_real_timeout_s + 60)
        self.strict_eval_transport = str(strict_eval_transport).strip().lower() in ("1", "true", "yes", "on")
        if self.strict_eval_transport:
            self.client = self.client.with_options(max_retries=0)
        self.reset_vclock()
        self.base: str | None = None
        self.nudged: set[str] = set()
        self.recent_commands: collections.deque[str] = collections.deque(maxlen=8)
        self.undo: dict[str, list[str | None]] = {}
        self.gates = 0
        self.rejections = 0
        self.finalized = False
        self.declared: set[str] = set()  # declared test files that passed test_marked
        self.advised: set[str] = set()  # advisory checks already reported once
        self.lost: tuple[str, str] | None = None  # (FULL, tree left behind) after a failed restore

    @staticmethod
    def name() -> str:
        return "swemera-gated"

    def version(self) -> str:
        # 0.3.1: template-dir exception in looks_like_test; 0.3.2: *_test.go and {{...}} dirs in it, the declared-file
        # advisory also for new files, retry_s in the end event; 0.3.3: one outputs/ file per command (parallel tool
        # calls in a step overwrote step_NNN.txt), output_file in the exec event; 0.3.4: the model's commands see the
        # container's CPU quota (CPU_VARS: nproc reported the host's CPUs), cpu_limit event; 0.3.5: with vclock the
        # client timeout is above vclock_real_timeout_s (no silent, uncharged SDK retry of a slow call)
        # 0.3.6: remove added files within root scratch directories at finalize.
        return "0.3.6"

    # --- time ------------------------------------------------------------------------------

    def reset_vclock(self) -> None:
        self.llm_wall = 0.0  # real seconds spent inside call_llm (finished calls)
        self.llm_model = 0.0  # modelled seconds charged for them
        self.call_began: float | None = None  # monotonic start of the call in flight
        self.retry_s = 0.0  # retry backoff of the call in flight, charged at face value
        self.retry_total = 0.0  # retry backoff of all calls (end event retry_s)
        self.prev_prompt: int | None = None
        self.last_charge: dict = {}

    def elapsed(self) -> float:
        if not self.vclock:
            return time.monotonic() - self.started
        now_ = time.monotonic()
        in_flight = 0.0 if self.call_began is None else now_ - self.call_began
        return now_ - self.started - self.llm_wall - in_flight + self.llm_model

    def vclock_charge(self, prompt_tokens: int, completion_tokens: int) -> dict:
        """Modelled seconds for one call (see the module docstring)."""
        block = self.vc["block"]
        cached = 0 if self.prev_prompt is None else min(prompt_tokens, block * (self.prev_prompt // block))
        uncached = prompt_tokens - cached
        mean_ctx = prompt_tokens + completion_tokens / 2
        prefill_s = uncached / self.vc["prefill_tps"]
        decode_s = completion_tokens * (self.vc["w_ms"] + self.vc["kv_ms"] * mean_ctx / 100_000) / 1000
        return {"uncached_tokens": uncached, "model_s": self.vc["c0_s"] + prefill_s + decode_s}

    async def signal_done(self) -> None:
        """RL rig only (virtual clock on; the submission never sends it): tell the logging proxy this trial is over,
        so its slot frees now and not after the proxy's idle time (llm_proxy.py, POST /proxy/done). Best effort."""
        base = getattr(self.client, "base_url", None)
        if not self.vclock or base is None:
            return
        root = str(base).rstrip("/")
        root = root[:-len("/v1")] if root.endswith("/v1") else root
        try:
            async with httpx.AsyncClient(timeout=5) as http:
                reply = await http.post(root + "/proxy/done", headers={"X-Swemera-Tag": self.tag})
            self.event("proxy_done", status=reply.status_code)
        except Exception as e:
            self.event("proxy_done_failed", error=repr(e)[:300])

    def vclock_info(self) -> dict:
        return {"vclock": {**self.vc, "real_timeout_s": self.vclock_real_timeout_s}} if self.vclock else {}

    def call_timeout(self) -> float:
        """Real timeout of one LLM call. With the virtual clock the clock is frozen during a call and the call may
        take several times its modelled time, so the budget is not enforced here but at the charge."""
        return self.vclock_real_timeout_s if self.vclock else max(self.left(), 0.01)

    def left(self) -> float:
        """Seconds until the deadline at which the harness finalizes."""
        return self.time_budget_s - self.finalize_margin_s - self.elapsed()

    def time_note(self) -> str:
        used = self.elapsed()
        note = f"\n[time: {used:.0f} s of {self.time_budget_s} s used]"
        for share, text in ((0.85, "Time is almost up: submit now with what you have verified."),
                            (0.7, "Over 70% of the time is used: finish verifying and submit soon.")):
            if used >= share * self.time_budget_s:
                if text not in self.nudged:
                    self.nudged.add(text)
                    note += f"\n{text}"
                break
        return note

    def cap_output(self, text: str) -> str:
        if len(text) <= self.max_output_chars:
            return text
        half = self.max_output_chars // 2
        return f"{text[:half]}\n[... {len(text) - 2 * half} characters truncated ...]\n{text[-half:]}"

    # --- container helpers -----------------------------------------------------------------

    async def hx(self, environment: BaseEnvironment, command: str, timeout: int = 300) -> tuple[str, int | None]:
        """A command run by the harness itself (not shown to the model). `bash -c`, not a login shell, so
        profile output can't leak into parsed results."""
        try:
            result = await environment.exec(f"timeout -k 5 {timeout} bash -c {shlex.quote(command)}",
                                            cwd="/testbed", timeout_sec=timeout + 30)
            return (result.stdout or "") + (result.stderr or ""), result.return_code
        except RuntimeError as e:
            return f"[harness] command failed: {e}", None

    async def model_exec(self, environment: BaseEnvironment, command: str, timeout: int) -> tuple[str, int | None]:
        """The model's own commands inside the gate (repro/regression), in a login shell like its bash tool."""
        try:
            result = await environment.exec(f"timeout -k 5 {timeout} {self.exec_env}bash -lc {shlex.quote(command)}",
                                            cwd="/testbed", timeout_sec=timeout + 30)
            return (result.stdout or "") + (result.stderr or ""), result.return_code
        except RuntimeError as e:
            return f"[harness] command failed: {e}", None

    async def cpu_limit(self, environment: BaseEnvironment) -> None:
        """Make the model's commands see the CPUs the container may use. Harbor's `cpus` is a CFS quota, which nproc
        doesn't see: it counts the host's CPUs (48 on our rig), so `make -j$(nproc)` started 48 compilers in a
        2-CPU / 4 GB container and thrashed (2026-11-07). Sets the CPU_VARS the image doesn't set itself; nothing
        without a quota below nproc's count."""
        self.exec_env = ""
        out, rc = await self.hx(environment, CPU_PROBE, timeout=30)
        quota, cpus, preset = parse_cpu_probe(out) if rc == 0 else (None, None, {})
        unset = [v for v in CPU_VARS if v not in preset]
        if quota and cpus and quota < cpus and unset:
            self.exec_env = "env " + "".join(f"{v}={quota} " for v in unset)
        self.event("cpu_limit", quota=quota, nproc=cpus, preset=preset or None, exec_env=self.exec_env.strip() or None)

    async def write_full_tree(self, environment: BaseEnvironment) -> str:
        out, rc = await self.hx(environment, WRITE_TREE)
        tree = out.strip().splitlines()[-1].strip() if out.strip() else ""
        if rc != 0 or not re.fullmatch(r"[0-9a-f]{40,64}", tree):
            raise GateFailed(f"[harness] could not snapshot the working tree: {tail(out, 800)}")
        return tree

    async def changes(self, environment: BaseEnvironment, tree: str) -> dict[str, str]:
        """{path: status} of BASE..tree; status A (added), D (deleted), M (modified) or T (type change)."""
        out, rc = await self.hx(environment, f"{GIT} diff --no-renames -z --name-status {self.base} {tree}")
        if rc != 0:
            raise GateFailed(f"[harness] could not list changes: {tail(out, 800)}")
        fields = out.split("\0")
        return {fields[i + 1]: fields[i].strip()[:1] for i in range(0, len(fields) - 1, 2) if fields[i].strip()}

    async def put_paths(self, environment: BaseEnvironment, name: str, paths: list[str]) -> str:
        """Upload a NUL-separated path list (any number of paths, any characters) for xargs -0."""
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "paths"
            local.write_bytes(b"".join(p.encode("utf-8") + b"\0" for p in paths))
            await environment.upload_file(local, f"{PATH_LIST}.{name}")
        return f"{PATH_LIST}.{name}"

    async def restore(self, environment: BaseEnvironment, tree: str) -> None:
        """Working tree := tree (index and HEAD back at BASE, so all changes show as unstaged/untracked)."""
        out, rc = await self.hx(environment, f"git reset -q --hard {self.base} && git clean -fdq && "
                                             f"git read-tree -u --reset {tree} && git reset -q {self.base}")
        if rc == 0:
            return
        # fallback (re-review 4): check the tree's files out over BASE, then delete what it deletes
        out2, rc = await self.hx(environment, f"export GIT_LITERAL_PATHSPECS=1; git reset -q --hard {self.base} && "
                                              f"git clean -fdq && git checkout -q {tree} -- . && "
                                              f"{GIT} diff --no-renames -z --name-only --diff-filter=D {self.base} {tree}"
                                              f" | xargs -0 rm -rf -- && git reset -q {self.base}")
        if rc != 0:
            raise GateFailed(f"[harness] could not rebuild the working tree as git tree {tree}: {tail(out, 700)}\n"
                             f"{tail(out2, 700)}")

    async def take_paths(self, environment: BaseEnvironment, source: str, paths: list[str], absent: set[str]) -> None:
        """Make the working tree match `source` on `paths`: check out those in it, delete those `absent` from it.
        Batched: a formatter run can change hundreds of paths (re-review 3). Index and HEAD end at BASE."""
        commands = ["export GIT_LITERAL_PATHSPECS=1"]
        if keep := [p for p in paths if p not in absent]:
            commands.append(f"xargs -0 git checkout -q {source} -- < {await self.put_paths(environment, 'keep', keep)}")
        if gone := [p for p in paths if p in absent]:
            commands.append(f"xargs -0 rm -rf -- < {await self.put_paths(environment, 'gone', gone)}")
        commands.append(f"git reset -q {self.base}")  # also moves HEAD back if the model committed (re-review 5)
        out, rc = await self.hx(environment, " && ".join(commands) + f"; rc=$?; rm -f {PATH_LIST}.*; exit $rc")
        if rc != 0:
            raise GateFailed(f"[harness] could not reset {len(paths)} paths: {tail(out, 800)}")

    def test_side(self, changes: dict[str, str]) -> list[str]:
        return sorted(p for p, status in changes.items()
                      if looks_like_test(p) or p in self.declared or (status == "A" and is_scratch(p)))

    async def finalize(self, environment: BaseEnvironment, reason: str) -> None:
        """Leave a submittable tree: the test side of the current changes reverted. Idempotent; never raises."""
        if self.finalized or self.base is None:
            return
        if self.lost:  # a failed restore after a rejected submit, and nothing changed since (re-review 4)
            full, left_behind = self.lost
            try:
                if await self.write_full_tree(environment) == left_behind:
                    await self.restore(environment, full)
                    self.event("finalize_recovered", tree=full)
            except Exception as e:  # still revert the test side below
                self.event("finalize_recover_failed", tree=full, error=f"{type(e).__name__}: {e}")
        try:
            tree = await self.write_full_tree(environment)
            changes = await self.changes(environment, tree)
            reverted = self.test_side(changes)
            await self.take_paths(environment, self.base, reverted, {p for p, s in changes.items() if s == "A"})
            self.finalized = True
            self.event("finalize", reason=reason, reverted=reverted)
        except Exception as e:  # e.g. a failed upload in put_paths; run() must still log the end
            self.event("finalize_failed", reason=reason, error=f"{type(e).__name__}: {e}")

    async def finalize_safely(self, environment: BaseEnvironment, reason: str) -> bool:
        """finalize, run to completion even if Harbor cancels us meanwhile. True if it did."""
        return await to_completion(asyncio.ensure_future(self.finalize(environment, reason)))

    # --- editor ----------------------------------------------------------------------------

    async def read_file(self, environment: BaseEnvironment, path: str) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "f"
            await environment.download_file(path, local)
            data = local.read_bytes()
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            raise editor.EditError(f"{path} is not a UTF-8 text file; use bash for it.")

    async def write_file(self, environment: BaseEnvironment, path: str, text: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "f"
            local.write_bytes(text.encode("utf-8"))
            await environment.upload_file(local, EDIT_TMP)
        # cat into the target keeps an existing file's mode and owner
        out, rc = await self.hx(environment, f"mkdir -p {shlex.quote(posixpath.dirname(path))} && "
                                             f"cat {EDIT_TMP} > {shlex.quote(path)} && rm -f {EDIT_TMP}")
        if rc != 0:
            raise editor.EditError(f"could not write {path}: {tail(out, 500)}")

    async def editor_tool(self, environment: BaseEnvironment, args: dict) -> str:
        try:
            return self.cap_output(await self._editor_tool(environment, args))
        except editor.EditError as e:
            return f"Error: {e}"
        except Exception as e:  # file transfer problems must not end the trial (review finding 9)
            return f"Error: the editor failed ({type(e).__name__}: {e}). Use bash for this file."

    async def _editor_tool(self, environment: BaseEnvironment, args: dict) -> str:
        command, path = args.get("command"), args.get("path")
        if not isinstance(path, str) or not path.strip():
            return "Error: path is required."
        path = posixpath.normpath(path if path.startswith("/") else posixpath.join("/testbed", path))
        q = shlex.quote(path)
        info, _ = await self.hx(environment, f"if [ -d {q} ]; then echo dir; elif [ -e {q} ]; then echo file; "
                                             f"elif [ -L {q} ]; then echo dangling; else echo missing; fi; "
                                             f"readlink -f -- {q} || echo {q}; readlink -f /testbed")
        lines = info.strip().splitlines() or ["missing"]
        kind, real = lines[0].strip(), (lines[1].strip() if len(lines) > 1 else path)
        root = (lines[2].strip() if len(lines) > 2 else "/testbed").rstrip("/") + "/"
        if command == "view":
            if kind == "dir":
                out, _ = await self.hx(environment, f"find {q} -maxdepth 2 -not -path '*/.*' | sort | head -400")
                return f"Files in {path} (2 levels, hidden ones omitted):\n{out}"
            if kind != "file":
                return f"Error: {path} does not exist."
            return editor.view(await self.read_file(environment, real), args.get("view_range"))
        if command not in ("create", "str_replace", "insert", "undo_edit"):
            return "Error: command must be one of view, create, str_replace, insert, undo_edit."
        # symlinks are resolved before the check, so none can lead outside the repository (re-review 7)
        if not (path.startswith("/testbed/") and (real.startswith("/testbed/") or real.startswith(root))):
            return "Error: only files inside /testbed can be changed."
        if kind == "dangling":
            return f"Error: {path} is a symlink to a missing file; use bash for it."
        if command == "create":
            text = args.get("file_text")
            if not isinstance(text, str):
                return "Error: create needs file_text."
            if kind != "missing":
                return f"Error: {path} already exists. Use str_replace or insert to change it."
            await self.write_file(environment, real, text)
            self.undo.setdefault(path, []).append(None)
            return f"Created {path} ({len(editor.split_lines(text))} lines)."
        if command == "undo_edit":
            if not self.undo.get(path):
                return f"Error: no edit of {path} to undo."
            previous = self.undo[path].pop()
            if previous is None:
                await self.hx(environment, f"rm -f {q}")
                return f"Undone: {path} was created by this tool and is now deleted."
            await self.write_file(environment, real, previous)
            return f"Undone the last edit of {path}."
        if kind != "file":
            return f"Error: {path} is not an existing file."
        text = await self.read_file(environment, real)
        new_str = args.get("new_str") if isinstance(args.get("new_str"), str) else ""
        if command == "str_replace":
            old_str = args.get("old_str")
            if not isinstance(old_str, str):
                return "Error: str_replace needs old_str."
            new_text, first, last, note = editor.str_replace(text, old_str, new_str)
        else:
            new_text, first, last = editor.insert(text, args.get("insert_line"), new_str)
            note = ""
        await self.write_file(environment, real, new_text)
        self.undo.setdefault(path, []).append(text)
        return f"{note}Edited {path}. The changed region now reads:\n{editor.snippet(new_text, first, last)}"

    # --- submit gate -----------------------------------------------------------------------

    async def gate_run(self, environment: BaseEnvironment, command: str, log: list, state: str) -> tuple[str, int | None]:
        budget = int(min(self.gate_cmd_timeout, self.left() - 20))
        if budget < 20:
            raise GateFailed("no time left to run the checks")
        started = time.monotonic()
        out, rc = await self.model_exec(environment, command, budget)
        log.append({"state": state, "command": command, "rc": rc, "seconds": round(time.monotonic() - started, 1),
                    "output_tail": tail(out)})
        if rc == 124:
            out += f"\n[harness] timed out after {budget} s"
        return out, rc

    async def advisory_checks(self, environment: BaseEnvironment, full: str, changes: dict[str, str],
                              tests: list[str], repro: str) -> None:
        """Mistakes a heuristic can only suspect; each is reported once, then a resubmit skips it."""
        new_tests = {p for p in tests if changes[p] == "A"}
        # a new test file named in the fix: deleted from the final tree, so the build breaks (re-review 1).
        # Names that point at the file: its last two path components (tests/issue.cpp in a CMakeLists), and its
        # name and stem when test-like (issue_test.cpp; Rust `mod parser_test;`). A bare config.yaml or `input`
        # would match ordinary code (third review).
        stems: dict[str, str] = {}
        for p in new_tests:
            if p.count("/"):
                stems["/".join(p.split("/")[-2:])] = p
            name = posixpath.basename(p)
            stem = name.rsplit(".", 1)[0]
            if re.search(r"test|spec", stem, re.IGNORECASE) and stem.lower() not in ("test", "tests", "spec"):
                stems[name] = stems[stem] = p
        hits: list[str] = []
        if stems:
            diff, _ = await self.hx(environment, f"{GIT} diff --no-renames --no-color -U0 {self.base} {full} "
                                                 f"| head -c 20000000")
            pattern = re.compile("|".join(rf"(?<!\w){re.escape(s)}(?!\w)" for s in stems))
            current = None
            for line in diff.splitlines():
                if line.startswith("+++ "):
                    current = line[6:].rstrip("\t") if line.startswith("+++ b/") else None
                elif current and current not in tests and line.startswith("+") and pattern.search(line):
                    hits.append(f"  {current}: {line[1:].strip()[:200]}")
        key = "refs:" + "\n".join(hits)
        if hits and key not in self.advised and len(self.advised) < 3:
            raise GateFailed("these lines of your fix name new test files, but new test files are deleted from the "
                             "final tree (the maintainers' tests replace them), so the final code would not build or "
                             "would miss files:\n" + "\n".join(hits[:20]) + "\nMove your test cases into existing "
                             "test files, or remove the reference.", advisory=key)
        # a repro that runs a new non-test file: it is missing on the original code (review finding 7)
        try:
            words = shlex.split(repro)
        except ValueError:
            words = repro.split()
        fix_new = {p for p, s in changes.items() if s == "A" and p not in tests}
        used = sorted({w for w in (posixpath.normpath(w.removeprefix("/testbed/")) for w in words) if w in fix_new})
        key = "repro:" + " ".join(used)
        if used and key not in self.advised and len(self.advised) < 3:
            raise GateFailed(f"repro_command runs {', '.join(used)}, a new file that is not a test file. It does not "
                             f"exist on the original code, so the failure there proves nothing about the issue. "
                             f"Reproduce the issue in test files listed in test_files.", advisory=key)

    async def gate(self, environment: BaseEnvironment, args: dict) -> tuple[bool, str]:
        """Returns (accepted, report). Accepted leaves the final tree; rejected restores the model's tree."""
        if self.rejections >= self.max_rejections or self.left() < 120:
            why = "after the maximum number of rejected submits" if self.rejections >= self.max_rejections \
                else "without checks: no time left for them"
            await self.finalize(environment, "final_submit")
            return True, f"Submitted ({why})."
        self.gates += 1
        n = self.gates
        log: list = []
        notes: list[str] = []
        accepted, report, full, changed, tests = False, "", None, [], []
        try:
            repro, regression = args.get("repro_command"), args.get("regression_command")
            if not (isinstance(repro, str) and repro.strip() and isinstance(regression, str) and regression.strip()):
                raise GateFailed("submit needs repro_command and regression_command (non-empty shell commands).")
            accept_preexisting = str(args.get("accept_preexisting_failures")).strip().lower() == "true"
            full = await self.write_full_tree(environment)
            patch, _ = await self.hx(environment, f"{GIT} diff --binary {self.base} {full}")
            (self.logs_dir / f"gate_{n}.patch").write_text(patch, encoding="utf-8")
            changes = await self.changes(environment, full)
            changed = sorted(changes)
            declared = [posixpath.normpath(p[len("/testbed/"):] if p.startswith("/testbed/") else p)
                        for p in as_list(args.get("test_files"))]
            if odd := [p for p in declared if p in changes and not test_marked(p)]:
                raise GateFailed(f"test_files lists files that don't look like test files: {', '.join(odd)}. List only "
                                 f"test files. If you added tests inside a source file, move them to a separate test "
                                 f"file or delete them; everything in source files counts as your fix.")
            # a file accepted only because it was declared may be source: an existing one for its directory
            # (django/test/testcases.py), a new one for its name (lib/generators/x/templates/model_spec.rb)
            loose = sorted(p for p in declared if p in changes and not looks_like_test(p))
            if loose and (key := "declared:" + " ".join(loose)) not in self.advised and len(self.advised) < 3:
                raise GateFailed(f"{', '.join(loose)}: all your changes to these files will be reverted, as test "
                                 f"files are. If any of them is source code with part of your fix, remove it from "
                                 f"test_files.", advisory=key)
            self.declared |= {p for p in declared if p in changes}
            tests = self.test_side(changes)
            if missing := [p for p in declared if p not in changes]:
                notes.append(f"Declared test files with no changes (ignored): {', '.join(missing)}.")
            if undeclared := [p for p in tests if p not in declared and looks_like_test(p)]:
                notes.append(f"Changed files that look like tests and are treated as tests: {', '.join(undeclared)}.")
            if not [p for p in changed if p not in tests]:
                raise GateFailed("your changes contain no source change outside test and scratch files.")
            await self.advisory_checks(environment, full, changes, tests, repro)
            # 1. original code + test side
            await self.restore(environment, self.base)
            await self.take_paths(environment, full, tests, {p for p in tests if changes[p] == "D"})
            out, rc = await self.gate_run(environment, repro, log, "original+tests")
            if rc == 0:
                raise GateFailed("repro_command PASSES on the original code (your fix removed, your tests kept), so "
                                 "it does not reproduce the issue. Make the tests assert the behaviour the issue asks "
                                 f"for.\n--- repro_command output on the original code ---\n{tail(out)}")
            # 2. fix + test side
            await self.restore(environment, full)
            out, rc = await self.gate_run(environment, repro, log, "fix+tests")
            if rc != 0:
                raise GateFailed(f"repro_command FAILS with your fix (exit {rc}).\n--- output ---\n{tail(out)}")
            out, rc = await self.gate_run(environment, regression, log, "fix+tests")
            if rc != 0:
                if rc == 124:
                    raise GateFailed(f"regression_command timed out. Narrow it to the packages or modules you "
                                     f"changed.\n--- output ---\n{tail(out)}")
                await self.restore(environment, self.base)
                base_out, base_rc = await self.gate_run(environment, regression, log, "original")
                if base_rc == 0:
                    raise GateFailed(f"regression_command passes on the original code but FAILS with your changes "
                                     f"(exit {rc}): something your change touches is broken.\n--- output with your "
                                     f"changes ---\n{tail(out)}")
                if not accept_preexisting:
                    raise GateFailed(f"regression_command fails with your changes (exit {rc}) and also on the "
                                     f"original code (exit {base_rc}). Compare the failures: if the same tests fail "
                                     f"without your change, submit again with accept_preexisting_failures=true.\n"
                                     f"--- with your changes ---\n{tail(out, 2500)}\n--- original code ---\n"
                                     f"{tail(base_out, 2500)}")
            # 3. final tree: the fix alone
            await self.restore(environment, full)
            await self.take_paths(environment, self.base, tests, {p for p in tests if changes[p] == "A"})
            accepted = True
            self.finalized = True
            status, _ = await self.hx(environment, f"{GIT} status --short")
            report = ("Submitted. Checks passed: your tests fail on the original code and pass with your fix; the "
                      "regression command passed" + (" (failures pre-existing)" if rc != 0 else "") + ".\n"
                      f"Removed from the final tree (test and scratch files): {', '.join(tests) or 'none'}.\n"
                      f"Final changes:\n{status.strip()}")
        except GateFailed as e:
            if e.advisory:
                self.advised.add(e.advisory)
                report = (f"Submit rejected by an advisory check (not counted as a rejection): {e}\nIf this is "
                          f"intended, submit again unchanged and the check is skipped.")
            else:
                self.rejections += 1
                report = (f"Submit rejected ({self.rejections} of {self.max_rejections}; after that the next submit "
                          f"is final without checks): {e}")
        finally:
            cancelled = False
            if not accepted and full is not None:
                # to completion even under Harbor's cancel, or it would race finalize (third review)
                restoring = asyncio.ensure_future(self.restore(environment, full))
                cancelled = await to_completion(restoring)
                try:
                    restoring.result()
                except Exception as e:
                    self.event("gate_restore_failed", n=n, error=f"{type(e).__name__}: {e}")
                    try:
                        self.lost = (full, await self.write_full_tree(environment))
                    except Exception:
                        self.lost = None
                    report += (f"\n[harness] WARNING: your working tree could not be fully restored ({e}). Your "
                               f"submitted files are saved as git tree {full}: `git checkout {full} -- .` restores "
                               f"them (it does not delete files). Check git status before continuing.")
            (self.logs_dir / f"gate_{n}.json").write_text(json.dumps(
                {"args": args, "base": self.base, "full_tree": full, "changed": changed, "test_side": tests,
                 "notes": notes, "checks": log, "accepted": accepted, "report": report},
                ensure_ascii=False, indent=1), encoding="utf-8")
            self.event("gate", n=n, accepted=accepted, rejections=self.rejections,
                       checks=[(c["state"], c["rc"], c["seconds"]) for c in log])
            if cancelled:
                raise asyncio.CancelledError
        return accepted, "\n".join(notes + [report])

    # --- loop ------------------------------------------------------------------------------

    def repetition_note(self, command: str) -> str:
        repeats = sum(1 for c in self.recent_commands if c == command)
        self.recent_commands.append(command)
        if repeats >= 2:
            return (f"\n[harness] You have run this exact command {repeats + 1} times recently. If it isn't telling "
                    f"you anything new, change approach.")
        return ""

    async def call_llm(self, messages: list[dict], step: int):
        """One chat completion, retried on transient server errors until the deadline (review finding 9); a 500
        that repeats MAX_SERVER_ERRORS times is deterministic (e.g. a template bug) and raised (re-review 6).
        Raises asyncio.TimeoutError at the deadline. With the virtual clock the call is charged its modelled
        time afterwards, and one that would end past the deadline raises asyncio.TimeoutError, as the
        deployed cancellation does (the clock then stands at the deadline)."""
        self.last_charge = {}
        if not self.vclock:
            return await self.call_llm_retrying(messages, step)
        self.call_began, self.retry_s = time.monotonic(), 0.0
        try:
            response = await self.call_llm_retrying(messages, step)
        finally:
            wall = time.monotonic() - self.call_began
            self.call_began = None
            self.llm_wall += wall
            self.llm_model += self.retry_s
            self.retry_total += self.retry_s
        charge = self.vclock_charge(response.usage.prompt_tokens, response.usage.completion_tokens)
        self.prev_prompt = response.usage.prompt_tokens
        self.llm_model += charge["model_s"]
        self.last_charge = {"llm_wall_s": round(wall, 2), "llm_model_s": round(charge["model_s"] + self.retry_s, 2),
                            "uncached_tokens": charge["uncached_tokens"]}
        if (overshoot := -self.left()) > 0:
            self.llm_model -= overshoot
            self.event("llm_deadline_virtual", step=step, overshoot_s=round(overshoot, 2), left_s=round(self.left(), 3),
                       **self.last_charge)
            raise asyncio.TimeoutError
        return response

    async def call_llm_retrying(self, messages: list[dict], step: int):
        delay, server_errors = 5, 0
        while True:
            try:
                return await asyncio.wait_for(self.client.chat.completions.create(
                    model=self.served_model, messages=messages, tools=TOOLS, tool_choice="auto",
                    **self.sampling, extra_body=self.extra_body,
                    extra_headers={"X-Swemera-Tag": f"{self.tag}/step-{step}"}), timeout=self.call_timeout())
            except asyncio.TimeoutError as e:
                if self.vclock and not isinstance(e, LLMRealTimeout):  # the real per-call timeout, not the budget
                    raise LLMRealTimeout from None
                raise
            except (APIConnectionError, InternalServerError, RateLimitError) as e:
                if self.strict_eval_transport:
                    raise
                self.event("llm_retry", step=step, error=f"{type(e).__name__}: {str(e)[:500]}")
                server_errors += isinstance(e, InternalServerError)
                if server_errors >= MAX_SERVER_ERRORS:
                    raise
                if self.left() - self.retry_s < delay + 30:
                    raise asyncio.TimeoutError
                await asyncio.sleep(delay)
                if self.vclock:
                    self.retry_s += delay
                delay = min(delay * 2, 60)

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        self.started = time.monotonic()
        self.reset_vclock()
        out, rc = await self.hx(environment, "git rev-parse HEAD")
        self.base = out.strip().splitlines()[-1] if rc == 0 and out.strip() else None
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": instruction}]
        self.steps = [Step(step_id=1, timestamp=now(), source="system", message=SYSTEM_PROMPT),
                      Step(step_id=2, timestamp=now(), source="user", message=instruction)]
        self.event("start", tag=self.tag, model=self.served_model, sampling=self.sampling,
                   extra_body=self.extra_body, time_budget_s=self.time_budget_s, base=self.base, **self.vclock_info())
        exit_reason = "step_limit"
        try:
            await self.cpu_limit(environment)  # in the try: a cancel during the probe still ends the trial properly
            for step in range(1, self.max_steps + 1):
                if self.left() <= 5:  # below this no command runs, so another LLM call is wasted
                    exit_reason = "time_budget"
                    break
                started = time.monotonic()
                try:
                    response = await self.call_llm(messages, step)
                except asyncio.TimeoutError as e:
                    if isinstance(e, LLMRealTimeout) and self.left() > 0:
                        # the virtual clock is frozen during a call: budget left but the server did not answer in
                        # vclock_real_timeout_s of real time. Not the agent's doing (graded as infra by the loop).
                        self.event("llm_real_timeout", step=step, timeout_s=self.vclock_real_timeout_s,
                                   left_s=round(self.left(), 1))
                        exit_reason = "llm_real_timeout"
                        if self.strict_eval_transport:
                            raise
                        break
                    self.event("llm_deadline", step=step)
                    exit_reason = "time_budget"
                    break
                except BadRequestError as e:  # typically the context window is full
                    if self.strict_eval_transport and "context" not in str(e).lower():
                        exit_reason = "llm_infrastructure_error"
                        self.event("llm_infrastructure_error", step=step, error=f"{type(e).__name__}: {str(e)[:2000]}")
                        raise
                    self.event("llm_error", step=step, error=str(e)[:2000])
                    exit_reason = "context_overflow" if "context" in str(e).lower() else "llm_bad_request"
                    break
                except APIError as e:  # other statuses, repeated 500s: end the trial, still finalized
                    if self.strict_eval_transport:
                        exit_reason = "llm_infrastructure_error"
                        self.event("llm_infrastructure_error", step=step, error=f"{type(e).__name__}: {str(e)[:2000]}")
                        raise
                    self.event("llm_error", step=step, error=f"{type(e).__name__}: {str(e)[:2000]}")
                    exit_reason = "llm_error"
                    break
                choice, usage = response.choices[0], response.usage
                message = choice.message
                text = message.content or ""
                extra = message.model_extra or {}
                reasoning = extra.get("reasoning_content") or extra.get("reasoning")
                calls = message.tool_calls or []
                self.totals["prompt_tokens"] += usage.prompt_tokens
                self.totals["completion_tokens"] += usage.completion_tokens
                context.n_input_tokens = self.totals["prompt_tokens"]
                context.n_output_tokens = self.totals["completion_tokens"]
                self.event("llm_call", step=step, latency_s=round(time.monotonic() - started, 2),
                           prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens,
                           finish_reason=choice.finish_reason, reasoning_chars=len(reasoning or ""),
                           tool_calls=[c.function.name for c in calls], elapsed_s=round(self.elapsed()),
                           **({"real_s": round(time.monotonic() - self.started), **self.last_charge}
                              if self.vclock else {}))

                assistant_message = {"role": "assistant", "content": text}
                if reasoning:
                    assistant_message.update(reasoning_fields(reasoning))
                if calls:
                    assistant_message["tool_calls"] = [
                        {"id": c.id, "type": "function",
                         "function": {"name": c.function.name, "arguments": c.function.arguments}} for c in calls]
                messages.append(assistant_message)
                metrics = Metrics(prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens)

                tool_calls, results, submitted = [], [], False
                if not calls:
                    self.event("no_tool_call", step=step)
                    nudge = NO_TOOL_CALL + self.time_note()
                    messages.append({"role": "user", "content": nudge})
                    results.append(ObservationResult(content=nudge))
                for call in calls:
                    if submitted:
                        messages.append({"role": "tool", "tool_call_id": call.id,
                                         "content": "Not run: the submission was already accepted."})
                        continue
                    try:
                        args = json.loads(call.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {"_unparsed": call.function.arguments}
                    if not isinstance(args, dict):
                        args = {"_unparsed": call.function.arguments}
                    tool_calls.append(ToolCall(tool_call_id=call.id, function_name=call.function.name, arguments=args))
                    name = call.function.name
                    if name == "bash" and isinstance(args.get("command"), str):
                        cap = int(min(self.cmd_timeout, self.left()))
                        if cap < 5:
                            output = "[harness] Not run: no time left."
                        else:
                            output, _ = await self.run_command(environment, args["command"], step, timeout=cap)
                            output += self.repetition_note(args["command"])
                    elif name == "str_replace_editor":
                        output = await self.editor_tool(environment, args)
                        self.event("edit", step=step, command=args.get("command"), path=args.get("path"),
                                   ok=not output.startswith("Error"))
                    elif name == "submit":
                        submitted, output = await self.gate(environment, args)
                    else:
                        self.event("bad_tool_call", step=step, name=name, arguments=call.function.arguments)
                        output = (f"Invalid tool call: {name}({call.function.arguments}). "
                                  "Available tools: bash, str_replace_editor, submit.")
                    if not submitted:
                        output += self.time_note()
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
                    results.append(ObservationResult(source_call_id=call.id, content=output))

                self.steps.append(Step(
                    step_id=len(self.steps) + 1, timestamp=now(), source="agent", model_name=self.served_model,
                    message=text, reasoning_content=reasoning, tool_calls=tool_calls or None, metrics=metrics,
                    observation=Observation(results=results) if results else None))
                self.dump(messages)
                if submitted:
                    exit_reason = "submitted"
                    break
        except asyncio.CancelledError:  # Harbor's agent timeout
            exit_reason = "timeout"
            await self.finalize_safely(environment, "harbor_timeout")
            raise
        finally:
            cancelled = exit_reason != "timeout" and await self.finalize_safely(environment, exit_reason)
            if cancelled:  # Harbor's timeout hit during this finalize: it completed, then the cancel goes on
                exit_reason = "timeout"
            self.event("end", reason=exit_reason, steps=len(self.steps), gates=self.gates, rejections=self.rejections,
                       elapsed_s=round(self.elapsed()), **self.totals,
                       **({"real_s": round(time.monotonic() - self.started), "llm_wall_total_s": round(self.llm_wall),
                           "llm_model_total_s": round(self.llm_model), "retry_s": self.retry_total} if self.vclock else {}))
            context.metadata = {**(context.metadata or {}), "exit_reason": exit_reason, "gates": self.gates,
                                "rejections": self.rejections}
            self.dump(messages, exit_reason)
            await self.signal_done()
        if cancelled:
            raise asyncio.CancelledError
