"""Native-tool agent with testing guidance and an independent review of each submission (v0.2).

    harbor run --path tasks --agent swemera_agents.reviewed:ReviewedAgent --model openai/<served-name> \
        --ak api_base=http://localhost:<proxy-port>/v1 ...

Solver: like NativeToolAgent (bash + submit), with a system prompt that says how to test.
On submit the harness saves the candidate patch and starts a reviewer: same model, fresh
context (review prompt, the task, the diff, git status), tools bash + verdict. Anything the
reviewer changes in /testbed is reverted to the saved patch. If it requests changes, its
feedback becomes the result of the solver's submit call and the solver continues; after
max_reviews reviews the next submit is final.

Logs: as BasicAgent (messages.json is the solver's conversation), plus per review review_N.json
(the reviewer's conversation) and review_N.patch (the candidate it reviewed).
Trajectory steps and events carry the role; LLM calls are tagged <job>/<trial>/<role>/step-N.
"""

import asyncio
import json
import shlex
import time

from openai import BadRequestError

from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import Metrics, Observation, ObservationResult, Step, ToolCall

from swemera_agents.basic import BasicAgent, now, reasoning_fields

SOLVER_PROMPT = """You are an autonomous software engineer working in a Linux container.
The repository to fix is at /testbed.

Use the `bash` tool to explore, edit and test. Each call runs in a fresh `bash -lc` in /testbed;
only files persist between calls. Long output is truncated. Never use interactive programs
(vim, less, a python REPL, git commands that open a pager). Edit files with sed, a python script,
or a `cat <<'EOF'` heredoc.

How to test:
- Before changing code, find the existing tests that cover it (search the test files for the
  functions you will touch) and read how they are built: table-driven cases, shared helpers,
  fixtures, and wrappers that run every case in several forms.
- Reproduce the issue by adding cases to those existing tests, in the same style. The project's
  own tests are what will judge the fix, so exercise the code the way they do.
- Fix the root cause, then make behaviour consistent: look for sibling functions and code paths
  with the same pattern and decide whether they need the same change.
- Run the complete test suites of every package or module you touched, not only your new cases.
  A crash or failure anywhere in them counts as a failed fix.
- Before submitting, revert your edits to existing test files, delete test files and scratch
  files you created, and check `git status`: the final diff should contain only the fix.

When the fix is complete and verified, call the `submit` tool. An independent reviewer may send
back feedback; verify each point yourself, address the ones that hold, and submit again."""

REVIEWER_PROMPT = """You are a senior engineer reviewing a candidate fix written by another engineer.
The repository is at /testbed, with the candidate fix applied to the working tree.

Use the `bash` tool to inspect the code and run tests. Each call runs in a fresh `bash -lc` in
/testbed. Never use interactive programs. Any change you make to /testbed is reverted after your
review, so you may add temporary tests there to try things out.

Review for correctness, not style:
- Does the change fix the root cause of the issue, for every case the issue describes?
- Find the existing tests for the changed code and how they exercise it (table-driven cases,
  helpers, wrappers that run each case in several forms). Would the fix hold if the maintainers
  added tests for this issue in that style? Write and run such cases.
- Are there sibling functions or code paths with the same pattern that maintainers would fix
  in the same change for consistency?
- Run the complete test suites of the touched packages or modules. Any regression or crash?
- Does the diff contain anything besides the fix: scratch, reproduction or output files, or
  edits to existing tests?

Then call `verdict`. Approve only if you found no real problem. If you request changes, give
concrete, verified findings (what fails, how you checked, what should change); don't send
speculation or style remarks."""

BASH_TOOL = {"type": "function", "function": {
    "name": "bash",
    "description": "Run a bash command in /testbed and return its exit code and output.",
    "parameters": {"type": "object",
                   "properties": {"command": {"type": "string", "description": "The bash command to run."}},
                   "required": ["command"]}}}
SUBMIT_TOOL = {"type": "function", "function": {
    "name": "submit",
    "description": "Finish the task. Call this only when the fix is complete and verified.",
    "parameters": {"type": "object", "properties": {}}}}
VERDICT_TOOL = {"type": "function", "function": {
    "name": "verdict",
    "description": "Finish the review.",
    "parameters": {"type": "object",
                   "properties": {"approve": {"type": "boolean",
                                              "description": "true if the fix is correct and complete."},
                                  "feedback": {"type": "string",
                                               "description": "Verified findings and requested changes "
                                                              "(empty when approving)."}},
                   "required": ["approve", "feedback"]}}}

NO_TOOL_CALL = "Continue by calling a tool: `bash` to run a command, or `{finish}` when you are done."
FEEDBACK = """An independent reviewer looked at your submission and requested changes:

{feedback}

Verify each point yourself, address the ones that hold, and call `submit` again."""

PATCH = "/tmp/.swemera_submit.patch"
AFTER = "/tmp/.swemera_after.patch"
SNAPSHOT_CMD = "git add -A && git diff --cached --binary HEAD > {out}; rc=$?; git reset -q; [ $rc -eq 0 ]"
RESTORE_CMD = (f"git reset -q --hard && git clean -fdq && "
               f"if [ -s {PATCH} ]; then git apply --binary --whitespace=nowarn {PATCH}; fi")
MAX_DIFF_CHARS = 40000


class ReviewedAgent(BasicAgent):

    def __init__(self, *args, max_reviews=2, review_max_steps=40, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_reviews = max_reviews
        self.review_max_steps = review_max_steps
        self.n_calls = 0  # all LLM calls (solver + reviewer); numbers outputs/step_NNN.txt

    @staticmethod
    def name() -> str:
        return "swemera-reviewed"

    def version(self) -> str:
        return "0.2"

    async def harness_exec(self, environment: BaseEnvironment, command: str) -> tuple[str, int | None]:
        """A command run by the harness itself (not shown to the model)."""
        try:
            result = await environment.exec(f"timeout -k 5 120 bash -lc {shlex.quote(command)}",
                                            cwd="/testbed", timeout_sec=150)
            return (result.stdout or "") + (result.stderr or ""), result.return_code
        except RuntimeError as e:
            return f"[harness] command failed: {e}", None

    async def loop(self, role: str, messages: list[dict], tools: list[dict], finish: str, max_steps: int,
                   environment: BaseEnvironment, context: AgentContext, save) -> tuple[str, dict | None, str | None]:
        """Tool-calling turns until the model calls `finish`. Returns (reason, finish args, finish call id);
        the caller appends the finish call's tool result."""
        for _ in range(max_steps):
            self.n_calls += 1
            n = self.n_calls
            started = time.monotonic()
            try:
                response = await self.client.chat.completions.create(
                    model=self.served_model, messages=messages, tools=tools, tool_choice="auto",
                    **self.sampling, extra_body=self.extra_body,
                    extra_headers={"X-Swemera-Tag": f"{self.tag}/{role}/step-{n}"})
            except BadRequestError as e:  # typically the context window is full
                self.event("llm_error", role=role, step=n, error=str(e)[:2000])
                return ("context_overflow" if "context" in str(e).lower() else "llm_bad_request"), None, None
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
            self.event("llm_call", role=role, step=n, latency_s=round(time.monotonic() - started, 2),
                       prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens,
                       finish_reason=choice.finish_reason, reasoning_chars=len(reasoning or ""),
                       tool_calls=[c.function.name for c in calls])

            assistant_message = {"role": "assistant", "content": text}
            if reasoning:
                assistant_message.update(reasoning_fields(reasoning))
            if calls:
                assistant_message["tool_calls"] = [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.function.name, "arguments": c.function.arguments}} for c in calls]
            messages.append(assistant_message)
            metrics = Metrics(prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens)

            tool_calls, results, finished = [], [], None
            if not calls:
                self.event("no_tool_call", role=role, step=n)
                nudge = NO_TOOL_CALL.format(finish=finish)
                messages.append({"role": "user", "content": nudge})
                results.append(ObservationResult(content=nudge))
            for call in calls:
                if finished is not None:  # calls after the finish call are not run
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "content": f"Not run: `{finish}` was called first."})
                    continue
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {"_unparsed": call.function.arguments}
                tool_calls.append(ToolCall(tool_call_id=call.id, function_name=call.function.name, arguments=args))
                if call.function.name == finish and isinstance(args, dict):
                    finished = (args, call.id)
                    continue
                if call.function.name == "bash" and isinstance(args, dict) and isinstance(args.get("command"), str):
                    output, _ = await self.run_command(environment, args["command"], n)
                else:
                    self.event("bad_tool_call", role=role, step=n, name=call.function.name,
                               arguments=call.function.arguments)
                    output = f"Invalid tool call: {call.function.name}({call.function.arguments}). " \
                             f"Available tools: bash(command), {finish}."
                messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
                results.append(ObservationResult(source_call_id=call.id, content=output))

            self.steps.append(Step(
                step_id=len(self.steps) + 1, timestamp=now(), source="agent", model_name=self.served_model,
                message=text, reasoning_content=reasoning, tool_calls=tool_calls or None, metrics=metrics,
                observation=Observation(results=results) if results else None, extra={"role": role}))
            save()
            if finished is not None:
                return "finished", finished[0], finished[1]
        return "step_limit", None, None

    async def review(self, n: int, instruction: str, environment: BaseEnvironment,
                     context: AgentContext) -> tuple[bool, str]:
        """Independent review of the current working tree. Returns (approve, feedback)."""
        out, rc = await self.harness_exec(environment, SNAPSHOT_CMD.format(out=PATCH))
        if rc != 0:
            self.event("review_skipped", review=n, error=out[-2000:])
            return True, ""
        diff, _ = await self.harness_exec(environment, f"cat {PATCH}")
        (self.logs_dir / f"review_{n}.patch").write_text(diff, encoding="utf-8")  # the candidate under review
        status, _ = await self.harness_exec(environment, "git status --short")
        if len(diff) > MAX_DIFF_CHARS:
            diff = diff[:MAX_DIFF_CHARS] + f"\n[... diff truncated, {len(diff)} characters in total ...]"
        role = f"review-{n}"
        task = (f"The engineer was given this task:\n\n<task>\n{instruction}\n</task>\n\n"
                f"Their candidate fix (git diff against the original commit, new files included):\n\n"
                f"<diff>\n{diff or '(empty diff)'}\n</diff>\n\n"
                f"git status --short:\n<status>\n{status.strip() or '(clean)'}\n</status>\n\n"
                f"Review it and call `verdict`.")
        messages = [{"role": "system", "content": REVIEWER_PROMPT}, {"role": "user", "content": task}]
        self.steps += [Step(step_id=len(self.steps) + 1, timestamp=now(), source="system",
                            message=REVIEWER_PROMPT, extra={"role": role}),
                       Step(step_id=len(self.steps) + 2, timestamp=now(), source="user",
                            message=task, extra={"role": role})]
        self.event("review_start", review=n, diff_chars=len(diff))

        def save():
            (self.logs_dir / f"review_{n}.json").write_text(
                json.dumps(messages, ensure_ascii=False, indent=1), encoding="utf-8")
            self.dump(self.solver_messages)

        try:
            reason, args, _ = await self.loop(role, messages, [BASH_TOOL, VERDICT_TOOL], "verdict",
                                              self.review_max_steps, environment, context, save)
        finally:
            await self.restore_if_changed(n, environment)
        if reason != "finished":
            self.event("review_end", review=n, reason=reason, approve=True)
            return True, ""
        approve = str(args.get("approve")).strip().lower() != "false"  # parsers may return "false"
        feedback = str(args.get("feedback") or "").strip()
        if not approve and not feedback:
            approve = True
        self.event("review_end", review=n, reason=reason, approve=approve, feedback=feedback[:4000])
        return approve, feedback

    async def restore_if_changed(self, n: int, environment: BaseEnvironment) -> None:
        """Put the working tree back to the saved candidate patch if the reviewer changed it."""
        snap = await asyncio.shield(self.harness_exec(
            environment, f"{SNAPSHOT_CMD.format(out=AFTER)} && cmp -s {PATCH} {AFTER}"))
        if snap[1] == 0:  # unchanged (a failed snapshot counts as changed)
            return
        out, rc = await asyncio.shield(self.harness_exec(environment, RESTORE_CMD))
        self.event("review_restore", review=n, rc=rc, output=out[-2000:])

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        messages = [{"role": "system", "content": SOLVER_PROMPT}, {"role": "user", "content": instruction}]
        self.solver_messages = messages
        self.steps = [Step(step_id=1, timestamp=now(), source="system", message=SOLVER_PROMPT,
                           extra={"role": "solver"}),
                      Step(step_id=2, timestamp=now(), source="user", message=instruction, extra={"role": "solver"})]
        self.event("start", tag=self.tag, model=self.served_model, sampling=self.sampling,
                   extra_body=self.extra_body, max_reviews=self.max_reviews)
        exit_reason, reviews, solver_calls = "step_limit", 0, 0
        try:
            while True:
                before = self.n_calls
                reason, _, call_id = await self.loop("solver", messages, [BASH_TOOL, SUBMIT_TOOL], "submit",
                                                     self.max_steps - solver_calls, environment, context,
                                                     lambda: self.dump(messages))
                solver_calls += self.n_calls - before
                if reason != "finished":
                    exit_reason = reason
                    break
                if reviews >= self.max_reviews:
                    messages.append({"role": "tool", "tool_call_id": call_id, "content": "Submitted."})
                    exit_reason = "submitted"
                    break
                reviews += 1
                approve, feedback = await self.review(reviews, instruction, environment, context)
                if approve:
                    messages.append({"role": "tool", "tool_call_id": call_id, "content": "Submitted."})
                    exit_reason = "submitted"
                    break
                feedback_text = FEEDBACK.format(feedback=feedback)
                messages.append({"role": "tool", "tool_call_id": call_id, "content": feedback_text})
                self.steps.append(Step(step_id=len(self.steps) + 1, timestamp=now(), source="user",
                                       message=feedback_text, extra={"role": "solver", "review": reviews}))
                self.dump(messages)
        except asyncio.CancelledError:  # Harbor's agent timeout
            exit_reason = "timeout"
            raise
        finally:
            self.event("end", reason=exit_reason, steps=len(self.steps), llm_calls=self.n_calls,
                       reviews=reviews, **self.totals)
            context.metadata = {**(context.metadata or {}), "exit_reason": exit_reason, "reviews": reviews}
            self.dump(messages, exit_reason)
