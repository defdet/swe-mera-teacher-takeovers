"""Minimal host-side agent: one bash command per turn, with full logging. Baseline for the harness.

    harbor run --path tasks --agent swemera_agents.basic:BasicAgent --model openai/<served-name> \
        --ak api_base=http://localhost:18011/v1 ...

Writes into the trial's agent/ dir (rewritten or appended after every step, so a timeout loses nothing):
  trajectory.json      Harbor ATIF trajectory
  messages.json        the exact conversation as last sent to the model
  events.jsonl         harness events: llm calls (latency, tokens), execs (rc, duration), errors, end reason
  outputs/step_NNN.txt full command output (the model sees a truncated copy); a step's later commands get
                       step_NNN_2.txt, ... (the exec event names the file)
Every LLM request carries "X-Swemera-Tag: <job>/<trial>/step-N" for the logging proxy (tools/llm_proxy.py).
"""

import asyncio
import datetime
import errno
import json
import re
import shlex
import time
import uuid

from openai import AsyncOpenAI, BadRequestError

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import (
    Agent, FinalMetrics, Metrics, Observation, ObservationResult, Step, ToolCall, Trajectory,
)
from harbor.utils.trajectory_utils import format_trajectory_json

SUBMIT_MARKER = "SWEMERA_SUBMIT"

SYSTEM_PROMPT = f"""You are an autonomous software engineer working in a Linux container.
The repository to fix is at /testbed.

On every turn, reply with brief reasoning followed by exactly ONE bash code block:

```bash
<command>
```

Each command runs in a fresh `bash -lc` in /testbed; only files persist between commands.
Long output is truncated. Never use interactive programs (vim, less, a python REPL, git commands that open a pager).
Edit files with sed, a python script, or a `cat <<'EOF'` heredoc.

When the fix is complete and verified, delete any scratch or reproduction files you created,
then reply with exactly this command:

```bash
echo {SUBMIT_MARKER}
```"""

FORMAT_ERROR = ("Your reply must contain exactly one ```bash code block. "
                f"To finish, reply with the command `echo {SUBMIT_MARKER}`.")

BASH_BLOCK_RE = re.compile(r"```bash\s*\n(.*?)```", re.DOTALL)


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def reasoning_fields(reasoning: str) -> dict:
    """Earlier thinking for an assistant message we send back. vLLM 0.31 ignores an input
    "reasoning_content" and maps "reasoning" to the template's message.reasoning_content; older
    vLLM passes "reasoning_content" through as is. Sending both renders it once on either
    (checked via /tokenize on v0.31.0)."""
    return {"reasoning": reasoning, "reasoning_content": reasoning}


class BasicAgent(BaseAgent):
    SUPPORTS_ATIF = True

    def __init__(self, *args, api_base="http://localhost:18011/v1", max_steps=500, cmd_timeout=300,
                 max_output_chars=20000, temperature=None, top_p=None, top_k=None, max_tokens=None,
                 preserve_thinking=None, reasoning_effort=None, **kwargs):
        """Sampling params left as None are not sent, so the server's defaults (the model's
        generation_config.json) apply; vLLM logs those at startup. preserve_thinking and
        reasoning_effort go to the chat template (Qwen3.5+ templates: preserve_thinking defaults
        to true = all earlier reasoning is re-rendered; reasoning_effort defaults to xhigh)."""
        super().__init__(*args, **kwargs)
        self.client = AsyncOpenAI(base_url=api_base, api_key=self._get_env("OPENAI_API_KEY") or "dummy",
                                  timeout=1800)
        self.max_steps = max_steps
        self.cmd_timeout = cmd_timeout
        self.exec_env = ""  # "env NAME=value ... " put before the model's commands (gated sets the CPU count)
        self.max_output_chars = max_output_chars
        self.sampling = {k: v for k, v in {"temperature": temperature, "top_p": top_p,
                                           "max_tokens": max_tokens}.items() if v is not None}
        self.extra_body = {"top_k": top_k} if top_k is not None else {}
        template_kwargs = {k: v for k, v in {"preserve_thinking": preserve_thinking,
                                             "reasoning_effort": reasoning_effort}.items() if v is not None}
        if template_kwargs:
            self.extra_body["chat_template_kwargs"] = template_kwargs
        self.served_model = (self.model_name or "local").split("/", 1)[-1]
        trial_dir = self.logs_dir.parent
        self.tag = f"{trial_dir.parent.name}/{trial_dir.name}"
        self.steps: list[Step] = []
        self.totals = {"prompt_tokens": 0, "completion_tokens": 0}

    @staticmethod
    def name() -> str:
        return "swemera-basic"

    def version(self) -> str:
        return "0.1"

    async def setup(self, environment: BaseEnvironment) -> None:
        (self.logs_dir / "outputs").mkdir(parents=True, exist_ok=True)

    # --- logging ---------------------------------------------------------------------------

    def event(self, kind: str, **fields) -> None:
        with (self.logs_dir / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": now(), "event": kind, **fields}, ensure_ascii=False) + "\n")

    def dump(self, messages: list[dict], exit_reason: str | None = None) -> None:
        (self.logs_dir / "messages.json").write_text(
            json.dumps(messages, ensure_ascii=False, indent=1), encoding="utf-8")
        trajectory = Trajectory(
            session_id=self.session_id,
            agent=Agent(name=self.name(), version=self.version(), model_name=self.model_name,
                        extra={"sampling": self.sampling, **self.extra_body}),
            steps=self.steps,
            final_metrics=FinalMetrics(total_prompt_tokens=self.totals["prompt_tokens"],
                                       total_completion_tokens=self.totals["completion_tokens"],
                                       total_steps=len(self.steps),
                                       extra={"exit_reason": exit_reason}),
        )
        (self.logs_dir / "trajectory.json").write_text(
            format_trajectory_json(trajectory.model_dump(mode="json", exclude_none=True)), encoding="utf-8")

    # --- loop ------------------------------------------------------------------------------

    async def run_command(self, environment: BaseEnvironment, command: str, step: int,
                          timeout: int | None = None) -> tuple[str, int | None]:
        timeout = timeout or self.cmd_timeout
        wrapped = f"timeout -k 5 {timeout} {self.exec_env}bash -lc {shlex.quote(command)}"
        started = time.monotonic()
        try:
            result = await environment.exec(wrapped, cwd="/testbed", timeout_sec=timeout + 30)
            output, rc = (result.stdout or "") + (result.stderr or ""), result.return_code
        except OSError as e:
            if e.errno != errno.E2BIG:
                raise
            output, rc = ("[harness] command was too large for the execution environment; "
                          "split it into smaller commands and try again."), None
        except RuntimeError as e:
            output, rc = f"[harness] command failed: {e}", None
        # several tool calls in one step (or a reviewer's step n) get step_NNN_2.txt, ... instead of overwriting
        path, k = self.logs_dir / "outputs" / f"step_{step:03d}.txt", 1
        while path.exists():
            k += 1
            path = self.logs_dir / "outputs" / f"step_{step:03d}_{k}.txt"
        path.write_text(output, encoding="utf-8")
        truncated = len(output) > self.max_output_chars
        self.event("exec", step=step, rc=rc, duration_s=round(time.monotonic() - started, 2),
                   output_chars=len(output), truncated=truncated, output_file=path.name)
        if rc == 124:
            output += f"\n[harness] command timed out after {timeout}s"
        if truncated:
            half = self.max_output_chars // 2
            output = (f"{output[:half]}\n[... {len(output) - 2 * half} characters truncated ...]\n"
                      f"{output[-half:]}")
        return f"exit code: {rc}\n{output}", rc

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": instruction}]
        self.steps = [Step(step_id=1, timestamp=now(), source="system", message=SYSTEM_PROMPT),
                      Step(step_id=2, timestamp=now(), source="user", message=instruction)]
        self.event("start", tag=self.tag, model=self.served_model, sampling=self.sampling)
        exit_reason = "step_limit"
        try:
            for step in range(1, self.max_steps + 1):
                started = time.monotonic()
                try:
                    response = await self.client.chat.completions.create(
                        model=self.served_model, messages=messages, **self.sampling,
                        extra_body=self.extra_body, extra_headers={"X-Swemera-Tag": f"{self.tag}/step-{step}"})
                except BadRequestError as e:  # typically the context window is full
                    self.event("llm_error", step=step, error=str(e)[:2000])
                    exit_reason = "context_overflow" if "context" in str(e).lower() else "llm_bad_request"
                    break
                choice, usage = response.choices[0], response.usage
                text = choice.message.content or ""
                # Thinking, split out by vLLM's --reasoning-parser. It is sent back with the assistant
                # message; the chat template decides whether to render it (preserve_thinking).
                extra = choice.message.model_extra or {}
                reasoning = extra.get("reasoning_content") or extra.get("reasoning")
                self.totals["prompt_tokens"] += usage.prompt_tokens
                self.totals["completion_tokens"] += usage.completion_tokens
                context.n_input_tokens = self.totals["prompt_tokens"]
                context.n_output_tokens = self.totals["completion_tokens"]
                self.event("llm_call", step=step, latency_s=round(time.monotonic() - started, 2),
                           prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens,
                           finish_reason=choice.finish_reason, reasoning_chars=len(reasoning or ""))
                assistant_message = {"role": "assistant", "content": text}
                if reasoning:
                    assistant_message.update(reasoning_fields(reasoning))
                messages.append(assistant_message)
                metrics = Metrics(prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens)

                blocks = BASH_BLOCK_RE.findall(text)
                if len(blocks) != 1:
                    self.event("format_error", step=step, n_blocks=len(blocks))
                    observation = FORMAT_ERROR
                    tool_calls = None
                elif SUBMIT_MARKER in blocks[0]:
                    self.steps.append(Step(step_id=len(self.steps) + 1, timestamp=now(), source="agent",
                                           model_name=self.served_model, message=text,
                                           reasoning_content=reasoning, metrics=metrics))
                    exit_reason = "submitted"
                    break
                else:
                    call_id = uuid.uuid4().hex[:12]
                    tool_calls = [ToolCall(tool_call_id=call_id, function_name="bash",
                                           arguments={"command": blocks[0]})]
                    observation, _ = await self.run_command(environment, blocks[0], step)

                messages.append({"role": "user", "content": observation})
                self.steps.append(Step(
                    step_id=len(self.steps) + 1, timestamp=now(), source="agent", model_name=self.served_model,
                    message=text, reasoning_content=reasoning, tool_calls=tool_calls, metrics=metrics,
                    observation=Observation(results=[ObservationResult(
                        source_call_id=tool_calls[0].tool_call_id if tool_calls else None, content=observation)])))
                self.dump(messages)
        except asyncio.CancelledError:  # Harbor's agent timeout
            exit_reason = "timeout"
            raise
        finally:
            self.event("end", reason=exit_reason, steps=len(self.steps), **self.totals)
            context.metadata = {**(context.metadata or {}), "exit_reason": exit_reason}
            self.dump(messages, exit_reason)
