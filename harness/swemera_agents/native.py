"""Host-side agent using the model's native tool calling (OpenAI tools API), with full logging.

    harbor run --path tasks --agent swemera_agents.native:NativeToolAgent --model openai/<served-name> \
        --ak api_base=http://localhost:<proxy-port>/v1 ...

The vLLM server needs --enable-auto-tool-choice and the model's --tool-call-parser
(qwen3_coder for Qwen3.5+), plus --reasoning-parser for thinking models. Tools: bash(command),
submit(). Tool results go back as role "tool" messages; each assistant message carries its
reasoning_content so the chat template can re-render it (Qwen: preserve_thinking).
Logs are the same as BasicAgent's (trajectory.json, messages.json, events.jsonl, outputs/).
"""

import asyncio
import json
import time

from openai import BadRequestError

from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import Metrics, Observation, ObservationResult, Step, ToolCall

from swemera_agents.basic import BasicAgent, now, reasoning_fields

SYSTEM_PROMPT = """You are an autonomous software engineer working in a Linux container.
The repository to fix is at /testbed.

Use the `bash` tool to explore, edit and test. Each call runs in a fresh `bash -lc` in /testbed;
only files persist between calls. Long output is truncated. Never use interactive programs
(vim, less, a python REPL, git commands that open a pager). Edit files with sed, a python script,
or a `cat <<'EOF'` heredoc.

When the fix is complete and verified, delete any scratch or reproduction files you created,
then call the `submit` tool."""

TOOLS = [
    {"type": "function", "function": {
        "name": "bash",
        "description": "Run a bash command in /testbed and return its exit code and output.",
        "parameters": {"type": "object",
                       "properties": {"command": {"type": "string", "description": "The bash command to run."}},
                       "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "submit",
        "description": "Finish the task. Call this only when the fix is complete and verified.",
        "parameters": {"type": "object", "properties": {}}}},
]

NO_TOOL_CALL = "Continue by calling a tool: `bash` to run a command, or `submit` when the task is done."


class NativeToolAgent(BasicAgent):

    @staticmethod
    def name() -> str:
        return "swemera-native"

    def version(self) -> str:
        return "0.1"

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": instruction}]
        self.steps = [Step(step_id=1, timestamp=now(), source="system", message=SYSTEM_PROMPT),
                      Step(step_id=2, timestamp=now(), source="user", message=instruction)]
        self.event("start", tag=self.tag, model=self.served_model, sampling=self.sampling, extra_body=self.extra_body)
        exit_reason = "step_limit"
        try:
            for step in range(1, self.max_steps + 1):
                started = time.monotonic()
                try:
                    response = await self.client.chat.completions.create(
                        model=self.served_model, messages=messages, tools=TOOLS, tool_choice="auto",
                        **self.sampling, extra_body=self.extra_body,
                        extra_headers={"X-Swemera-Tag": f"{self.tag}/step-{step}"})
                except BadRequestError as e:  # typically the context window is full
                    self.event("llm_error", step=step, error=str(e)[:2000])
                    exit_reason = "context_overflow" if "context" in str(e).lower() else "llm_bad_request"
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

                if not calls:
                    self.event("no_tool_call", step=step)
                    messages.append({"role": "user", "content": NO_TOOL_CALL})
                    self.steps.append(Step(
                        step_id=len(self.steps) + 1, timestamp=now(), source="agent", model_name=self.served_model,
                        message=text, reasoning_content=reasoning, metrics=metrics,
                        observation=Observation(results=[ObservationResult(content=NO_TOOL_CALL)])))
                    self.dump(messages)
                    continue

                tool_calls, results, submitted = [], [], False
                for call in calls:
                    try:
                        args = json.loads(call.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {"_unparsed": call.function.arguments}
                    tool_calls.append(ToolCall(tool_call_id=call.id, function_name=call.function.name, arguments=args))
                    if call.function.name == "submit":
                        submitted = True
                        output = "Submitted."
                    elif call.function.name == "bash" and isinstance(args.get("command"), str):
                        output, _ = await self.run_command(environment, args["command"], step)
                    else:
                        self.event("bad_tool_call", step=step, name=call.function.name, arguments=call.function.arguments)
                        output = f"Invalid tool call: {call.function.name}({call.function.arguments}). " \
                                 "Available tools: bash(command), submit()."
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
                    results.append(ObservationResult(source_call_id=call.id, content=output))
                    if submitted:
                        break

                self.steps.append(Step(
                    step_id=len(self.steps) + 1, timestamp=now(), source="agent", model_name=self.served_model,
                    message=text, reasoning_content=reasoning, tool_calls=tool_calls, metrics=metrics,
                    observation=Observation(results=results)))
                self.dump(messages)
                if submitted:
                    exit_reason = "submitted"
                    break
        except asyncio.CancelledError:  # Harbor's agent timeout
            exit_reason = "timeout"
            raise
        finally:
            self.event("end", reason=exit_reason, steps=len(self.steps), **self.totals)
            context.metadata = {**(context.metadata or {}), "exit_reason": exit_reason}
            self.dump(messages, exit_reason)
