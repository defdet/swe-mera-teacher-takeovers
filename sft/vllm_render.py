"""CPU-only use of vLLM 0.31's own request preprocessing and output parsing (no weights, no GPU).

`Renderer.render_chat(request_dict)` runs what the OpenAI server runs before a chat request reaches the engine:
ChatCompletionRequest validation, chat message parsing (incl. the JSON -> mapping conversion of tool_call arguments),
the model's chat template, tokenization. It builds the very same objects `vllm launch render` builds
(`init_render_app_state`) and calls `OnlineRenderer.render_chat`, the code `OpenAIServingChat.render_chat_request`
delegates to. Serving flags mirror the submission: --reasoning-parser qwen3 --enable-auto-tool-choice
--tool-call-parser qwen3_coder, the model's own chat template, no chat_template_kwargs.

`Renderer.parse(text, request_dict)` is the server's non-streaming output path (`Parser.parse`, the same class
`OpenAIServingChat._make_parser` builds), `Renderer.encode(text)` the tokenization the renderer applies to a rendered
prompt (no special tokens added on top of the template's).

Two environment facts (this module sets them before importing vLLM):
* the container has no GPU, so vLLM cannot infer a device: VLLM_TARGET_DEVICE=cpu (the CPU platform is only used for
  config construction here);
* a rendered conversation may be longer than the model's 262144 positions (we measure, not serve): the renderer is built with
  a much larger --max-model-len and VLLM_ALLOW_LONG_MAX_MODEL_LEN so that vLLM's own length check never fires; the
  caller applies the real 262144 limit.
"""
from __future__ import annotations

import asyncio
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")
os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")

MODEL_DIR = os.environ.get("SFT_MODEL_DIR", "./model")
SERVED = "qwen"


class RenderError(RuntimeError):
    """vLLM refused the request (what the server would answer with an HTTP error)."""


class Renderer:
    def __init__(self, model_dir: str = MODEL_DIR, max_model_len: int = 4_194_304):
        from starlette.datastructures import State
        from vllm import AsyncEngineArgs
        from vllm.config import VllmConfig
        from vllm.entrypoints.launchers.cli_args import make_arg_parser
        from vllm.entrypoints.launchers.render.app_state import init_render_app_state
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        parser = make_arg_parser(FlexibleArgumentParser())
        args = parser.parse_args([
            "--model", model_dir, "--served-model-name", SERVED, "--max-model-len", str(max_model_len),
            "--reasoning-parser", "qwen3", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"])
        engine_args = AsyncEngineArgs.from_cli_args(args)
        self.model_config = engine_args.create_model_config()
        self.model_config.quantization = None  # exactly what `vllm launch render` does
        vllm_config = VllmConfig(model_config=self.model_config, logging_config=engine_args.create_logging_config())
        self.loop = asyncio.new_event_loop()
        self.state = State()
        self.loop.run_until_complete(init_render_app_state(vllm_config, self.state, args))
        self.online = self.state.online_renderer
        self.tokenizer = self.online.renderer.tokenizer
        self.args = args
        self.parser_cls = self.online.parser  # the Parser class the server's chat handler builds (ParserManager.get_parser(...))
        assert self.parser_cls is not None and self.parser_cls.tool_parser_cls is not None             and self.parser_cls.reasoning_parser_cls is not None, "qwen3 / qwen3_coder parsers not wired"

    @staticmethod
    def _request(request: dict):
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        return ChatCompletionRequest.model_validate({**request, "model": SERVED})

    def render_chat(self, request: dict) -> tuple[list[int], str]:
        """(prompt token ids, rendered prompt text) of a chat-completions request body, as the server computes them."""
        out = self.loop.run_until_complete(self.online.render_chat(self._request(request)))
        if not isinstance(out, tuple):
            raise RenderError(f"vLLM render error: {str(out)[:500]}")
        engine_input = out[1][0]
        return list(engine_input["prompt_token_ids"]), engine_input["prompt"]

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def parse(self, text: str, request: dict, token_ids=()):
        """The server's non-streaming parse of a completion text (generated text without the stop token):
        -> (reasoning, content, [FunctionCall(name, arguments JSON string)])."""
        req = self._request(request)
        kwargs = (req.build_chat_params(self.online.chat_template, self.online.chat_template_content_format)
                  .with_defaults(self.online.default_chat_template_kwargs).chat_template_kwargs)  # _effective_chat_template_kwargs
        p = self.parser_cls(self.tokenizer, req.tools, chat_template_kwargs=kwargs, model_config=self.model_config)
        req = p.adjust_request(req)  # the server's request object went through this in the render step
        return p.parse(text, req, enable_auto_tools=self.args.enable_auto_tool_choice, model_output_token_ids=list(token_ids))
