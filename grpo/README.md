# Adapter training

`python grpo/grpo_step.py --help` describes the local adapter trainer. Select `--loss-mode sft`, `dpo`, or the GRPO modes as appropriate. Supply a step directory containing locally prepared records and rewards, and a compatible model checkpoint. The trainer uses one process with local GPU threads. Synthetic CPU tests exercise its optimizer and loss plumbing. It requires PyTorch, Transformers, safetensors and architecture-specific dependencies; no weights or training data are included. Set `PYTHONPATH=grpo` when invoking SFT scripts that import its modules.

Run the synthetic CPU trainer test separately from the GPU and checkpoint diagnostics.

~~~bash
PYTHONPATH=grpo python -m pytest grpo/tests/test_sft.py
~~~

Scripts under `grpo/tests` that instantiate the full model need `Q38_MODEL_DIR` and the CUDA runtime. Some are standalone diagnostics and take positional arguments. Run them directly as described in their module docstrings.
