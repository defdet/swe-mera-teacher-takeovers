"""PEFT LoRA adapter I/O for the trainer's {layer: {module: [A, B]}} params (A [r, in], B [out, r], fp32).

Key format = what HF PEFT writes for Qwen3_5ForConditionalGeneration and what vLLM 0.31 loads (grpo/make_lora.py writes
the same layout):
    base_model.model.model.language_model.layers.<i>.<mlp|self_attn>.<module>.lora_<A|B>.weight
vLLM's PEFTHelper reads r, lora_alpha, target_modules (scaling = lora_alpha / r; bias must be "none"; no DoRA, no
modules_to_save). MLP gate/up are packed into gate_up_proj by vLLM; that is transparent here.
"""
import json
import os
import re

import torch
from safetensors.torch import load_file, save_file

MLP = ("gate_proj", "up_proj", "down_proj")
PFX = "base_model.model.model.language_model.layers."
KEY = re.compile(r"^base_model\.model\.model\.language_model\.layers\.(\d+)\.(mlp|self_attn|linear_attn)\.(\w+_proj)\.lora_([AB])\.weight$")
BASE_MODEL = "Qwen/Qwen3.8-27B-FP8"


def save_adapter(params, out_dir, r, alpha, dtype=torch.float32, extra=None, base_model=BASE_MODEL):
    os.makedirs(out_dir, exist_ok=True)
    sd, targets = {}, set()
    for i, d in sorted(params.items()):
        for n, (A, B) in sorted(d.items()):
            blk = "mlp" if n in MLP else "self_attn"
            sd[f"{PFX}{i}.{blk}.{n}.lora_A.weight"] = A.detach().to("cpu", dtype).contiguous()
            sd[f"{PFX}{i}.{blk}.{n}.lora_B.weight"] = B.detach().to("cpu", dtype).contiguous()
            targets.add(n)
    tmp = os.path.join(out_dir, ".adapter_model.safetensors.tmp")
    save_file(sd, tmp, metadata={"format": "pt"})
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_model,
           "r": r, "lora_alpha": alpha, "lora_dropout": 0.0, "target_modules": sorted(targets), "bias": "none",
           "fan_in_fan_out": False, "use_rslora": False, "use_dora": False, "modules_to_save": None,
           "init_lora_weights": True, "inference_mode": True}
    with open(os.path.join(out_dir, ".adapter_config.json.tmp"), "w") as f:
        json.dump(cfg, f, indent=1)
    os.replace(tmp, os.path.join(out_dir, "adapter_model.safetensors"))           # atomic for concurrent readers
    os.replace(os.path.join(out_dir, ".adapter_config.json.tmp"), os.path.join(out_dir, "adapter_config.json"))
    if extra:
        with open(os.path.join(out_dir, "trainer_state.json"), "w") as f:
            json.dump(extra, f, indent=1)
    return len(sd)


def load_adapter(in_dir):
    """-> (params {layer: {module: [A fp32, B fp32]}}, r, alpha)."""
    cfg = json.load(open(os.path.join(in_dir, "adapter_config.json")))
    sd = load_file(os.path.join(in_dir, "adapter_model.safetensors"))
    params = {}
    for k, v in sd.items():
        m = KEY.match(k)
        assert m, f"unexpected adapter key {k}"
        i, _, n, ab = int(m.group(1)), m.group(2), m.group(3), m.group(4)
        params.setdefault(i, {}).setdefault(n, [None, None])[0 if ab == "A" else 1] = v.float()
    return params, cfg["r"], cfg["lora_alpha"]
