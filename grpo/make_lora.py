"""Write a synthetic PEFT LoRA adapter for Qwen3.8-27B (zero-B or random-B), MLP-only by default, in the layout HF PEFT
produces on Qwen3_5ForConditionalGeneration and vLLM 0.31 loads:

    base_model.model.model.language_model.layers.<i>.mlp.{gate,up,down}_proj.lora_{A,B}.weight

Shapes come from the model's config.json (text_config: hidden_size, intermediate_size, num_hidden_layers), so no
weights are read. A is PEFT's default init (Kaiming uniform, a=sqrt(5)); B is zero (the adapter is the identity) or
N(0, b_std). scaling = alpha / r; the RL recipe uses r=32, alpha=32 (scaling 1; changed from r=16, alpha=32 on 2026-10-31), so the default alpha is the rank.

    python3 make_lora.py OUT --model <dir with config.json> --rank 32 [--alpha 32] [--init zero|random]
                         [--b-std 0.01] [--seed 0] [--dtype bfloat16] [--targets gate_proj,up_proj,down_proj]

Runs in any container with torch + safetensors (the vLLM image works on CPU):
    docker run --rm --entrypoint python3 -v $W:$W <vllm image> $W/grpo/make_lora.py ...
"""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file


def text_config(model_dir: Path) -> dict:
    cfg = json.loads((model_dir / "config.json").read_text())
    return cfg.get("text_config", cfg)


def module_shapes(tc: dict, targets: list[str]) -> dict[str, tuple[int, int]]:
    """{target: (out_features, in_features)} of the MLP projections."""
    h, i = tc["hidden_size"], tc["intermediate_size"]
    shapes = {"gate_proj": (i, h), "up_proj": (i, h), "down_proj": (h, i)}
    unknown = [t for t in targets if t not in shapes]
    if unknown:
        raise SystemExit(f"unsupported targets {unknown}: only {sorted(shapes)} (MLP-only adapters)")
    return {t: shapes[t] for t in targets}


def build(tc: dict, rank: int, init: str, b_std: float, seed: int, dtype, targets: list[str]) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    sd: dict[str, torch.Tensor] = {}
    shapes = module_shapes(tc, targets)
    for layer in range(tc["num_hidden_layers"]):
        for target, (out_f, in_f) in shapes.items():
            pre = f"base_model.model.model.language_model.layers.{layer}.mlp.{target}"
            A = torch.empty(rank, in_f)
            torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5), generator=g)
            B = torch.zeros(out_f, rank) if init == "zero" else torch.randn(out_f, rank, generator=g) * b_std
            sd[f"{pre}.lora_A.weight"] = A.to(dtype).contiguous()
            sd[f"{pre}.lora_B.weight"] = B.to(dtype).contiguous()
    return sd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", type=Path, required=True, help="model dir with config.json")
    ap.add_argument("--base-model-name", default="Qwen/Qwen3.8-27B-FP8")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=None, help="default = rank")
    ap.add_argument("--targets", default="gate_proj,up_proj,down_proj")
    ap.add_argument("--init", choices=["zero", "random"], default="zero")
    ap.add_argument("--b-std", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()
    targets = a.targets.split(",")
    tc = text_config(a.model)
    sd = build(tc, a.rank, a.init, a.b_std, a.seed, getattr(torch, a.dtype), targets)
    a.out.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(a.out / "adapter_model.safetensors"), metadata={"format": "pt"})
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": a.base_model_name,
           "r": a.rank, "lora_alpha": a.alpha if a.alpha is not None else a.rank, "lora_dropout": 0.0,
           "target_modules": targets, "bias": "none", "fan_in_fan_out": False, "use_rslora": False,
           "modules_to_save": None, "init_lora_weights": True, "inference_mode": True}
    (a.out / "adapter_config.json").write_text(json.dumps(cfg, indent=1))
    n = sum(t.numel() for t in sd.values())
    print(f"{a.out}: {len(sd) // 2} modules over {tc['num_hidden_layers']} layers, {n / 1e6:.1f}M params, "
          f"{(a.out / 'adapter_model.safetensors').stat().st_size / 1e6:.0f} MB, rank {a.rank}, "
          f"alpha {cfg['lora_alpha']}, init={a.init}")


if __name__ == "__main__":
    main()
