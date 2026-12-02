"""Experimental LoRA attachment to a *restored* ModelOpt terminal model.

The original quantized linear is called unchanged, including both input and
weight quantizers. This module is not a production trainer: export parity,
GDN backward and memory/long-context tests are still required.
"""
import math

import torch
from torch import nn

TARGETS = ("gate_proj", "up_proj", "down_proj")


class MixedLoraLinear(nn.Module):
    def __init__(self, base, rank=32, alpha=32):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("Expected a ModelOpt Linear")
        for name in ("input_quantizer", "weight_quantizer"):
            q = getattr(base, name, None)
            if q is None or not q.is_enabled or getattr(q, "_amax", None) is None:
                raise ValueError("Missing calibrated quantizer: " + name)
        if base.weight.device.type == "meta" or getattr(base, "_hf_hook", None) is not None:
            raise ValueError("Offloaded/meta target is not supported by this experimental path")
        self.base = base
        self.scale = float(alpha) / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        # LoRA is added in parallel to the *unmodified* ModelOpt base, with the
        # original input, as in PEFT. Do not quantize the LoRA branch.
        base = self.base(x)
        update = (x @ self.lora_A.to(x.dtype).t()) @ self.lora_B.to(x.dtype).t()
        return base + update * self.scale


def attach(model, rank=32, alpha=32):
    """Freeze the restored base and attach fresh MLP-only adapters, all layers.

    Validate all targets before changing the model. The caller owns optimizer,
    checkpointing, model placement and the terminal/export parity checks.
    """
    if rank != 32 or alpha != 32:
        raise ValueError("DAgger requires rank 32 and alpha 32")
    layers = model.model.language_model.layers
    if not layers:
        raise ValueError("No decoder layers")
    # Construct before mutating the model, so a failed validation cannot leave
    # a partly adapted model. No HF offload hooks until backward is audited.
    wrappers = []
    for layer in layers:
        for target in TARGETS:
            wrappers.append((layer.mlp, target, MixedLoraLinear(getattr(layer.mlp, target), rank, alpha)))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parent, target, wrapper in wrappers:
        setattr(parent, target, wrapper)
    return [p for _, _, wrapper in wrappers for p in (wrapper.lora_A, wrapper.lora_B)]
