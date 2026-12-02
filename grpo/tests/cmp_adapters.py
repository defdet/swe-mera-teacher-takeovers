"""Diagnostic: relative differences between the adapters of two step dirs (and their train_log step metrics).
    cmp_adapters.py STEP_A STEP_B"""
import json
import sys
import torch
from safetensors.torch import load_file

a = load_file(sys.argv[1] + "/adapter_out/adapter_model.safetensors")
b = load_file(sys.argv[2] + "/adapter_out/adapter_model.safetensors")
assert a.keys() == b.keys()
worst = {}
for k in a:
    x, y = a[k].double(), b[k].double()
    kind = "lora_B" if "lora_B" in k else "lora_A"
    r = ((x - y).norm() / y.norm().clamp_min(1e-30)).item()
    worst.setdefault(kind, []).append(r)
for kind, v in worst.items():
    v = torch.tensor(v)
    print(f"{kind}: n={len(v)} rel diff max {v.max():.2e} median {v.median():.2e}")
la = json.load(open(sys.argv[1] + "/train_log.json"))
lb = json.load(open(sys.argv[2] + "/train_log.json"))
for ha, hb in zip(la["history"], lb["history"]):
    print("step", ha["step"], {k: (round(ha[k], 6), round(hb[k], 6)) for k in ("loss", "grad_norm", "entropy", "clip_frac")})
