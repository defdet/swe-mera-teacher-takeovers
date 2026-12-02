"""Copy a PEFT LoRA adapter with every lora_B tensor multiplied by a factor (config, dtype and key names unchanged).
A stronger test signal for trainer-vs-vLLM parity probes: a mis-scaled alpha/r or a gate/up swap becomes a large
per-token error instead of one hidden in the noise.

    scale_lora_b.py <adapter_dir_in> <adapter_dir_out> <factor>

Runs on the CPU; needs torch + safetensors (the vLLM image has them):
  docker run --rm --user $(id -u):$(id -g) -v $W:$W -e HOME=/tmp --entrypoint python3 swemera/vllm-openai:v0.31.0-tune \
      $W/grpo/scale_lora_b.py <in> <out> 10
"""
import json
import os
import shutil
import sys

from safetensors.torch import load_file, save_file

src, dst, factor = sys.argv[1], sys.argv[2], float(sys.argv[3])
os.makedirs(dst, exist_ok=True)
t = load_file(os.path.join(src, "adapter_model.safetensors"))
nb = 0
for k in t:
    if ".lora_B." in k:
        t[k] = (t[k].float() * factor).to(t[k].dtype)
        nb += 1
save_file(t, os.path.join(dst, "adapter_model.safetensors"), metadata={"format": "pt"})
shutil.copy(os.path.join(src, "adapter_config.json"), os.path.join(dst, "adapter_config.json"))
for f in os.listdir(dst):
    os.chmod(os.path.join(dst, f), 0o644)
print(f"{nb} lora_B tensors x {factor} of {len(t)} -> {dst}", json.dumps({k: str(v.dtype) for k, v in list(t.items())[:2]}))
