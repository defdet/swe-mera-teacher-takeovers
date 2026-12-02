"""Export the selected block-FP8 base plus MLP LoRA as a mixed FP8/FP16 model.

Run in the trainer image on CPU; output must not exist. Manifest is written last.
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--adapter', type=Path, required=True)
    p.add_argument('--adapter-sha256', default='9091d53940a68c6d4f3c7e716126f1fad5ac5e8ede2a0e7068de633cc449b2cb')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    af = a.adapter / 'adapter_model.safetensors'
    digest = sha(af)
    if digest != a.adapter_sha256:
        raise ValueError('unexpected adapter SHA256 ' + digest)
    ac = json.loads((a.adapter / 'adapter_config.json').read_text())
    assert ac['r'] == 32 and ac['lora_alpha'] == 32 and not ac['use_dora']
    a.out.mkdir(parents=True, exist_ok=False)
    config = json.loads((a.base / 'config.json').read_text())
    skip = config['quantization_config']['modules_to_not_convert']
    index = json.loads((a.base / 'model.safetensors.index.json').read_text())
    weights = index['weight_map']
    lora = safe_open(af, framework='pt', device='cpu')
    added_bytes = 0
    for src in sorted(a.base.iterdir()):
        if src.name in ('config.json', 'model.safetensors.index.json'):
            continue
        if not src.name.startswith('layers-') or src.suffix != '.safetensors':
            if src.is_file():
                shutil.copyfile(src, a.out / src.name)
            continue
        with safe_open(src, framework='pt', device='cpu') as f:
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        i = int(src.stem.split('-')[1])
        for name in ('gate_proj', 'up_proj', 'down_proj'):
            module = f'model.language_model.layers.{i}.mlp.{name}'
            key = module + '.weight'
            q = tensors[key]
            scale = tensors.pop(module + '.weight_scale_inv')
            assert q.dtype == torch.float8_e4m3fn and q.ndim == 2
            o, n = q.shape
            dense = (q.float().reshape(o // 128, 128, n // 128, 128) * scale.float()[:, None, :, None]).reshape(o, n).half()
            prefix = 'base_model.model.' + module
            A = lora.get_tensor(prefix + '.lora_A.weight').float()
            B = lora.get_tensor(prefix + '.lora_B.weight').float()
            tensors[key] = (dense.float() + B @ A).half().contiguous()
            added_bytes += q.numel() - scale.numel() * scale.element_size()
            del weights[module + '.weight_scale_inv']
            skip.append(module)
        save_file(tensors, a.out / src.name, metadata={'format': 'pt'})
        print(f'merged layer {i}', flush=True)
    if 'total_size' in index.get('metadata', {}):
        index['metadata']['total_size'] += added_bytes
    (a.out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    (a.out / 'model.safetensors.index.json').write_text(json.dumps(index, indent=2) + '\n')
    files = {p.name: sha(p) for p in sorted(a.out.iterdir()) if p.is_file()}
    manifest = dict(base=str(a.base), base_config_sha256=sha(a.base / 'config.json'), adapter=str(a.adapter), adapter_sha256=digest,
                    method='FP8 dequantize and round to fp16, add fp32 B@A, round to fp16; other weights unchanged', files=files)
    (a.out / 'merge_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('complete', flush=True)


if __name__ == '__main__':
    main()
