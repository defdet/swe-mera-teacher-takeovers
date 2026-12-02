"""Merge an explicitly selected DPO adapter into the dense-MLP merged SFT base.

CPU trainer image only. Both source manifest and adapter weights/config are
pinned by caller-provided SHA256. A manifest is written last; its absence marks
an incomplete output. This does not start training or select a checkpoint.
"""
import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--base-manifest-sha256', required=True)
    p.add_argument('--adapter', type=Path, required=True)
    p.add_argument('--adapter-sha256', required=True)
    p.add_argument('--adapter-config-sha256', required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--preflight', action='store_true', help='check one real layer without producing a model')
    a = p.parse_args()
    if not a.preflight and a.out is None:
        p.error('--out is required for a merge')
    base, adapter = a.base.resolve(), a.adapter.resolve()
    out = a.out.resolve() if a.out else None
    bm, af, acf = base / 'merge_manifest.json', adapter / 'adapter_model.safetensors', adapter / 'adapter_config.json'
    for file, expected in ((bm, a.base_manifest_sha256), (af, a.adapter_sha256), (acf, a.adapter_config_sha256)):
        if sha(file) != expected.lower():
            raise ValueError(f'hash mismatch: {file}')
    manifest = json.loads(bm.read_text(encoding='utf-8'))
    files = manifest['files']
    if not isinstance(files, dict) or not files or 'config.json' not in files or 'model.safetensors.index.json' not in files:
        raise ValueError('base manifest is incomplete')
    for name, expected in files.items():
        if name == 'merge_manifest.json':
            raise ValueError('base manifest cannot hash itself')
        if Path(name).name != name or not (base / name).is_file() or (not a.preflight and sha(base / name) != expected):
            raise ValueError(f'base file missing or changed: {name}')
    cfg = json.loads((base / 'config.json').read_text(encoding='utf-8'))
    index = json.loads((base / 'model.safetensors.index.json').read_text(encoding='utf-8'))
    ac = json.loads(acf.read_text(encoding='utf-8'))
    if (ac.get('peft_type') != 'LORA' or ac.get('bias') != 'none' or ac.get('use_dora') or ac.get('use_rslora')
            or ac.get('fan_in_fan_out') or ac.get('modules_to_save') or ac.get('rank_pattern') or ac.get('alpha_pattern')
            or set(ac.get('target_modules') or []) != {'gate_proj', 'up_proj', 'down_proj'}):
        raise ValueError('unsupported adapter configuration')
    if Path(ac.get('base_model_name_or_path', '')).resolve() != base:
        raise ValueError('adapter config is not pinned to the selected merged SFT base')
    r, alpha = int(ac['r']), float(ac['lora_alpha'])
    if r <= 0 or not math.isfinite(alpha):
        raise ValueError('invalid LoRA scale')
    n = int(cfg['text_config']['num_hidden_layers'])
    modules = [f'model.language_model.layers.{i}.mlp.{name}' for i in range(n)
               for name in ('gate_proj', 'up_proj', 'down_proj')]
    skips = set(cfg['quantization_config']['modules_to_not_convert'])
    weights = index['weight_map']
    for mod in modules:
        if mod not in skips or mod + '.weight' not in weights or mod + '.weight_scale_inv' in weights:
            raise ValueError(f'base is not dense MLP: {mod}')
        if weights[mod + '.weight'] not in files:
            raise ValueError(f'base shard is absent from manifest: {mod}')
    expected_keys = {f'base_model.model.{mod}.lora_{ab}.weight' for mod in modules for ab in ('A', 'B')}
    lora = safe_open(af, framework='pt', device='cpu')
    if set(lora.keys()) != expected_keys:
        raise ValueError('adapter tensor keys do not match all and only the expected MLPs')
    if a.preflight:
        mod = modules[0]
        shard = base / weights[mod + '.weight']
        if sha(shard) != files[shard.name]:
            raise ValueError('preflight layer shard hash differs from base manifest')
        with safe_open(shard, framework='pt', device='cpu') as f:
            weight = f.get_tensor(mod + '.weight')
        A = lora.get_tensor('base_model.model.' + mod + '.lora_A.weight').float()
        B = lora.get_tensor('base_model.model.' + mod + '.lora_B.weight').float()
        if weight.dtype != torch.float16 or A.shape != (r, weight.shape[1]) or B.shape != (weight.shape[0], r):
            raise ValueError('preflight shape/dtype mismatch')
        merged = (weight[:1].float() + (alpha / r) * (B[:1] @ A)).half()
        if not torch.isfinite(merged).all():
            raise ValueError('preflight produced nonfinite values')
        print(json.dumps({'preflight': True, 'base_manifest_sha256': sha(bm), 'adapter_sha256': sha(af),
                          'module': mod, 'shape': list(weight.shape), 'r': r, 'alpha': alpha}))
        return
    out.mkdir(parents=True, exist_ok=False)
    by_shard = {}
    for mod in modules:
        by_shard.setdefault(weights[mod + '.weight'], []).append(mod)
    for name in sorted(files):
        src, dst = base / name, out / name
        if name not in by_shard:
            shutil.copyfile(src, dst)
            continue
        with safe_open(src, framework='pt', device='cpu') as f:
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        for mod in by_shard[name]:
            key = mod + '.weight'
            weight = tensors[key]
            A = lora.get_tensor('base_model.model.' + mod + '.lora_A.weight').float()
            B = lora.get_tensor('base_model.model.' + mod + '.lora_B.weight').float()
            if weight.dtype != torch.float16 or weight.ndim != 2 or A.shape != (r, weight.shape[1]) or B.shape != (weight.shape[0], r):
                raise ValueError(f'wrong dtype or shape for {mod}')
            if not torch.isfinite(A).all() or not torch.isfinite(B).all():
                raise ValueError(f'nonfinite adapter values: {mod}')
            merged = (weight.float() + (alpha / r) * (B @ A)).half().contiguous()
            if not torch.isfinite(merged).all():
                raise ValueError(f'nonfinite merged weight: {mod}')
            tensors[key] = merged
        save_file(tensors, dst, metadata={'format': 'pt'})
        print(f'merged {name}', flush=True)
    out_files = {path.name: sha(path) for path in sorted(out.iterdir()) if path.is_file()}
    result = {'base': str(base), 'base_manifest_sha256': sha(bm), 'adapter': str(adapter),
              'adapter_sha256': sha(af), 'adapter_config_sha256': sha(acf), 'rank': r, 'alpha': alpha,
              'method': 'dense fp16 SFT base plus fp32 (alpha/r)*B@A, rounded to fp16; other weights unchanged',
              'files': out_files}
    (out / 'merge_manifest.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print('complete', flush=True)


if __name__ == '__main__':
    main()
