"""Streaming derivative of the existing merged checkpoint; never merges adapters."""
import argparse, gc, hashlib, json, os, re, shutil
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''): h.update(b)
    return h.hexdigest()


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.new')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    os.replace(tmp, path)


def prepare(source, out):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    source, out = Path(source).resolve(), Path(out).resolve()
    manifest = json.loads((source / 'merge_manifest.json').read_text())
    if manifest.get('adapter_sha256') != '9091d53940a68c6d4f3c7e716126f1fad5ac5e8ede2a0e7068de633cc449b2cb':
        raise ValueError('Unrecognized selected adapter')
    source_hashes = {p.name: sha(p) for p in sorted(source.iterdir()) if p.is_file()}
    for name, digest in manifest['files'].items():
        if source_hashes.get(name) != digest: raise ValueError('Source hash mismatch: ' + name)
    inputs = {'source': str(source), 'source_files': source_hashes, 'converter_sha256': sha(Path(__file__))}
    if out.exists():
        if not (out / 'preparation-state.json').exists(): raise ValueError('Existing output has no resumable state')
        state = json.loads((out / 'preparation-state.json').read_text())
        if state['inputs'] != inputs: raise ValueError('Preparation inputs changed')
        if (out / 'preparation-manifest.json').exists(): raise ValueError('Completed output already exists')
    else:
        out.mkdir(parents=True)
        state = {'inputs': inputs, 'tensors': {}}
        atomic_json(out / 'preparation-state.json', state)
    mapping = json.loads((source / 'model.safetensors.index.json').read_text())['weight_map']
    scales = {k for k in mapping if k.endswith('.weight_scale_inv')}
    total = 0
    for i, key in enumerate(sorted(set(mapping) - scales)):
        filename = f'tensor-{i:05d}.safetensors'
        old = state['tensors'].get(key)
        if old:
            if sha(out / old['file']) != old['sha256']: raise ValueError('Output shard changed: ' + key)
            total += old['bytes']; continue
        with safe_open(source / mapping[key], framework='pt', device='cpu') as f:
            tensor = f.get_tensor(key)
            original_dtype = str(tensor.dtype)
            if tensor.dtype == torch.float8_e4m3fn:
                skey = key.removesuffix('.weight') + '.weight_scale_inv'
                if skey not in scales: raise ValueError('Missing block scale: ' + key)
                with safe_open(source / mapping[skey], framework='pt', device='cpu') as sf: scale = sf.get_tensor(skey)
                o, n = tensor.shape
                if o % 128 or n % 128 or list(scale.shape) != [o // 128, n // 128]: raise ValueError('Unexpected block layout')
                # Row blocks bound the float32 intermediate, including the full lm_head.
                dense = torch.empty((o, n), dtype=torch.float16)
                for row in range(0, o, 128):
                    dense[row:row+128] = (tensor[row:row+128].float().reshape(128,n//128,128) * scale[row//128][None,:,None].float()).reshape(128,n).half()
                tensor = dense; del scale, dense
            elif tensor.is_floating_point() and tensor.dtype != torch.float16:
                tensor = tensor.half()
            merged_mlp = bool(re.fullmatch(r'model\.language_model\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)\.weight', key))
            if merged_mlp and original_dtype != 'torch.float16': raise ValueError('MLP was not already merged FP16: ' + key)
            tmp = out / (filename + '.new')
            save_file({key: tensor.contiguous()}, tmp, metadata={'format':'pt'})
            os.replace(tmp, out / filename)
            if merged_mlp:
                with safe_open(out / filename, framework='pt', device='cpu') as check:
                    if not torch.equal(check.get_tensor(key), tensor): raise ValueError('MLP preservation failed')
            row = {'file':filename, 'sha256':sha(out/filename), 'bytes':tensor.numel()*tensor.element_size(), 'source_dtype':original_dtype, 'dtype':str(tensor.dtype), 'shape':list(tensor.shape)}
        del tensor; gc.collect()
        total += row['bytes']; state['tensors'][key] = row
        atomic_json(out / 'preparation-state.json', state)
        print(key, flush=True)
    config = json.loads((source / 'config.json').read_text())
    def clean(c):
        if isinstance(c, dict):
            c.pop('quantization_config', None)
            if 'dtype' in c: c['dtype'] = 'float16'
            if 'torch_dtype' in c: c['torch_dtype'] = 'float16'
            for v in c.values(): clean(v)
        elif isinstance(c, list):
            for v in c: clean(v)
    clean(config); config['dtype']='float16'; config['text_config']['dtype']='float16'
    atomic_json(out/'config.json', config)
    atomic_json(out/'model.safetensors.index.json', {'metadata':{'total_size':total}, 'weight_map':{k:v['file'] for k,v in state['tensors'].items()}})
    for p in source.iterdir():
        if p.is_file() and p.suffix != '.safetensors' and p.name not in ('config.json','model.safetensors.index.json','merge_manifest.json'):
            shutil.copyfile(p,out/p.name)
    atomic_json(out/'preparation-manifest.json', {'inputs':inputs, 'method':'existing merged FP16 preserved; remaining block-FP8 dequantized in 128-row tiles; floating tensors cast FP16', 'consumed_scales':sorted(scales), 'tensors':state['tensors'], 'files':{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}})

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--source',required=True); p.add_argument('--out',required=True); a=p.parse_args(); prepare(a.source,a.out)
