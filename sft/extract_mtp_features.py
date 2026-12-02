"""Extract full-prefix target features for the offline MTP pilot.

JSONL rows contain id, input_ids and loss_start (first generated target index).
Each output contains CPU tensors input_ids [T], hidden_states [T, 5120] and
loss_mask [T]. Hidden row i is the target model state after token i. Sequences
above --max-tokens are rejected, never cropped or shifted. One CUDA device is
used; choose its visibility externally. The optional dense head is dequantized
weight only and does not reproduce NVFP4 activation quantization.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

# These must be set before importing the model implementation.
os.environ['Q38_EXPERIMENTAL_MIXED'] = '1'
os.environ['Q38_CANONICAL_FLA'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'grpo'))

ADAPTER_HASHES = {
    'adapter_model.safetensors': '32f4e4259af694dd86d8edad576459deb3731ca5014bb36f04613042c00636b3',
    'adapter_config.json': '1614cc312ab4dcd5db844edff1f5af2573ce6dfcca213a791801338c81f1db01',
}


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def rows(path, max_samples, max_tokens, vocab):
    count = 0
    with path.open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            if count >= max_samples:
                break
            row = json.loads(line)
            ids, start = row['input_ids'], row['loss_start']
            if (not isinstance(row.get('id'), (str, int)) or isinstance(row.get('id'), bool)
                    or not isinstance(ids, list) or not 3 <= len(ids) <= max_tokens
                    or any(type(x) is not int or x < 0 or x >= vocab for x in ids)
                    or type(start) is not int or not 0 <= start < len(ids)):
                raise ValueError(f'{path}:{line_no}: invalid id, tokens, loss_start or sequence exceeds limit')
            yield count, row['id'], ids, start
            count += 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--base', type=Path, required=True, help='verified mixed Q0 model directory')
    p.add_argument('--adapter', type=Path, required=True, help='verified PEFT adapter directory')
    p.add_argument('--adapter-model-sha256', help='pin a different adapter together with its config hash')
    p.add_argument('--adapter-config-sha256', help='pin a different adapter together with its model hash')
    p.add_argument('--device', default='cuda:0', help='one CUDA device, relative to CUDA_VISIBLE_DEVICES')
    p.add_argument('--max-samples', type=int, required=True)
    p.add_argument('--max-tokens', type=int, required=True, help='reject longer samples; do not truncate')
    p.add_argument('--norm-tile', type=int, default=1024)
    p.add_argument('--export-weights', action='store_true', help='also save embedding.pt and effective lm_head.pt')
    p.add_argument('--head-tile', type=int, default=1024, help='rows per bounded CPU head decode')
    args = p.parse_args()
    if min(args.max_samples, args.max_tokens, args.norm_tile, args.head_tile) < 1 or args.max_tokens < 3:
        p.error('limits must be positive and max-tokens at least 3')
    hashes = dict(ADAPTER_HASHES)
    supplied = (args.adapter_model_sha256, args.adapter_config_sha256)
    if any(supplied):
        if any(value is None or len(value) != 64 or set(value) - set('0123456789abcdef') for value in supplied):
            p.error('provide both lowercase SHA-256 adapter hashes')
        hashes = dict(zip(('adapter_model.safetensors', 'adapter_config.json'), supplied, strict=True))
    for name, expected in hashes.items():
        if sha256(args.adapter / name) != expected:
            raise ValueError(f'Adapter hash mismatch: {name}')
    import torch
    import q38model as model
    from peft_io import load_adapter
    from mixed_primitives import decode_nvfp4_rows
    dev = torch.device(args.device)
    if dev.type != 'cuda' or not torch.cuda.is_available():
        raise ValueError('a CUDA device is required')
    t0 = time.monotonic()
    hw = model.HostWeights(str(args.base), pin=True, head=args.export_weights)
    if not getattr(hw, 'is_mixed', False) or hw.cfg['hidden_size'] != 5120:
        raise ValueError('expected the mixed Q0 model with hidden size 5120')
    adapter, rank, alpha = load_adapter(str(args.adapter))
    if rank != 32 or alpha != 32 or set(adapter) != set(hw.layers):
        raise ValueError('unexpected rank-32 adapter layout')
    worker = model.Worker(hw, dev, adapter, alpha / rank)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    print(json.dumps({'event': 'loaded', 'seconds': time.monotonic()-t0,
                      'device': str(dev), 'max_samples': args.max_samples,
                      'max_tokens': args.max_tokens}), flush=True)
    if args.export_weights:
        t = time.monotonic()
        torch.save(hw.embed.cpu().contiguous(), args.output_dir / 'embedding.pt')
        head = hw.mixed_head.views(hw.mixed_head.buf)
        w = head['weight']
        dense = torch.empty((w.shape[0], w.shape[1] * 2), dtype=torch.float16)
        for s in range(0, len(dense), args.head_tile):
            e = min(s + args.head_tile, len(dense))
            dense[s:e].copy_(decode_nvfp4_rows(w, head['weight_scale'], head['weight_scale_2'], s, e, validated=True))
        torch.save(dense, args.output_dir / 'lm_head.pt')
        del dense
        print(json.dumps({'event': 'weights', 'seconds': time.monotonic()-t}), flush=True)
    count = 0
    with (args.output_dir / 'manifest.jsonl').open('w', encoding='utf-8', buffering=1) as manifest:
        for index, sample_id, ids, loss_start in rows(args.input, args.max_samples, args.max_tokens, hw.cfg['vocab_size']):
            t = time.monotonic()
            tokens = torch.tensor(ids, dtype=torch.int64)
            with torch.no_grad():
                residual, _, _ = worker.forward(tokens, keep=False)
                hidden = torch.empty((len(ids), 5120), dtype=torch.float16)
                for s in range(0, len(ids), args.norm_tile):
                    e = min(s + args.norm_tile, len(ids))
                    normalized = model.rms(residual[s:e].to(dev), worker.final_norm, hw.eps, out=model.H)
                    hidden[s:e].copy_(normalized.cpu())
            if not torch.isfinite(hidden).all():
                raise ValueError(f'nonfinite hidden states for sample {sample_id!r}')
            mask = torch.arange(len(ids)) >= loss_start
            filename = f'{index:06d}.pt'
            torch.save({'input_ids': tokens, 'hidden_states': hidden, 'loss_mask': mask}, args.output_dir / filename)
            info = {'event': 'sample', 'index': index, 'id': sample_id, 'file': filename,
                    'tokens': len(ids), 'loss_start': loss_start, 'seconds': time.monotonic()-t}
            manifest.write(json.dumps(info, ensure_ascii=False) + '\n')
            print(json.dumps(info, ensure_ascii=False), flush=True)
            count += 1
    if not count:
        raise ValueError('no input samples')
    print(json.dumps({'event': 'complete', 'samples': count, 'seconds': time.monotonic()-t0}), flush=True)


if __name__ == '__main__':
    main()
