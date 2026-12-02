"""Build/verify explicitly synthetic fixtures for the actual PTQ CLI smoke.

This is integration test data, never training calibration or a real model source.
"""
import argparse
import json
import random
from pathlib import Path

from quantization.prepare import atomic_json, sha


def build(root):
    import torch
    from transformers import Qwen3_5Config, Qwen3_5TextConfig, Qwen3_5ForConditionalGeneration
    root.mkdir(parents=True, exist_ok=False)
    source = root / 'SYNTHETIC-model'
    calibration = root / 'SYNTHETIC-calibration'
    calibration.mkdir()
    torch.manual_seed(1234)
    text = Qwen3_5TextConfig(hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, vocab_size=256, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        max_position_embeddings=4096, layer_types=['linear_attention'] * 3 + ['full_attention'],
        partial_rotary_factor=0.5)
    config = Qwen3_5Config(text_config=text.to_dict(), vision_config={'depth': 1,
        'hidden_size': 64, 'intermediate_size': 128, 'num_heads': 4,
        'out_hidden_size': 64, 'deepstack_visual_indexes': []})
    config._attn_implementation = 'eager'
    model = Qwen3_5ForConditionalGeneration(config).half().eval()
    model.save_pretrained(source, safe_serialization=True)
    atomic_json(source / 'preparation-manifest.json', {
        'purpose': 'SYNTHETIC full-entrypoint integration smoke only',
        'files': {str(p.relative_to(source)): sha(p) for p in sorted(source.rglob('*')) if p.is_file()}})
    rng = random.Random(1234)
    with (calibration / 'windows.jsonl').open('w') as f:
        for _ in range(4):
            f.write(json.dumps({'input_ids': [rng.randrange(256) for _ in range(32)]}) + '\n')
    atomic_json(calibration / 'manifest.json', {'purpose': 'SYNTHETIC test IDs; no real calibration',
        'count': 4, 'length': 32, 'seed': 1234, 'windows_sha256': sha(calibration / 'windows.jsonl')})


def verify(root):
    out = root / 'output'
    state = json.loads((out / 'run-state.json').read_text())
    assert state['stage'] == 'complete', state['stage']
    assert state['inputs']['pilot'] == 4 and state['inputs']['disk_offload']
    assert state['inputs']['image_id'].startswith('sha256:')
    baseline = json.loads((out / 'baseline.json').read_text())
    diagnostic = json.loads((out / 'quantized-training-window-diagnostic.json').read_text())
    assert baseline['logits_shape'] == diagnostic['logits_shape'] == [1, 32, 256]
    assert len(baseline['target_logprobs']) == len(diagnostic['target_logprobs']) == 31
    assert baseline['window_sha256'] == diagnostic['window_sha256']
    layerwise = out / 'layerwise-checkpoints'
    progress = json.loads((layerwise / 'manifest.json').read_text())
    assert progress['last_completed_layer'] == 4 and progress['num_layers'] == 5
    assert all((layerwise / f'layer_{i:04d}').is_dir() for i in range(5))
    terminal = json.loads((out / 'terminal-checkpoint/manifest.json').read_text())
    names = {g['name'] for g in terminal['groups']}
    assert {f'decoder-{i:04d}' for i in range(4)} <= names
    assert any('lm_head' in n for n in names)
    terminal_dir = out / 'terminal-checkpoint'
    assert all(sha(terminal_dir / row['file']) == row['sha256'] for row in terminal['groups'])
    assert sha(terminal_dir / 'modelopt-state.pt') == terminal['modelopt_state_sha256']
    audit = json.loads((out / 'export-audit.json').read_text())
    assert audit['passed'] and audit['checked']['nvfp4'] == 13 and audit['checked']['fp8'] > 0
    manifest = json.loads((out / 'export-manifest.json').read_text())
    export = Path(manifest['export_directory'])
    assert manifest['files'] and all(sha(export / n) == h for n, h in manifest['files'].items())
    atomic_json(root / 'smoke-result.json', {'passed': True,
        'purpose': 'SYNTHETIC actual CLI integration only; no real-model quality evidence',
        'stage': state['stage'], 'checked': audit['checked'], 'image_id': state['inputs']['image_id']})
    print('FULL_ENTRYPOINT_SMOKE_PASSED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['build', 'verify'])
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    (build if args.action == 'build' else verify)(args.root)
