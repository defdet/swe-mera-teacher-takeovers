"""Reject obsolete plans and changed prior-training manifests."""
import argparse
import hashlib
import dagger_freeze
import json
import pathlib
import sys


def verify(plan, harness_dir=None):
    meta = json.loads((pathlib.Path(plan) / 'plan.json').read_text(encoding='utf-8'))
    sources = meta.get('seen_training_sources')
    if meta.get('freshness_policy') != 'no-dpo-lineage-v2' or meta.get('model_lineage') != ('sft-step121-mixed-plus-round1-adapter' if meta.get('round') == '2' else 'sft-step121-mixed') or not isinstance(sources, list):
        raise ValueError('legacy plan lacks prior-training exclusions; prepare a new plan')
    kinds = [s.get('kind') for s in sources]
    if kinds.count('sft') != 1 or any(k not in ('sft', 'exposure', 'dagger') for k in kinds):
        raise ValueError('incomplete prior-training source provenance')
    if meta.get('no_prior_dagger') is True:
        if 'dagger' in kinds:
            raise ValueError('contradictory prior DAgger declaration')
    elif meta.get('no_prior_dagger') is not False or 'dagger' not in kinds:
        raise ValueError('missing prior DAgger declaration')
    for name, expected in [('split.jsonl', meta.get('split_sha256')), ('samples.jsonl', meta.get('samples_sha256'))]:
        if hashlib.sha256((pathlib.Path(plan) / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'plan file changed: {name}')
    if hashlib.sha256(pathlib.Path(meta['cutoff_evidence']).read_bytes()).hexdigest() != meta['cutoff_evidence_sha256']:
        raise ValueError('cutoff evidence changed')
    if hashlib.sha256(meta['prompt'].encode('utf-8')).hexdigest() != meta['prompt_sha256']:
        raise ValueError('prompt hash mismatch')
    if hashlib.sha256(json.dumps(meta['tools'], sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest() != meta['tools_sha256']:
        raise ValueError('tool schema hash mismatch')
    for key in ('qualification_report', 'qualification_rows'):
        if hashlib.sha256(pathlib.Path(meta[key]).read_bytes()).hexdigest() != meta[key + '_sha256']:
            raise ValueError(f'qualification changed: {key}')
    if meta['round'] == '2' and hashlib.sha256((pathlib.Path(meta['round1_plan']) / 'plan.json').read_bytes()).hexdigest() != meta['round1_plan_sha256']:
        raise ValueError('round 1 plan changed')
    if meta['round'] == '2':
        adapter = meta.get('round1_adapter') or {}
        for filename, key in [('adapter_model.safetensors', 'weights_sha256'), ('adapter_config.json', 'config_sha256')]:
            if not adapter.get('path') or hashlib.sha256((pathlib.Path(adapter['path']) / filename).read_bytes()).hexdigest() != adapter.get(key):
                raise ValueError('round 1 adapter changed: ' + filename)
    if harness_dir is not None:
        actual = dagger_freeze.extract(harness_dir)
        for key in ('prompt', 'prompt_sha256', 'tools', 'tools_sha256', 'gated_sha256', 'editor_sha256', 'dagger_sha256', 'dagger_wire_sha256', 'basic_sha256'):
            if actual[key] != meta.get(key):
                raise ValueError(f'staged harness changed: {key}')
    for source in sources:
        path = pathlib.Path(source['train_manifest'])
        if path.name != 'train.jsonl' or hashlib.sha256(path.read_bytes()).hexdigest() != source.get('sha256'):
            raise ValueError(f'prior training manifest changed: {path}')
    return meta


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('plan')
    ap.add_argument('--harness-dir', required=True)
    args = ap.parse_args()
    verify(args.plan, args.harness_dir)
