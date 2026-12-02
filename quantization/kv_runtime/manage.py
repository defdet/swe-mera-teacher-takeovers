"""Merge observer files, produce E4M3 scales, and validate runtime readback."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def records(directory):
    files = sorted(directory.glob('*.json'))
    if not files:
        raise ValueError('no JSON records in ' + str(directory))
    return [load(p) for p in files]


def merge(directory):
    layers = {}
    rows = records(directory / 'stats')
    grouped = {}
    for row in rows:
        grouped.setdefault(row['pid'], []).append(row['layer'])
    inventories = []
    for pid, names in grouped.items():
        if len(names) != 17 or len(set(names)) != 17 or sum('mtp.' in n.lower() for n in names) != 1:
            raise ValueError(f'pid {pid}: expected 16 target and one mtp layer, got {sorted(names)}')
        inventories.append(set(names))
    if any(names != inventories[0] for names in inventories):
        raise ValueError('worker layer inventories differ')
    for row in rows:
        name = row['layer']
        dst = layers.setdefault(name, {'calls': 0, 'tokens': 0, 'amax': {k: 0. for k in 'qkv'}})
        dst['calls'] += row['calls']
        dst['tokens'] += row['tokens']
        for k in 'qkv':
            dst['amax'][k] = max(dst['amax'][k], row['amax'][k])
    output = {}
    for name, row in sorted(layers.items()):
        if row['tokens'] <= 0 or row['calls'] <= 0:
            raise ValueError('no tokens for ' + name)
        scales = {k: row['amax'][k] / 448. for k in 'qkv'}
        if any(not math.isfinite(x) or x <= 0 for x in scales.values()):
            raise ValueError('invalid or zero maximum for ' + name)
        output[name] = scales
    return {'format': 'swemera-kv-scales-v1', 'layers': output, 'statistics': layers}


def check(doc, directory):
    expected = doc['layers']
    seen = {}
    for row in records(directory / 'readback'):
        name = row['layer']
        if name not in expected:
            raise ValueError('unexpected layer ' + name)
        for k in 'qkv':
            val = expected[name][k]
            for field in ('device', 'float', 'cpu'):
                actual = row[k][field]
                if actual is not None and not math.isclose(actual, val, rel_tol=1e-6, abs_tol=0):
                    raise ValueError(f'{name} {k} {field}: {actual} != {val}')
        if not row['cache_dtype'].startswith('fp8'):
            raise ValueError('not fp8: ' + name)
        seen[name] = row['backend']
    missing = set(expected) - set(seen)
    if missing:
        raise ValueError('missing readbacks: ' + ', '.join(sorted(missing)))
    return seen


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('merge'); p.add_argument('directory', type=Path); p.add_argument('output', type=Path)
    p.add_argument('--fp16-queries', action='store_true',
                   help='Keep query scaling at unity when both prefill and decode use FP16 queries.')
    p = sub.add_parser('check'); p.add_argument('scales', type=Path); p.add_argument('directory', type=Path)
    p = sub.add_parser('diagnostic'); p.add_argument('scales', type=Path); p.add_argument('output', type=Path); p.add_argument('--factor', type=float, required=True)
    p = sub.add_parser('check-probe'); p.add_argument('directory', type=Path)
    args = parser.parse_args()
    if args.cmd == 'merge':
        result = merge(args.directory)
        if args.fp16_queries:
            for values in result['layers'].values():
                values['q'] = 1.0
            result['query_dtype'] = 'float16'
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        print('layers:', len(result['layers']), 'tokens:', {n: r['tokens'] for n, r in result['statistics'].items()})
    elif args.cmd == 'diagnostic':
        if not math.isfinite(args.factor) or args.factor <= 0 or args.factor == 1:
            raise ValueError('diagnostic factor must be finite, positive, and not 1')
        result = load(args.scales)
        result['layers'] = {n: {k: v * args.factor for k, v in row.items()} for n, row in result['layers'].items()}
        result['diagnostic_factor'] = args.factor
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    elif args.cmd == 'check-probe':
        grouped = {}
        for row in records(args.directory / 'readback'):
            grouped.setdefault(row['pid'], []).append(row)
        for pid, rows in grouped.items():
            names = {row['layer'] for row in rows}
            draft = [n for n in names if 'mtp.' in n.lower()]
            if len(rows) != 17 or len(names) != 17 or len(draft) != 1:
                raise ValueError(f'pid {pid}: expected 16 target and 1 mtp layer, got {sorted(names)}')
            layers = {}
            for name in names:
                bits = int.from_bytes(hashlib.sha256(name.encode()).digest()[:3], 'big')
                layers[name] = {key: (16 + ((bits >> (i * 5)) & 31)) / 1024. for i, key in enumerate('qkv')}
            # check() sees all workers; each must have the same layer inventory.
            check({'layers': layers}, args.directory)
            forward = [r for r in records(args.directory / 'forward') if r['pid'] == pid]
            if {r['layer'] for r in forward} != names:
                raise ValueError(f'pid {pid}: missing post-warmup forward evidence')
            for row in forward:
                vals = layers[row['layer']]
                for key in 'qkv':
                    if row[key] != vals[key]:
                        raise ValueError(f"{row['layer']}: forward {key} mismatch")
                if row['bmm1_scale'] is not None:
                    want = row['attention_scale'] * vals['q'] * vals['k']
                    if not math.isclose(row['bmm1_scale'], want, rel_tol=1e-6):
                        raise ValueError(f"{row['layer']}: cached bmm1 scale mismatch")
                if row['bmm2_scale'] is not None and not math.isclose(row['bmm2_scale'], vals['v'], rel_tol=1e-6):
                    raise ValueError(f"{row['layer']}: cached bmm2 scale mismatch")
        print('probe passed for worker PIDs:', sorted(grouped))
    else:
        print(json.dumps(check(load(args.scales), args.directory), indent=2, sort_keys=True))

if __name__ == '__main__':
    main()
