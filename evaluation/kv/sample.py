"""Select reproducible, task-disjoint token sequences from recorded calls."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training', type=Path, required=True, help='Training manifest JSONL')
    p.add_argument('--training-records', type=Path, required=True)
    p.add_argument('--stress-manifest', type=Path, required=True)
    p.add_argument('--stress-records', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--counts', type=int, nargs=5, default=[48, 16, 12, 4, 6], metavar=('CAL_BASE', 'CAL_CORRECTION', 'VAL_BASE', 'VAL_CORRECTION', 'STRESS'))
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--max-tokens', type=int, default=262144)
    a = p.parse_args()
    rng = random.Random(a.seed)
    training_bytes = a.training.read_bytes()
    stress_bytes = a.stress_manifest.read_bytes()
    training = [json.loads(x) for x in training_bytes.splitlines() if x.strip()]
    stress = [json.loads(x) for x in stress_bytes.splitlines() if x.strip()]
    seen, queue = set(), []
    for split, counts in [('cal', a.counts[:2]), ('val', a.counts[2:4])]:
        for correction, count in enumerate(counts):
            groups = defaultdict(list)
            for row in training:
                if bool(row.get('sample_id')) == bool(correction):
                    groups[row['lang']].append(row)
            langs = sorted(groups)
            rng.shuffle(langs)
            for rows in groups.values(): rng.shuffle(rows)
            fractions = ([0.15, 0.45, 0.75, 1.0] * ((count + 3) // 4))[:count]
            rng.shuffle(fractions)
            while fractions:
                added = False
                for lang in langs:
                    rows = groups[lang]
                    while rows and rows[-1]['task'] in seen: rows.pop()
                    if rows and fractions:
                        row = rows.pop(); seen.add(row['task'])
                        queue.append((a.training_records, row, split, fractions.pop()))
                        added = True
                if not added: raise ValueError(f'insufficient distinct tasks for {split}, correction={correction}')
    remaining = a.counts[4]
    for row in sorted(stress, key=lambda r: -r['max_seq_tokens']):
        if not remaining: break
        if row['task'] not in seen:
            seen.add(row['task']); queue.append((a.stress_records, row, 'stress', 1.0)); remaining -= 1
    if remaining: raise ValueError('insufficient distinct stress tasks')
    a.out.mkdir(parents=True, exist_ok=True)
    info = []
    staging = a.out / 'inputs.jsonl.gz.partial'
    with gzip.open(staging, 'wt', encoding='utf-8', compresslevel=2) as out:
        for directory, row, split, q in queue:
            src = (directory / row['record_file']).resolve()
            if not src.is_relative_to(directory.resolve()): raise ValueError('record path escapes records directory')
            raw = src.read_bytes()
            records = [json.loads(line) for line in gzip.decompress(raw).splitlines() if line.strip()]
            eligible = sorted((r for r in records if r.get('prompt_ids') and r.get('completion_ids') and r.get('http_status') == 200), key=lambda r: len(r['prompt_ids']) + len(r['completion_ids']))
            if not eligible: raise ValueError(f'no eligible calls in {src}')
            rec = eligible[round((len(eligible)-1)*q)]
            ids = rec['prompt_ids'] + rec['completion_ids']
            if not 0 < len(ids) <= a.max_tokens or not all(type(x) is int and x >= 0 for x in ids): raise ValueError(f'invalid token IDs in {src}')
            meta = dict(task=row['task'], repo=row.get('repo'), lang=row['lang'], split=split, episode=row.get('group'), file=row['record_file'], correction=bool(row.get('sample_id')), call=rec['call_idx'], source_sha256=sha(raw), tokens=len(ids), prompt_tokens=len(rec['prompt_ids']), ids_sha256=sha(json.dumps(ids, separators=(',', ':')).encode()))
            info.append(meta)
            out.write(json.dumps(dict(**meta, ids=ids), separators=(',', ':')) + '\n')
    staging.replace(a.out / 'inputs.jsonl.gz')
    (a.out / 'sample.json').write_text(json.dumps(dict(seed=a.seed, rows=info, train_manifest=sha(training_bytes), stress_manifest=sha(stress_bytes), inputs_sha256=sha((a.out / 'inputs.jsonl.gz').read_bytes())), indent=2), encoding='utf-8')
    print(f'Selected {len(info)} task-disjoint records into {a.out}')


if __name__ == '__main__': main()
