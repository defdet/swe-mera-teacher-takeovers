"""Summarize local replay outputs and paired per-task likelihood differences."""
import argparse
import json
from pathlib import Path
import random

NAMES = {'num_preemptions_total', 'request_decode_time_seconds_sum', 'request_decode_time_seconds_count', 'generation_tokens_total', 'spec_decode_num_drafts_total', 'spec_decode_num_draft_tokens_total', 'spec_decode_num_accepted_tokens_total', 'prefix_cache_hits_total', 'prefix_cache_queries_total'}


def counters(path):
    result = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.startswith('vllm:'): continue
        fields = line.split()
        name = fields[0].split('{', 1)[0].removeprefix('vllm:')
        if name in NAMES: result[name] = result.get(name, 0.0) + float(fields[1])
    return result


def delta(directory, stem):
    before, after = (counters(directory / (stem + '.' + t)) for t in ('before', 'after'))
    if any(after[k] < before.get(k, 0) for k in after): raise ValueError(f'counter reset in {stem}')
    return {k: v - before.get(k, 0) for k, v in after.items()}


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]


def ratio(a, b):
    return a / b if b else None


def arm(directory, stem, tools_stem, stress_stem, tools_file):
    score = rows(directory / (stem + '.jsonl'))
    tasks = {x['task']: dict(labels=x['labels'], nll_sum=x['nll_sum'], context=x['context']) for x in score}
    if len(tasks) != len(score) or any(x['labels'] <= 0 for x in score): raise ValueError('duplicate tasks or zero labels')
    labels = sum(x['labels'] for x in score)
    if not labels: raise ValueError('empty validation set')
    result = dict(nll=sum(x['nll_sum'] for x in score) / labels, labels=labels, tasks=tasks)
    if tools_file:
        tool = json.loads(tools_file.read_text(encoding='utf-8'))
        result['valid_tool_responses'] = sum(x['valid'] for x in tool)
        result['tool_responses'] = len(tool)
    for name, s in [('tools', tools_stem), ('stress', stress_stem)]:
        if not s: continue
        d = delta(directory, s)
        tokens = d.get('generation_tokens_total', 0) - d.get('request_decode_time_seconds_count', 0)
        result[name] = dict(metrics=d, decode_tokens_per_second=ratio(tokens, d.get('request_decode_time_seconds_sum', 0)), mtp_draft_acceptance=ratio(d.get('spec_decode_num_accepted_tokens_total', 0), d.get('spec_decode_num_draft_tokens_total', 0)))
        if name == 'stress':
            warm = [x for x in rows(directory / (s + '.jsonl')) if x.get('turn') == 1]
            result[name]['warm_cached_tokens'] = [x.get('usage', {}).get('prompt_tokens_details', {}).get('cached_tokens') for x in warm]
            result[name]['warm_contexts'] = [x['context'] for x in warm]
    return result


def paired(ref, candidate, seed=1234, samples=5000):
    if not ref or ref.keys() != candidate.keys() or any(ref[k]['labels'] != candidate[k]['labels'] or ref[k]['context'] != candidate[k]['context'] for k in ref):
        raise ValueError('paired tasks, label counts and contexts must match and be nonempty')
    pairs = [(candidate[k]['nll_sum'] - ref[k]['nll_sum'], ref[k]['labels']) for k in sorted(ref)]
    def diff(items): return sum(x for x, _ in items) / sum(n for _, n in items)
    rng = random.Random(seed)
    boots = sorted(diff(rng.choices(pairs, k=len(pairs))) for _ in range(samples))
    return dict(delta=diff(pairs), task_bootstrap_95=[boots[int(.025*(samples-1))], boots[int(.975*(samples-1))]], tasks=len(pairs), bootstrap_samples=samples, seed=seed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--val-stem', default='val-0-None')
    p.add_argument('--tools-stem', help='Optional metrics snapshot stem')
    p.add_argument('--stress-stem', help='Optional metrics snapshot and JSONL stem')
    p.add_argument('--reference-tools', type=Path, help='Optional JSON array from check_tools.py')
    p.add_argument('--candidate-tools', type=Path)
    p.add_argument('--long-context', type=int, default=60000)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    ref = arm(a.reference, a.val_stem, a.tools_stem, a.stress_stem, a.reference_tools)
    cand = arm(a.candidate, a.val_stem, a.tools_stem, a.stress_stem, a.candidate_tools)
    result = dict(reference=ref, candidate=cand, paired=paired(ref['tasks'], cand['tasks']))
    subset = {k: v for k, v in ref['tasks'].items() if v['context'] >= a.long_context}
    result['long_context'] = dict(threshold=a.long_context, paired=paired(subset, {k: cand['tasks'][k] for k in subset}) if subset else None)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result['paired'], indent=2))


if __name__ == '__main__': main()
