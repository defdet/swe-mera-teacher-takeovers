"""Build a smoke-only DPO pair from explicitly reviewed, stable train-split trials."""
import argparse
import json
import os
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'sft'), str(ROOT / 'grpo')]
import ds_records
import grpo_data


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]


def key(x):
    return tuple(x[k] for k in ('experiment', 'job', 'trial'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('candidates', 'regrade', 'run', 'sft_data', 'out'):
        p.add_argument('--' + flag.replace('_', '-'), type=pathlib.Path, required=True)
    p.add_argument('--verdict', action='append', type=pathlib.Path, required=True)
    p.add_argument('--task', required=True)
    a = p.parse_args()
    if a.task == 'php-00675':
        raise ValueError('php-00675 is permanently excluded from training')
    candidates = {key(x): x for x in rows(a.candidates)}
    grades = rows(a.regrade)
    if len({key(x) for x in grades}) != len(grades):
        raise ValueError('duplicate regrade')
    verdicts = {}
    for path in a.verdict:
        for v in rows(path):
            verdicts[key(v)] = v
    train = rows(a.sft_data / 'train.jsonl')
    choices = [x for x in train if x['task'] == a.task]
    if not choices:
        raise ValueError('task is absent from SFT training split')
    task_grades = [x for x in grades if x['task'] == a.task]
    # The entire task is discarded if any chosen regrade is unstable or unresolved.
    if any(x.get('regrade_status') != 'stable' or not x.get('keep_regrade')
           for x in task_grades if x['reward'] == 1):
        raise ValueError('chosen regrade is not stable')
    stable = [x for x in task_grades if x.get('regrade_status') == 'stable' and x.get('keep_regrade')
              and key(x) in candidates and x.get('class') == 'valid' and x.get('exit') == 'submitted'
              and not x.get('trace_problems') and len(x.get('grades', [])) == 3]
    chosen = [(x, y) for x in stable if x['reward'] == 1 for y in choices
              if y['record_file'] == x['job'] + '/' + x['trial'] + '.jsonl.gz' and y['repo'] == x['repo']]
    negative = [x for x in stable if x['reward'] == 0 and
                verdicts.get(key(x), {}).get('verdict') == 'policy_error' and
                verdicts.get(key(x), {}).get('confidence') in ('high', 'medium')]
    if not chosen or not negative:
        raise ValueError('no stable train-split chosen and explicitly reviewed negative')
    c, cdata = min(chosen, key=lambda pair: pair[1]['trunk_tokens'])
    n = min(negative, key=key)
    a.out.mkdir(parents=True, exist_ok=False)
    records = a.out / 'records'
    records.mkdir()
    source = a.sft_data / 'records' / cdata['record_file']
    ds_records.make_renderer()
    ds_records.worker_init()
    result = ds_records.convert_trial(dict(experiment=n['experiment'], job=n['job'], trial=n['trial'],
                                           out_dir=str(a.out), exp_dir=str(a.run / 'experiments' / n['experiment'])))
    if result['status'] != 'ok':
        raise ValueError(f'negative conversion failed: {result}')
    negpath = records / result['record_file']
    calls, info = grpo_data.load_episode(str(negpath))
    if info['check_failed'] or not calls:
        raise ValueError('negative record failed trainer checks')
    count = sum(len(grpo_data.build_trunk(ch)['tgt']) for ch in grpo_data.chains(calls))
    if not count:
        raise ValueError('empty negative loss rows')
    output = []
    for split in ('train', 'val'):
        for label, path, loss, trunk, row in ((1, source, cdata['loss_tokens'], cdata['trunk_tokens'], c),
                                             (0, negpath, count, result['trunk_tokens'], n)):
            rel = f'{split}/{row["trial"]}.jsonl.gz'
            dest = records / rel
            dest.parent.mkdir(exist_ok=True)
            os.link(path, dest)
            output.append(dict(record_file=rel, task=a.task, group=a.task, reward=label,
                               lang=row['lang'], repo=row['repo'], loss_tokens=loss, trunk_tokens=trunk))
        (a.out / f'{split}.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in output[-2:]))
    (a.out / 'SMOKE_ONLY.txt').write_text('Same reviewed training pair is used for training and plumbing evaluation; no generalization claim.\n')
    (a.out / 'selection.json').write_text(json.dumps(dict(task=a.task, chosen=list(key(c)), rejected=list(key(n)),
        verdict=verdicts[key(n)], sft_split='train'), indent=2) + '\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
