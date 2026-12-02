"""Prepare one unreviewed candidate pair for forward-only GPU numerical checks.

Never use this output for training: candidate rewards have not been reviewed.
Run inside the CPU trainer image, with the same converter as dpo_gradient_check.
"""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'sft'), str(ROOT / 'grpo')]
import ds_records
import grpo_data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates', type=pathlib.Path, required=True)
    p.add_argument('--run', type=pathlib.Path, required=True)
    p.add_argument('--task', required=True)
    p.add_argument('--out', type=pathlib.Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(x) for x in a.candidates.read_text().splitlines() if x.strip()]
    ds_records.make_renderer()
    ds_records.worker_init()
    selected = []
    for label in (1, 0):
        candidates = sorted((x for x in rows if x['task'] == a.task and x['reward'] == label),
                            key=lambda x: (x['experiment'], x['job'], x['trial']))
        for row in candidates:
            item = dict(experiment=row['experiment'], job=row['job'], trial=row['trial'], out_dir=str(a.out),
                        exp_dir=str(a.run / 'experiments' / row['experiment']))
            result = ds_records.convert_trial(item)
            print('conversion', json.dumps({k: result.get(k) for k in ('trial', 'status', 'reason', 'detail')}), flush=True)
            if result['status'] == 'error':
                raise RuntimeError(result['detail'])
            if result['status'] != 'ok':
                continue
            path = (a.out / 'records' / result['record_file']).resolve()
            calls, info = grpo_data.load_episode(str(path))
            if info['check_failed'] or not calls:
                raise ValueError('record failed trainer checks')
            trunks = [grpo_data.build_trunk(ch) for ch in grpo_data.chains(calls)]
            count = sum(len(t['tgt']) for t in trunks)
            if not count:
                raise ValueError('empty loss rows')
            selected.append(dict(id=f'{a.task}-{label}', record_file=str(path), task=a.task, group=a.task,
                                 reward=label, loss_tokens=count, not_for_training=True,
                                 experiment=row['experiment'], job=row['job'], trial=row['trial']))
            break
        else:
            raise ValueError(f'no convertible candidate for reward {label}')
    (a.out / 'rewards.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in selected))
    (a.out / 'NOT_FOR_TRAINING.txt').write_text('Unreviewed candidate labels. Forward-only numerical checks only.\n')
    print(json.dumps(selected, indent=2))


if __name__ == '__main__':
    main()
