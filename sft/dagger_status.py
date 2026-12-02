"""Scan fenced DAgger samples, writing a converter manifest and status.

Run after launches complete; incomplete fences are reported, never relaunched.
"""
import argparse
import json
import pathlib


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('round_dir', type=pathlib.Path)
    a = p.parse_args()
    rd = a.round_dir.resolve()
    plans = [json.loads(x) for x in (rd / 'plan/samples.jsonl').read_text().splitlines() if x.strip()]
    manifest, status = [], []
    for sample in plans:
        sid = sample['sample_id']
        state = rd / 'state' / sid
        s = {'sample_id': sid, 'task': sample['task'], 'status': 'pending'}
        if state.is_dir():
            s['status'] = 'fenced'
            exps = list((rd / 'experiments').glob('*-dagger-' + sid))
            if len(exps) > 1:
                raise ValueError(f'multiple experiments for {sid}')
            if exps:
                exp = exps[0]
                jobs = [x for x in (exp / 'jobs').glob('*/*') if x.is_dir() and x.name.startswith(sample['task'] + '__')]
                if len(jobs) > 1:
                    raise ValueError(f'multiple trials for sample {sid}')
                if jobs and (state / 'teacher_log_dir').is_file():
                    trial = jobs[0]
                    manifest.append({'sample_id': sid, 'experiment_dir': str(exp), 'job': trial.parent.name,
                                     'trial': trial.name, 'teacher_log_dir': (state / 'teacher_log_dir').read_text().strip()})
                    s['status'] = 'finished' if (state / 'exit_code').exists() else 'running_or_interrupted'
            if (state / 'exit_code').exists():
                s['exit_code'] = (state / 'exit_code').read_text().strip()
        status.append(s)
    (rd / 'manifest.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in manifest), encoding='utf-8')
    (rd / 'status.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in status), encoding='utf-8')
    counts = {}
    for row in status:
        counts[row['status']] = counts.get(row['status'], 0) + 1
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    main()
