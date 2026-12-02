"""Check DPO surrogate gradients on converted, real chosen/rejected candidate records.

This tests the trajectory arithmetic through a small CPU language-model layer; it
is not a numerical check of Qwen or its custom backward kernels. The converter
uses the same logged teacher calls and trainer record loader as DPO preparation.
"""
import argparse
import collections
import json
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'sft'), str(ROOT / 'grpo')]
import torch
import torch.nn.functional as F
import ds_records
import grpo_data
from dpo import weights


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates', required=True, type=pathlib.Path)
    p.add_argument('--run', required=True, type=pathlib.Path)
    p.add_argument('--task', required=True, help='task with both candidate labels')
    a = p.parse_args()
    rows = [json.loads(x) for x in a.candidates.read_text().splitlines() if x.strip()]
    rows = [x for x in rows if x['task'] == a.task]
    by_label = {r: sorted((x for x in rows if x['reward'] == r),
                          key=lambda x: (x['experiment'], x['job'], x['trial'])) for r in (1, 0)}
    if not all(by_label.values()):
        raise ValueError('task must have both candidate labels')
    ds_records.make_renderer()
    ds_records.worker_init()
    with tempfile.TemporaryDirectory(prefix='dpo-gradient-') as tmp:
        episodes = []
        for label in (1, 0):
            for row in by_label[label]:
                item = dict(experiment=row['experiment'], job=row['job'], trial=row['trial'], out_dir=tmp,
                            exp_dir=str(a.run / 'experiments' / row['experiment']))
                result = ds_records.convert_trial(item)
                print('conversion', json.dumps({k: result.get(k) for k in ('trial', 'status', 'reason', 'detail')}), flush=True)
                if result['status'] == 'error':
                    raise RuntimeError(result['detail'])
                if result['status'] != 'ok':
                    continue
                path = pathlib.Path(tmp) / 'records' / result['record_file']
                calls, info = grpo_data.load_episode(str(path))
                if info['check_failed'] or not calls:
                    raise ValueError('record failed trainer checks')
                trunks = [grpo_data.build_trunk(ch) for ch in grpo_data.chains(calls)]
                if sum(len(t['tgt']) for t in trunks) == 0:
                    raise ValueError('empty loss rows')
                episodes.append((label, row, trunks))
                break
            else:
                raise ValueError(f'no convertible candidate for reward {label}')
        # Tiny causal next-token head. Real input and target IDs are mapped to a
        # small vocabulary solely to keep this CPU check inexpensive.
        torch.manual_seed(123)
        layer = torch.nn.Linear(16, 64, dtype=torch.float64)
        embedding = torch.nn.Embedding(64, 16, dtype=torch.float64)
        params = list(embedding.parameters()) + list(layer.parameters())
        def scores():
            out = []
            for _, _, trunks in episodes:
                parts = []
                for t in trunks:
                    inputs = torch.tensor([t['ids'][i] % 64 for i in t['hidx']], dtype=torch.long)
                    targets = torch.tensor([x % 64 for x in t['tgt']], dtype=torch.long)
                    parts.append(-F.cross_entropy(layer(embedding(inputs)), targets, reduction='none'))
                out.append(parts)
            return out
        # Offset references create a nonzero, non-saturated margin while testing
        # the exact same detached prepass and per-trunk surrogate as the trainer.
        for seq in ('sum', 'mean'):
            for alpha in (0.0, 1.0):
                parts = scores()
                sums = [sum(x.sum() for x in ep) for ep in parts]
                counts = [sum(x.numel() for x in ep) for ep in parts]
                refs = [s.detach().item() - off for s, off in zip(sums, (1.3, -0.7))]
                beta = 0.1
                es = [dict(id=str(i), group=a.task, reward=episodes[i][0], lp=sums[i].detach().item(),
                           ref_lp=refs[i], rows=counts[i]) for i in range(2)]
                ws, _ = weights(es, beta, alpha, seq)
                delta = [(sums[i] - refs[i]) / (counts[i] if seq == 'mean' else 1) for i in range(2)]
                objective = -F.logsigmoid(beta * (delta[0] - delta[1])) - alpha * sums[0] / counts[0]
                exact = torch.autograd.grad(objective, params)
                parts2 = scores()
                surrogate = sum(-x.sum() * ws[str(i)] for i, ep in enumerate(parts2) for x in ep)
                actual = torch.autograd.grad(surrogate, params)
                for x, y in zip(exact, actual):
                    torch.testing.assert_close(x, y, rtol=1e-9, atol=1e-10)
                print(f'PASS seq={seq} alpha={alpha} rows={counts} max_abs={max((x-y).abs().max().item() for x,y in zip(exact,actual)):.3g}', flush=True)
        print('candidates', json.dumps([dict(task=x[1]['task'], experiment=x[1]['experiment'], job=x[1]['job'], trial=x[1]['trial'], reward=x[0]) for x in episodes]))


if __name__ == '__main__':
    main()
