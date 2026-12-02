"""CPU checks on an actual SFT record and a prepared DAgger plan; no LLM calls."""
import argparse
import json
import pathlib
import tempfile

import grpo_data
from swemera_agents.dagger import DaggerAgent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sft', type=pathlib.Path, required=True)
    ap.add_argument('--plan', type=pathlib.Path, required=True)
    a = ap.parse_args()
    sample = json.loads((a.plan / 'samples.jsonl').read_text().splitlines()[0])
    with tempfile.TemporaryDirectory() as t:
        logs = pathlib.Path(t) / 'job' / 'trial' / 'agent'
        logs.mkdir(parents=True)
        kw = dict(logs_dir=logs, model_name='openai/local', api_base='http://127.0.0.1:12341/v1',
                  teacher_api_base='http://127.0.0.1:12342/v1', teacher_model='provider/model',
                  switch_seed=sample['switch_seed'], switch_min_turn=sample['switch_min_turn'],
                  switch_max_turn=sample['switch_max_turn'], vclock=True, vclock_real_timeout_s=1800)
        x, y = DaggerAgent(**kw), DaggerAgent(**kw)
        assert x.student_turns == y.student_turns
        assert sample['switch_min_turn'] <= x.student_turns <= sample['switch_max_turn']
        assert '/student/' in x.tag and x.tag.split('/')[1].startswith('trial~')
        assert x.client.timeout > x.vclock_real_timeout_s and x.teacher_client.timeout > x.vclock_real_timeout_s
    rows = [json.loads(s) for s in (a.sft / 'train.jsonl').read_text().splitlines() if s.strip()]
    for row in rows:
        calls, info = grpo_data.load_episode(str(a.sft / 'records' / row['record_file']), None)
        if len(calls) < 2 or any(info[k] for k in ('check_failed', 'failed_calls', 'requeue_dropped')):
            continue
        chunks = grpo_data.chains(calls)
        if len(chunks) != 1:
            continue
        suffix = calls[len(calls) // 2:]
        trunk = grpo_data.build_trunk(suffix)
        first = len(suffix[0]['prompt'])
        assert trunk['tgt'] and all(i + 1 >= first for i in trunk['hidx'])
        assert len(trunk['tgt']) == sum(len(c['completion']) for c in suffix)
        assert trunk['drift_tokens'] == 0
        assert trunk['ids'][:first] == suffix[0]['prompt']
        print(json.dumps({'record': row['record_file'], 'source_calls': len(calls), 'teacher_calls': len(suffix),
                          'prefix_tokens': first, 'loss_tokens': len(trunk['tgt']), 'sample_id': sample['sample_id']}))
        return
    raise ValueError('no usable real multi-turn SFT record found')


if __name__ == '__main__':
    main()
