"""Converter plumbing checks; these temporary files are not training data."""
import pathlib
import hashlib
import json
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import dagger_convert


class RewardBeforeEventsTest(unittest.TestCase):
    def test_teacher_index_preserves_order_duplicates_and_unicode(self):
        samples = {}
        rows = []
        with tempfile.TemporaryDirectory() as tmp:
            for sid in ('a', 'b'):
                directory = pathlib.Path(tmp) / sid
                directory.mkdir()
                row = {'sample_id': sid, 'job': 'job', 'trial': 'trial', 'teacher_log_dir': str(directory)}
                rows.append(row)
                samples[sid] = {'switch_seed': sid}
                prefix = dagger_convert.tag_prefix('job', 'trial', 'teacher', sid)
                records = [{'tag': prefix + suffix, 'request': {'messages': []},
                            'message': {'content': 'русский 中文'}} for suffix in ('4x', '4', '4', '5')]
                (directory / '2026.jsonl').write_text(
                    '\n'.join(json.dumps(record, ensure_ascii=False) for record in records), encoding='utf-8')
            index = dagger_convert.index_teacher_logs(rows, samples)
            with mock.patch.object(dagger_convert.ds_core, '_distill_collect') as collect:
                collect.return_value.answered.side_effect = lambda record: record['message']
                for row in rows:
                    args = (pathlib.Path(row['teacher_log_dir']), 'job', 'trial', 'teacher', row['sample_id'])
                    expected = dagger_convert.answered(*args)
                    self.assertEqual([call['step'] for call in expected], [4, 4, 5])
                    self.assertEqual(dagger_convert.answered(*args, index), expected)

    def test_answered_skips_untagged_records_and_keeps_exact_match(self):
        seed = 'seed'
        sample_tag = hashlib.sha256(seed.encode()).hexdigest()
        tag = f'job/trial~{sample_tag}/teacher/{sample_tag}/step-2'
        records = [{'tag': None}, {}, {'tag': 123}, {'tag': tag + '-extra'},
                   {'tag': tag, 'request': {'messages': []}, 'response': {'usage': {}}}]
        with tempfile.TemporaryDirectory() as tmp:
            logdir = pathlib.Path(tmp)
            (logdir / '2026.jsonl').write_text('\n'.join(map(json.dumps, records)), encoding='utf-8')
            with mock.patch.object(dagger_convert.ds_core, '_distill_collect') as collect:
                collect.return_value.answered.return_value = {'role': 'assistant'}
                calls = dagger_convert.answered(logdir, 'job', 'trial', 'teacher', seed)
            self.assertEqual([call['tag'] for call in calls], [tag])
            self.assertEqual(calls[0]['step'], 2)
            collect.return_value.answered.assert_called_once_with(records[-1])

    def test_reward_selection_without_agent_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            row = {'experiment_dir': tmp, 'job': 'job', 'trial': 'task__trial'}
            sample = {'task': 'task', 'sample_id': 'sample'}
            reward = root / 'jobs/job/task__trial/verifier/reward.txt'
            self.assertEqual(dagger_convert.convert(row, sample, root)['status'], 'ungraded')
            reward.parent.mkdir(parents=True)
            for value, status in [('invalid', 'ungraded'), ('0', 'failed')]:
                reward.write_text(value, encoding='utf-8')
                self.assertEqual(dagger_convert.convert(row, sample, root)['status'], status)
            reward.write_text('1', encoding='utf-8')
            with self.assertRaises(FileNotFoundError):
                dagger_convert.convert(row, sample, root)
            reward.write_text('0.5', encoding='utf-8')
            with self.assertRaises(ValueError):
                dagger_convert.convert(row, sample, root)


if __name__ == '__main__':
    unittest.main()
