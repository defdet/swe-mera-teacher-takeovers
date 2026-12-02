import hashlib
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import dagger_convert


class ReplayIdentityTest(unittest.TestCase):
    def test_round2_replay_is_capped_stable_and_sft_only(self):
        rows = [{'lang': lang, 'record_file': f'{lang}/{i}'} for lang in ('go', 'python') for i in range(31)]
        chosen = dagger_convert.select_round2_replay(rows)
        self.assertEqual(len(chosen), 40)
        self.assertEqual(chosen, dagger_convert.select_round2_replay(list(reversed(rows))))
        self.assertEqual({lang: sum(x['lang'] == lang for x in chosen) for lang in ('go', 'python')}, {'go': 20, 'python': 20})
        with self.assertRaises(ValueError):
            dagger_convert.select_round2_replay(rows + rows[:1])

    def test_exact_round1_plan_and_aggregate_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp); sft = root / 'sft'; replay = root / 'r1'
            sft.mkdir(); replay.mkdir()
            (sft / 'train.jsonl').write_text('original\n')
            (replay / 'train.jsonl').write_text('original\nround1\n')
            h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
            prior = {'round': '1', 'sft_train_sha256': h(sft / 'train.jsonl'),
                     'aggregate_train_sha256': h(replay / 'train.jsonl'), 'plan_metadata_sha256': 'frozen-r1'}
            (replay / 'convert.json').write_text(json.dumps(prior))
            meta = {'round1_plan_sha256': 'frozen-r1', 'seen_training_sources': [
                {'kind': 'dagger', 'train_manifest': str(replay / 'train.jsonl'), 'sha256': h(replay / 'train.jsonl')}]}
            dagger_convert.verify_prior_aggregate(replay, sft, meta)
            for mutation in ('wrong-plan', 'wrong-hash', 'wrong-path', 'changed-train'):
                candidate = json.loads(json.dumps(meta))
                if mutation == 'wrong-plan': candidate['round1_plan_sha256'] = 'other'
                if mutation == 'wrong-hash': candidate['seen_training_sources'][0]['sha256'] = 'other'
                if mutation == 'wrong-path': candidate['seen_training_sources'][0]['train_manifest'] = str(sft / 'train.jsonl')
                if mutation == 'changed-train': (replay / 'train.jsonl').write_text('tampered\n')
                with self.assertRaises(ValueError):
                    dagger_convert.verify_prior_aggregate(replay, sft, candidate)

if __name__ == '__main__':
    unittest.main()
