import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import results


class KVTests(unittest.TestCase):
    def test_sample_and_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); records = base / 'records'; records.mkdir()
            rows = []
            for i in range(3):
                name = f'{i}.jsonl.gz'
                with gzip.open(records / name, 'wt') as f:
                    f.write(json.dumps(dict(prompt_ids=[1, 2], completion_ids=[3], http_status=200, call_idx=0)) + '\n')
                rows.append(dict(task=str(i), lang='go', record_file=name, max_seq_tokens=3))
            manifest = base / 'train.jsonl'
            manifest.write_text(''.join(json.dumps(x)+'\n' for x in rows))
            out = base / 'out'
            subprocess.run([sys.executable, str(HERE/'sample.py'), '--training', str(manifest), '--training-records', str(records), '--stress-manifest', str(manifest), '--stress-records', str(records), '--out', str(out), '--counts', '1', '0', '1', '0', '1'], check=True)
            with gzip.open(out / 'inputs.jsonl.gz', 'rt') as f: selected = [json.loads(x) for x in f]
            self.assertEqual({x['split'] for x in selected}, {'cal', 'val', 'stress'})
            self.assertEqual(len({x['task'] for x in selected}), 3)
            receipt = json.loads((out/'sample.json').read_text(encoding='utf-8'))
            self.assertEqual(receipt['inputs_sha256'], __import__('hashlib').sha256((out/'inputs.jsonl.gz').read_bytes()).hexdigest())
        ref = {'x': {'labels': 2, 'nll_sum': 4, 'context': 3}}
        cand = {'x': {'labels': 2, 'nll_sum': 5, 'context': 3}}
        self.assertEqual(results.paired(ref, cand, samples=100)['delta'], .5)
        cand['x']['context'] = 4
        with self.assertRaises(ValueError): results.paired(ref, cand)

    def test_counters_and_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/'a.before').write_text('vllm:generation_tokens_total{a="1"} 3\n')
            (d/'a.after').write_text('vllm:generation_tokens_total{a="1"} 5\n')
            self.assertEqual(results.delta(d, 'a')['generation_tokens_total'], 2)
            (d/'a.after').write_text('vllm:generation_tokens_total 1\n')
            with self.assertRaises(ValueError): results.delta(d, 'a')


if __name__ == '__main__': unittest.main()
