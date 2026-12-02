import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import dpo_build
import ds_records


class LineageTest(unittest.TestCase):
    def test_derived_lineage_and_reject_tampering(self):
        with tempfile.TemporaryDirectory() as td:
            w = pathlib.Path(td)
            src, derived = w / 'faithful', w / 'derived'
            src.mkdir(); derived.mkdir()
            row = {'experiment': 'e', 'job': 'j', 'trial': 't', 'status': 'ok', 'record_file': 'j/t.gz', 'loss_tokens': 10}
            (src / 'convert.json').write_text(json.dumps({'converter_version': ds_records.CONVERTER_VERSION}))
            (src / 'trials.jsonl').write_text(json.dumps(row) + '\n')
            (derived / 'trials.jsonl').write_text((src / 'trials.jsonl').read_text())
            (derived / 'convert.json').write_text(json.dumps({'source': 'faithful', 'singlechain': True}))
            (derived / 'report.json').write_text(json.dumps({'converter_version': ds_records.CONVERTER_VERSION, 'singlechain': {'source': str(src), 'dropped': []}}))
            prev, _ = dpo_build.load_sft_lineage(w, derived)
            self.assertEqual(prev[('e', 'j', 't')]['loss_tokens'], 10)
            (derived / 'trials.jsonl').write_text('{}\n')
            with self.assertRaises(ValueError): dpo_build.load_sft_lineage(w, derived)

    def test_canonical_empty_think_and_roundtrip_failure(self):
        import ds_singlechain as sc
        class Tok:
            def decode(self, ids, **kwargs): return ids
            def encode(self, ids, **kwargs): return [sc.IM_START, 248068, 271, 248069, 271, 42]
        old = sc._TOK
        sc._TOK = Tok()
        try:
            rec = {'call_idx': 0, 'prompt_ids': [sc.IM_START, 248068, 198],
                   'completion_ids': [198, 248069, 271, 42]}
            nxt = [sc.IM_START, 248068, 271, 248069, 271, 42, 99]
            rewritten = sc.rewrite_call(rec, nxt)
            self.assertEqual(rewritten['prompt_ids'] + rewritten['completion_ids'], nxt[:-1])
            with self.assertRaises(sc.Unfit): sc.rewrite_call(rec, nxt[:-2] + [9])
            sc._TOK.encode = lambda *a, **kw: []
            with self.assertRaises(sc.Unfit): sc.rewrite_call(rec, nxt)
        finally:
            sc._TOK = old

    def test_trainer_statistics(self):
        import gzip
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / 'r.gz'
            rec = {'http_status': 200, 'prompt_ids': [1, 2], 'completion_ids': [3, 4], 'call_idx': 0}
            with gzip.open(p, 'wt') as f: f.write(json.dumps(rec) + '\n')
            meta = {'loss_tokens': 2, 'trunk_tokens': 4, 'max_seq_tokens': 4, 'calls': 1}
            dpo_build.check_record(p, meta)
            with self.assertRaises(ValueError): dpo_build.check_record(p, {**meta, 'loss_tokens': 3})

if __name__ == '__main__': unittest.main()
