"""Focused checks for qualification identity and pipeline stages."""
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import dagger_qualify as q
import ds_identity


class QualificationTest(unittest.TestCase):
    def test_alias_identity(self):
        repo = {'status': 'ok', 'id': 7, 'root_id': 7, 'root_full_name': 'new/name'}
        ident = ds_identity.IdentityMap({'repos': {'old/name': repo, 'new/name': repo}})
        self.assertEqual(q.key({'repo': 'old/name', 'instance_id': 'x-42'}, ident),
                         q.key({'repo': 'new/name', 'instance_id': 'y-42'}, ident))
        with self.assertRaises(ValueError):
            q.key({'repo': 'unknown/name', 'instance_id': 'x-42'}, ident)

    def test_pipeline_stages_without_solve_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            script = root / 'script.jsonl'
            verdict_dir = root / 'verdicts'
            verdict_dir.mkdir()
            script.write_text(json.dumps({'task': 'go-00001', 'language': 'go', 'keep': True, 'why': []}) + '\n')
            first = verdict_dir / 'p.jsonl'
            first.write_text(json.dumps({'task': 'go-00001', 'verdict': 'guess'}) + '\n')
            redo = verdict_dir / 'r.jsonl'
            redo.write_text(json.dumps({'task': 'go-00001', 'verdict': 'likely'}) + '\n')
            # Even an old failing solve manifest is irrelevant to task admission.
            (root / 'manifest.jsonl').write_text(json.dumps({'task': 'go-00001', 'reward': 0}) + '\n')
            scripts, verdicts, files = q.load_stages(script, verdict_dir)
            self.assertEqual(files, [first, redo])
            self.assertEqual(q.stage_reasons('go-00001', 'go', scripts, verdicts, {'ok', 'likely'}), [])
            self.assertTrue(q.stage_reasons('go-00001', 'go', {}, verdicts, {'ok', 'likely'}))
            self.assertTrue(q.stage_reasons('go-00001', 'go', scripts, {}, {'ok', 'likely'}))
            scripts['go-00001']['keep'] = False
            self.assertTrue(q.stage_reasons('go-00001', 'go', scripts, verdicts, {'ok', 'likely'}))
            scripts['go-00001']['keep'] = True
            verdicts['go-00001']['verdict'] = 'unsolvable'
            self.assertTrue(q.stage_reasons('go-00001', 'go', scripts, verdicts, {'ok', 'likely'}))
            redo.write_text('{bad json}\n')
            with self.assertRaises(ValueError):
                q.load_stages(script, verdict_dir)

    def test_judge_required_even_if_split_config_relaxes_it(self):
        class Split:
            @staticmethod
            def usable(row, cfg):
                return row.get('validated', False)

        self.assertTrue(q.validation_passed({'validated': True, 'judge': {'passed': True}}, {}, Split))
        for row in ({'validated': True}, {'validated': True, 'judge': {'passed': False}},
                    {'validated': False, 'judge': {'passed': True}}):
            self.assertFalse(q.validation_passed(row, {}, Split))

    def test_old_and_selection(self):
        baseline_ids = {'go-00001', 'go-00002'}
        old = {'go-00001'}
        keys = {('id:1', 42), ('id:2', 43)}
        old_keys = {'go-00001': {('id:1', 42)}}
        args = (baseline_ids, keys, old, old_keys)
        self.assertEqual(q.old_reasons('go-00001', 'go', ('id:1', 42), *args), [])
        self.assertTrue(q.old_reasons('go-00002', 'go', ('id:2', 43), *args))
        self.assertTrue(q.old_reasons('go-00003', 'go', ('id:2', 43), *args))
        self.assertTrue(q.old_reasons('scala-00001', 'scala', ('id:3', 1), *args))
        self.assertTrue(q.old_reasons('go-00001', 'go', ('id:3', 1), *args))
        report = [{'task': f'scala-{i:05}', 'identity': ['id:1', i], 'eligible': True,
                   'language': 'scala'} for i in range(6)]
        q.validate_selection([r['task'] for r in report[:5]], report)
        with self.assertRaises(ValueError):
            q.validate_selection([r['task'] for r in report], report)


if __name__ == '__main__':
    unittest.main()
