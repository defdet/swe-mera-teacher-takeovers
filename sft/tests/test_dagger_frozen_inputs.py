import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import dagger_plan
import dagger_freeze
import ds_identity


class IdentityEquivalence(unittest.TestCase):
    def test_extension_allowed_and_existing_changes_blocked(self):
        def repo(i, name):
            return {'status': 'ok', 'id': i, 'root_id': i, 'root_full_name': name}
        old = ds_identity.IdentityMap({'repos': {'a/b': repo(1, 'a/b')}})
        extended = ds_identity.IdentityMap({'repos': {'a/b': repo(1, 'a/b'), 'c/d': repo(2, 'c/d')}})
        dagger_plan.check_identity_equivalence(old, extended)
        for entries in ({}, {'a/b': repo(2, 'a/b')}, {'a/b': repo(1, 'renamed/b')}):
            with self.assertRaises(ValueError):
                dagger_plan.check_identity_equivalence(old, ds_identity.IdentityMap({'repos': entries}))

    def test_source_freeze_detects_changed_prompt_and_tools(self):
        source = pathlib.Path(__file__).resolve().parents[2] / 'harness'
        first = dagger_freeze.extract(source)
        self.assertEqual(len(first['prompt_sha256']), 64)
        self.assertEqual(len(first['tools']), 3)
        with tempfile.TemporaryDirectory() as tmp:
            import shutil
            target = pathlib.Path(tmp) / 'swemera_agents'
            target.mkdir()
            for name in ('gated.py', 'editor.py', 'dagger.py', 'dagger_wire.py', 'basic.py'):
                shutil.copyfile(source / 'swemera_agents' / name, target / name)
            self.assertEqual(first, dagger_freeze.extract(tmp))
            path = target / 'gated.py'
            path.write_text(path.read_text(encoding='utf-8').replace('You are an autonomous software engineer', 'You are a software engineer', 1), encoding='utf-8')
            self.assertNotEqual(first['gated_sha256'], dagger_freeze.extract(tmp)['gated_sha256'])

if __name__ == '__main__':
    unittest.main()
