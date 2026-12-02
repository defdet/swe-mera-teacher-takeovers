import sys
import json
import tempfile
import time
import urllib.error
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dagger_vast import Ambiguous, create, deadline, destroy_exact, watchdog


class VastTest(unittest.TestCase):
    def test_budget_includes_fixed_cost_and_teardown_margin(self):
        q = dict(budget_usd=2.42, fixed_usd=.5, teardown_reserve_usd=.2,
                 hourly_all_in_usd=1, minimum_useful_seconds=3600,
                 quote_evidence='quote', transfer_evidence='measurement')
        self.assertAlmostEqual(deadline(q, 0), 6192)
        q['minimum_useful_seconds'] = 6200
        with self.assertRaises(ValueError):
            deadline(q, 0)

    def test_ambiguous_delete_checks_exact_id_and_does_not_repeat_delete(self):
        calls = []
        def call(path, payload=None, method='GET'):
            calls.append((path, method))
            if method == 'DELETE':
                raise Ambiguous('reply lost')
            return {'instances': {}}
        self.assertTrue(destroy_exact(123, call))
        self.assertEqual(calls, [('/instances/123/', 'DELETE'), ('/instances/123/', 'GET')])

    def test_unrecognized_response_does_not_claim_deletion(self):
        self.assertFalse(destroy_exact(123, lambda *a: {'unexpected': 'value'}))

    def test_repeat_delete_404_still_verifies_instance_absent(self):
        calls = []
        def call(path, payload=None, method='GET'):
            calls.append((path, method))
            if method == 'DELETE':
                raise urllib.error.HTTPError(path, 404, 'gone', {}, None)
            return {'instances': {}}
        self.assertTrue(destroy_exact(123, call))
        self.assertEqual(calls, [('/instances/123/', 'DELETE'), ('/instances/123/', 'GET')])

    def test_ambiguous_create_reconciles_one_label_without_retry(self):
        calls = []
        label = 'dagger-abcdefghijklmnop'
        def call(path, payload=None, method='GET'):
            calls.append((path, method))
            if method == 'PUT':
                raise Ambiguous('response lost')
            if path == '/instances/':
                return {'instances': [{'label': label, 'id': 42}]}
            return {'instances': {'id': 42, 'dph_total': .5}}
        quote = dict(budget_usd=2.42, fixed_usd=.1, teardown_reserve_usd=.2, hourly_all_in_usd=1,
                     minimum_useful_seconds=100, quote_evidence='q', transfer_evidence='t')
        spec = dict(label=label, image='nvcr.io/nvidia/vllm@sha256:' + 'a' * 64, offer_id=1,
                    disk_gb=100, driver_verified=True, quote=quote)
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / 'lease.json'
            state.with_name(state.name + '.heartbeat').touch()
            result = create(state, spec, call)
            self.assertEqual(result['instance_id'], 42)
            self.assertEqual(sum(method == 'PUT' for _, method in calls), 1)
            with self.assertRaises(ValueError):
                create(state, spec, call)

    def test_watchdog_destroys_recorded_instance_at_deadline(self):
        calls = []
        def call(path, payload=None, method='GET'):
            calls.append((path, method))
            return {'instances': {}} if method == 'GET' else {}
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / 'lease.json'
            state.write_text(json.dumps({'instance_id': 73, 'deadline': time.time() - 1, 'quote': {}}))
            watchdog(state, call, .01)
            self.assertEqual(calls, [('/instances/73/', 'DELETE'), ('/instances/73/', 'GET')])
            result = json.loads(state.with_name(state.name + '.watchdog').read_text())
            self.assertIn('instance_absent_at', result)
            self.assertFalse(result['persistent_storage_verified_absent'])


if __name__ == '__main__':
    unittest.main()
