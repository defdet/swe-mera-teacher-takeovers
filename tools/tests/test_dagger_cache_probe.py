"""One CPU-only HTTP fixture for the single selected cache-check profile."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import re
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest


REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('dagger_cache_probe', REPO / 'tools/dagger_cache_probe.py')
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class Server(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        data = b'vllm:num_preemptions_total{model_name="local"} 0\n'
        self.send_response(200)
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.requests.append(body)
        index = int(re.search(r'Synthetic cache fixture [0-9a-f]+/(\d+)', body['messages'][1]['content']).group(1))
        prior = [1, 1000 + index] + list(range(30))
        followup = any(m['role'] == 'tool' for m in body['messages'])
        ids = prior + [300, 301] if followup else prior
        response = {'prompt_token_ids': ids, 'usage': {'prompt_tokens': len(ids),
                    'prompt_tokens_details': {'cached_tokens': len(prior) - 2 if followup else 0}},
                    'choices': [{'finish_reason': 'tool_calls', 'message': {'role': 'assistant', 'content': None,
                    'tool_calls': [{'id': 'call-' + str(index), 'type': 'function',
                                    'function': {'name': 'bash', 'arguments': '{"command":"true"}'}}]}}]}
        time.sleep(.04)  # warm requests must actually overlap at the HTTP boundary
        data = json.dumps(response).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class CacheProbeTest(unittest.TestCase):
    def test_two_slots_and_one_slot_with_real_http_and_tool_gap(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), Server)
        server.requests = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                prompt = 'synthetic frozen system prompt'
                tools = [{'type': 'function', 'function': {'name': 'bash', 'parameters': {'type': 'object'}}}]
                plan = {'prompt': prompt, 'prompt_sha256': probe.sha(prompt.encode()),
                        'tools': tools, 'tools_sha256': probe.sha(probe.canonical(tools))}
                (root / 'plan.json').write_text(json.dumps(plan))
                (root / 'capacity.json').write_text(json.dumps({'model': 'local', 'engine_id': 'fixture-engine',
                    'variant': 'synthetic', 'capacity_report': 'fixture', 'context_tokens': 262144,
                    'measured_full_context_slots': 2}))
                (root / 'context.txt').write_text('synthetic context only')
                url = 'http://127.0.0.1:' + str(server.server_port)
                common = dict(api_base=url + '/v1', metrics_url=url + '/metrics', model='local',
                              plan=str(root / 'plan.json'), capacity_report=str(root / 'capacity.json'),
                              context_file=str(root / 'context.txt'), window_min_tokens=20, window_max_tokens=100,
                              min_distinct_tokens=20, alignment_allowance=2, tool_gap_seconds=0,
                              synthetic_max_tokens=256, http_timeout=5)
                two = probe.run(SimpleNamespace(**common, admission=2, output=str(root / 'two')))
                one = probe.run(SimpleNamespace(**common, admission=1, output=str(root / 'one')))
                self.assertEqual(two['status'], 'passed')
                self.assertTrue(two['multi_live_replacement_exercised'])
                self.assertFalse(one['multi_live_replacement_exercised'])
                self.assertTrue(any(m['role'] == 'tool' for req in server.requests for m in req['messages']))
                self.assertTrue(all(req['return_token_ids'] is True for req in server.requests))
                with self.assertRaises(probe.ProbeError):
                    probe.no_preemption({'vllm:num_preemptions_total': 1}, {'vllm:num_preemptions_total': 2})
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == '__main__':
    unittest.main()
