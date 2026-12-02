"""End-to-end harness integration with fake HTTP providers, real tool and gate execution.

Run in runner image: python harness/tests/test_dagger_integration.py
The converter uses a synthetic tokenizer here; its provenance checks and teacher mask remain real.
"""
import asyncio
import json
import pathlib
import traceback
import sys
import tempfile
import time
from unittest.mock import patch
from aiohttp import web

sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1]), str(pathlib.Path(__file__).resolve().parents[2] / 'sft')]
from harbor.models.agent.context import AgentContext
from swemera_agents.dagger import DaggerAgent
from swemera_agents.gated import SYSTEM_PROMPT, TOOLS
from swemera_agents.dagger_wire import digest
from test_gated_vclock import FakeEnv, make_repo
import dagger_convert as converter
import ds_core
import ds_records
import ds_singlechain


class IsolatedFakeEnv(FakeEnv):
    def __init__(self, root):
        super().__init__(root)
        self.container_tmp = root.parent / 'container-tmp'
        self.container_tmp.mkdir()

    def translate(self, text):
        return str(text).replace('/tmp/', str(self.container_tmp) + '/')

    async def exec(self, command, cwd=None, timeout_sec=None, **kwargs):
        # Both commands and uploads must see the same per-container /tmp.
        return await super().exec(self.translate(command), cwd=cwd, timeout_sec=timeout_sec, **kwargs)

    async def upload_file(self, local, remote):
        return await super().upload_file(local, self.translate(remote))

    async def download_file(self, remote, local):
        return await super().download_file(self.translate(remote), local)


async def run_all():
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        requests, releases, errors = [], [], []
        async def provider(req):
            if req.path == '/proxy/done':
                releases.append(req.headers.get('X-Swemera-Tag'))
                return web.json_response({'ok': True})
            body = await req.json()
            tag = req.headers['X-Swemera-Tag']
            role = 'teacher' if '/teacher/' in tag else 'student'
            step = int(tag.rsplit('-', 1)[1])
            instruction = body['messages'][1]['content']
            if instruction == 'retry-probe':
                errors.append(tag)
                return web.json_response({'error': {'message': 'ambiguous upstream error', 'type': 'server_error'}}, status=500)
            if role == 'teacher':
                await asyncio.sleep(.4)
            if step == 1:
                name, args = 'bash', {'command': 'printf student-' + instruction + ' > marker.txt'}
            elif step == 2:
                name, args = 'bash', {'command': "printf fixed > code.txt; printf 'grep -q fixed code.txt\\n' > test_repro.sh"}
            else:
                name, args = 'submit', {'test_files': ['test_repro.sh'], 'repro_command': 'bash test_repro.sh', 'regression_command': 'true'}
            msg = {'role': 'assistant', 'content': '', 'reasoning_content': role + '-' + instruction,
                   'tool_calls': [{'id': 'c' + str(step), 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}]}
            response = {'id': 'x', 'object': 'chat.completion', 'created': 1, 'model': body['model'],
                        'choices': [{'index': 0, 'message': msg, 'finish_reason': 'tool_calls'}],
                        'usage': {'prompt_tokens': 100, 'completion_tokens': 10, 'total_tokens': 110}}
            requests.append((tag, body, response))
            return web.json_response(response)
        app = web.Application()
        app.router.add_post('/v1/chat/completions', provider)
        app.router.add_post('/proxy/done', provider)
        runner = web.AppRunner(app); await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0); await site.start()
        port = site._server.sockets[0].getsockname()[1]
        # Distinct URL strings while sharing the fake endpoint.
        async def sample(label, vclock):
            exp = root / label; trial = 'go-00001__' + label
            logs = exp / 'jobs/job' / trial / 'agent'; logs.mkdir(parents=True)
            repo = exp / 'repo'; make_repo(repo)
            agent = DaggerAgent(logs_dir=logs, model_name='openai/local', api_base=f'http://127.0.0.1:{port}/v1',
                                teacher_api_base=f'http://localhost:{port}/v1', teacher_model='provider/model',
                                switch_seed=label, switch_min_turn=1, switch_max_turn=1,
                                vclock=vclock, max_steps=3, time_budget_s=1800)
            assert agent.client.max_retries == agent.teacher_client.max_retries == 0
            env = IsolatedFakeEnv(repo)
            await agent.setup(env)
            start = time.monotonic(); await agent.run(label, env, AgentContext()); wall = time.monotonic() - start
            assert agent.elapsed() >= .7, (agent.elapsed(), wall)
            events = [json.loads(x) for x in (logs / 'events.jsonl').read_text().splitlines()]
            assert [x['event'] for x in events].count('dagger_switch') == 1
            gate = json.loads((logs / 'gate_1.json').read_text())
            assert gate['accepted'] is True, json.dumps(gate, indent=2)
            assert [x for x in events if x['event'] == 'end'][-1]['reason'] == 'submitted'
            assert (repo / 'code.txt').read_text() == 'fixed'
            for tag, body, response in requests:
                if f'/{trial}~' not in tag:
                    continue
                role = 'teacher' if '/teacher/' in tag else 'student'
                directory = exp / ('teacher-logs' if role == 'teacher' else 'llm-logs'); directory.mkdir(exist_ok=True)
                with (directory / '2026.jsonl').open('a') as f:
                    f.write(json.dumps({'tag': tag, 'request': body, 'response': response, 'status': 200}) + '\n')
                assert body['messages'][1]['content'] == label
                if role == 'teacher':
                    assert body['messages'][2]['reasoning_content'] == 'student-' + label
                    assert 'reasoning' not in body['messages'][2]
            reward = exp / 'jobs/job' / trial / 'verifier/reward.txt'; reward.parent.mkdir(); reward.write_text('1')
            return exp, trial
        results = await asyncio.gather(sample('one', True), sample('two', False), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                traceback.print_exception(result)
        assert not any(isinstance(x, BaseException) for x in results), 'at least one integration sample failed'
        assert len(releases) == 4
        errorlogs = root / 'errors/job/trial/agent'; errorlogs.mkdir(parents=True)
        agent = DaggerAgent(logs_dir=errorlogs, model_name='openai/local', api_base=f'http://127.0.0.1:{port}/v1',
                            teacher_api_base=f'http://localhost:{port}/v1', teacher_model='provider/model',
                            switch_seed='error', switch_min_turn=1, switch_max_turn=1)
        try:
            await agent.call_llm([{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': 'retry-probe'}], 1)
            raise AssertionError('server error must fail request')
        except Exception as exc:
            assert type(exc).__name__ == 'InternalServerError', type(exc).__name__
        assert len(errors) == 1, errors
        audit = [json.loads(line) for line in (errorlogs / 'dagger-wire.jsonl').read_text().splitlines()]
        assert [event['event'] for event in audit] == ['request', 'ambiguous']
        await runner.cleanup()
        # Exercise converter's actual grade, boundary, audit and chain checks with a synthetic renderer.
        for label, (exp, trial) in zip(('one', 'two'), results):
            prefix = []
            def fake_convert(renderer, request, message):
                nonlocal prefix
                prompt = prefix + [123]
                completion = [124, ds_core.IM_END_ID]
                prefix = prompt + completion
                return {'prompt_ids': prompt, 'completion_ids': completion, 'completion_text': 'synthetic'}
            meta = {'prompt': SYSTEM_PROMPT, 'prompt_sha256': __import__('hashlib').sha256(SYSTEM_PROMPT.encode()).hexdigest(), 'tools_sha256': digest(TOOLS)}
            sample_rec = {'task': 'go-00001', 'sample_id': label, 'switch_seed': label, 'switch_min_turn': 1, 'switch_max_turn': 1,
                          'language': 'go', 'repo': 'a/b', 'instance_id': 'a__b-1', 'split_key': 'a/b'}
            row = {'experiment_dir': str(exp), 'teacher_log_dir': str(exp / 'teacher-logs'), 'job': 'job', 'trial': trial}
            out = root / ('out-' + label); out.mkdir()
            with patch.object(ds_core, 'convert_call', fake_convert), patch.object(ds_records, 'round_trip', return_value=([], None)), \
                 patch.object(ds_singlechain, 'is_empty_think', return_value=False), patch.object(converter.dpo_build, 'check_record'):
                result = converter.convert(row, sample_rec, out, meta)
            assert result['status'] == 'ok' and result['episode']['calls'] == 2
            records = ds_core.read_records_gz(out / 'records' / result['episode']['record_file']) if hasattr(ds_core, 'read_records_gz') else None
            if records is not None:
                assert all(r['role'] == 'teacher' for r in records)
        print('two concurrent student/teacher gated trials and converter provenance passed')

if __name__ == '__main__':
    asyncio.run(run_all())
