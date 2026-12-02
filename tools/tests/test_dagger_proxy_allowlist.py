"""HTTP-level peer isolation and strict request forwarding; run in the runner image."""
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from aiohttp import ClientSession, TCPConnector, web
import llm_proxy


class ClientAllowlistTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.upstream_calls = []
        async def upstream(request):
            body = await request.read()
            self.upstream_calls.append((request.path, body))
            if request.path == '/v1/chat/completions':
                return web.Response(status=500, body=b'{"error":"injected"}', content_type='application/json')
            return web.Response(body=b'{"ok":true}', content_type='application/json')
        app = web.Application()
        app.router.add_route('*', '/{tail:.*}', upstream)
        self.upstream_runner, self.upstream_port = await self.serve(app)
        self.runners = []

    async def serve(self, app):
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        return runner, site._server.sockets[0].getsockname()[1]

    async def start_proxy(self, allowed):
        proxy = llm_proxy.Proxy([f'http://127.0.0.1:{self.upstream_port}'], pathlib.Path(self.tmp.name), 400,
                                dagger_strict=True, allow_client_ip=allowed)
        runner, port = await self.serve(llm_proxy.make_app(proxy))
        self.runners.append(runner)
        return f'http://127.0.0.1:{port}'

    async def asyncTearDown(self):
        for runner in self.runners:
            await runner.cleanup()
        await self.upstream_runner.cleanup()
        self.tmp.cleanup()

    async def test_peers_routes_spoof_and_strict_single_post(self):
        base = await self.start_proxy(['::ffff:127.0.0.1'])
        payload = b'{ "model" : "local", "messages" : [], "unicode":"\\u0436" }'
        async with ClientSession(connector=TCPConnector(local_addr=('127.0.0.1', 0))) as client:
            async with client.get(base + '/proxy/stats') as r:
                self.assertEqual(r.status, 200)
            async with client.post(base + '/tokenize', data=b'hello') as r:
                self.assertEqual(r.status, 200)
            async with client.post(base + '/proxy/done', json={'trial': 'job/trial'}) as r:
                self.assertEqual(r.status, 200)
            async with client.post(base + '/v1/chat/completions', data=payload,
                                   headers={'Content-Type': 'application/json'}) as r:
                self.assertEqual(r.status, 500)
                self.assertEqual(await r.read(), b'{"error":"injected"}')
        self.assertEqual([x for x in self.upstream_calls if x[0] == '/v1/chat/completions'],
                         [('/v1/chat/completions', payload)])
        before = len(self.upstream_calls)
        # 127/8 is loopback on the Linux runner and gives an actual different socket peer.
        async with ClientSession(connector=TCPConnector(local_addr=('127.0.0.2', 0))) as client:
            for method, path in [('GET', '/proxy/stats'), ('POST', '/proxy/done'),
                                 ('POST', '/tokenize'), ('POST', '/detokenize'),
                                 ('POST', '/v1/chat/completions'), ('GET', '/v1/models')]:
                async with client.request(method, base + path, data=b'{}',
                                          headers={'X-Forwarded-For': '127.0.0.1', 'X-Real-IP': '127.0.0.1'}) as r:
                    self.assertEqual(r.status, 403, path)
        self.assertEqual(len(self.upstream_calls), before)

    async def test_legacy_without_allowlist(self):
        base = await self.start_proxy(None)
        async with ClientSession(connector=TCPConnector(local_addr=('127.0.0.2', 0))) as client:
            async with client.get(base + '/proxy/stats') as r:
                self.assertEqual(r.status, 200)

    async def test_invalid_configuration_and_normalization(self):
        self.assertEqual(llm_proxy.normalize_client_ip('::ffff:192.0.2.10'), '192.0.2.10')
        for bad in ('localhost', '192.0.2.10/24', '', ' 127.0.0.1', '::1%lo', '999.1.1.1'):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    llm_proxy.Proxy(['http://127.0.0.1:1'], pathlib.Path(self.tmp.name), 400, allow_client_ip=[bad])
                with patch.object(sys, 'argv', ['llm_proxy', '--listen', '1', '--upstream', 'http://localhost:1',
                                                '--log-dir', self.tmp.name, '--allow-client-ip', bad]):
                    with self.assertRaises(SystemExit) as e:
                        llm_proxy.main()
                    self.assertEqual(e.exception.code, 2)
        with self.assertRaises(ValueError):
            llm_proxy.Proxy(['http://127.0.0.1:1'], pathlib.Path(self.tmp.name), 400, allow_client_ip=[])


if __name__ == '__main__':
    unittest.main()
