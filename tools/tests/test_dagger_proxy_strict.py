import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aiohttp import ClientSession, web
import llm_proxy


class StrictProxyTest(unittest.IsolatedAsyncioTestCase):
    async def test_disconnected_generation_is_sent_only_once(self):
        seen = []

        async def disconnect(request):
            await request.read()
            seen.append(1)
            request.transport.close()
            return web.Response()

        upstream = web.Application()
        upstream.router.add_post('/v1/chat/completions', disconnect)
        runner = web.AppRunner(upstream)
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        with tempfile.TemporaryDirectory() as tmp:
            proxy = llm_proxy.Proxy(['http://127.0.0.1:' + str(port)], Path(tmp), 400, dagger_strict=True)
            proxyrunner = web.AppRunner(llm_proxy.make_app(proxy))
            await proxyrunner.setup()
            proxysite = web.TCPSite(proxyrunner, '127.0.0.1', 0)
            await proxysite.start()
            proxyport = proxysite._server.sockets[0].getsockname()[1]
            try:
                async with ClientSession() as client:
                    async with client.post('http://127.0.0.1:%d/v1/chat/completions' % proxyport,
                                           json={'model': 'local', 'messages': []}) as response:
                        self.assertEqual(response.status, 502)
                self.assertEqual(len(seen), 1)
            finally:
                await proxyrunner.cleanup()
                await runner.cleanup()


if __name__ == '__main__':
    unittest.main()
