"""The Harbor runner name must not depend on a container-local PID."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class HarborRunnerNameTest(unittest.TestCase):
    def test_independent_launchers_use_distinct_kernel_uuid_names(self):
        repo = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bindir = root / 'fakebin'
            bindir.mkdir()
            stat = bindir / 'stat'
            stat.write_text('#!/bin/sh\nprintf "123\\n"\n')
            stat.chmod(0o755)
            docker = bindir / 'docker'
            docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$PROBE_ARGS"\n')
            docker.chmod(0o755)
            outputs = [root / 'args-0', root / 'args-1']
            env = dict(os.environ, SWE_ROOT=str(root), DOCKER=str(docker), USER='probe',
                       PATH=str(bindir) + os.pathsep + os.environ['PATH'])
            # Bash subshells inherit the same $$ as their parent, even though
            # each executes its own fake Docker process. This reproduces the
            # equal-PID condition of the separate driver PID namespaces.
            script = ('set -e; (export PROBE_ARGS="$2"; source "$1" run --yes) & p1=$!; '
                      '(export PROBE_ARGS="$3"; source "$1" run --yes) & p2=$!; '
                      'wait "$p1"; wait "$p2"')
            result = subprocess.run(['bash', '-c', script, 'probe', str(repo / 'remote/harbor'),
                                     *(str(path) for path in outputs)], cwd=root, env=env,
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            names = []
            for output in outputs:
                args = output.read_text().splitlines()
                self.assertIn('--rm', args)
                names.append(args[args.index('--name') + 1])
            self.assertNotEqual(names[0], names[1])
            for name in names:
                # The suffix contains a UUID only: even callers both seeing
                # PID 117 cannot produce the previous PID-derived name.
                self.assertRegex(name, r'^harbor-runner-probe-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$')
                self.assertNotEqual(name, 'harbor-runner-probe-117')


if __name__ == '__main__':
    unittest.main()
