"""Exercise the same bubblewrap command used by a configured engine with managed weights."""

from unittest.mock import patch
from pathlib import Path

import subprocess
import tempfile
import unittest
import socket
import os

from shoo import registry_sandbox, recipe_sources, recipes, runtime, catalog, gpu, ShooError

if __package__:
    from . import test_weight_recipes
else:
    import test_weight_recipes


class SandboxTests(unittest.TestCase):
    def test_model_code_requires_independent_device_specific_approval(self):
        with tempfile.TemporaryDirectory() as home, patch.object(catalog, 'CONFIG', Path(home) / 'config.toml'), \
                patch.object(recipes.packages.store, 'DATA', Path(home) / 'data'), \
                patch.object(recipe_sources, '_cache', return_value=Path(home) / 'catalog'):
            entry = recipes.load('moss')
            def pending(index):
                card = gpu.GPU(index, 'RTX', 'GPU-' + str(index), total=24000, cc='8.6', cuda='13.5')
                return recipes.plan(entry, card)
            first, second = pending(0), pending(1)
            self.assertIn('moss_orbitquant.py', first['model_code'])
            self.assertNotEqual(first['code_approval'], second['code_approval'])
            with patch.object(registry_sandbox, 'probe', side_effect=AssertionError):
                with self.assertRaisesRegex(ShooError, 'trust-code'):
                    recipes.execute(second, second['fingerprint'], trust_code=first['code_approval'])
            self.assertEqual(list(Path(home).iterdir()), [])

    def test_configured_engine_sees_only_its_inputs(self):
        if not Path(registry_sandbox.BWRAP).is_file() or os.getuid() == 0:
            self.skipTest('Needs unprivileged bubblewrap')
        fixture = test_weight_recipes.WeightRecipes()
        self.addCleanup(fixture.doCleanups)
        real_run = subprocess.Popen
        fixture.setUp()
        fixture.settings['llama'] = dict(binary=str(fixture.binary))
        weights = fixture.install('oss-20b-gguf', {'model.gguf': b'generated-weights'})
        token = fixture.binary.parent / '.env'
        token.write_text('fixture')
        private = fixture.home / 'private'
        private.write_text('fixture')
        with socket.create_server(('127.0.0.1', 0)) as host:
            fixture.binary.write_text(f'''#!/usr/bin/python3 -IS
from pathlib import Path
import socket, sys, os
assert 'PRIVATE_TOKEN' not in os.environ
assert not Path({str(private)!r}).exists()
assert not Path('/runtime/.env').exists()
assert not Path('/dev/nvidia0').exists()
p = Path(sys.argv[sys.argv.index('--model')+1])
assert p.read_bytes() == b'generated-weights'
try:
    p.open('ab')
except OSError:
    pass
else:
    raise AssertionError('writable input')
with socket.socket() as sock:
    sock.settimeout(1)
    assert sock.connect_ex(('127.0.0.1', {host.getsockname()[1]})) != 0
print('isolated')
''')
            model, = catalog.discover().values()
            args, env, cwd, _, _ = runtime.launch_plan(model, gpu.cpu(), 55110)
            # Exercise the inner command directly with no host listener or bridge.
            command = args[args.index(registry_sandbox.BWRAP):]
            index = command.index('inside')
            del command[index - 3:index + 2]
            self.assertIn('--disable-userns', command)
            with patch.object(subprocess, 'Popen', real_run):
                result = subprocess.run(command, cwd=cwd, env=env, timeout=10, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(b'isolated', result.stdout)
            self.assertEqual((weights / 'model.gguf').read_bytes(), b'generated-weights')
