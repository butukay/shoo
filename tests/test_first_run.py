"""Fresh installation behavior, without live services or physical GPUs."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest
import socket
import os

from shoo import recipe_sources, registry_store, ShooError, gateway, runtime, catalog, recipes, gpu


class FirstRun(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(catalog, 'CONFIG', self.home / 'config.toml'))
        self.enterContext(patch.object(runtime, 'RUNTIME', self.home / 'run'))
        self.enterContext(patch.object(runtime, 'STATE', self.home / 'state'))
        self.enterContext(patch.object(registry_store, 'DATA', self.home / 'data'))
        self.enterContext(patch.object(recipe_sources, 'cached', return_value=[]))
        self.enterContext(patch('shoo.sources.entries', return_value=[]))
        self.enterContext(patch.object(catalog, 'discover', return_value={}))
        self.command = self.enterContext(patch.object(runtime, 'command', side_effect=AssertionError('No user services')))

    def test_gateway_only_on_confirmed_launch(self):
        self.assertTrue(gateway.automatic())
        self.enterContext(patch.object(runtime, 'available', return_value=True))
        recipes.plan(recipes.load('gemma4-12b'), gpu.cpu())
        self.command.assert_not_called()
        for config in ('[gateway]\nport = 8345\n', '[gateway]\nautostart = false\n'):
            catalog.CONFIG.write_text(config)
            gateway.ensure()
        self.command.assert_not_called()

    def test_gateway_starts_once_with_private_paths(self):
        calls = []
        def start(args, **kw):
            calls.append(args)

        with patch.object(runtime, 'command', side_effect=start), patch.object(gateway, '_ours', return_value=True), \
                patch.object(runtime, 'available', side_effect=lambda port: not calls), \
                patch.dict(os.environ, {'XDG_STATE_HOME': '/test home', 'TEST_KEY': 'private'}):
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(lambda _: gateway.ensure(), range(2)))
        cmd, = calls
        self.assertEqual(cmd[0:2], ['systemd-run', '--user'])
        self.assertIn('--service-type=notify', cmd)
        self.assertIn('--setenv=XDG_STATE_HOME=/test home', cmd)
        self.assertNotIn('private', ' '.join(cmd))
        self.assertEqual(cmd[-5:], ['gateway', '--host', '127.0.0.1', '--port', '8410'])

    def test_foreign_port_and_stale_identity_are_never_reused(self):
        with socket.create_server(('127.0.0.1', 0)) as listener:
            port = listener.getsockname()[1]
            catalog.CONFIG.write_text(f'[gateway]\nport = {port}\nautostart = true\n')
            with self.assertRaisesRegex(ShooError, 'separate ports'):
                gateway.ensure(backend_port=port)
            record = dict(pid=os.getpid(), socket=os.fstat(listener.fileno()).st_ino, fd=listener.fileno())
            runtime.write_json(gateway._marker(port), record)
            gateway.ensure()
            self.command.assert_not_called()
            runtime.write_json(gateway._marker(port), dict(record, socket=0))
            with patch.object(runtime, 'command') as status, patch.object(socket.socket, 'connect', side_effect=AssertionError):
                status.return_value.stdout = ''
                with self.assertRaisesRegex(ShooError, 'listener'):
                    gateway.ensure()
                self.assertEqual(status.call_args.args[0][:3], ['systemctl', '--user', 'show'])

    def test_live_vram_limits_recommendations_without_blocking_profiles(self):
        card = gpu.GPU(0, 'GPU', 'GPU-test', total=24576, used=16384, cc='8.6', cuda='12.8')
        rows = recipes.search(card)
        top = [r for r in rows if r['state'] == 'Recommended']
        self.assertEqual(len(top), len({r['kind'] for r in top}))
        self.assertTrue(top)
        self.assertTrue(all(0 < r['size'] <= 6 * 2**30 and r['profile'] for r in top))
        large = next(r for r in rows if r['id'] == 'gemma4-31b')
        self.assertEqual((large['state'], large['issue']), ('Low VRAM', ''))
        self.assertEqual(recipes.plan(recipes.load(large['id']), card, requested='8k')['profile'], '8k')
        unknown = gpu.GPU(0, 'GPU', 'GPU-test', total=24576, cc='8.6', cuda='12.8')
        self.assertNotIn('Recommended', [r['state'] for r in recipes.search(unknown)])
