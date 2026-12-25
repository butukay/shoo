"""Portable documents, hardware selection and the same approval path in the CLI and TUI."""

from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest
import hashlib
import json

from shoo import recipe_sources, registry_sandbox, ShooError, registry, recipes, presets, runtime, catalog, gpu

if __package__:
    from . import test_terminal, test_refs
else:
    import test_terminal
    import test_refs


class Documents(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(catalog, 'CONFIG', self.home / 'config.toml'))
        self.enterContext(patch.object(recipes.packages.store, 'DATA', self.home / 'packages'))
        self.enterContext(patch.object(recipe_sources, '_cache', return_value=self.home / 'cache'))
        self.enterContext(patch.object(runtime, 'STATE', self.home / 'state'))
        self.card = gpu.GPU(0, 'RTX 3090', 'GPU-test', total=24576, cc='8.6', cuda='13.5', driver='620.85.02')

    def test_public_index_matches_every_document(self):
        folder = registry.ROOT.parent
        self.assertEqual(recipe_sources.index(folder), (folder / 'recipes.toml').read_text())
        self.assertGreaterEqual(len(recipes.inventory()), 16)

    def test_untrusted_fields_do_not_become_commands(self):
        for extra in ('command="python"', 'args=["--host"]', 'host="0.0.0.0"', 'schema=2', 'env={PATH="."}',
                      'settings={context=nan}', 'settings={nested={}}', 'settings={x="bad\\u001b"}',
                      '[[profiles]]\nid="evil"\ndevice="cuda"\ncommand="sh"'):
            with self.subTest(extra=extra), self.assertRaises(ShooError):
                recipes.parse(('name="test"\nweights="shoo/model"\n' + extra).encode())
        with self.assertRaises(ShooError):
            recipes.parse(b'name="bad"\nweights="../../config.toml"')
        self.assertFalse(list(self.home.iterdir()))

    def test_profiles_are_preferences_not_device_privileges(self):
        entry = recipes.load('gpt-oss')
        automatic = recipes.plan(entry, self.card)
        self.assertEqual((automatic['profile'], automatic['settings']['context']), ('long', 16384))
        manual = recipes.plan(entry, self.card, requested='compact')
        self.assertEqual(manual['settings']['context'], 4096)
        self.assertNotEqual(manual['fingerprint'], automatic['fingerprint'])
        with self.assertRaisesRegex(ShooError, 'CC 8.6'):
            recipes.plan(recipes.load('qwen4-basalt'), self.card)

    def test_search_never_fetches_metadata(self):
        data = (b'name="A new model"\nweights="hf/team/model"\n'
                b'[[profiles]]\nid="desktop"\ndevice="cuda"\nmin_vram=16000\nquant="Q4_K_M"')
        item = dict(data=data, sha256=hashlib.sha256(data).hexdigest(), id='qwen-chat', source='https://example.org/a.toml')
        with patch.object(recipe_sources, 'cached', return_value=[item]), patch('socket.socket.connect', side_effect=AssertionError), \
                patch('subprocess.Popen', side_effect=AssertionError), patch('urllib.request.build_opener', side_effect=AssertionError):
            rows = recipes.search(self.card)
            new, = recipes.filter_rows(rows, 'A new model')
            self.assertEqual((new['id'], new['profile'], new['state']), ('catalog/qwen-chat', 'desktop', 'Check on review'))
            other, = recipes.filter_rows(recipes.search(gpu.cpu()), 'A new model')
            self.assertEqual(other['state'], 'Check on review')
            self.assertIn('qwen-chat', {r['id'] for r in rows})
            self.assertEqual(recipes.filter_rows(rows, 'Basalt')[0]['state'], 'Unavailable')
            self.assertEqual(recipes.filter_rows(rows, 'GPT OSS 20B')[0]['state'], 'Compatible')
        self.assertEqual(list(self.home.iterdir()), [])


class Lifecycle(unittest.TestCase):
    setUp = test_refs.InstallTests.setUp
    command = test_refs.InstallTests.command
    metadata = test_refs.InstallTests.metadata

    def test_from_file_install_launch_and_reuse(self):
        file = self.home / 'new.toml'
        file.write_text('name="Small"\nweights="shoo/model"\nartifact="small"\n[settings]\ncontext=4096')
        args = ('run', str(file), '--device', 'cpu')
        with patch.object(runtime, 'start', return_value=dict(state='active', endpoint='local')) as start:
            op = json.loads(self.command(*args, '--dry-run'))
            self.assertEqual(self.fixture.requests, [])
            self.assertFalse(start.called)
            self.command(*args, '--confirm', op['fingerprint'])
            model = start.call_args.args[0]
            self.assertEqual(model.id, 'pkg/model/small/engine')
            self.assertEqual(start.call_args.kwargs['options'], {'context': 4096})
            self.assertEqual(len(self.fixture.requests), 3)
            # Only inspect argv here. The sandbox suite executes real bubblewrap separately.
            with patch.object(registry_sandbox, 'BWRAP', str(self.home / 'fixture-bwrap')):
                stub = Path(registry_sandbox.BWRAP)
                stub.touch(mode=0o700)
                argv, env, *_ = runtime.launch_plan(model, gpu.cpu(), 8080)
            self.assertIn(str(stub), argv)
            self.assertIn('--unshare-all', argv)
            self.assertIn('--disable-userns', argv)
            self.assertNotIn('XDG_CONFIG_HOME', env)
            again = json.loads(self.command(*args, '--dry-run'))
            self.assertEqual(again['bytes'], 0)
            self.command(*args, '--confirm', again['fingerprint'])
            self.assertEqual(len(self.fixture.requests), 3)
            self.assertEqual(start.call_count, 2)
            self.assertEqual(len(presets.items()), 1)

    def test_never_install_a_changed_document_or_without_a_sandbox(self):
        data = b'name="Review"\nweights="shoo/model"\nartifact="small"\n'
        src = 'https://example.org/example.toml'
        def request(*args, **kwargs):
            return dict(source=src, data=data, sha256=hashlib.sha256(data).hexdigest())
        with patch.object(recipe_sources, 'fetch', side_effect=request):
            args = ('run', src, '--device', 'cpu')
            op = json.loads(self.command(*args, '--dry-run'))
            data += b'# updated by provider\n'
            self.command(*args, '--confirm', op['fingerprint'], fail=True)
            self.assertFalse(self.fixture.requests)
            op = json.loads(self.command(*args, '--dry-run'))
            with patch.object(registry_sandbox, 'probe', side_effect=ShooError('no sandbox')):
                self.assertIn('sandbox', self.command(*args, '--confirm', op['fingerprint'], fail=True))
            self.assertFalse(self.fixture.requests)
            self.assertFalse(presets.items())

    def test_unlisted_huggingface_repo_selects_a_quantization_and_pins_the_commit(self):
        op = json.loads(self.command('run', self.reference, '--device', 'cpu', '--dry-run'))
        self.assertEqual(op['artifact'], 'q4_k_m')
        self.assertEqual(op['commit'], '1' * 40)
        self.assertFalse(self.fixture.requests)


class SearchTerminal(unittest.TestCase):
    terminal = test_terminal.TerminalTests.terminal

    def test_search_review_and_resize_are_offline(self):
        term = self.terminal(size=(120, 36))
        self.assertIn('Find recipe', term.send('2/', .65))
        for width, height in ((108, 32), (80, 24), (45, 19)):
            self.assertIn('Search', term.resize(width, height))
        self.assertIn('Qwen Chat', term.send('qwen-chat', .28))
        self.assertIn('Review recipe', term.send('\x02', .6))
        self.assertIn('Review recipe', term.resize(80, 24))
        self.assertIn('Find recipe', term.send('\x1b', .3))
        self.assertIn('Enter to review', term.send('\x15github/team/repo', .3))
        term.send('\x1b', .25)
        self.assertEqual(term.trace.read_text(), '')
