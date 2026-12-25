"""Offline catalog details and reviewed installation of managed MCP recipes."""

from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest

from shoo import registry_sandbox, registry_store, recipe_sources, ShooError, registry, recipes
from shoo import runtime, catalog, sources, mcp, gpu

if __package__:
    from . import test_packages
else:
    import test_packages


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(catalog, 'CONFIG', self.home / 'config.toml'))
        self.enterContext(patch.object(registry_store, 'DATA', self.home / 'data'))
        self.enterContext(patch.object(sources, 'directory', return_value=self.home / 'registry'))
        self.enterContext(patch.object(recipe_sources, '_cache', return_value=self.home / 'catalog'))
        self.enterContext(patch.object(runtime, 'STATE', self.home / 'state'))
        self.card = gpu.GPU(0, 'RTX 3090', 'GPU-test', total=24576, cc='8.6', cuda='13.5', driver='620.85.02')

    def test_bundled_models_search_offline_across_devices(self):
        smaller = gpu.GPU(1, 'RTX 3060', 'GPU-test-b', total=12288, cc='8.6', cuda='13.5')
        with patch('socket.socket.connect', side_effect=AssertionError), patch('subprocess.Popen', side_effect=AssertionError):
            for device, context in [(gpu.cpu(), 4096), (smaller, 8192), (self.card, 16384)]:
                with self.subTest(device=device.label):
                    rows = recipes.search(device)
                    gemma, = recipes.filter_rows(rows, 'gemma4-12b')
                    self.assertEqual((gemma['kind'], gemma['identity']), ('Vision', 'google/gemma-4-12B-it-qat-q4_0-gguf'))
                    turbo, = recipes.filter_rows(rows, 'whisper turbo')
                    self.assertEqual((turbo['kind'], turbo['engine']), ('Speech', 'Whisper'))
                    model, = recipes.filter_rows(rows, 'ministral3-14b')
                    self.assertEqual(model['settings']['context'], context)
                    if device.uuid != 'cpu':
                        qwen, = recipes.filter_rows(rows, 'qwen4-35b llama.cpp')
                        self.assertEqual(qwen['state'], 'Needs RAM')
        self.assertEqual(list(self.home.iterdir()), [])

    def test_details_without_download_install_or_execution(self):
        with patch('socket.socket.connect', side_effect=AssertionError), patch('subprocess.Popen', side_effect=AssertionError), \
                patch.object(recipes.packages, '_plan', side_effect=AssertionError), \
                patch.object(recipes, 'plan', side_effect=AssertionError):
            entries = recipes.search(self.card)
            rows = {r['id']: r for r in entries}
            qwen = rows['qwen-chat']
            self.assertEqual((qwen['kind'], qwen['engine_version'], qwen['settings']['context']), ('LLM', 'b13708', 4096))
            self.assertEqual(qwen['identity'], 'Qwen/Qwen2.5-0.5B-Instruct-GGUF')
            self.assertIn('Q4_K_M', qwen['quant'])
            self.assertEqual(len(qwen['revision']), 40)
            self.assertEqual(qwen['requirements']['device'], 'cuda')
            self.assertEqual(qwen['model_id'], 'pkg/qwen-05b/q4/llama-cuda')
            self.assertEqual(rows['vision']['kind'], 'Vision')
            self.assertEqual(rows['flux']['kind'], 'Image')
            self.assertEqual(rows['whisper']['kind'], 'Speech')
            self.assertIn('compact', rows['gpt-oss']['profiles'])
            self.assertEqual(rows['qwen4-basalt']['state'], 'Unavailable')
            self.assertEqual(rows['qwen4-basalt']['requirements']['min_cc'], '12.0')
            self.assertIn(qwen, recipes.filter_rows(entries, 'q4_k_m'))
            self.assertIn(rows['mcp/scratch-fs'], recipes.filter_rows(entries, 'MCP'))
            self.assertEqual(list(self.home.iterdir()), [])


class ServiceRecipes(unittest.TestCase):
    def setUp(self):
        self.fixture = test_packages.PackageTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.home = registry.ROOT.parent
        self.enterContext(patch.object(catalog, 'CONFIG', self.home / 'config.toml'))
        self.enterContext(patch.object(runtime, 'command', side_effect=AssertionError('No real services')))
        self.start = self.enterContext(patch.object(mcp, 'start', return_value={'state': 'active'}))
        self.entry = recipes.load('mcp/service')

    def test_staged_service_install_then_explicit_start(self):
        row, = recipes.search(gpu.cpu())
        self.assertEqual((row['kind'], row['model_id'], row['engine']), ('MCP', 'service', 'stdio'))
        self.assertFalse(row['installed'])
        self.assertEqual(recipes.load(row['id'], row['sha256']), self.entry)
        self.assertEqual(recipes.load('shoo/service@1'), self.entry)
        with self.assertRaises(ShooError):
            recipes.load('shoo/service@2')
        op = recipes.plan(self.entry, launch=False)
        self.assertEqual(op['code'], {'service': '1'})
        self.assertIn('no external network', op['review'])
        self.assertIn('Install only', op['review'])
        self.assertTrue(op['trust'])
        self.assertFalse(self.fixture.requests)
        with self.assertRaises(ShooError):
            recipes.execute(dict(op, start=True), op['fingerprint'])
        self.assertEqual(recipes.execute(op, op['fingerprint'])['state'], 'installed')
        self.start.assert_not_called()
        self.assertEqual(self.fixture.requests, ['service.tar.gz'])
        self.assertTrue(mcp.discover()['service'].managed)
        self.assertTrue(recipes.search(gpu.cpu())[0]['installed'])
        run = recipes.plan(self.entry)
        self.assertEqual((run['bytes'], run['trust']), (0, ''))
        result = recipes.execute(run, run['fingerprint'])
        self.start.assert_called_once_with('service')
        self.assertEqual((result['service'], result['state'], result['endpoint']), ('service', 'active', '/mcp/service'))
        self.assertEqual(self.fixture.requests, ['service.tar.gz'])

    def test_personal_conflict_and_model_controls_cannot_be_approved(self):
        for options in ({'replace': 'other.service'}, {'requested': 'fast'}, {'alongside': True}, {'storage': '/tmp'}):
            with self.assertRaises(ShooError):
                recipes.plan(self.entry, **options)
        op = recipes.plan(self.entry)
        directory = self.home / 'recipes'
        directory.mkdir()
        (directory / 'service.toml').write_text('kind = "service"\ncommand = ["/bin/false"]\n')
        self.assertEqual(recipes.search(gpu.cpu())[0]['state'], 'Unavailable')
        with self.assertRaisesRegex(ShooError, 'personal'):
            recipes.execute(op, op['fingerprint'])
        self.assertFalse(self.fixture.requests)
        self.start.assert_not_called()

    def test_reject_modified_manifest_and_missing_sandbox(self):
        op = recipes.plan(self.entry)
        with patch.object(registry_sandbox, 'probe', side_effect=ShooError('no sandbox')), self.assertRaisesRegex(ShooError, 'sandbox'):
            recipes.execute(op, op['fingerprint'])
        self.fixture.fixture('2')
        with self.assertRaises(ShooError):
            recipes.load('mcp/service', self.entry['sha256'])
        with self.assertRaises(ShooError):
            recipes.execute(op, op['fingerprint'])
        with self.assertRaises(ShooError):
            recipes.load('mcp/engine')
        self.start.assert_not_called()
        self.assertFalse(self.fixture.requests)

    def test_locally_imported_manifest_is_searchable(self):
        manifest = registry.load()['service'] | dict(id='another')
        entry = dict(source='fixture', current=True, recipe=manifest)
        with patch.object(sources, 'entries', return_value=[entry]):
            row, = recipes.filter_rows(recipes.search(gpu.cpu()), 'another')
            self.assertEqual(row['id'], 'mcp/another')
            self.assertEqual(recipes.plan(recipes.load(row['id']))['code'], {'another': '1'})
        self.assertFalse(self.fixture.requests)
