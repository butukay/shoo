"""Preset and component views never launch, download or change the settings."""

from unittest.mock import patch
from dataclasses import replace
from pathlib import Path

import tempfile
import unittest

from shoo import ShooError, registry_store, selection, packages, presets, runtime, catalog, library, gpu


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(catalog, 'CONFIG', self.home / 'config.toml'))
        self.enterContext(patch.object(runtime, 'RUNTIME', self.home / 'run'))
        self.enterContext(patch.object(runtime, 'STATE', self.home / 'state'))
        self.enterContext(patch.object(registry_store, 'DATA', self.home / 'packages'))
        self.enterContext(patch('shoo.sources.entries', return_value=[]))
        self.enterContext(patch('urllib.request.build_opener', side_effect=AssertionError('No downloads')))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No services')))
        self.enterContext(patch.object(catalog, 'config', return_value={}))
        self.engine = self.home / 'local-engine'
        self.engine.touch(mode=0o700)
        weights = self.home / 'local.gguf'
        weights.write_bytes(b'local')
        self.model = catalog.Model('qwen-05b', 'Local', 'llama.cpp', weights, dict(binary=str(self.engine)))
        self.models = {self.model.id: self.model}
        self.enterContext(patch.object(catalog, 'discover', return_value=self.models))
        self.gpu = gpu.GPU(1, 'Test', 'GPU-fixture', total=16000, cuda='12.8', cc='8.6')

    def test_components_and_installed_presets_do_not_shadow_each_other(self):
        shelf = library.read()
        row, = library.ready(shelf, gpu.cpu())
        self.assertEqual(row['model'], self.model)
        ids = [(c['kind'], c['id']) for c in shelf['components']]
        self.assertEqual(ids.count(('Weights', 'qwen-05b')), 2)
        self.assertIn(('Engine', 'llama-cuda'), ids)
        self.assertIn(('MCP', 'scratch-fs'), ids)
        component = next(c for c in shelf['components'] if c['id'] == 'qwen-05b' and not c['local'])
        selected = library.choices(component, self.gpu)[0]
        self.assertEqual(selected.id, 'pkg/qwen-05b/q4/llama-cuda')
        self.assertEqual(library.choices(component, gpu.cpu())[0].id, 'pkg/qwen-05b/q4/llama-cpu')
        self.assertEqual(library.install_plan(selected, self.gpu, '')['model'], selected.id)
        self.assertFalse(registry_store.DATA.exists())
        self.assertFalse(presets.items())

    def test_missing_local_build_is_not_offered_for_launch(self):
        self.engine.unlink()
        shelf = library.read()
        self.assertEqual(library.ready(shelf, gpu.cpu()), [])
        self.assertTrue(any(c['kind'] == 'Weights' and c['local'] for c in shelf['components']))
        self.assertNotIn(str(self.engine), [c['id'] for c in shelf['inventory']])
        with self.assertRaisesRegex(ShooError, 'missing'):
            library.assemble('Chat', self.model, self.gpu, {})

    def test_inventory_and_catalog_search_keep_distinct_bindings(self):
        shelf = library.read()
        self.assertEqual([c['label'] for c in shelf['inventory']], ['Local', 'llama.cpp'])
        self.assertFalse(library.in_inventory(dict(local=True, binding={'error': 'Source only'})))
        self.assertTrue(library.in_inventory(dict(local=False, package={'installed': '1', 'dependency_error': 'offline'})))
        rows = shelf['components']
        registry_row, = library.search(rows, 'shoo/qwen-05b')
        self.assertFalse(registry_row['local'])
        self.assertEqual(library.search(rows, 'Instruct QWEN2.5'), [registry_row])
        matches = library.search(rows, 'Instruct QWEN')
        self.assertTrue({'qwen-05b', 'qwen3-4b', 'qwen3-vl-8b'} <= {item['id'] for item in matches})
        self.assertFalse(any(item['local'] for item in matches))
        self.assertEqual(len(library.search(rows, 'qwen-05b')), 2)
        self.assertFalse(registry_store.DATA.exists())

    def test_named_profiles_share_components_across_compatible_devices(self):
        library.assemble('Short', self.model, self.gpu, {'context': 4096})
        library.assemble('Long', self.model, self.gpu, {'context': 8192})
        shelf = library.read()
        rows = library.ready(shelf, self.gpu)
        self.assertEqual([r['label'] for r in rows], ['Long', 'Short'])
        self.assertEqual([r['options']['context'] for r in rows], [8192, 4096])
        self.assertEqual([r['label'] for r in library.ready(shelf, gpu.cpu())], ['Long', 'Short'])
        self.assertEqual(len([c for c in shelf['components'] if c['local'] and c['kind'] == 'Engine']), 1)

    def test_recipe_change_before_review_or_during_install_cannot_save_a_preset(self):
        original = packages.preview('qwen-05b', engine='llama-cuda')
        altered = replace(original, settings=dict(original.settings, package=dict(
            original.settings['package'], digest='0' * 64)))
        with self.assertRaisesRegex(ShooError, 'changed'):
            library.install_plan(altered, self.gpu, '')
        with patch.object(selection, 'resolve', return_value=altered), self.assertRaisesRegex(ShooError, 'changed'):
            library.assemble('New', original, self.gpu, {}, install=lambda: None)
        self.assertFalse(presets.items())
