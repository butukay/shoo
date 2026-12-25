"""Resolve the bundled llama.cpp recipes against an empty, offline installation."""

from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest

from shoo import registry_store, recipe_sources, registry, recipes, runtime, catalog, sources, hub, gpu


class BundledGGUF(unittest.TestCase):
    def test_cpu_and_cuda_plans_include_complete_weights(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(catalog, 'CONFIG', home / 'config.toml'))
        self.enterContext(patch.object(registry_store, 'DATA', home / 'packages'))
        self.enterContext(patch.object(runtime, 'STATE', home / 'state'))
        self.enterContext(patch.object(recipe_sources, 'cached', return_value=[]))
        self.enterContext(patch.object(sources, 'entries', return_value=[]))
        self.enterContext(patch.object(catalog, 'discover', return_value={}))
        self.enterContext(patch('socket.socket.connect', side_effect=AssertionError))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError))
        self.enterContext(patch.object(gpu, 'read', side_effect=AssertionError))

        packages = registry.bundled()
        self.enterContext(patch.object(registry, 'bundled', return_value=packages))
        card = gpu.GPU(0, 'RTX 3090', 'GPU-test', total=24576, cc='8.6', cuda='13.5', driver='620.85.02')
        devices = {'llama-cpu': gpu.cpu(), 'llama-cuda': card}
        checked = set()
        for name, entry in recipes.inventory().items():
            ref = entry['recipe']['weights']
            package = packages.get(ref.removeprefix('shoo/').partition('@')[0], {})
            variants = {v['id']: v for v in package.get('artifacts', []) if devices.keys() <= v['engines'].keys()}
            if not ref.startswith('shoo/') or not variants:
                continue
            for engine, device in devices.items():
                with self.subTest(recipe=name, engine=engine):
                    plan = recipes.plan(entry, device)
                    self.assertEqual((plan['id'], plan['engine'], plan['device']), (package['id'], engine, device.uuid))
                    variant = variants[plan['artifact']]
                    build = registry.build(packages, engine, variant['engines'][engine])
                    weights = [f for f in package['fetch'] if f['name'] in variant['files']]
                    expected = build['fetch'] + weights
                    self.assertCountEqual(plan['sources'], expected)
                    self.assertEqual(plan['bytes'], sum(f['size'] for f in expected))
                    # The Hub parser checks shard numbering and identifies the companion projector.
                    parsed, = hub._gguf(weights, variant['engines'])
                    self.assertEqual(variant['files'], parsed['files'])
                    self.assertEqual(variant.get('projector'), parsed.get('projector'))
                    checked.add(name)
        self.assertTrue({'gpt-oss', 'vision', 'qwen4-35b', 'gemma4-12b', 'inkling2-mini'} <= checked)
        self.assertEqual(list(home.iterdir()), [])
