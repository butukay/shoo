"""Model-first selection stays offline, including for previously unseen hardware."""

from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest
import json
import sys
import io

from shoo import ShooError, registry_store, selection, packages, runtime, catalog, bench, gpu, cli


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(catalog, 'CONFIG', self.home / 'config.toml'))
        self.enterContext(patch.object(catalog, 'config', return_value={}))
        self.enterContext(patch.object(registry_store, 'DATA', self.home / 'packages'))
        self.enterContext(patch.object(runtime, 'STATE', self.home / 'state'))
        self.enterContext(patch.object(runtime, 'RUNTIME', self.home / 'run'))
        self.enterContext(patch.object(runtime, 'command', side_effect=AssertionError('real service')))
        self.enterContext(patch('shoo.sources.entries', return_value=[]))
        self.enterContext(patch('shoo.selection.platform.machine', return_value='x86_64'))
        self.enterContext(patch('urllib.request.build_opener', side_effect=AssertionError('download')))
        self.gpu = gpu.GPU(4, 'Test', 'GPU-fixture', used=2000, total=16000, cuda='12.8', cc='8.6')
        self.enterContext(patch.object(gpu, 'read', return_value=([self.gpu], '')))

    def test_device_contract(self):
        for device, engine in [(self.gpu, 'llama-cuda'), (gpu.cpu(), 'llama-cpu')]:
            model = selection.resolve('qwen-05b', device)
            plan = selection.plan('qwen-05b', device)
            self.assertEqual(model.id, f'pkg/qwen-05b/q4/{engine}')
            self.assertEqual(plan['model'], model.id)
            self.assertEqual(plan['preset'], 'compact')
            self.assertEqual(selection.options(model, device), {'context': 4096})
            self.assertEqual(plan['dependencies'][0]['id'], engine)
        self.assertFalse(registry_store.DATA.exists())
        with self.assertRaisesRegex(ShooError, 'CUDA'):
            selection.resolve('qwen-05b', replace(self.gpu, cuda='12.3'))
        with self.assertRaisesRegex(ShooError, 'CPU build'):
            selection.resolve('qwen-05b', self.gpu, engine='llama-cpu')

    def test_manual_choice_and_measured_best(self):
        large = selection.resolve('qwen-05b', self.gpu, artifact='q8')
        selection.remember('qwen-05b', self.gpu, large)
        self.assertEqual(selection.resolve('qwen-05b', self.gpu).id, large.id)
        self.assertIn('/q4/', selection.resolve('qwen-05b', gpu.cpu()).id)
        self.assertIn('/q4/', selection.resolve('qwen-05b', self.gpu, artifact='q4').id)
        selection.remember('qwen-05b', self.gpu, None)
        self.assertIn('/q4/', selection.resolve('qwen-05b', self.gpu).id)
        with patch.object(bench, 'best', return_value={'context': 8192}):
            self.assertEqual(selection.options(large, self.gpu), {'context': 8192})
            runtime.save_model_options(large, self.gpu, {'context': 2048})
            self.assertEqual(selection.options(large, self.gpu), {'context': 2048})
            runtime.save_model_options(large, self.gpu, {}, reset=True)
            self.assertEqual(selection.options(large, self.gpu), {})

    def test_one_row_per_model_and_no_engines_or_shadowing(self):
        cpu = packages.preview('qwen-05b')
        cuda = packages.preview('qwen-05b', engine='llama-cuda')
        for model in (cpu, cuda):
            del model.settings['package']['preview']
        with patch.object(catalog, 'discover', return_value={m.id: m for m in (cuda, cpu)}):
            entries, tools, error = selection.inventory()
        self.assertFalse(error)
        self.assertIn('scratch-fs', tools)
        self.assertEqual([e['id'] for e in entries].count('qwen-05b'), 1)
        self.assertFalse({'llama-cpu', 'llama-cuda'} & {e['id'] for e in entries})
        row = selection.for_device(entries, self.gpu)[0]
        self.assertEqual(row['model'], cuda)
        self.assertFalse(row['missing'])
        legacy = catalog.Model('qwen-05b', 'Local Qwen', 'llama.cpp', self.home, {})
        self.assertIs(selection.resolve('qwen-05b', self.gpu, models={legacy.id: legacy, cuda.id: cuda}), legacy)

    def test_automatic_cli_plan_and_launch_with_missing_component(self):
        def command(*args):
            with patch.object(sys, 'argv', ['shoo', *args]), redirect_stdout(io.StringIO()) as out, \
                    redirect_stderr(io.StringIO()) as err:
                return cli.main(), out.getvalue(), err.getvalue()

        code, text, _ = command('start', 'qwen-05b', '4', '--dry-run')
        self.assertEqual(code, 0)
        review = json.loads(text)
        self.assertEqual(review['options']['context'], 4096)
        self.assertIn('llama-cuda', review['install']['dependencies'][0]['id'])
        with patch.object(packages, 'install') as install, patch.object(runtime, 'start') as start:
            self.assertEqual(command('start', 'qwen-05b', '4')[0], 1)
            self.assertEqual(command('start', 'qwen-05b', '4', '--install', '--trust', 'wrong')[0], 1)
            install.assert_not_called()
            start.assert_not_called()
            ready = packages.preview('qwen-05b', engine='llama-cuda')
            del ready.settings['package']['preview']
            start.return_value = dict(state='activating', endpoint='fixture')
            with patch.object(catalog, 'discover', side_effect=[{}, {ready.id: ready}]):
                code, text, error = command('start', 'qwen-05b', '4', '--install', '--trust', review['install']['trust'])
            self.assertEqual((code, error), (0, ''))
            self.assertEqual(install.call_args.kwargs['engine'], 'llama-cuda')
            self.assertEqual(start.call_args.args[0], ready)
            self.assertEqual(start.call_args.kwargs['options'], {'context': 4096})
