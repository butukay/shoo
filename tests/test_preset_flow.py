"""Install → compose → relocate → run. Use the private loopback registry fixture."""

from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
from unittest.mock import patch
from pathlib import Path

import unittest
import json
import sys
import io

from shoo import registry_sandbox, registry_store, packages, runtime, registry, catalog, gpu, cli

if __package__:
    from . import test_packages
else:
    import test_packages


class PresetFlowTests(unittest.TestCase):
    def setUp(self):
        self.upstream = test_packages.PackageTests()
        self.addCleanup(self.upstream.doCleanups)
        self.upstream.setUp()
        home = registry.ROOT.parent
        self.fast, self.archive = home / 'fast disk', home / 'archive'
        self.fast.mkdir()
        self.archive.mkdir()
        self.card = gpu.GPU(4, 'Test', 'GPU-aabbccdd-1111-2222-3333-444455556666', total=8192, cuda='12.8')
        self.enterContext(patch.object(catalog, 'CONFIG', home / 'config.toml'))
        self.enterContext(patch.object(runtime, 'STATE', home / 'state'))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No real service or engine')))
        self.enterContext(patch.object(registry_sandbox, '_base', side_effect=lambda: ['fixture-sandbox']))
        self.enterContext(patch.object(Path, 'is_char_device', lambda path: str(path).startswith('/dev/nvidia')))
        self.enterContext(patch.object(gpu, 'environment', return_value={}))
        self.enterContext(patch.object(gpu, 'minor', return_value=42))
        self.devices = self.enterContext(patch.object(gpu, 'read', return_value=([self.card], '')))
        self.cuda_build()

    def cuda_build(self):
        recipe = registry.ROOT / 'engines/engine/package.toml'
        recipe.write_text(recipe.read_text().replace('device="cpu"', 'device="cuda", min_cuda="12.8"'))

    def command(self, *args, fail=False):
        with patch.object(sys, 'argv', ['shoo', *args]), redirect_stdout(io.StringIO()) as out, \
                redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cli.main(), int(fail), err.getvalue())
        return err.getvalue() if fail else out.getvalue()

    def install(self, name, artifact, disk):
        args = name, '--device', '4', '--storage', str(disk), '--artifact', artifact
        plan = json.loads(self.command('package', 'plan', *args))
        self.assertEqual(plan['storage'], str(disk))
        self.command('package', 'install', *args, '--trust', plan['trust'], '--expected', plan['fingerprint'])
        return plan

    def test_pinned_preset_survives_disk_move_and_gpu_renumbering(self):
        self.upstream.clone_model('other')
        self.install('model', 'small', self.fast)
        second = self.install('other', 'large', self.archive)
        self.assertTrue(second['dependencies'][0]['reused'])
        downloads = self.upstream.requests.copy()
        self.assertCountEqual(downloads, ['a.gguf', 'projection.gguf', 'b.gguf', 'build.tar.gz'])
        key = 'pkg/model/small/engine'
        installed = packages.models()
        self.assertTrue(installed[key].source.is_relative_to(self.fast))
        shared = installed['pkg/other/large/engine'].binary
        self.assertTrue(shared.is_relative_to(registry_store.DATA))
        self.assertEqual(installed[key].binary, shared)
        self.command('preset', 'create', 'desk', 'model', '--device', '4', '--artifact', 'small',
                     '--engine', 'engine', '--set', 'context=8192', '--set', 'layers=12')
        saved = self.command('preset', 'list', '--json')
        self.assertNotIn(str(self.fast), saved)
        move = 'package', 'move', 'model', '--storage', str(self.archive)
        review = json.loads(self.command(*move, '--dry-run'))
        self.assertEqual(packages.models()[key], installed[key])
        self.command(*move, '--expected', review['fingerprint'])
        self.assertEqual(self.command('preset', 'list', '--json'), saved)

        # Another GPU now occupies the old index. The preset must follow the original UUID.
        other = replace(self.card, uuid=self.card.uuid.replace('aabbccdd', '00000000'))
        self.devices.return_value = ([other, replace(self.card, index=2)], '')
        run = 'preset', 'run', 'desk', '--dry-run'
        plan = json.loads(self.command(*run))
        self.assertEqual((plan['model'], plan['device']), (key, self.card.uuid))
        moved = packages.models()[key]
        self.assertTrue(moved.source.is_relative_to(self.archive))
        args = plan['args']
        for path in (moved.source, catalog.projector(moved), shared):
            self.assertTrue(path.is_file())
            self.assertIn(str(path), args)
        self.assertNotIn(str(installed[key].source), args)
        self.assertEqual(args[args.index('--ctx-size') + 1], '8192')
        self.assertEqual(args[args.index('--n-gpu-layers') + 1], '12')
        env = json.loads(args[args.index('verify') + 2])
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], self.card.uuid)
        self.devices.return_value = ([other], '')
        self.assertIn(self.card.uuid, self.command(*run, fail=True))
        self.assertEqual(self.upstream.requests, downloads)

        self.devices.return_value = ([self.card], '')
        self.upstream.next_engine()
        self.cuda_build()
        self.install('model', 'small', self.archive)
        self.assertNotEqual(packages.models()[key].binary, shared)
        self.assertEqual(packages.models()['pkg/other/large/engine'].binary, shared)
        self.assertIn('changed', self.command(*run, fail=True))
        self.command('package', 'rollback', 'model')
        self.assertIn(str(shared), json.loads(self.command(*run))['args'])
