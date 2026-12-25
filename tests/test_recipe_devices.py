"""One installed model and one saved recipe can be placed on multiple compatible devices."""

from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest
import json
import sys
import io

from shoo import ShooError, isolation, packages, presets, runtime, catalog, library, gpu, cli


class RecipeDevicesTests(unittest.TestCase):
    def setUp(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(catalog, 'CONFIG', home / 'config.toml'))
        self.enterContext(patch.object(runtime, 'STATE', home / 'state'))
        self.enterContext(patch.object(runtime, 'RUNTIME', home / 'run'))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No real services')))
        self.enterContext(patch('urllib.request.build_opener', side_effect=AssertionError('No downloads')))
        self.enterContext(patch.object(gpu, 'environment', return_value={}))
        self.enterContext(patch.object(runtime, 'available', return_value=True))
        self.enterContext(patch.object(runtime, 'status_records', return_value={}))
        self.enterContext(patch('shoo.sources.entries', return_value=[]))
        engine = home / 'engine'
        engine.touch(mode=0o700)
        weights = home / 'a.gguf'
        weights.write_text('fixture')
        self.model = catalog.Model('chat', 'Chat', 'llama.cpp', weights, dict(binary=str(engine)))
        self.models = {self.model.id: self.model}
        self.enterContext(patch.object(catalog, 'discover', return_value=self.models))
        self.primary = gpu.GPU(0, 'Primary', 'GPU-a', total=24576, cuda='12.8', cc='8.6')
        self.second = gpu.GPU(1, 'Second', 'GPU-b', total=16000, cuda='12.8', cc='12.0')
        self.devices = [self.primary, self.second]
        self.read = self.enterContext(patch.object(gpu, 'read', return_value=(self.devices, '')))

    def command(self, *args, fail=False, legacy=False):
        argv = ['shoo', 'preset' if legacy else 'recipe', 'run', 'Desk', *args]
        with patch.object(sys, 'argv', argv), redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cli.main(), int(fail), err.getvalue())
        return err.getvalue() if fail else out.getvalue()

    def test_explicit_placement_only_changes_this_launch(self):
        row = presets.save('Desk', self.model, self.primary, {'context': 4096})
        initial = presets._path().read_bytes()
        original = json.loads(self.command('--dry-run'))
        another = json.loads(self.command('--device', '1', '--dry-run'))
        self.assertEqual(another['device'], self.second.uuid)
        self.assertEqual(another['default_device'], self.primary.uuid)
        self.assertEqual(original['device'], self.primary.uuid)
        self.assertEqual(original['args'][0], another['args'][0])
        self.assertIn(str(self.model.source), another['args'])
        self.assertNotEqual(original['port'], another['port'])
        self.assertEqual(another['options'], row['options'])
        with patch.object(runtime, 'start', return_value=dict(state='active', endpoint='fixture')) as start:
            self.command('--device', self.second.uuid, '--replace', 'old.service', '--trust-code', 'custom')
            start.assert_called_once_with(self.model, self.second, options=row['options'], replace='old.service',
                                          alongside=False, trust_code='custom', preset_name='Desk')
            self.command(legacy=True)
            self.assertEqual(start.call_args.args[1], self.primary)
        self.assertEqual(presets._path().read_bytes(), initial)

    def test_missing_default_requires_explicit_target_and_never_uses_old_index(self):
        presets.save('Desk', self.model, self.primary, {})
        self.read.return_value = ([replace(self.second, index=0)], '')
        self.assertIn('unavailable', self.command('--dry-run', fail=True))
        self.assertIn('not found', self.command('--device', '9', fail=True))
        self.assertEqual(json.loads(self.command('--device', '0', '--dry-run'))['device'], self.second.uuid)
        self.read.reset_mock()
        cpu = json.loads(self.command('--device', 'CPU', '--dry-run'))
        self.read.assert_not_called()
        self.assertEqual(cpu['device'], 'cpu')
        self.assertEqual(cpu['args'][cpu['args'].index('--n-gpu-layers') + 1], '0')

    def test_cross_device_recipe_visibility_respects_build_and_options(self):
        model = packages.preview('qwen-05b', engine='llama-cuda')
        del model.settings['package']['preview']
        self.models[model.id] = model
        saved = presets.save('Desk', model, self.primary, {})
        shelf = dict(saved=[saved], models=self.models, entries=[])
        for device in self.devices:
            row, = library.ready(shelf, device)
            self.assertIs(row['model'], model)
            self.assertEqual(row['preset'], saved)
        self.assertFalse(library.ready(shelf, gpu.cpu()))
        self.assertFalse(library.ready(shelf, replace(self.second, cuda='11.4')))
        self.assertIn('NVIDIA', self.command('--device', 'cpu', '--dry-run', fail=True))
        with patch.dict(model.settings['package'], engine_digest='changed'):
            self.assertFalse(library.ready(shelf, self.second))
            self.assertIn('changed', self.command('--device', '1', '--dry-run', fail=True))
        shelf['saved'] = [presets.save('GPU', self.model, self.primary, {'layers': 8})]
        self.assertTrue(library.ready(shelf, self.second))
        self.assertFalse(library.ready(shelf, gpu.cpu()))

    def test_shared_settings_must_preserve_default_and_check_stale_revisions(self):
        first = presets.save('Desk', self.model, gpu.cpu(), {})
        with self.assertRaisesRegex(ShooError, 'default device'):
            presets.update_options(first, self.model, self.second, {'layers': 3}, self.devices)
        self.assertEqual(presets.items(), [first])
        presets.update_options(first, self.model, self.second, {'context': 8192}, self.devices)
        saved, = presets.items()
        self.assertEqual(saved['device'], 'cpu')
        self.assertEqual(saved['options'], {'context': 8192})
        with self.assertRaisesRegex(ShooError, 'changed'):
            presets.resolve(first, self.devices, target=self.second.uuid)
        with self.assertRaisesRegex(ShooError, 'changed'):
            presets.update_options(first, self.model, self.second, {}, self.devices)
        self.model.binary.write_bytes(b'changed')
        with self.assertRaisesRegex(ShooError, 'changed'):
            presets.resolve(saved, self.devices, target=self.second.uuid)

    def test_preview_avoids_another_devices_port(self):
        presets.save('Desk', self.model, self.primary, {})
        port = runtime.port_for(self.model, self.second)
        live = dict(state='active', port=port, unit='old.service', gpu=self.primary.uuid, model=self.model.id)
        with patch.object(runtime, 'status_records', return_value={'old.service': live}):
            preview = json.loads(self.command('--device', '1', '--dry-run'))
            self.assertEqual(preview['port'], port + 1)
            self.assertEqual(preview['args'][preview['args'].index('--port') + 1], str(port + 1))
            self.assertIn('changed', self.command('--device', '1', '--dry-run', '--replace', 'old.service', fail=True))

    def test_code_approval_follows_target(self):
        home = self.model.source.parent
        source = home / 'snapshot'
        source.mkdir()
        (source / 'loader.py').write_text('# no code')
        (home / 'start.sh').touch(mode=0o700)
        settings = dict(root=str(home), cache=str(home), key_file=str(home / 'unused'))
        model = catalog.Model('image/test', 'Image', 'ImageGen', source, settings)
        self.models[model.id] = model
        presets.save('Desk', model, self.primary, {})
        with patch.object(isolation, 'image_plan', return_value=(['preview'], {}, home)):
            previous = json.loads(self.command('--dry-run'))['trust_code']
            current = json.loads(self.command('--device', '1', '--dry-run'))['trust_code']
        self.assertNotEqual(previous, current)
        self.assertIn(current, self.command('--device', '1', '--trust-code', previous, fail=True))
