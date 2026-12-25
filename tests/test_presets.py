"""Named presets use offline model fixtures. No engines or services run here."""

from contextlib import redirect_stdout, redirect_stderr
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path

import tempfile
import unittest
import json
import sys
import io

from shoo import ShooError, selection, packages, presets, runtime, catalog, bench, gpu, cli


class PresetTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(catalog, 'CONFIG', self.home / 'config.toml'))
        self.enterContext(patch.object(runtime, 'STATE', self.home / 'state'))
        self.enterContext(patch.object(runtime, 'RUNTIME', self.home / 'run'))
        self.enterContext(patch.object(runtime, 'command', side_effect=AssertionError('No real services')))
        self.enterContext(patch.object(gpu, 'environment', return_value={}))
        self.enterContext(patch('urllib.request.build_opener', side_effect=AssertionError('Offline only')))
        self.enterContext(patch('shoo.sources.entries', return_value=[]))
        engine = self.home / 'engine'
        engine.touch(mode=0o700)
        weights = self.home / 'desk.gguf'
        weights.write_text('fixture')
        self.model = catalog.Model('desk', 'My model', 'llama.cpp', weights, dict(binary=str(engine)))
        self.models = {self.model.id: self.model}
        self.discover = self.enterContext(patch.object(catalog, 'discover', return_value=self.models))
        self.gpu = gpu.GPU(0, 'GPU', 'GPU-fixture', total=16000, cuda='12.8', cc='8.6')
        self.hardware = self.enterContext(patch.object(gpu, 'read', return_value=([self.gpu], '')))

    def test_create_rename_and_delete_with_stale_edits(self):
        first = presets.save('Чат 1', self.model, self.gpu, {'context': 4096})
        with self.assertRaisesRegex(ShooError, 'already exists'):
            presets.save('чат 1', self.model, gpu.cpu(), {})
        second = presets.save('Чат 1', self.model, self.gpu, {'context': 8192}, expected=first)
        with self.assertRaisesRegex(ShooError, 'changed'):
            presets.save('Чат 1', self.model, gpu.cpu(), {}, expected=first)
        with self.assertRaisesRegex(ShooError, 'changed'):
            presets.remove('Чат 1', expected=first)
        final = presets.save('Portable', self.model, gpu.cpu(), {}, expected=second)
        self.assertEqual(presets.items(), [final])
        presets.remove('portable', expected=final)
        self.assertEqual(presets.items(), [])
        self.assertTrue(self.model.source.is_file())
        self.assertTrue(self.model.binary.is_file())

    def test_name_is_checked_before_install_and_again_during_commit(self):
        presets.validate_name('Desk')
        self.assertFalse(presets._path().exists())
        row = presets.save('desk', self.model, self.gpu, {})
        presets.validate_name('DESK', expected=row)
        with self.assertRaisesRegex(ShooError, 'already exists'):
            presets.validate_name('DESK')
        self.model.binary.write_text('replacement engine')
        with self.assertRaisesRegex(ShooError, 'changed'):
            presets.save('desk', self.model, self.gpu, {'context': 8192}, expected=row)
        self.assertEqual(presets.items(), [row])

    def test_concurrent_updates_only_one_can_win(self):
        original = presets.save('desk', self.model, self.gpu, {})

        def update(size):
            try:
                return presets.save('desk', self.model, self.gpu, {'context': size}, expected=original)
            except ShooError:
                return None

        with ThreadPoolExecutor(2) as pool:
            rows = list(pool.map(update, [4096, 8192]))
        self.assertEqual(rows.count(None), 1)
        self.assertEqual(presets.items(), [row for row in rows if row])

    def test_bad_inputs_and_uninstalled_build_do_not_write(self):
        for name in ('', ' ', 'a/b', '\x1b[31m', '-flag', 'a' * 65):
            with self.assertRaises(ShooError):
                presets.save(name, self.model, self.gpu, {})
        for options in ({'shell': 'no'}, {'context': -1}, {'layers': True}, {'top_p': float('nan')}):
            with self.assertRaises(ShooError):
                presets.save('demo', self.model, self.gpu, options)
        with self.assertRaisesRegex(ShooError, 'Install'):
            presets.save('demo', packages.preview('qwen-05b'), gpu.cpu(), {})
        with self.assertRaisesRegex(ShooError, 'changed'):
            presets.save('demo', replace(self.model, id='absent'), gpu.cpu(), {})
        self.assertFalse(presets._path().exists())

    def test_snapshot_is_pure_and_execution_checks_files(self):
        row = presets.save('desk', self.model, self.gpu, {'context': 4096})
        self.discover.reset_mock()
        with patch.object(bench, '_stamp', side_effect=AssertionError('No file scans')), patch.object(
                selection, 'check', side_effect=AssertionError('No device discovery')):
            model, target, settings = presets.resolve(row, [replace(self.gpu, index=2)], self.models)
            self.assertEqual((model, target.uuid, target.index), (self.model, self.gpu.uuid, 2))
            settings.clear()
            self.assertEqual(row['options'], {'context': 4096})
        self.discover.assert_not_called()
        self.hardware.assert_not_called()
        self.model.source.write_text('different fixture')
        with self.assertRaisesRegex(ShooError, 'changed'):
            presets.resolve(row, [self.gpu])
        with self.assertRaisesRegex(ShooError, 'unavailable'):
            presets.resolve(row, [replace(self.gpu, uuid='GPU-other')], self.models)

    def test_disk_change_keeps_pins_but_changed_digests_require_review(self):
        model = packages.preview('qwen-05b', engine='llama-cuda')
        del model.settings['package']['preview']
        self.models[model.id] = model
        row = presets.save('Qwen', model, self.gpu, {})
        moved = replace(model, source=self.home / 'other' / model.source.name)
        self.models[moved.id] = moved
        self.assertEqual(presets.resolve(row, [self.gpu])[0], moved)
        for key in ('digest', 'revision', 'engine_digest', 'engine_version'):
            with patch.dict(moved.settings['package'], {key: 'changed'}), self.assertRaisesRegex(ShooError, 'changed'):
                presets.resolve(row, [self.gpu])
        with self.assertRaisesRegex(ShooError, 'missing'):
            presets.resolve(row, [self.gpu], {})

    def command(self, *args, fail=False):
        with patch.object(sys, 'argv', ['shoo', 'preset', *args]), redirect_stdout(io.StringIO()) as out, \
                redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cli.main(), int(fail), err.getvalue())
        return err.getvalue() if fail else out.getvalue()

    def test_cli_profiles_settings_dry_run_and_explicit_replacement(self):
        with patch.object(runtime, 'start', return_value=dict(state='active', endpoint='fixture')) as start:
            self.command('create', 'desk', 'desk', '--device', 'cpu', '--profile', 'ctx4096', '--set', 'parallel=2')
            row, = json.loads(self.command('list', '--json'))
            self.assertEqual(row['options'], dict(context=4096, parallel=2))
            plan = json.loads(self.command('run', 'desk', '--dry-run'))
            self.assertEqual(plan['device'], 'cpu')
            self.assertEqual(plan['args'][plan['args'].index('--n-gpu-layers') + 1], '0')
            start.assert_not_called()
            self.command('run', 'desk', '--replace', 'old.service', '--trust-code', 'digest')
            start.assert_called_once_with(self.model, gpu.cpu(), options=row['options'], replace='old.service',
                                          alongside=False, trust_code='digest', preset_name='desk')
            self.command('remove', 'desk')
            self.assertIn('not found', self.command('run', 'desk', fail=True))
            self.hardware.assert_not_called()

    def test_file_failure_preserves_previous_data_and_does_not_change_legacy_options(self):
        runtime.save_model_options(self.model, self.gpu, {'context': 2048})
        row = presets.save('desk', self.model, self.gpu, {})
        with patch.object(runtime, 'write_json', side_effect=OSError('failure')), self.assertRaises(OSError):
            presets.remove('desk', expected=row)
        self.assertEqual(presets.items(), [row])
        self.assertEqual(runtime.model_options(self.model, self.gpu), {'context': 2048})
        presets._path().write_text('{"schema":999}')
        with self.assertRaisesRegex(ShooError, 'Invalid'):
            presets.save('new', self.model, self.gpu, {})
        self.assertEqual(presets._path().read_text(), '{"schema":999}')
