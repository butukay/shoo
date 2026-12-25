"""CLI contract for device presets and legacy model recipes, without services."""

from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import Mock, patch
from pathlib import Path

import tempfile
import unittest
import json
import sys
import io

from shoo import ShooError, presets, runtime, layouts, catalog, cli
import shoo


class LayoutCliTests(unittest.TestCase):
    def setUp(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(catalog, 'CONFIG', home / 'config.toml'))
        self.enterContext(patch.object(runtime, 'RUNTIME', home / 'run'))
        self.enterContext(patch.object(runtime, 'STATE', home / 'state'))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No real services')))
        self.enterContext(patch('socket.socket.connect', side_effect=AssertionError('Offline only')))
        self.layouts = Mock(spec=['items', 'plan', 'apply', 'capture', 'save', 'remove'])
        self.enterContext(patch.object(shoo, 'layouts', self.layouts, create=True))
        self.current = dict(name='Desk', revision='one', models=[dict(label='Chat', model='x', device='GPU-1')])
        self.layouts.items.return_value = [self.current]
        self.plan = dict(name='Desk', fingerprint='ab' * 32, revision='one', actions=[], approvals=[])
        self.layouts.plan.return_value = self.plan

    def command(self, *args, fail=False):
        with patch.object(sys, 'argv', ['shoo', *args]), redirect_stdout(io.StringIO()) as out, \
                redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cli.main(), int(fail), err.getvalue())
        return err.getvalue() if fail else out.getvalue()

    def create_recipe(self):
        path = catalog.CONFIG.parent
        binary = path / 'launcher'
        binary.touch(mode=0o700)
        weights = path / 'weights.gguf'
        weights.write_bytes(b'fixture')
        model = catalog.Model('x', 'Chat', 'llama.cpp', weights, dict(binary=str(binary)))
        self.enterContext(patch.object(catalog, 'discover', return_value={model.id: model}))
        self.command('recipe', 'create', 'Desk', 'x', '--device', 'cpu', '--profile', 'ctx4096')

    def test_apply_requires_fingerprint_and_forwards_individual_trust(self):
        self.assertEqual(json.loads(self.command('preset', 'plan', 'Desk')), self.plan)
        result = self.command('preset', 'apply', 'Desk', '--trust-code', 'a')
        self.assertEqual(json.loads(result), self.plan)
        self.layouts.apply.assert_not_called()
        self.layouts.apply.return_value = 'Done'
        args = 'preset', 'apply', 'Desk', '--confirm', self.plan['fingerprint']
        self.assertIn('Done', self.command(*args, '--trust-code', 'a', '--trust-code', 'b'))
        self.layouts.apply.assert_called_once_with('Desk', expected=self.plan['fingerprint'], trust_codes=['a', 'b'])
        self.layouts.apply.side_effect = ShooError('Plan changed')
        self.assertIn('Plan changed', self.command(*args, fail=True))

    def test_save_uses_current_revision_and_rejects_stale_replacement(self):
        snapshot = dict(self.current, revision='two')
        self.layouts.capture.return_value = snapshot
        self.layouts.save.return_value = snapshot
        self.assertIn('--replace one', self.command('preset', 'save', 'DESK', fail=True))
        self.command('preset', 'save', 'Desk', '--replace', 'old', fail=True)
        self.layouts.capture.assert_not_called()
        self.layouts.save.assert_not_called()
        self.assertEqual(json.loads(self.command('preset', 'save', 'Desk', '--replace', 'one')), snapshot)
        self.layouts.save.assert_called_once_with(snapshot, expected=self.current)
        self.layouts.items.return_value = []
        self.command('preset', 'save', 'Desk', '--replace', 'one', fail=True)
        self.command('preset', 'save', 'Desk')
        self.layouts.save.assert_called_with(snapshot, expected=None)

    def test_recipe_aliases_and_mixed_list(self):
        self.create_recipe()
        recipe, = json.loads(self.command('recipe', 'list', '--json'))
        self.assertEqual(recipe['options'], {'context': 4096})
        layout, old = json.loads(self.command('preset', 'list', '--json'))
        self.assertEqual(layout, dict(self.current, kind='preset'))
        self.assertEqual(old, dict(recipe, kind='recipe'))
        text = self.command('preset', 'list')
        self.assertIn('preset  Desk', text)
        self.assertIn('recipe  Desk', text)
        self.assertIn('one', text)
        self.layouts.items.return_value = []
        self.assertEqual(json.loads(self.command('preset', 'list', '--json')), [recipe])
        with patch.object(runtime, 'start', return_value=dict(state='active', endpoint='fixture')) as start:
            self.command('recipe', 'run', 'Desk')
            self.command('preset', 'run', 'Desk')
            self.assertEqual(start.call_count, 2)
            self.assertEqual(start.call_args_list[0], start.call_args_list[1])
            self.assertEqual(start.call_args.kwargs['preset_name'], 'Desk')

    def test_ambiguous_remove_requires_explicit_target(self):
        self.create_recipe()
        self.assertIn('--expected one', self.command('preset', 'remove', 'desk', fail=True))
        self.command('preset', 'remove', 'DESK', '--expected', 'old', fail=True)
        self.layouts.remove.assert_not_called()
        self.command('preset', 'remove', 'Desk', '--expected', 'one')
        self.layouts.remove.assert_called_once_with('Desk', expected=self.current)
        self.layouts.items.return_value = []
        self.command('preset', 'remove', 'Desk', '--expected', 'one', fail=True)
        self.assertEqual(len(presets.items()), 1)
        self.command('recipe', 'remove', 'Desk')
        self.assertEqual(presets.items(), [])
        self.layouts.remove.assert_called_once()

    def test_device_capture_and_recipe_survive_independent_edits(self):
        self.create_recipe()
        recipe, = presets.items()
        instance = dict(model='x', label='Chat', unit='fixture.service', gpu='cpu', engine='llama.cpp',
                        state='active', preset_name='Desk', options=recipe['options'])
        with patch.object(shoo, 'layouts', layouts), patch.object(runtime, 'instances', return_value=[instance]):
            saved = json.loads(self.command('preset', 'save', 'Desk'))
            self.assertEqual(saved, layouts.items()[0])
            self.assertEqual(saved['models'][0]['recipe'], 'Desk')
            self.command('preset', 'remove', 'Desk', fail=True)
            instance['options'] = {'context': 8192}
            revised = json.loads(self.command('preset', 'save', 'Desk', '--replace', saved['revision']))
            self.assertNotEqual(revised['revision'], saved['revision'])
            self.assertEqual(revised['models'][0]['options'], instance['options'])
            self.command('preset', 'remove', 'Desk', '--expected', saved['revision'], fail=True)
            self.command('preset', 'remove', 'Desk', '--expected', revised['revision'])
            self.assertEqual(layouts.items(), [])
            self.assertEqual(presets.items(), [recipe])

    def test_no_recipe_fallback_with_unrelated_presets(self):
        self.create_recipe()
        self.layouts.items.return_value = [dict(self.current, name='Other')]
        self.assertIn('recipe remove', self.command('preset', 'remove', 'Desk', fail=True))
        self.assertEqual(len(presets.items()), 1)
        self.command('preset', 'remove', 'Other')
        self.layouts.remove.assert_called_once_with('Other', expected=self.layouts.items.return_value[0])
