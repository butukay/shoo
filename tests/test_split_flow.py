"""One layer split remains a single instance in the API, resource view, presets and job guards."""

from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch
from dataclasses import replace

import unittest
import json
import sys
import io

from shoo import ShooError, resources, layouts, presets, runtime, bench, split, cli, gpu

if __package__:
    from . import test_runtime
else:
    import test_runtime


class SplitFlowTests(unittest.TestCase):
    def setUp(self):
        lab = self.lab = test_runtime.RuntimeTests()
        self.addCleanup(lab.doCleanups)
        lab.setUp()
        self.a, self.b = lab.a, lab.b
        self.enterContext(patch.object(gpu, 'environment', return_value={}))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No real launch')))

    def cli(self, *args, fail=False):
        with patch.object(sys, 'argv', ['shoo', *args]), redirect_stdout(io.StringIO()) as out, \
                redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cli.main(), int(fail), err.getvalue())
        return err.getvalue() if fail else out.getvalue()

    def test_device_order_port_and_worker_payload(self):
        for bad in ('1', '1:0', '1:-13', '0:40', 'cpu:50', '1:100', '1:5:4'):
            self.cli('start', 'first', '0', '--split', bad, '--dry-run', fail=True)
        args = ('start', 'first', '0', '--split', '1:40')
        plan = json.loads(self.cli(*args, '--dry-run'))
        self.assertEqual(plan['split']['shares'], [60, 40])
        self.assertEqual(plan['env']['CUDA_VISIBLE_DEVICES'], 'GPU-a,GPU-b')
        self.assertFalse(self.lab.units)
        with patch.object(runtime, 'command', wraps=self.lab.command) as cmd:
            self.cli(*args)
        argv = cmd.call_args.args[0]
        with patch.object(runtime, 'serve', return_value=0) as serve:
            self.cli(*argv[argv.index('_run'):])
            self.assertEqual(serve.call_args.kwargs['split'], (self.b, 40))
        self.assertEqual(len(json.loads(self.cli('instances'))), 1)
        self.assertTrue(bench._on_device('GPU-b'))
        self.assertIn('primary', self.cli('stop', '1', fail=True))
        self.assertFalse(self.lab.stops)
        self.cli('stop', '0')

    def test_recipe_override_and_layout_survive_renumbering(self):
        presets.save('Same', self.lab.first, self.b, {})
        args = ('recipe', 'run', 'Same', '--device', '0', '--split', '1:40')
        plan = json.loads(self.cli(*args, '--dry-run'))
        self.assertEqual(plan['default_device'], self.b.uuid)
        self.assertEqual(plan['split']['secondary'], self.b.uuid)
        self.cli(*args)
        layout = layouts.save(layouts.capture('Demo'))
        self.assertEqual(layout['models'][0]['split'], [self.b.uuid, 40])
        self.assertEqual(layouts.plan('Demo')['actions'][0]['action'], 'keep')
        runtime.stop(self.a)
        gpu.read.return_value = ([replace(self.a, index=2), replace(self.b, index=0)], '')
        plan = layouts.plan('Demo')
        self.assertIn('GPU 2', plan['actions'][0]['device'])
        self.assertIn('60/40', plan['actions'][0]['device'])
        runtime.start(self.lab.next, self.b)
        with self.assertRaises(ShooError):
            layouts.apply('Demo', expected=plan['fingerprint'])
        self.assertFalse(self.lab.stops[1:])
        runtime.stop(self.b)
        plan = layouts.plan('Demo')
        layouts.apply('Demo', expected=plan['fingerprint'])
        row, = runtime.instances()
        self.assertEqual(row['split'], [self.b.uuid, 40])
        self.assertEqual(row['gpu'], self.a.uuid)
        self.assertEqual(row['preset_name'], 'Same')

    def test_secondary_conflict_blocks_a_single_card_preset_and_counts_only_actual_memory(self):
        runtime.start(self.lab.first, self.b)
        layouts.save(layouts.capture('One'))
        runtime.stop(self.b)
        row = runtime.start(self.lab.next, self.a, split=(self.b, 25))
        with self.assertRaisesRegex(ShooError, 'conflict'):
            layouts.plan('One')
        stats = dict(gpus=[dict(uuid=card.uuid, processes=[dict(pid=1, unit=row['unit'], mib=amount)])
                           for card, amount in [(self.a, 2021), (self.b, 330)]])
        a, b = resources.allocations([self.a, self.b], runtime.instances(), stats)
        self.assertEqual([a['managed'], b['managed']], [2021, 330])
        self.assertFalse(b['assignments'][0]['resident'])
        self.assertTrue(b['assignments'][0]['split'])
        self.assertTrue(split.touches(row, {self.b.uuid}))
