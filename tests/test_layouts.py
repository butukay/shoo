"""Full preset capture, review and restore using a private fake service manager."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from unittest.mock import patch
from dataclasses import replace

import unittest
import json
import sys
import io

from shoo import ShooError, registry_sandbox, isolation, layouts, runtime, gpu, cli

if __package__:
    from . import test_runtime
else:
    import test_runtime


class DevicePresetTests(unittest.TestCase):
    def setUp(self):
        lab = self.lab = test_runtime.RuntimeTests()
        self.addCleanup(lab.doCleanups)
        lab.setUp()
        self.a, self.b, self.cpu = lab.a, lab.b, gpu.cpu()
        self.first, self.next = lab.first, lab.next
        self.enterContext(patch.object(gpu, 'environment', return_value={}))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No real commands')))
        self.enterContext(patch('urllib.request.build_opener', side_effect=AssertionError('No network')))

    def save(self):
        return layouts.save(layouts.capture('Studio'))

    def apply(self, plan=None, codes=()):
        plan = plan or layouts.plan('Studio')
        return layouts.apply('Studio', expected=plan['fingerprint'], trust_codes=codes)

    def command(self, *args):
        with patch.object(sys, 'argv', ['shoo', 'preset', *args]), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(), 0)
        return out.getvalue()

    def test_round_trip_shared_gpu_cpu_legacy_units_and_renumbering(self):
        first = runtime.start(self.first, self.a, options={'context': 4096}, preset_name='Short')
        runtime.start(self.next, self.a, alongside=True)
        runtime.start(self.first, self.b)
        runtime.start(self.next, self.cpu)
        row = json.loads(self.command('save', 'Studio'))
        self.assertEqual(len(row['models']), 4)
        self.assertNotIn(first['unit'], str(row))
        self.assertNotIn('port', str(row))
        self.assertNotIn(str(self.lab.home), str(row))
        runtime.save_model_options(self.first, self.a, {'context': 32768})
        for item in runtime.instances():
            runtime.stop(gpu.choose([self.a, self.b], item['gpu']), expected=item['unit'])
        gpu.read.return_value = ([replace(self.b, index=0), replace(self.a, index=3)], '')
        before = len(self.lab.units)
        plan = json.loads(self.command('apply', 'Studio'))
        self.assertEqual(len(self.lab.units), before)
        self.assertEqual([a['action'] for a in plan['actions']], ['start'] * 4)
        self.assertIn('GPU 3', plan['actions'][0]['device'])
        self.assertIn('4 running', self.command('apply', 'Studio', '--confirm', plan['fingerprint']))
        active = runtime.instances()
        self.assertEqual(len({r['port'] for r in active}), 4)
        restored = next(r for r in active if r['preset_name'] == 'Short')
        self.assertEqual((restored['gpu'], restored['options']), (self.a.uuid, {'context': 4096}))
        self.assertEqual({a['action'] for a in layouts.plan('studio')['actions']}, {'keep'})
        self.apply()
        self.assertEqual(len(self.lab.units), before + 4)
        layouts.remove('Studio', expected=row)
        self.assertEqual(len(runtime.instances()), 4)

    def test_keep_match_stop_surplus_replace_only_reviewed_units(self):
        runtime.start(self.first, self.a)
        runtime.start(self.next, self.b)
        self.save()
        runtime.stop(self.b)
        changed = runtime.start(self.first, self.b)
        surplus = runtime.start(self.next, self.a, alongside=True)
        outside = runtime.start(self.next, self.cpu)
        self.lab.stops.clear()
        plan = layouts.plan('Studio')
        self.assertEqual([a['action'] for a in plan['actions']], ['keep', 'stop', 'replace', 'skip'])
        self.assertFalse(self.lab.stops)
        self.apply(plan)
        self.assertCountEqual(self.lab.stops, [surplus['unit'], changed['unit']])
        self.assertIn(outside['unit'], {r['unit'] for r in runtime.instances()})

    def test_stale_snapshot_preview_and_version_never_evict_new_work(self):
        runtime.start(self.first, self.a)
        shot = layouts.capture('Studio')
        runtime.stop(self.a)
        runtime.start(self.first, self.a)
        with self.assertRaisesRegex(ShooError, 'changed'):
            layouts.save(shot)
        saved = self.save()
        runtime.stop(self.a)
        runtime.start(self.next, self.a)
        plan = layouts.plan('Studio')
        runtime.stop(self.a)
        newer = runtime.start(self.next, self.a)
        self.lab.stops.clear()
        with self.assertRaisesRegex(ShooError, 'changed'):
            self.apply(plan)
        self.assertEqual(runtime.instances()[0]['unit'], newer['unit'])
        layouts.save(layouts.capture('Studio'), expected=saved)
        with self.assertRaisesRegex(ShooError, 'changed'):
            layouts.remove('Studio', expected=saved)
        self.assertFalse(self.lab.stops)

    def test_device_absence_port_conflict_or_file_change_prevent_first_replacement(self):
        runtime.start(self.first, self.a)
        runtime.start(self.next, self.b)
        self.save()
        runtime.stop(self.a)
        runtime.stop(self.b)
        runtime.start(self.next, self.a)
        plan = layouts.plan('Studio')
        self.lab.stops.clear()
        with patch.object(gpu, 'read', return_value=([self.a], '')), self.assertRaisesRegex(ShooError, 'unavailable'):
            self.apply(plan)
        with patch.object(runtime, 'available', return_value=False), self.assertRaisesRegex(ShooError, 'external'):
            self.apply(plan)
        self.lab.file.write_text('new revision')
        with self.assertRaisesRegex(ShooError, 'changed'):
            self.apply(plan)
        self.assertFalse(self.lab.stops)

    def test_one_of_two_concurrent_approvals_becomes_stale(self):
        runtime.start(self.first, self.a)
        self.save()
        runtime.stop(self.a)
        runtime.start(self.next, self.a)
        plan = layouts.plan('Studio')
        self.lab.stops.clear()

        def apply(_):
            try:
                self.apply(plan)
                return True
            except ShooError:
                return False

        with ThreadPoolExecutor(2) as pool:
            self.assertCountEqual(list(pool.map(apply, range(2))), [True, False])
        self.assertEqual(len(self.lab.stops), 1)
        self.assertEqual(runtime.instances()[0]['model'], self.first.id)

    def test_benchmark_and_unknown_state_protection(self):
        runtime.start(self.first, self.a, owner='test')
        with self.assertRaisesRegex(ShooError, 'at least one'):
            layouts.capture('Studio')
        runtime.start(self.first, self.b)
        row = self.save()
        self.assertEqual([m['device'] for m in row['models']], [self.b.uuid])
        runtime.stop(self.b)
        other = runtime.start(self.next, self.b, owner='another')
        with self.assertRaisesRegex(ShooError, 'benchmark'):
            layouts.plan('Studio')
        runtime.stop(self.b, expected=other['unit'], owner='another')
        busy = runtime.start(self.first, self.b)
        self.lab.units[busy['unit']] = 'unknown'
        with self.assertRaisesRegex(ShooError, 'unstable'):
            layouts.plan('Studio')

    def test_trust_is_per_launch_and_sandbox_failure_leaves_existing_unit(self):
        runtime.start(self.first, self.a)
        saved = self.save()
        runtime.stop(self.a)
        runtime.start(self.next, self.a)
        self.lab.stops.clear()
        code = 'a' * 64
        with patch.object(isolation, 'fingerprint', return_value=code), patch.object(registry_sandbox, 'probe') as probe:
            plan = layouts.plan('Studio')
            self.assertEqual(plan['approvals'][0]['digest'], code)
            probe.assert_not_called()
            self.assertNotIn(code, str(saved))
            with self.assertRaisesRegex(ShooError, 'trust-code'):
                self.apply(plan)
            probe.side_effect = ShooError('no isolation')
            with self.assertRaisesRegex(ShooError, 'isolation'):
                self.apply(plan, [code])
            self.assertFalse(self.lab.stops)
            probe.side_effect = None
            self.apply(plan, [code])
            self.assertNotIn(code, layouts._path().read_text())

    def test_recheck_after_loading_protects_a_changed_second_device(self):
        runtime.start(self.first, self.a)
        runtime.start(self.next, self.b)
        self.save()
        runtime.stop(self.a)
        runtime.stop(self.b)
        runtime.start(self.first, self.b)
        plan = layouts.plan('Studio')
        wait = runtime.wait

        def intervene(*args):
            ready = wait(*args)
            runtime.stop(self.b)
            runtime.start(self.first, self.b, options={'context': 8192})
            return ready

        with patch.object(runtime, 'wait', intervene), self.assertRaisesRegex(ShooError, 'changed'):
            self.apply(plan)
        active = runtime.status_records()
        self.assertEqual(active[self.b.uuid]['options'], {'context': 8192})
        self.assertEqual(active[self.a.uuid]['model'], self.first.id)

    def test_second_launch_fails_then_retry_keeps_first(self):
        runtime.start(self.first, self.a)
        runtime.start(self.next, self.b)
        self.save()
        runtime.stop(self.a)
        runtime.stop(self.b)
        start = runtime.start

        def fail_second(model, device, **kwargs):
            if device == self.b:
                raise ShooError('fixture failure')
            return start(model, device, **kwargs)

        with patch.object(runtime, 'start', fail_second), self.assertRaisesRegex(ShooError, 'fixture failure'):
            self.apply()
        survivor, = runtime.instances()
        plan = layouts.plan('Studio')
        self.assertEqual([s['action'] for s in plan['actions']], ['keep', 'start'])
        self.apply(plan)
        self.assertIn(survivor['unit'], {r['unit'] for r in runtime.instances()})
