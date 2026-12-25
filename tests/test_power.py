from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest

from shoo import ShooError, runtime, power, gpu

UUID = 'GPU-12345678-aaaa-bbbb-cccc-123456789012'
TOKEN = 'a' * 64


class FakeDriver:
    def __init__(self):
        self.device = gpu.GPU(0, 'test', UUID, limit=240.5, minimum=100, maximum=300, default=280)
        self.writes = []
        self.allowed = True
        self.fail_after_write = False

    def read(self, uuid):
        assert uuid == UUID
        return self.device

    def permitted(self, uuid, values):
        assert uuid == UUID
        return self.allowed

    def write(self, device, watts):
        assert self.device == device
        self.writes.append(watts)
        self.device = replace(device, limit=watts)
        if self.fail_after_write:
            self.fail_after_write = False
            raise ShooError('lost acknowledgement')


class PowerTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(runtime, 'STATE', Path(directory)))
        self.driver = FakeDriver()
        self.path = runtime.STATE / 'temporary-power' / (UUID + '.json')
        self.enterContext(patch.object(gpu, 'set_power', side_effect=AssertionError('real driver')))
        self.enterContext(patch.object(gpu, 'read', side_effect=AssertionError('real driver')))

    def test_journal_before_change_and_restore_initial_on_cancel(self):
        before = runtime.STATE / 'power.json'
        before.write_text('unchanged')
        write = self.driver.write

        def checked(device, watts):
            journal = runtime.read_json(self.path, {})
            self.assertEqual((journal['original'], journal['expected']), (240.5, 180))
            write(device, watts)

        self.driver.write = checked
        with self.assertRaises(KeyboardInterrupt):
            with power.temporary(UUID, 180, TOKEN, lambda: None, driver=self.driver):
                self.assertEqual(self.driver.device.limit, 180)
                raise KeyboardInterrupt
        self.assertEqual(self.driver.writes, [180, 240.5])
        self.assertFalse(self.path.exists())
        self.assertEqual(before.read_text(), 'unchanged')

    def test_success_and_reentrant_guard_excludes_competitor(self):
        with power.guard(UUID), power.temporary(UUID, 160, TOKEN, lambda: None, driver=self.driver):
            with power.guard(UUID):
                self.assertEqual(self.driver.device.limit, 160)
            with ThreadPoolExecutor(max_workers=1) as pool:
                self.assertRaises(power.Busy, pool.submit(power.guard(UUID).__enter__).result)
        self.assertEqual(self.driver.writes, [160, 240.5])

    def test_intervention_not_overwritten(self):
        with self.assertRaisesRegex(ShooError, 'external change'):
            with power.temporary(UUID, 170, TOKEN, lambda: None, driver=self.driver):
                self.driver.device = replace(self.driver.device, limit=220)
        self.assertEqual(self.driver.writes, [170])
        self.assertEqual(self.driver.device.limit, 220)
        self.assertTrue(self.path.with_suffix('.intervention').exists())
        self.assertEqual(power.recover(self.driver), [])

    def test_lost_acknowledgement(self):
        self.driver.fail_after_write = True
        with self.assertRaisesRegex(ShooError, 'lost'):
            with power.temporary(UUID, 130, TOKEN, lambda: None, driver=self.driver):
                self.fail('unexpected trial')
        self.assertEqual(self.driver.writes, [130, 240.5])

    def test_recover_after_crash_and_retry_permission(self):
        power.durable(self.path, dict(gpu=UUID, original=200, expected=240.5, consent=TOKEN))
        self.driver.allowed = False
        self.assertTrue(power.recover(self.driver))
        self.assertEqual(self.driver.writes, [])
        self.assertTrue(self.path.exists())
        with self.assertRaises(ShooError), power.guard(UUID):
            self.fail()
        self.driver.allowed = True
        self.assertFalse(power.recover(self.driver))
        self.assertEqual(self.driver.writes, [200])
        self.assertFalse(self.path.exists())

    def test_refuse_unknown_unavailable_unapproved_or_busy(self):
        def busy():
            raise ShooError('busy')

        for watts, token, idle in [(500, TOKEN, lambda: None), (120, '', lambda: None),
                                   (180, TOKEN, busy), (None, TOKEN, lambda: None)]:
            with self.subTest(watts=watts), self.assertRaises(ShooError):
                with power.temporary(UUID, watts, token, idle, driver=self.driver):
                    self.fail()
        self.driver.allowed = False
        with self.assertRaises(ShooError), power.temporary(UUID, 210, TOKEN, lambda: None, driver=self.driver):
            self.fail()
        self.assertEqual(self.driver.writes, [])

    def test_nvml_counter_reset_and_missing_power(self):
        points = [dict(time=0, energy_mj=1200, draw=10), dict(time=2, energy_mj=5700, draw=20)]
        self.assertEqual(power.metrics(points)['joules'], 4.5)
        points[1]['energy_mj'] = 1
        data = power.metrics(points)
        self.assertEqual((data['source'], data['joules'], data['counter_reset']), ('integral W', 30, True))
        points[1]['draw'] = None
        self.assertIsNone(power.metrics(points)['joules'])

    def test_external_change_before_write_is_not_restored(self):
        def read(uuid):
            if self.path.is_file():
                self.driver.device = replace(self.driver.device, limit=190)
            return self.driver.device

        self.driver.read = read
        with self.assertRaisesRegex(ShooError, 'before the update'):
            with power.temporary(UUID, 190, TOKEN, lambda: None, driver=self.driver):
                self.fail()
        self.assertEqual(self.driver.writes, [])
        self.assertEqual(self.driver.device.limit, 190)
        self.assertFalse(self.path.exists())

    def test_orphaned_grant_cannot_invoke_driver(self):
        power.durable(self.path, dict(gpu=UUID, original=200, expected=240.5, consent=TOKEN, job='f' * 16))
        with patch.object(power.Driver, 'permitted', side_effect=AssertionError('no sudo')):
            self.assertTrue(power.recover())
        self.assertTrue(self.path.exists())
