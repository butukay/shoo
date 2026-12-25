"""Offline moves of installed engine builds and managed MCP packages."""

from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import unittest
import shutil
import stat

from shoo import ShooError, registry_sandbox, packages, registry, runtime, mcp, gpu
from shoo import registry_store as store

if __package__:
    from . import test_packages
else:
    import test_packages


class MoveComponentsTests(unittest.TestCase):
    def setUp(self):
        self.upstream = test_packages.PackageTests()
        self.addCleanup(self.upstream.doCleanups)
        self.upstream.setUp()
        self.disk = registry.ROOT.parent / 'other disk'
        self.disk.mkdir()
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No real services')))
        self.enterContext(patch.object(registry_sandbox, '_base', return_value=[]))
        self.enterContext(patch.object(gpu, 'environment', return_value={}))

    def model(self, name='model'):
        return packages.models()[f'pkg/{name}/small/engine']

    def folder(self, name):
        data = store.read()
        key = data['active'][name]
        return store.root(key, data['records'][key])

    def test_move_shared_engine_with_all_versions_libraries_and_rollback(self):
        self.upstream.clone_model('other')
        self.upstream.install()
        self.upstream.install('other')
        old = self.model()
        note = old.binary.parent / 'user.txt'
        note.write_text('leave me alone')
        preview = packages.move_plan('engine', self.disk)
        self.assertEqual(preview['kind'], 'engines')
        self.assertEqual(preview['bytes'], len(test_packages.FAKE_ENGINE) + len(b'shared'))
        self.assertFalse(list(self.disk.iterdir()))
        with patch('urllib.request.build_opener', side_effect=AssertionError('No network')):
            packages.move('engine', self.disk, expected=preview['fingerprint'])
            moved = self.model()
            self.assertEqual(moved.binary, self.model('other').binary)
            self.assertTrue(moved.binary.is_relative_to(self.disk))
            self.assertEqual(moved.source, old.source)
            self.assertFalse(old.binary.exists())
            self.assertEqual(note.read_text(), 'leave me alone')
            self.assertFalse((moved.binary.parent / note.name).exists())
            self.assertEqual(stat.S_IMODE(moved.binary.stat().st_mode), 0o500)
            link = moved.binary.parent / 'libfake.so'
            self.assertTrue(link.samefile(moved.binary.parent / 'libfake.so.1'))
            self.assertEqual(stat.S_IMODE(link.stat().st_mode), 0o400)
            self.assertIn(str(moved.binary), runtime.launch_plan(moved, gpu.cpu(), 50021)[0])
            self.assertEqual(packages.plan('engine')['storage'], '')
            self.assertEqual(packages.plan('engine')['installed_storage'], str(self.disk))
            self.assertEqual(packages.plan('model')['storage'], str(store.DATA))
            self.upstream.install('engine')
        self.upstream.next_engine()
        self.upstream.install()
        self.assertNotEqual(self.model().binary, moved.binary)
        self.assertTrue(self.model().binary.is_relative_to(self.disk))
        self.assertEqual(self.model('other').binary, moved.binary)
        requests = self.upstream.requests.copy()
        shutil.rmtree(registry.ROOT)
        with patch('urllib.request.build_opener', side_effect=AssertionError('No network')):
            packages.move('engine', store.DATA)
            one = self.model('other').binary
            two = self.model().binary
            self.assertNotEqual(one, two)
            self.assertTrue(all(b.is_relative_to(store.DATA) for b in (one, two)))
            self.assertFalse(moved.binary.exists())
            self.assertTrue((one.parent / 'libfake.so').samefile(one.parent / 'libfake.so.1'))
            packages.verify('engine')
            packages.rollback('model')
            self.assertEqual(self.model().binary, one)
            packages.rollback('model')
            self.assertEqual(self.model().binary, two)
            packages.remove('model')
            packages.remove('other')
            packages.remove('engine')
            self.assertFalse(one.exists() or two.exists())
            self.assertEqual(self.upstream.requests, requests)

    def test_mcp_move_rechecks_service_and_keeps_sandbox_and_trust(self):
        self.upstream.install('service')
        unit = 'shoo-mcp-service.service'
        idle = {unit: dict(ActiveState='inactive')}
        live = {unit: dict(ActiveState='active')}
        old = self.folder('service')
        before = store.read()
        for states in ([{}], [live], [idle, live]):
            with patch.object(mcp, '_unit_states', side_effect=states), self.assertRaisesRegex(ShooError, 'running'):
                packages.move('service', self.disk)
            self.assertEqual(store.read(), before)
            self.assertTrue(old.exists())
        with patch.object(mcp, '_unit_states', return_value=idle):
            with patch('urllib.request.build_opener', side_effect=AssertionError('No network')):
                packages.move('service', self.disk)
                moved = self.folder('service')
                self.assertTrue(moved.is_relative_to(self.disk))
                self.assertFalse(old.exists())
                self.assertIn(str(moved / 'example'), packages.servers()['service'].command)
                self.assertFalse(packages.plan('service')['trust'])
                self.upstream.install('service')
            self.upstream.next_engine()
            self.upstream.install('service')
            self.assertNotEqual(moved, self.folder('service'))
            self.assertTrue(self.folder('service').is_relative_to(self.disk))
            packages.move('service', store.DATA)
            packages.rollback('service')
            self.assertIn(str(self.folder('service') / 'example'), packages.servers()['service'].command)
            self.assertEqual(packages.plan('service')['installed'], '1')
            packages.verify('service')
            packages.remove('service')
            self.assertNotIn('service', packages.servers())

    def test_busy_or_swapped_device_cannot_replace_dependencies(self):
        self.upstream.install()
        before = store.read()
        busy = [dict(unit='worker', state='active', package=dict(id='other', engine='engine'))]
        for states in ([busy], [[], busy]):
            with patch.object(runtime, 'instances', side_effect=states), self.assertRaisesRegex(ShooError, 'Stop'):
                packages.move('engine', self.disk)
            self.assertEqual(store.read(), before)
        plan = packages.plan('model')
        packages.move('engine', self.disk)
        with self.assertRaisesRegex(ShooError, 'approval'):
            packages.install('model', expected=plan['fingerprint'])
        self.disk.rename(self.disk.with_name('offline'))
        self.disk.mkdir()
        self.assertFalse(packages.models())
        items = {item['id']: item for item in packages.items()}
        for name in ('model', 'engine'):
            self.assertTrue(items[name]['dependency_error'])
        self.assertEqual(items['engine']['installed_storage'], str(self.disk))
        self.assertFalse(items['service']['dependency_error'])
        for action in (packages.install, packages.verify, packages.remove):
            with self.assertRaises(ShooError):
                action('engine')

    def test_binary_corruption_wrong_permissions_or_no_space_block_commit(self):
        self.upstream.install('engine')
        original = self.folder('engine')
        binary = original / 'example'
        before = store.read()
        with patch.object(shutil, 'disk_usage', return_value=SimpleNamespace(free=0)), self.assertRaisesRegex(
                ShooError, 'space'):
            packages.move('engine', self.disk)
        binary.chmod(0o700)
        with self.assertRaisesRegex(ShooError, 'permissions'):
            packages.move('engine', self.disk)
        binary.write_bytes(b'changed')
        binary.chmod(0o500)
        with self.assertRaisesRegex(ShooError, 'verification'):
            packages.move('engine', self.disk)
        self.assertEqual(store.read(), before)
        self.assertEqual(binary.read_bytes(), b'changed')
        self.assertFalse([p for p in (self.disk / store.WEIGHTS).iterdir() if p.is_dir()])
