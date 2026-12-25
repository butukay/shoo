"""Device selection and disk placement are independent. All artifacts are local fixtures."""

from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import unittest
import shutil

from shoo import registry_store as store
from shoo import ShooError, packages, registry, runtime, catalog

if __package__:
    from . import test_packages
else:
    import test_packages


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.upstream = test_packages.PackageTests()
        self.addCleanup(self.upstream.doCleanups)
        self.upstream.setUp()
        self.disk = registry.ROOT.parent / 'other disk'
        self.disk.mkdir()
        self.enterContext(patch.object(runtime, 'command', side_effect=AssertionError('No real services')))

    def model(self):
        return packages.models()['pkg/model/small/engine']

    def test_preview_pins_path_and_mount_without_creating_files(self):
        planned = packages.plan('model', storage=self.disk)
        self.assertEqual(list(self.disk.iterdir()), [])
        self.assertFalse(store.DATA.exists())
        self.assertEqual(planned['storage'], str(self.disk))
        self.assertNotEqual(planned['fingerprint'], packages.plan('model')['fingerprint'])
        self.disk.rename(self.disk.with_name('old mount'))
        self.disk.mkdir()
        with self.assertRaisesRegex(ShooError, 'approval'):
            packages.install('model', planned['trust'], expected=planned['fingerprint'], storage=self.disk)
        self.assertFalse(self.upstream.requests)
        for name in ('engine', 'service'):
            with self.assertRaises(ShooError):
                packages.plan(name, storage=self.disk)

    def test_update_and_reinstall_keep_weight_cache_on_the_selected_disk(self):
        self.upstream.install(storage=self.disk)
        self.upstream.install()
        self.assertEqual(len(self.upstream.requests), 3)
        self.assertTrue(catalog.projector(self.model()).is_relative_to(self.disk))
        self.assertTrue(self.model().binary.is_relative_to(store.DATA))
        self.assertEqual(len(list((store.DATA / 'cache').iterdir())), 1)
        self.assertEqual(len(list((self.disk / store.WEIGHTS / 'cache').iterdir())), 2)
        self.upstream.install(artifact='large')
        self.assertTrue(all(model.source.is_relative_to(self.disk) for model in packages.models().values()))
        self.upstream.next_engine()
        self.upstream.install()
        self.assertEqual(self.model().source.read_bytes(), b'fixture-2')
        self.assertTrue(self.model().source.is_relative_to(self.disk))
        row = next(r for r in packages.items() if r['id'] == 'model')
        self.assertEqual(row['installed_storage'], str(self.disk))
        with self.assertRaisesRegex(ShooError, 'move'):
            packages.plan('model', storage=store.DATA)

    def test_move_is_offline_includes_rollback_and_keeps_unmanaged_files(self):
        self.upstream.install()
        first = self.model()
        self.upstream.next_engine()
        self.upstream.install()
        second = self.model()
        note = second.source.parent / 'notes.txt'
        note.write_text('leave me alone')
        shutil.rmtree(registry.ROOT)
        preview = packages.move_plan('model', self.disk)
        self.assertEqual(preview['bytes'], len(b'fixture-1fixture-2vision'))
        with patch('urllib.request.build_opener', side_effect=AssertionError('No network')):
            packages.move('model', self.disk, expected=preview['fingerprint'])
            self.assertEqual(second.binary, self.model().binary)
            self.assertTrue(self.model().source.is_relative_to(self.disk))
            self.assertFalse(second.source.exists())
            self.assertFalse(first.source.exists())
            self.assertEqual(note.read_text(), 'leave me alone')
            self.assertEqual(len(list((store.DATA / 'cache').iterdir())), 2)
            packages.rollback('model')
            self.assertEqual(self.model().source.read_bytes(), b'fixture-1')
            self.assertTrue(self.model().source.is_relative_to(self.disk))
            self.assertEqual(first.binary, self.model().binary)
            packages.move('model', store.DATA)
            self.assertTrue(self.model().source.is_relative_to(store.DATA))
            self.assertFalse(list((self.disk / store.WEIGHTS / 'cache').iterdir()))
            packages.verify('model')
            packages.remove('model')
            self.assertTrue(note.exists())

    def test_busy_or_newly_started_model_blocks_activation(self):
        self.upstream.install()
        model = self.model()
        live = [dict(unit='unit', state='active', package=dict(id='model'))]
        with patch.object(runtime, 'instances', return_value=live), self.assertRaisesRegex(ShooError, 'Stop'):
            packages.move('model', self.disk)
        self.assertFalse(list(self.disk.iterdir()))
        with patch.object(runtime, 'instances', side_effect=[[], live]), self.assertRaisesRegex(ShooError, 'Stop'):
            packages.move('model', self.disk)
        self.assertEqual(self.model(), model)
        self.assertFalse(list((self.disk / store.WEIGHTS / 'cache').iterdir()))
        packages.verify('model')

    def test_corruption_stale_preview_and_disk_full_keep_the_original(self):
        self.upstream.install()
        planned = packages.move_plan('model', self.disk)
        self.upstream.install(artifact='large')
        before = store.read()
        with self.assertRaisesRegex(ShooError, 'changed'):
            packages.move('model', self.disk, expected=planned['fingerprint'])
        with patch.object(shutil, 'disk_usage', side_effect=[SimpleNamespace(free=50), SimpleNamespace(free=0)]), \
                self.assertRaisesRegex(ShooError, 'disk space'):
            packages.move('model', self.disk)
        self.assertFalse(list((self.disk / store.WEIGHTS / 'cache').iterdir()))
        self.assertEqual(store.read(), before)
        packages.verify('model')
        path = self.model().source
        path.chmod(0o600)
        path.write_bytes(b'changed')
        with self.assertRaisesRegex(ShooError, 'verification'):
            packages.move('model', self.disk)
        self.assertEqual(path.read_bytes(), b'changed')
        self.assertEqual(store.read(), before)

    def test_missing_or_different_disk_preserves_other_models_and_receipts(self):
        self.upstream.clone_model('other')
        self.upstream.install(storage=self.disk)
        self.upstream.install('other')
        before = store.read()
        backup = self.disk.with_name('unplugged')
        self.disk.rename(backup)
        self.disk.mkdir()
        for changed in (False, True):
            if changed:
                store.location(*store.destination(self.disk))
            self.assertEqual(list(packages.models()), ['pkg/other/small/engine'])
            self.assertTrue(next(r['dependency_error'] for r in packages.items() if r['id'] == 'model'))
            for action in (packages.verify, packages.remove, packages.install):
                with self.assertRaises(ShooError):
                    action('model')
            self.assertEqual(store.read(), before)
        self.disk.rename(backup.with_name('different'))
        backup.rename(self.disk)
        packages.verify('model')

    def test_unmanaged_and_symlink_paths_are_rejected(self):
        link = self.disk.with_name('link')
        link.symlink_to(self.disk)
        foreign = self.disk / store.WEIGHTS
        foreign.mkdir(mode=0o700)
        note = foreign / 'my file'
        note.write_text('private')
        for path in (link, self.disk, self.disk / '..', self.disk / 'missing', Path('relative')):
            with self.subTest(path=path), self.assertRaises(ShooError):
                packages.plan('model', storage=path)
        self.assertEqual(note.read_text(), 'private')
        self.assertFalse(self.upstream.requests)

    def test_volumes_do_not_lookup_network_or_automounts(self):
        remote = self.disk / 'nas'
        auto = self.disk / 'automount'
        table = {self.disk: ('ext4', True), remote: ('cifs', True), auto: ('autofs', True),
                 auto / 'share': ('ext4', True)}
        original = Path.is_symlink

        def local_only(path):
            if path in (remote, auto):
                raise AssertionError('Network lookup')
            return original(path)

        with patch.object(store, 'mounts', return_value=table), patch.object(Path, 'is_symlink', local_only):
            volumes = packages.volumes()
            self.assertEqual([r['path'] for r in volumes], [str(store.DATA), str(self.disk)])
            self.assertTrue(all(r['free'] > 0 for r in volumes))
            for path in (remote, auto / 'share'):
                with self.assertRaises(ShooError):
                    packages.plan('model', storage=path)
        self.assertFalse(store.DATA.exists())
