"""Generate small local archives. No real Python installation, registry access or execution."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest
import hashlib
import tarfile
import io
import os

from shoo import ShooError, python_store as python, registry_store as store


def archive(*entries, minor=12, executable=True):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode='w:gz') as tar:
        if executable:
            entry = tarfile.TarInfo(f'python/bin/python3.{minor}')
            entry.mode = 0o6755
            entry.size = 7
            tar.addfile(entry, io.BytesIO(b'fixture'))
        for name, value in entries:
            entry = tarfile.TarInfo(name)
            content = None
            if isinstance(value, bytes):
                entry.size = len(value)
                content = io.BytesIO(value)
            elif isinstance(value, str):
                entry.type = tarfile.SYMTYPE
                entry.linkname = value
            else:
                entry.type, entry.linkname = value
            tar.addfile(entry, content)
    return data.getvalue()


def spec(data, minor=12):
    version = f'3.{minor}.1'
    release = '20000101'
    name = f'cpython-{version}+{release}-x86_64-unknown-linux-gnu-install_only.tar.gz'
    url = f'{python.UPSTREAM}/{release}/{name}'.replace('+', '%2B')
    step = dict(name=name, url=url, size=len(data), sha256=hashlib.sha256(data).hexdigest())
    return dict(id=f'python3.{minor}', version=version, release=release, fetch=[step])


class StandalonePythonTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(store, 'DATA', self.home / 'store'))
        self.enterContext(patch('urllib.request.build_opener', side_effect=AssertionError('No network')))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No execution')))
        self.source = self.home / 'archive'
        self.download = store._download
        self.fetch = self.enterContext(patch.object(store, '_download', return_value=self.source))
        self.working = archive(('python/bin/python', 'python3'), ('python/bin/python3', 'python3.12'),
                               ('python/lib/alias', '../bin/python3.12'), ('python/lib/test.py', b'x' * (2**20 + 1)),
                               ('python/lib', (tarfile.DIRTYPE, '')))
        self.spec = self.prepare(self.working)

    def prepare(self, data, minor=12):
        if self.source.exists():
            self.source.unlink()
        self.source.write_bytes(data)
        return spec(data, minor)

    def test_preview_install_and_reuse_without_cache(self):
        env = os.environ.copy()
        expected = python.path(self.spec)
        self.assertIsNone(python.resolve(self.spec))
        self.assertFalse(store.DATA.exists())
        self.fetch.assert_not_called()
        self.assertEqual(python.install(self.spec), expected)
        self.fetch.assert_called_once_with(self.spec['fetch'][0], None, store.DATA)
        self.assertEqual(python.resolve(self.spec), expected)
        self.assertEqual(expected.read_bytes(), b'fixture')
        self.assertEqual(expected.stat().st_mode & 0o7777, 0o500)
        self.assertEqual((expected.parents[1] / 'lib/test.py').stat().st_mode & 0o7777, 0o400)
        for link in ('bin/python', 'bin/python3', 'lib/alias'):
            self.assertEqual((expected.parents[1] / link).resolve(strict=True), expected)
        self.source.unlink()
        self.assertTrue(python.verify(self.spec))
        self.assertEqual(python.install(self.spec), expected)
        self.assertEqual(self.fetch.call_count, 1)
        self.assertEqual(dict(os.environ), env)
        self.assertEqual(store.read()['active'], {})

    def test_verified_cache_hit_and_refusal_to_replace_an_unmanaged_directory(self):
        generation = python.path(self.spec).parents[2]
        with store.locked():
            cache = store.DATA / 'cache'
            cache.mkdir(mode=0o700)
            target = cache / self.spec['fetch'][0]['sha256']
            target.write_bytes(self.working)
            target.chmod(0o400)

        def intervening_change():
            if not generation.exists() and any(generation.parent.glob('*/python/bin/python3.12')):
                generation.mkdir(mode=0o700)

        with patch.object(store, '_download', self.download):
            with self.assertRaisesRegex(ShooError, 'changed'):
                python.install(self.spec, check=intervening_change)
            self.assertFalse(list(generation.iterdir()))
            generation.rmdir()
            python.install(self.spec)
            self.assertTrue(target.samefile(generation / python.ARCHIVE))
            target.unlink()
            self.assertTrue(python.verify(self.spec))

    def test_one_generation_under_concurrent_installs_and_existing_lock(self):
        with ThreadPoolExecutor(4) as workers:
            paths = list(workers.map(python.install, [self.spec] * 4))
        self.assertEqual(paths, [python.path(self.spec)] * 4)
        self.assertEqual(self.fetch.call_count, 1)
        with store.locked(), patch.object(store, 'locked', side_effect=AssertionError('Nested lock')):
            for minor in (11, 12, 13, 14):
                runtime = self.prepare(archive(minor=minor), minor)
                self.assertEqual(python.install(runtime, locked=True), python.path(runtime))
        self.assertTrue(python.verify(self.spec))

    def test_allowlist_is_exact_and_checked_before_writes(self):
        step = self.spec['fetch'][0]
        bad = [self.spec | {key: value} for key, value in [('id', '../../bin'), ('version', '3.13.1'),
                                                           ('release', 'abcdef'), ('fetch', []), ('run', 'script')]]
        for k, value in [('url', step['url'].replace('astral-sh', 'other')), ('url', step['url'] + '?token=key'),
                         ('url', step['url'].replace('%2B', '+')), ('name', '../runtime.tar.gz'),
                         ('size', -1), ('size', True), ('size', python.MAX_ARCHIVE + 1), ('sha256', '../digest')]:
            bad.append(self.spec | dict(fetch=[step | {k: value}]))
        for candidate in bad:
            with self.subTest(candidate=candidate), self.assertRaises(ShooError):
                python.install(candidate)
        self.fetch.assert_not_called()
        self.assertFalse(store.DATA.exists())

    def test_no_archive_escapes_special_files_or_invalid_link_graphs(self):
        for entries in [
            [('python/../escaped', b'x')], [('outside', b'x')], [('/absolute', b'x')], [('python//bad', b'x')],
            [('python/file', (tarfile.FIFOTYPE, ''))], [('python/file', (tarfile.CHRTYPE, ''))],
            [('python/file', (tarfile.LNKTYPE, 'python/bin/python3.12'))], [('python/bin/python3.12', b'other')],
            [('python/bin/escape', '../../bin')], [('python/bin/escape', '/usr/bin/python')],
            [('python/bad', 'missing')], [('python/a', 'b'), ('python/b', 'a')], [('python/bin/x', '..')],
            [('python/a', 'bin'), ('python/a/file', b'x')], [('python/a/file', b'x'), ('python/a', 'bin')],
            [('python/a', 'bin'), ('python/b', 'a/../bin/python3.12')],
        ]:
            candidate = self.prepare(archive(*entries))
            with self.subTest(entries=entries), self.assertRaises(ShooError):
                python.install(candidate)
            self.assertIsNone(python.resolve(candidate))
        self.assertFalse(list((store.DATA / 'python').iterdir()))

    def test_incomplete_corrupt_and_oversized_archives_are_never_published(self):
        self.source.write_bytes(b'changed' + self.working[7:])
        with self.assertRaisesRegex(ShooError, 'mismatch'):
            python.install(self.spec)
        for data in [b'not an archive', self.working[:-8], archive(executable=False)]:
            with self.assertRaises(ShooError):
                python.install(self.prepare(data))
        candidate = self.prepare(self.working)
        with patch.object(python, 'MAX_ENTRIES', 3), self.assertRaises(ShooError):
            python.install(candidate)
        with patch.object(python, 'MAX_BYTES', 4096), self.assertRaises(ShooError):
            python.install(candidate)
        space = SimpleNamespace(f_bavail=0, f_frsize=4096)
        with patch.object(os, 'fstatvfs', return_value=space), self.assertRaisesRegex(ShooError, 'disk space'):
            python.install(candidate)
        self.assertFalse(list((store.DATA / 'python').iterdir()))

    def test_cancel_during_staging(self):
        def cancel():
            if any((store.DATA / 'python').glob('*/python/bin/python3.12')):
                raise ShooError('cancelled')
        with self.assertRaisesRegex(ShooError, 'cancelled'):
            python.install(self.spec, check=cancel)
        self.fetch.assert_called_once_with(self.spec['fetch'][0], cancel, store.DATA)
        self.assertFalse(list((store.DATA / 'python').iterdir()))

    def test_verify_detects_every_part_of_the_private_tree(self):
        entry = python.install(self.spec)
        root = entry.parents[1]
        alias = root / 'bin/python'
        extra = root / 'lib/unexpected.py'
        extra.touch()
        with self.assertRaises(ShooError):
            python.verify(self.spec)
        extra.unlink()
        alias.unlink()
        alias.symlink_to('../lib/test.py')
        with self.assertRaises(ShooError):
            python.verify(self.spec)
        alias.unlink()
        alias.symlink_to('python3')
        self.assertTrue(python.verify(self.spec))
        lib = root / 'lib/test.py'
        lib.chmod(0o600)
        lib.write_bytes(b'modified')
        lib.chmod(0o400)
        with self.assertRaisesRegex(ShooError, 'verification failed'):
            python.verify(self.spec)
        with self.assertRaises(ShooError):
            python.install(self.spec)
        lib.unlink()
        with self.assertRaises(ShooError):
            python.verify(self.spec)
        self.assertEqual(self.fetch.call_count, 1)

    def test_build_paths_and_binary_cannot_be_substituted_by_symlinks(self):
        entry = python.install(self.spec)
        for target in (entry.parents[3], entry.parents[2], entry.parents[1], entry.parent, entry):
            moved = target.rename(self.home / 'moved')
            target.symlink_to(moved)
            with self.subTest(target=target):
                for call in (python.resolve, python.verify, python.install):
                    with self.assertRaises(ShooError):
                        call(self.spec)
            target.unlink()
            moved.rename(target)
        self.assertTrue(python.verify(self.spec))
        self.assertEqual(self.fetch.call_count, 1)
