"""Offline transfers and narrow redirect rules for inert public files."""

from urllib.request import Request
from unittest.mock import patch
from pathlib import Path
from io import BytesIO

import unittest
import tempfile
import hashlib
import stat

from shoo import registry_store as store
from shoo import ShooError


def recipe(payloads):
    fetch = [dict(name=name, size=len(data), sha256=hashlib.sha256(data).hexdigest(),
                  url='https://example.invalid/' + name) for name, data in payloads.items()]
    return dict(kind='files', id='fixture', fetch=fetch)


class FileStoreTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(store, 'DATA', self.home / 'data'))
        store.DATA.mkdir(mode=0o700)
        self.payloads = {'loader.py': b'raise RuntimeError', 'model/shard.bin': b'payload',
                         'model/nested/alias.bin': b'payload', 'model/_extra+data.pt': b'inert'}
        self.recipe = recipe(self.payloads)
        self.opener = self.enterContext(patch('urllib.request.build_opener')).return_value
        self.opener.open.side_effect = self.response

    def response(self, url, timeout):
        stream = BytesIO(self.payloads[url.removeprefix('https://example.invalid/')])
        stream.status = 200
        return stream

    def install(self, **kwargs):
        generation, files = store.stage(self.recipe, [], **kwargs)
        receipt = dict(kwargs.get('location') or {}, recipe=self.recipe, files=files)
        self.assertTrue(store.verify(generation, receipt))
        return generation, receipt, store.root(generation, receipt)

    def test_inert_payloads_share_cache_and_preserve_unmanaged_content(self):
        first, receipt, directory = self.install()
        second, other, copy = self.install()
        self.assertEqual(self.opener.open.call_count, 3)
        self.assertEqual(receipt['files'].keys(), self.payloads.keys())
        self.assertTrue((directory / 'model/shard.bin').samefile(copy / 'model/nested/alias.bin'))
        for name, data in self.payloads.items():
            path = directory / name
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o400)
        note = directory / 'model/notes'
        note.write_text('leave intact')
        store.discard(first, receipt, prune=True)
        self.assertEqual(note.read_text(), 'leave intact')
        self.assertFalse((directory / 'model/nested').exists())
        self.assertTrue(store.verify(second, other))
        store.discard(second, other, prune=True)
        self.assertFalse(copy.exists())
        self.assertEqual(list((store.DATA / 'cache').iterdir()), [])

    def test_move_uses_only_the_approved_source_and_separate_cache(self):
        generation, receipt, source = self.install()
        self.opener.open.side_effect = AssertionError('No network')
        disk = self.home / 'other'
        disk.mkdir()
        location = store.location(*store.destination(disk))
        moved, other, directory = self.install(location=location, source=source)
        self.assertTrue(directory.is_relative_to(disk))
        self.assertFalse((source / 'loader.py').samefile(directory / 'loader.py'))
        store.discard(generation, receipt, prune=True)
        self.assertTrue(store.verify(moved, other))
        self.assertFalse(source.exists())

    def test_paths_rejected_before_fetch_and_flat_packages_stay_flat(self):
        self.assertEqual(store.file_name('one/_two/item-0.1+2'), 'one/_two/item-0.1+2')
        self.assertTrue(store.file_name('a/' * 11 + 'b'))
        for name in (None, '', '..', 'a//b', './a', '/tmp', 'a/', 'a/../b', 'a/.hidden', 'a\\b',
                     'a%2fb', 'a:b', 'a\n', 'a' * 201, 'a/' * 12 + 'b'):
            with self.subTest(name=name), self.assertRaises(ShooError):
                store.file_name(name)
        duplicate = recipe({'a': b'a'})
        duplicate['fetch'] *= 2
        for bad in (duplicate, recipe({}), recipe({'a': b'a', 'a/b': b'b'}), recipe({'a/../b': b'b'})):
            with self.assertRaises(ShooError):
                store.stage(bad, [])
        with self.assertRaises(ShooError):
            store._download(self.recipe['fetch'][1], None, store.DATA)
        self.opener.open.assert_not_called()
        self.assertEqual(list(store.DATA.iterdir()), [])

    def test_tampering_does_not_remove_replacements(self):
        generation, receipt, directory = self.install()
        self.assertFalse(store.verify(generation, dict(receipt, files={})))
        path = directory / 'model/nested/alias.bin'
        path.unlink()
        path.write_bytes(b'changed')
        path.chmod(0o400)
        program = directory / 'loader.py'
        program.chmod(0o500)
        self.assertFalse(store.verify(generation, receipt))
        store.discard(generation, receipt, prune=True)
        self.assertEqual(path.read_bytes(), b'changed')
        self.assertTrue(program.exists())

    def test_no_traversal_of_symlinks_during_verification_or_removal(self):
        for name in ('model/nested/alias.bin', 'model/nested', 'model'):
            with self.subTest(name=name):
                generation, receipt, directory = self.install()
                path = directory / name
                stored = self.home / generation
                path.rename(stored)
                path.symlink_to(stored)
                self.assertFalse(store.verify(generation, receipt))
                store.discard(generation, receipt, prune=True)
                self.assertTrue(path.is_symlink())
                self.assertEqual((directory / 'model/nested/alias.bin').read_bytes(), b'payload')

    def test_offline_copy_rejects_linked_ancestors_folders_and_leaves(self):
        self.recipe = recipe({'dir/file': b'example'})
        private = self.home / 'foreign/source/dir'
        private.mkdir(parents=True)
        (private / 'file').write_bytes(b'example')
        for name in ('foreign', 'foreign/source', 'foreign/source/dir', 'foreign/source/dir/file'):
            path = self.home / name
            path.rename(self.home / 'real')
            path.symlink_to(self.home / 'real')
            with self.subTest(name=name), self.assertRaises(ShooError):
                store.stage(self.recipe, [], source=self.home / 'foreign/source')
            path.unlink()
            (self.home / 'real').rename(path)
        self.opener.open.assert_not_called()
        self.assertEqual((private / 'file').read_bytes(), b'example')
        self.assertEqual(list((store.DATA / 'cache').iterdir()), [])

    def test_existing_cache_cannot_mask_changed_source_paths(self):
        generation, receipt, directory = self.install()
        folder = directory / 'model'
        folder.rename(self.home / 'elsewhere')
        folder.symlink_to(self.home / 'elsewhere')
        self.opener.open.side_effect = AssertionError('No network')
        with self.assertRaises(ShooError):
            store.stage(self.recipe, [], source=directory)
        self.assertFalse(store.verify(generation, receipt))
        self.assertTrue((directory / 'loader.py').exists())

    def test_cancellation_keeps_completed_cache_entries_for_retry(self):
        def cancel():
            if self.opener.open.call_count == 2:
                raise ShooError('cancelled')

        with self.assertRaisesRegex(ShooError, 'cancelled'):
            store.stage(self.recipe, [], check=cancel)
        self.assertEqual([p.name for p in store.DATA.iterdir()], ['cache'])
        self.assertEqual(len(list((store.DATA / 'cache').iterdir())), 1)
        self.install()
        self.assertEqual(self.opener.open.call_count, 4)

    def test_partial_copy_cleans_the_new_cache_without_touching_the_source(self):
        path = self.home / 'source'
        path.mkdir()
        (path / 'loader.py').write_bytes(self.payloads['loader.py'])
        (path / 'model').mkdir()
        (path / 'model/shard.bin').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ShooError, 'SHA-256'):
            store.stage(self.recipe, [], source=path)
        self.assertEqual([p.name for p in store.DATA.iterdir()], ['cache'])
        self.assertEqual(list((store.DATA / 'cache').iterdir()), [])
        self.assertEqual((path / 'model/shard.bin').read_bytes(), b'corrupt')

    def test_ollama_redirect_is_scoped_to_one_source_and_cdn(self):
        def redirect(origin, target):
            request = Request('https://' + origin + '/blob')
            return store._Redirect().redirect_request(request, None, 302, '', {}, target + '?sig=private')

        origin = 'registry.ollama.ai'
        cdn = store.OLLAMA_CDN
        self.assertEqual(redirect(origin, 'https://' + cdn + '/blob').host, cdn)
        self.assertEqual(redirect('huggingface.co', 'https://cdn.hf.co/data').host, 'cdn.hf.co')
        for host, url in [('huggingface.co', 'https://' + cdn), ('evil.' + origin, 'https://' + cdn),
                          (origin, 'http://' + cdn), (origin, 'https://user@' + cdn),
                          (origin, 'https://@' + cdn), (origin, 'https://other.' + cdn),
                          (origin, 'https://' + cdn + '.invalid'), (origin, 'https://' + cdn + ':444'),
                          (origin, 'https://' + cdn + ':bad')]:
            with self.subTest(host=host, url=url), self.assertRaises(ShooError) as caught:
                redirect(host, url)
            self.assertNotIn('private', str(caught.exception))
