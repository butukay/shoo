"""Private filesystem fixtures for package and drive usage."""

from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest
import shutil
import stat
import json
import os

from shoo import registry_store as store
from shoo import storage, catalog


def local(model):
    return dict(local=True, package=None, id=model.id, kind='Weights', variants=[model])


def allocated(*paths):
    return sum(path.stat().st_blocks * 512 for path in paths)


class DiskUsageTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(store, 'DATA', self.home / 'store'))
        self.mounts = {self.home: ('ext4', True)}
        self.enterContext(patch.object(store, 'mounts', return_value=self.mounts))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No services')))
        self.enterContext(patch('socket.socket.connect', side_effect=AssertionError('Offline only')))

    def test_receipt_counts_linked_files_once_and_ignores_cache_and_notes(self):
        first, second = '1' * 32, '2' * 32
        recipe = dict(id='model', kind='models')
        old = dict(recipe=recipe, files={'a.gguf': 'a' * 64})
        new = dict(recipe=recipe, files={'a.gguf': 'a' * 64, 'b.gguf': 'b' * 64})
        with store.locked() as data:
            data['active']['model'] = second
            data['records'].update({first: old, second: new})
            data['previous']['model'] = {'model': first}
            for generation in (first, second):
                store.root(generation).mkdir()
            a = store.root(first) / 'a.gguf'
            a.write_bytes(b'fake')
            os.link(a, store.root(second) / 'a.gguf')
            b = store.root(second) / 'b.gguf'
            with b.open('wb') as stream:
                stream.seek(1024 * 1024)
                stream.write(b'fake')
            (store.root(second) / 'notes').write_text('private')
            (store.DATA / 'cache').mkdir()
            (store.DATA / 'cache' / 'unused').write_text('ignored')
            store.save(data)
        item = dict(local=False, package=dict(installed='2'), id='model', kind='Weights')
        available = dict(item, package=dict(installed=''))
        row, missing = storage.footprints([item, available])
        self.assertEqual(row, dict(bytes=allocated(a, b), path=str(store.DATA), mount=str(self.home), partial=False))
        self.assertIsNone(missing['bytes'])
        self.assertFalse(missing['partial'])
        b.unlink()
        partial, = storage.footprints([item])
        self.assertEqual(partial['bytes'], allocated(a))
        self.assertTrue(partial['partial'])

    def test_moved_managed_build_deduplicates_library_aliases_and_excludes_other_stores(self):
        disk = self.home / 'external'
        disk.mkdir()
        self.mounts[disk] = ('xfs', True)
        location = store.location(*store.destination(disk))
        generation = 'c' * 32
        names = ['runner', 'libx.so', 'libx.so.1']
        receipt = dict(location, recipe=dict(id='engine', kind='engines'), files=dict.fromkeys(names, 'a' * 64))
        folder = store.root(generation, receipt)
        folder.mkdir()
        binary, library, alias = [folder / name for name in names]
        binary.write_bytes(b'runner')
        library.write_bytes(b'lib')
        os.link(library, alias)
        with store.locked() as data:
            data['active']['engine'] = generation
            data['records'][generation] = receipt
            store.save(data)
        item = dict(local=False, id='engine', kind='Engine', package=dict(installed='1', installed_storage=str(disk)))
        row, = storage.footprints([item])
        self.assertEqual(row, dict(path=str(disk), mount=str(disk), bytes=allocated(binary, library), partial=False))
        disk.rename(self.home / 'detached')
        disk.mkdir()
        row, = storage.footprints([item])
        self.assertTrue(row['partial'])
        self.assertIsNone(row['bytes'])
        self.assertFalse(list(disk.iterdir()))

    def test_local_shards_and_projector_exclude_other_models(self):
        files = [self.home / name for name in ['chat-00001-of-00002.gguf', 'chat-00002-of-00002.gguf',
                                              'mmproj-chat.gguf', 'other.gguf', 'mmproj-other.gguf']]
        for path in files:
            path.write_bytes(b'test')
        model = catalog.Model('chat', 'Chat', 'llama.cpp', files[0], {})
        row, = storage.footprints([local(model)])
        self.assertEqual(row['bytes'], allocated(*files[:3]))
        self.assertFalse(row['partial'])
        files[1].unlink()
        row, = storage.footprints([local(model)])
        self.assertTrue(row['partial'])
        self.assertEqual(row['bytes'], allocated(files[0], files[2]))

    def test_locally_shared_shards_are_charged_once(self):
        items = []
        for name in ('fast', 'full'):
            source = self.home / name
            source.mkdir()
            shard = source / 'weights.safetensors'
            if items:
                os.link(self.home / 'fast/weights.safetensors', shard)
            else:
                shard.write_bytes(b'fake')
            (source / 'config.json').write_text('{}')
            items.append(local(catalog.Model(name, name, 'vLLM', source, {})))
        first, second = storage.footprints(items)
        self.assertEqual(second['shared_bytes'], allocated(shard))
        self.assertEqual(first['bytes'] + second['bytes'], allocated(shard, *self.home.glob('*/config.json')))

    def test_snapshot_and_binary_links(self):
        source = self.home / 'snapshots' / 'revision'
        source.mkdir(parents=True)
        blob = self.home / 'blobs' / 'weights'
        blob.parent.mkdir()
        blob.write_text('fixture')
        (source / 'part').symlink_to('../../blobs/weights')
        (source / 'component').mkdir()
        (source / 'component' / 'part').symlink_to(blob)
        (source / 'alias').symlink_to('component')
        binary = self.home / 'bin'
        binary.symlink_to(blob)
        model = catalog.Model('image', 'Image', 'ImageGen', source, {})
        engine = dict(local=True, id=str(binary), kind='Engine', package=None, variants=[])
        snapshot, launcher = storage.footprints([local(model), engine])
        self.assertEqual(snapshot['bytes'], allocated(blob))
        self.assertTrue(snapshot['partial'])
        self.assertEqual(launcher['bytes'], allocated(blob))
        self.assertTrue(launcher['partial'])
        (source / 'alias').unlink()
        self.assertFalse(storage.footprints([local(model)])[0]['partial'])

    def test_ollama_manifest_only_referenced_blobs(self):
        manifest = self.home / 'manifests' / 'runner'
        manifest.parent.mkdir()
        blobs = self.home / 'blobs'
        blobs.mkdir()
        first, second, unused = [blobs / ('sha256-' + letter * 64) for letter in 'abc']
        for path in (first, second, unused):
            path.write_bytes(b'fake')
        manifest.write_text(json.dumps(dict(config={'digest': 'sha256:' + 'a' * 64},
                                            layers=[{'digest': 'sha256:' + 'b' * 64}] * 2)))
        model = catalog.Model('ollama/demo', 'Demo', 'Ollama', self.home, {}, manifest='manifests/runner')
        row, = storage.footprints([local(model)])
        self.assertEqual(row['bytes'], allocated(manifest, first, second))
        self.assertFalse(row['partial'])

    def test_remote_and_autofs_are_never_probed_even_via_links(self):
        remote = self.home / 'remote'
        auto = self.home / 'auto'
        self.mounts.update({remote: ('nfs4', True), auto: ('autofs', True), auto / 'disk': ('ext4', True)})
        folder = self.home / 'snapshot'
        folder.mkdir()
        (folder / 'bad').symlink_to(remote / 'data')
        (folder / 'worse').symlink_to(auto / 'disk' / 'weights')
        original = Path.lstat

        def local_only(path):
            if path.is_relative_to(remote) or path.is_relative_to(auto):
                raise AssertionError('Network lookup')
            return original(path)

        model = catalog.Model('test', 'Test', 'Whisper', folder, {})
        with patch.object(Path, 'lstat', local_only):
            row, = storage.footprints([local(model)])
            volumes = storage.volumes([str(remote / 'data'), str(auto / 'disk')])
        self.assertTrue(row['partial'])
        self.assertIsNone(row['bytes'])
        self.assertEqual([v['path'] for v in volumes], [str(self.home)])

    def test_monitor_prioritizes_installed_filesystems_and_deduplicates_bind_mounts(self):
        first, second, alias, failed = (self.home / key for key in ('one', 'two', 'bind', 'missing'))
        self.mounts.update({path: ('xfs', True) for path in (first, second, alias, failed)})
        devices = {self.home: 1, first: 2, second: 3, alias: 3}

        def lookup(path, *args, **kwargs):
            if path == failed:
                raise PermissionError
            return path, SimpleNamespace(st_dev=devices[path], st_mode=stat.S_IFDIR), path

        with patch.object(storage, '_lookup', side_effect=lookup), patch.object(
                shutil, 'disk_usage', return_value=SimpleNamespace(total=100, used=80, free=19)):
            rows = storage.volumes([second / 'model'])
        self.assertEqual([row['path'] for row in rows], list(map(str, (self.home, second, first, failed))))
        self.assertEqual(rows[1], dict(path=str(second), total=100, used=80, free=19))
        self.assertIsNone(rows[-1]['used'])
        self.assertFalse(store.DATA.exists())
