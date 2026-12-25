"""Local engines and servers share program files without sharing ownership."""

from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest
import os

from shoo import registry_store as store
from shoo import storage


def component(kind, *paths):
    location = str(paths[0]) if paths else ''
    return dict(local=True, kind=kind, id='example', path=location, package=None, payload=list(map(str, paths)))


def allocated(*files):
    return sum(file.stat().st_blocks * 512 for file in files)


class LocalSizes(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.mounts = {self.home: ('ext4', True)}
        self.enterContext(patch.object(store, 'mounts', return_value=self.mounts))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No services')))
        self.enterContext(patch('socket.socket.connect', side_effect=AssertionError('No network')))

    def test_explicit_components_count_shared_env_and_hard_links_once(self):
        env = self.home / '.venv'
        lib = env / 'lib'
        lib.mkdir(parents=True)
        a, b = lib / 'large.so', lib / 'alias.so'
        with a.open('wb') as stream:
            stream.seek(2 ** 20)
            stream.write(b'a')
        os.link(a, b)
        engine = self.home / 'start.sh'
        engine.write_text('fixture')
        root = self.home / 'tool'
        root.mkdir()
        launcher = root / 'server.py'
        launcher.write_text('fixture')
        os.link(a, root / 'linked.so')
        first = component('Engine', engine, env, a)
        second = component('MCP', root, env)
        third = component('MCP', env)
        with patch.object(storage, '_payload', wraps=storage._payload) as reader:
            rows = storage.footprints([first, second, third])
        self.assertEqual(len([c for c in reader.call_args_list if c.args[0] == env]), 1)
        self.assertEqual([r['bytes'] for r in rows], [allocated(engine, a), allocated(launcher), 0])
        self.assertEqual([r['shared_bytes'] for r in rows], [0, allocated(a), allocated(a)])
        self.assertEqual(rows[1]['path'], str(root))
        self.assertTrue(all(not r['partial'] and r['mount'] == str(self.home) for r in rows))
        a.write_bytes(b'')
        row, = storage.footprints([third])
        self.assertEqual(row['bytes'], 0)
        self.assertEqual(row['shared_bytes'], 0)

    def test_skip_private_data_symlinks_and_nested_mounts(self):
        root = self.home / 'server'
        root.mkdir()
        code = root / 'tool.py'
        code.write_text('fixture')
        for name in ['.env', '.local', '.config', 'secrets', 'data', 'cache', 'credentials', 'keys.pem', 'api-key.txt']:
            folder = root / name
            folder.mkdir()
            (folder / 'miss').write_text('must be excluded')
        remote = root / 'remote'
        self.mounts[remote] = ('autofs', True)
        remote.mkdir()
        (remote / 'unknown').write_text('excluded')
        outside = self.home / 'outside'
        outside.mkdir()
        private = outside / 'unknown'
        private.write_text('excluded')
        (root / 'linked').symlink_to(outside, target_is_directory=True)
        (root / 'alias').symlink_to(private)
        item = component('MCP', root, root / 'linked', root / 'alias', remote)
        with patch('os.scandir', wraps=os.scandir) as scans, patch('builtins.open', side_effect=AssertionError):
            row, = storage.footprints([item])
        self.assertEqual(scans.call_count, 1)
        self.assertTrue(row['partial'])
        self.assertEqual(row['bytes'], allocated(code))

    def test_partial_or_missing_and_multiple_disks(self):
        disk = self.home / 'ssd'
        disk.mkdir()
        self.mounts[disk] = ('xfs', True)
        first, second = self.home / 'runner', disk / 'lib.so'
        for file in (first, second):
            file.write_text('test')
        item = component('Engine', first, second, self.home / 'missing')
        empty = dict(local=True, kind='MCP', id='example', path=str(self.home), package=None)
        older = dict(local=True, kind='Engine', id=str(first), package=None)
        row, blank, legacy = storage.footprints([item, empty, older])
        self.assertEqual(row['bytes'], allocated(first, second))
        self.assertEqual(row['mount'], '')
        self.assertTrue(row['partial'])
        self.assertIsNone(blank['bytes'])
        self.assertTrue(blank['partial'])
        self.assertEqual(legacy['bytes'], allocated(first))
        self.assertTrue(legacy['partial'])

    def test_scan_budget_limits_all_program_trees_in_one_poll(self):
        root = self.home / 'large'
        root.mkdir()
        a, b = root / 'a', root / 'b'
        for file in [a, b]:
            file.write_text('fixture')
        with patch.object(storage, 'PROGRAM_LIMIT', 2):
            row, other = storage.footprints([component('Engine', root), component('MCP', b)])
        self.assertTrue(row['partial'])
        self.assertEqual(row['bytes'], allocated(a))
        self.assertTrue(other['partial'])
        self.assertIsNone(other['bytes'])
