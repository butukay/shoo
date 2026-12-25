"""Interpreter discovery is limited to inert ELF fixtures or this test runner."""

from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest
import sqlite3
import struct
import sys
import os

from shoo import interpreters


def executable(path, version='3.12', *, static=False, main=True, machine=None):
    """ELF64 section metadata only. Never invoke these deliberately inert files."""
    arch = machine or interpreters.MACHINES[os.uname().machine]
    ident = b'\x7fELF\x02\x01\x01'.ljust(16, b'\0')
    strings = b'\0Py_BytesMain\0Py_Version\0libpython' + version.encode() + b'.so.1.0\0'
    symbols = struct.pack('<IBBHQQ', 1 if main else 0, 0x12, 0, 0, 0, 0)
    if static:
        symbols += struct.pack('<IBBHQQ', strings.index(b'Py_Version'), 0x11, 0, 3, 0x4000, 8)
        tail = struct.pack('<Q', 0x03000000 | int(version[2:]) << 16)
    else:
        tail = struct.pack('<QQ', 1, strings.index(b'libpython'))
    header = struct.pack('<16sHHIQQQIHHHHHH', ident, 3, arch, 1, 0x4000, 64, 120, 0, 64, 56, 1, 64, 4, 0)
    header += struct.pack('<IIQQQQQQ', 1, 5, 0, 0x4000, 0, 64, 64, 4096)
    contents = b''
    sections = bytes(64)
    for kind, blob, link, width in [(3, strings, 0, 0), (11, symbols, 1, 24),
                                    (1 if static else 6, tail, 0 if static else 1, 0 if static else 16)]:
        sections += struct.pack('<IIQQQQIIQQ', 0, kind, 2, 0x4000, 376 + len(contents), len(blob), link, 0, 1, width)
        contents += blob
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + sections + contents)
    path.chmod(0o700)
    return path


@unittest.skipUnless(os.uname().machine in ('x86_64', 'aarch64'), 'Linux ELF64 fixture')
class InterpreterTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.home = self.base / 'home'
        self.home.mkdir()
        self.root = self.base / 'system'
        self.path = self.root / 'usr/bin/python3.12'
        self.env = self.home / 'env'
        self.own = Path(sys.executable).resolve()
        self.enterContext(patch.object(interpreters, 'ROOT', self.root))
        self.enterContext(patch.object(sys, 'executable', ''))
        self.enterContext(patch.dict(os.environ, HOME=str(self.home), PATH=str(self.home / 'untrusted'),
                                     XDG_DATA_HOME=str(self.home / 'xdg')))
        self.mounts = {self.base: ('ext4', True)}
        self.enterContext(patch.object(interpreters.storage.store, 'mounts', return_value=self.mounts))
        for target in ('subprocess.Popen', 'os.system', 'socket.socket.connect', 'urllib.request.build_opener'):
            self.enterContext(patch(target, side_effect=AssertionError(f'Disallowed operation · {target}')))

    def test_environment_symlink_precedes_system_then_plain_uv_fallback(self):
        system = executable(self.path)
        uv = executable(self.home / '.local/share/uv/python/cpython-3.12.7-linux-x86_64-gnu/bin/python3.12')
        link = self.env / 'bin/python'
        link.parent.mkdir(parents=True)
        link.symlink_to(os.path.relpath(uv, link.parent))
        row = interpreters.find('3.12', environment=self.env)
        self.assertEqual(row['path'], str(uv))
        self.assertEqual(row['version'], '3.12')
        self.assertEqual(row['provider'], 'local')
        self.assertRegex(row['stamp'], r'^[0-9a-f]{64}$')
        self.assertEqual(interpreters.find('3.12')['path'], str(system))
        self.assertIsNone(interpreters.find('3.12', environment=self.env, provider='apt'))
        system.unlink()
        self.assertEqual(interpreters.find('3.12'), row)
        uv.unlink()
        self.assertIsNone(interpreters.find('3.12', environment=self.env))

    def test_static_interpreter_and_current_python_fallback(self):
        runner = executable(self.home / '.local/bin/python3.12', static=True)
        self.assertEqual(interpreters.find('3.12')['path'], str(runner))
        self.assertIsNone(interpreters.find('3.13'))
        runner.unlink()
        self.mounts[Path('/')] = ('ext4', True)
        with patch.object(sys, 'executable', str(self.own)):
            version = f'{sys.version_info.major}.{sys.version_info.minor}'
            row = interpreters.find(version)
            self.assertEqual(row['path'], str(self.own))
            self.assertEqual(row['version'], version)
            self.assertEqual(row['provider'], 'local')

    def test_no_path_search_scripts_renamed_foreign_or_invalid_python(self):
        executable(self.home / 'untrusted/python3.12')
        self.assertIsNone(interpreters.find('3.12'))
        for data in (b'#!/bin/sh\nexit 0', b'\x7fELF\x02\x01\x01', b'Py_BytesMain\0libpython3.12.so.1.0\0'):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_bytes(data)
            self.path.chmod(0o700)
            self.assertIsNone(interpreters.find('3.12'))
        for kwargs in (dict(version='3.13'), dict(main=False), dict(machine=1)):
            executable(self.path, **kwargs)
            with self.subTest(kwargs=kwargs):
                self.assertIsNone(interpreters.find('3.12'))
        executable(self.path).chmod(0o600)
        self.assertIsNone(interpreters.find('3.12'))
        self.path.chmod(0o700)
        for version in ('../python', '3.12/../../bin', '3.012', '3.12.1', '*', None):
            self.assertIsNone(interpreters.find(version))
        self.assertIsNone(interpreters.find('3.12', provider='unknown'))

    def test_local_provider_accepts_pacman_and_metadata_changes_invalidate_stamp(self):
        executable(self.path)
        listing = self.root / 'var/lib/pacman/local/python312-3.12.6-2/files'
        listing.parent.mkdir(parents=True)
        listing.write_text('%FILES%\nusr/bin/python3.120\n')
        self.assertIsNone(interpreters.find('3.12', provider='pacman'))
        listing.write_text('%FILES%\nusr/bin/python3.12\n')
        row = interpreters.find('3.12', provider='local')
        self.assertEqual(row['provider'], 'pacman')
        self.assertEqual(row, interpreters.find('3.12', provider='pacman'))
        self.assertIsNone(interpreters.find('3.12', provider='dnf'))
        self.path.unlink()
        executable(self.path)
        self.assertNotEqual(row['stamp'], interpreters.find('3.12')['stamp'])

    def test_dpkg_only_accepts_a_listing_for_the_actual_system_binary(self):
        system = executable(self.path)
        first = executable(self.env / 'bin/python')
        listing = self.root / 'var/lib/dpkg/info/python3.12-minimal:amd64.list'
        listing.parent.mkdir(parents=True)
        listing.write_text('/usr/bin/python3.12\n')
        self.assertEqual(interpreters.find('3.12', environment=self.env)['path'], str(first))
        row = interpreters.find('3.12', environment=self.env, provider='apt')
        self.assertEqual(row['path'], str(system))
        self.assertEqual(row['provider'], 'apt')
        system.unlink()
        self.assertIsNone(interpreters.find('3.12', environment=self.env, provider='apt'))

    def test_read_only_rpm_index_requires_matching_package_and_directory(self):
        executable(self.path)
        db = self.root / 'usr/lib/sysimage/rpm/rpmdb.sqlite'
        db.parent.mkdir(parents=True)
        conn = sqlite3.connect(db)
        try:
            conn.executescript("""
                CREATE TABLE Basenames (key BLOB, hnum INTEGER, idx INTEGER);
                CREATE TABLE Dirnames (key BLOB, hnum INTEGER, idx INTEGER);
                INSERT INTO Basenames VALUES ('python3.12', 3, 1);
                INSERT INTO Dirnames VALUES ('/usr/bin/', 2, 0);
            """)
            self.assertIsNone(interpreters.find('3.12', provider='dnf'))
            conn.execute('INSERT INTO Dirnames VALUES (?, 3, 0)', (b'/usr/bin/',))
            conn.commit()
        finally:
            conn.close()
        before = db.read_bytes()
        self.assertEqual(interpreters.find('3.12')['provider'], 'dnf')
        self.assertEqual(db.read_bytes(), before)
        self.assertEqual(list(db.parent.iterdir()), [db])
        db.write_text('broken database')
        self.assertEqual(interpreters.find('3.12')['provider'], 'local')

    def test_do_not_probe_remote_targets_even_through_symlinks(self):
        link = self.env / 'bin/python'
        link.parent.mkdir(parents=True)
        remote = self.home / 'remote'
        self.mounts[remote] = ('autofs', True)
        link.symlink_to(remote / 'bin/python3.12')
        uv = self.home / 'xdg/uv'
        uv.parent.mkdir()
        uv.symlink_to(remote, target_is_directory=True)
        original = Path.lstat

        def local_only(path):
            if path.is_relative_to(remote):
                raise AssertionError('Autofs lookup')
            return original(path)

        with patch.object(Path, 'lstat', local_only):
            self.assertIsNone(interpreters.find('3.12', environment=self.env))
