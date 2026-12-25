"""Find installed CPython binaries without executing them or consulting PATH."""

from contextlib import closing
from pathlib import Path
from struct import Struct

import sqlite3
import struct
import stat
import sys
import os
import re

from . import ShooError, registry, storage

ROOT = Path('/')
PROGRAM = Struct('<IIQQQQQQ')
SECTION = Struct('<IIQQQQIIQQ')
SYMBOL = Struct('<IBBHQQ')
MACHINES = {'x86_64': 62, 'aarch64': 183}
ERRORS = (OSError, ValueError, ShooError, IndexError, struct.error)


def _matches(path, version):
    """Linux ELF64. Identify CPython's entry symbol and the linked or embedded ABI."""
    data = registry.read_limited(path, 64 << 20)
    if data[:7] != b'\x7fELF\x02\x01\x01':
        return False
    kind, machine, _, entry, segments, offset = struct.unpack_from('<HHIQQQ', data, 16)
    psize, nsegments, stride, count = struct.unpack_from('<HHHH', data, 54)
    if kind not in (2, 3) or machine != MACHINES.get(os.uname().machine) or not entry:
        return False
    if psize != PROGRAM.size or not 1 <= nsegments <= 512:
        return False
    programs = (PROGRAM.unpack_from(data, segments + i * psize) for i in range(nsegments))
    if not any(t == 1 and flags & 1 and start <= entry < start + size and pos + size <= len(data)
               for t, flags, pos, start, _, size, _, _ in programs):
        return False
    if stride != SECTION.size or not 1 <= count <= 4096:
        return False
    sections = [SECTION.unpack_from(data, offset + i * stride) for i in range(count)]
    main = False
    embedded, needed = '', set()
    for _, section, _, _, start, size, link, _, _, width in sections:
        if section not in (6, 11):  # SHT_DYNAMIC, SHT_DYNSYM
            continue
        strings, length = sections[link][4:6]
        if sections[link][1] != 3 or strings + length > len(data) or start + size > len(data):
            return False
        if width != (16 if section == 6 else SYMBOL.size) or size % width or size // width > 65536:
            return False
        for pos in range(start, start + size, width):
            if section == 6:
                tag, name = struct.unpack_from('<QQ', data, pos)
                if tag != 1:  # DT_NEEDED
                    continue
            else:
                name, _, _, index, address, _ = SYMBOL.unpack_from(data, pos)
            name += strings
            end = data.find(b'\0', name, min(name + 80, strings + length))
            if end < 0:
                continue
            value = data[name:end]
            if section == 6:
                if match := re.fullmatch(rb'libpython(3\.\d+)\.so(?:\.\d+)*', value):
                    needed.add(match[1].decode())
            elif value == b'Py_BytesMain':
                main = True
            elif value == b'Py_Version' and index:
                # A non-shared CPython exports its packed version since 3.11.
                base, file_offset, span = sections[index][3:6]
                if base <= address <= base + span - 8:
                    number, = struct.unpack_from('<Q', data, file_offset + address - base)
                    embedded = f'{number >> 24}.{number >> 16 & 255}'
    return main and (needed == {version} if needed else embedded == version)


def _rpm(path):
    for folder in ('usr/lib/sysimage/rpm', 'var/lib/rpm'):
        db = ROOT / folder / 'rpmdb.sqlite'
        if not db.is_file() or db.with_suffix('.sqlite-wal').exists():
            continue
        try:
            with closing(sqlite3.connect(db.as_uri() + '?mode=ro&immutable=1', uri=True)) as conn:
                conn.execute('PRAGMA trusted_schema = OFF')
                conn.set_progress_handler(lambda: 1, 200_000)
                query = """SELECT 1 FROM Basenames b JOIN Dirnames d USING(hnum)
                           WHERE b.key IN (?,?) AND d.key IN (?,?) LIMIT 1"""
                if conn.execute(query, (path.name, path.name.encode(), '/usr/bin/', b'/usr/bin/')).fetchone():
                    return True
        except sqlite3.Error:
            continue
    return False


def _provider(path, version):
    """Only assign an OS provider to a system executable listed in its package database."""
    if path.parent != ROOT / 'usr/bin':
        return 'local'
    relative = path.relative_to(ROOT).as_posix()
    for provider, pattern, expected in (
        ('pacman', f'var/lib/pacman/local/python*-{version}.*/files', relative),
        ('apt', f'var/lib/dpkg/info/python{version}*.list', '/' + relative),
    ):
        for listing in ROOT.glob(pattern):
            try:
                if expected.encode() in registry.read_limited(listing, 8 << 20).splitlines():
                    return provider
            except ERRORS:
                continue
    return 'dnf' if _rpm(path) else 'local'


def _candidates(version, environment, table):
    binary = 'python' + version
    if environment:
        folder = Path(environment) / 'bin'
        for name in ('python', binary, 'python3'):
            yield folder / name
    home = Path.home()
    for folder in (ROOT / 'usr/bin', ROOT / 'usr/local/bin', home / '.local/bin'):
        yield folder / binary
    data = Path(os.environ.get('XDG_DATA_HOME', home / '.local/share'))
    for base in dict.fromkeys((data, home / '.local/share')):
        try:
            root, _, _ = storage._lookup(base / 'uv/python', table)
        except ERRORS:
            continue
        for folder in sorted(root.glob(f'cpython-{version}.*'), reverse=True):
            yield folder / 'bin' / binary
    if sys.executable:
        yield Path(sys.executable)


def find(version, *, environment=None, provider=''):
    """An installed path and metadata stamp, not a launch or a grant of code trust."""
    if not isinstance(version, str) or not re.fullmatch(r'3\.[1-9]\d?', version):
        return None
    if provider not in ('', 'local', 'pacman', 'apt', 'dnf'):
        return None
    try:
        table = storage.store.mounts()
    except ERRORS:
        return None
    seen = set()
    for candidate in _candidates(version, environment, table):
        try:
            path, info, _ = storage._lookup(candidate, table)
            if path in seen or not stat.S_ISREG(info.st_mode) or not os.access(path, os.X_OK):
                continue
            seen.add(path)
            if not _matches(path, version):
                continue
            owner = _provider(path, version)
            if provider not in ('', 'local', owner):
                continue
            stamp = registry.digest([str(path), version, owner, info.st_dev, info.st_ino,
                                     info.st_size, info.st_mtime_ns, info.st_ctime_ns])
            return dict(path=str(path), version=version, provider=owner, stamp=stamp)
        except ERRORS:
            continue
    return None
