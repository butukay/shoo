"""Private, content-addressed CPython dependencies. Never execute archive contents."""

from contextlib import contextmanager, nullcontext
from pathlib import Path

import tempfile
import hashlib
import tarfile
import stat
import gzip
import zlib
import os
import re

from .registry import require, fields, token, SHA256
from . import ShooError, registry_store as store

UPSTREAM = 'https://github.com/astral-sh/python-build-standalone/releases/download'
MAX_ARCHIVE = 256 << 20
MAX_BYTES = 1 << 30
MAX_ENTRIES = 65536
ARCHIVE = 'source.tar.gz'


def validate(spec):
    fields(spec, ['id', 'version', 'release', 'fetch'])
    token(spec.get('id'), r'python3\.1[1-4]')
    token(spec.get('release'), r'[0-9]{8}')
    token(spec.get('version'), re.escape(spec['id'][6:]) + r'\.[0-9]{1,3}')
    steps = spec.get('fetch')
    require(isinstance(steps, list) and len(steps) == 1, 'Expected one pinned Python archive.')
    step = steps[0]
    fields(step, ['name', 'url', 'size', 'sha256'])
    token(step['sha256'], SHA256)
    require(type(step['size']) is int and 0 < step['size'] <= MAX_ARCHIVE, 'Invalid Python archive size.')
    name = f'cpython-{spec["version"]}+{spec["release"]}-x86_64-unknown-linux-gnu-install_only.tar.gz'
    url = f'{UPSTREAM}/{spec["release"]}/{name}'
    require(step['name'] == name and step['url'] == url.replace('+', '%2B'),
            'Expected an exact python-build-standalone release URL.')
    return step


def path(spec):
    return store.DATA / 'python' / validate(spec)['sha256'] / 'python/bin' / spec['id']


@contextmanager
def _directory(parts, parent=None, *, create=False):
    """Walk relative to held directory descriptors. Never traverse a symlink."""
    fd = None
    try:
        for name in parts:
            base = parent if fd is None else fd
            if create:
                try:
                    os.mkdir(name, 0o700, dir_fd=base)
                except FileExistsError:
                    pass
            child = os.open(name, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=base)
            if fd is not None:
                os.close(fd)
            fd = child
            info = os.fstat(fd)
            require(info.st_uid == os.getuid() and not info.st_mode & 0o077, 'Expected private Python storage.')
        yield fd
    finally:
        if fd is not None:
            os.close(fd)


def resolve(spec):
    """Fast presence check for planning. Use verify before explicit launch."""
    binary = path(spec)
    try:
        with _directory((store.DATA, 'python', binary.parents[2].name)) as root:
            try:
                archive = os.stat(ARCHIVE, dir_fd=root, follow_symlinks=False)
                require(stat.S_ISREG(archive.st_mode) and archive.st_size == spec['fetch'][0]['size'],
                        'Invalid managed Python archive.')
                with _directory(('python', 'bin'), root) as folder:
                    info = os.stat(binary.name, dir_fd=folder, follow_symlinks=False)
                    require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and info.st_nlink == 1
                            and stat.S_IMODE(info.st_mode) == 0o500, 'Invalid managed Python executable.')
            except FileNotFoundError:
                raise ShooError('Incomplete managed Python build.') from None
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ShooError(f'Cannot inspect Python storage · {exc}') from None
    return binary


class _Gzip(gzip.GzipFile):
    def read(self, size=-1):
        # Also bound tar extension records before tarfile allocates memory for them.
        require(0 <= size <= 1 << 20 and self.tell() <= MAX_BYTES, 'Oversized Python archive.')
        return super().read(size)


def _parts(name):
    parts = tuple(name.split('/'))
    require(0 < len(name) <= 1024 and len(parts) <= 32 and name.isprintable() and '\\' not in name
            and parts[0] == 'python' and not {'', '.', '..'}.intersection(parts), 'Unsafe Python archive path.')
    return parts


def _links(entries):
    """Resolve the graph in memory before creating any link. No link may be a parent during extraction."""
    for name, (kind, target) in entries.items():
        if kind != 'link':
            continue
        seen = set()
        current = name
        while entries[current][0] == 'link':
            require(current not in seen and len(seen) < 40, 'Cyclic or excessive Python archive links.')
            seen.add(current)
            parts = list(current[:-1])
            for part in entries[current][1].split('/'):
                require(part and entries.get(tuple(parts), (None,))[0] == 'dir', 'Invalid Python symlink path.')
                if part == '..':
                    require(len(parts) > 1, 'Python symlink escapes its package.')
                    parts.pop()
                elif part != '.':
                    parts.append(part)
            current = tuple(parts)
            require(current in entries, 'Missing Python symlink target.')
        require(name[:len(current)] != current, 'Python symlink points at an ancestor.')
        yield name, target


@contextmanager
def _output(root, name, size, mode):
    with _directory(name[:-1], root, create=True) as parent:
        capacity = os.fstatvfs(parent)
        require(capacity.f_bavail * capacity.f_frsize >= size, 'Not enough disk space for Python.')
        fd = os.open(name[-1], os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode, dir_fd=parent)
        with os.fdopen(fd, 'wb') as dst:
            yield dst
            dst.flush()
            os.fsync(dst.fileno())


def _tar(stream, root, entry, write, check):
    entries, seen = {}, set()
    total = 0
    with _Gzip(fileobj=stream, mode='rb') as data, tarfile.open(fileobj=data, mode='r:') as archive:
        for i, member in enumerate(archive):
            if check:
                check()
            name = _parts(member.name)
            total += member.size
            require(i < MAX_ENTRIES and 0 <= member.size <= MAX_ARCHIVE and total <= MAX_BYTES
                    and not member.issparse(), 'Oversized or sparse Python archive.')
            require(name not in seen and (name not in entries or member.isdir()), 'Duplicate Python archive path.')
            seen.add(name)
            require(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) or member.size == 0,
                    'Unexpected payload in Python archive.')
            for depth in range(1, len(name)):
                parent = name[:depth]
                require(entries.setdefault(parent, ('dir', None))[0] == 'dir', 'Invalid Python archive parent.')
            require(len(entries) < MAX_ENTRIES, 'Too many Python archive paths.')
            if member.isdir():
                entries[name] = ('dir', None)
                if write:
                    with _directory(name, root, create=True):
                        pass
            elif member.issym():
                require(len(name) > 1 and 0 < len(member.linkname) <= 1024 and member.linkname.isprintable()
                        and '\\' not in member.linkname, 'Unsafe Python symlink target.')
                entries[name] = ('link', member.linkname)
            else:
                require(len(name) > 1 and member.type in (tarfile.REGTYPE, tarfile.AREGTYPE),
                        'Expected a regular Python archive file.')
                require(name != ('python', 'bin', entry) or member.size > 0, 'Empty Python executable.')
                mode = 0o500 if member.mode & 0o111 else 0o400
                digest = hashlib.sha256()
                output = _output(root, name, member.size, mode) if write else nullcontext()
                with archive.extractfile(member) as src, output as dst:
                    for chunk in store._chunks(src, check):
                        digest.update(chunk)
                        if write:
                            dst.write(chunk)
                entries[name] = (mode, (member.size, digest.digest()))
        while chunk := data.read(1 << 20):
            if check:
                check()
            require(not chunk.strip(b'\0'), 'Unexpected data after Python archive.')
    require(entries.get(('python', 'bin', entry), (None,))[0] == 0o500, 'Missing Python executable.')
    for name, target in _links(entries):
        if write:
            with _directory(name[:-1], root, create=True) as parent:
                os.symlink(target, name[-1], dir_fd=parent)
    return entries


def _check_tree(root, entries, check, write, prefix=()):
    for name in os.listdir(root):
        if check:
            check()
        if not prefix and name == ARCHIVE:
            continue
        key = (*prefix, name)
        require(key in entries, 'Unexpected file in managed Python.')
        kind, expected = entries.pop(key)
        info = os.stat(name, dir_fd=root, follow_symlinks=False)
        require(info.st_uid == os.getuid(), 'Invalid managed Python owner.')
        if kind == 'dir':
            with _directory((name,), root) as folder:
                _check_tree(folder, entries, check, write, key)
                if write:
                    os.fsync(folder)
        elif kind == 'link':
            require(stat.S_ISLNK(info.st_mode) and os.readlink(name, dir_fd=root) == expected,
                    'Python symlink verification failed.')
        else:
            size, digest = expected
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and stat.S_IMODE(info.st_mode) == kind,
                    'Invalid managed Python file.')
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=root)
            with os.fdopen(fd, 'rb') as file:
                require(os.path.samestat(info, os.fstat(fd)) and info.st_size == size
                        and hashlib.file_digest(file, 'sha256').digest() == digest, 'Python file verification failed.')


def _process(root, spec, *, write, check):
    step = validate(spec)
    fd = os.open(ARCHIVE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=root)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_size == step['size']
                and hashlib.file_digest(stream, 'sha256').hexdigest() == step['sha256'], 'Python archive mismatch.')
        stream.seek(0)
        entries = _tar(stream, root, spec['id'], write, check)
        after = os.stat(ARCHIVE, dir_fd=root, follow_symlinks=False)
        require(os.path.samestat(info, after) and info.st_ctime_ns == after.st_ctime_ns
                and info.st_size == after.st_size, 'Python archive changed during verification.')
    _check_tree(root, entries, check, write)
    require(not entries, 'Missing files in managed Python.')


def verify(spec, *, check=None):
    """Verify every file against the pinned archive, even if its download cache entry is gone."""
    try:
        parts = (store.DATA, 'python', validate(spec)['sha256'])
        with _directory(parts) as root:
            _process(root, spec, write=False, check=check)
            with _directory(parts) as current:
                require(os.path.samestat(os.fstat(root), os.fstat(current)), 'The Python store changed.')
    except (OSError, EOFError, tarfile.TarError, zlib.error, RecursionError, OverflowError) as exc:
        raise ShooError(f'Python verification failed · {exc}') from None
    return True


def install(spec, *, locked=False, check=None):
    """Only call after approval of the entire pinned dependency plan. No installer is run."""
    step = validate(spec)
    try:
        with nullcontext() if locked else store.locked(check):
            if resolve(spec):
                verify(spec, check=check)
                return path(spec)
            blob = store._download(step, check, store.DATA)
            with _directory((store.DATA, 'python'), create=True) as parent:
                base = Path('/proc/self/fd') / str(parent)
                with tempfile.TemporaryDirectory(dir=base) as temp:
                    folder = Path(temp)
                    with _directory((folder,)) as root:
                        os.link(blob, ARCHIVE, dst_dir_fd=root, follow_symlinks=False)
                        _process(root, spec, write=True, check=check)
                        os.fsync(root)
                        if check:
                            check()
                        require(os.path.samestat(os.fstat(root), folder.lstat())
                                and not os.path.lexists(base / step['sha256']), 'The Python store changed.')
                        folder.rename(base / step['sha256'])
                        os.fsync(parent)
    except (OSError, EOFError, tarfile.TarError, zlib.error, RecursionError, OverflowError) as exc:
        raise ShooError(f'Could not install managed Python · {exc}') from None
    require(resolve(spec), 'The Python store changed while installing.')
    return path(spec)
