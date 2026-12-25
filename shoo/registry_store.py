"""An atomic package index and private, volume-local caches."""

from contextlib import contextmanager, ExitStack, suppress
from urllib.parse import urlsplit
from pathlib import Path

import urllib.request
import urllib.error
import http.client
import tempfile
import hashlib
import tarfile
import shutil
import fcntl
import json
import stat
import time
import uuid
import os
import re

from .registry import require, token, FILE, SHA256
from . import transfers, ShooError


def _data_directory(root):
    # Older, still-running clients cannot enumerate the new file-set receipts.
    # Keep an existing store in place. Fresh installs use a separate directory.
    current, previous = root / 'packages-v2', root / 'packages-v1'
    if not current.exists() and (previous / 'index.json').is_file():
        return previous
    return current


DATA = _data_directory(Path(os.environ.get('XDG_DATA_HOME', Path.home() / '.local/share')) / 'shoo')
WEIGHTS = f'.shoo-weights-v1-{os.getuid()}'
LOCAL = {'ext2', 'ext3', 'ext4', 'btrfs', 'xfs', 'f2fs', 'zfs', 'bcachefs'}
OLLAMA_CDN = 'dd20bb891979d25aebc8bec07b2b3bbc.r2.cloudflarestorage.com'


def read():
    index = DATA / 'index.json'
    empty = {'schema': 1, 'active': {}, 'previous': {}, 'records': {}, 'builds': {}}
    if not DATA.exists():
        return empty
    info = DATA.lstat()
    require(not DATA.is_symlink() and info.st_uid == os.getuid() and not info.st_mode & 0o077,
            f'{DATA} must be a private directory owned by your account.')
    if not index.exists() and not any(DATA.iterdir()):
        return empty
    require(index.is_file() and not index.is_symlink(), f'Shoo does not manage {DATA}.')
    data = json.loads(index.read_text())
    require(data.get('schema') == 1, 'Unsupported package index format.')
    # Older indices only carried one active build per ID. Migrate in memory;
    # the next successful transaction will persist the version bindings.
    if 'builds' not in data:
        data['builds'] = {}
        for key, generation in data['active'].items():
            recipe = data['records'][generation]['recipe']
            if recipe['kind'] == 'engines':
                data['builds'][key] = {recipe['version']: generation}
    return data


def _sync(directory):
    fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(data):
    with tempfile.NamedTemporaryFile(mode='w', dir=DATA, delete=False) as out:
        json.dump(data, out, ensure_ascii=False)
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, DATA / 'index.json')
    _sync(DATA)


@contextmanager
def locked(check=None):
    DATA.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(DATA, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        while True:
            transfers.check()
            if check:
                check()
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | (fcntl.LOCK_NB if check or transfers.current() else 0))
                break
            except BlockingIOError:
                time.sleep(.2)
        data = read()
        if not (DATA / 'index.json').exists():
            save(data)
        yield data
    finally:
        os.close(fd)


def mounts():
    result = {}
    for line in Path('/proc/self/mountinfo').read_text(errors='replace').splitlines():
        details, info = line.split(' - ', 1)
        fields = details.split()
        name = re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), fields[4])
        result[Path(name)] = info.split()[0], 'rw' in fields[5].split(',')
    return result


def _local(path, table):
    # Detect autofs and remote filesystems before looking up any files on them.
    writable = True
    for parent in (*reversed(path.parents), path):
        if parent in table:
            kind, writable = table[parent]
            require(kind in LOCAL | {'tmpfs', 'overlay'}, f'Choose a local filesystem. Unavailable at {parent}.')
        require(not parent.is_symlink(), f'Unexpected symlink at {parent}.')
    require(writable, f'Read-only filesystem at {path}.')


def volumes():
    table = mounts()
    candidates = [DATA, *(path for path, (kind, rw) in table.items() if kind in LOCAL and rw)]
    result = []
    for path in candidates:
        try:
            _local(path, table)
            ancestor = path
            while path == DATA and not ancestor.exists():
                ancestor = ancestor.parent
            if ancestor.is_dir() and os.access(ancestor, os.W_OK | os.X_OK):
                result.append(dict(path=str(path), free=shutil.disk_usage(ancestor).free))
        except (OSError, ShooError):
            continue
    return result


def destination(storage):
    """The preview is side-effect-free. Bind its fingerprint to the chosen directory."""
    path = Path(storage) if storage else DATA
    require(path.is_absolute() and '..' not in path.parts and path.anchor == '/'
            and all(c.isprintable() for c in str(path)), 'Choose an absolute storage directory.')
    if path == DATA:
        return str(DATA), None
    require(DATA not in path.parents and WEIGHTS not in path.parts, 'Choose a directory outside the package store.')
    _local(path / WEIGHTS, mounts())
    require(path.is_dir() and os.access(path, os.W_OK | os.X_OK), f'Storage unavailable or read-only at {path}.')
    info = path.stat()
    if (path / WEIGHTS).exists():
        _storage(path)
    return str(path), [str(path), info.st_dev, info.st_ino]


def _storage(parent, *, expected='', create=False):
    base = parent / WEIGHTS
    marker = base / '.id'
    require(not base.is_symlink(), f'Unexpected symlink at {base}.')
    if create and not base.exists():
        base.mkdir(mode=0o700)
        with marker.open('x') as out:
            out.write(uuid.uuid4().hex)
            out.flush()
            os.fsync(out.fileno())
        _sync(base)
        _sync(parent)
    require(base.exists(), f'Package storage unavailable at {base}.')
    info = base.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077
            and not marker.is_symlink() and marker.is_file() and marker.stat().st_size == 32,
            f'Shoo does not manage {base}.')
    identity = marker.read_text(errors='replace')
    token(identity, r'[0-9a-f]{32}')
    require(not expected or identity == expected, f'The original package storage is unavailable at {base}.')
    return identity


def location(storage, identity):
    path, current = destination(storage)
    require(identity == current, 'The storage directory changed after approval.')
    if not identity:
        return {}
    return dict(storage=path, storage_id=_storage(Path(path), create=True))


def base_for(receipt):
    if not receipt or not receipt.get('storage'):
        return DATA
    parent = Path(receipt['storage'])
    require(parent.is_absolute() and '..' not in parent.parts, 'Invalid package storage path.')
    _local(parent / WEIGHTS, mounts())
    token(receipt['storage_id'], r'[0-9a-f]{32}')
    _storage(parent, expected=receipt['storage_id'])
    return parent / WEIGHTS


def root(generation, receipt=None):
    token(generation, r'[0-9a-f]{32}')
    directory = base_for(receipt) / generation
    require(not directory.is_symlink(), f'Unexpected symlink at {directory}.')
    return directory


def _chunks(stream, check):
    read = getattr(stream, 'read1', stream.read)
    while True:
        transfers.check()
        if check:
            check()
        chunk = read(1024 * 1024)
        transfers.check()
        if not chunk:
            break
        yield chunk


def file_name(name):
    """Validate the unnormalised path before any filesystem or URL operations."""
    require(isinstance(name, str) and len(name) <= 12 * 200 + 11 and '..' not in name
            and name.count('/') < 12 and all(re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.+-]{0,199}', segment)
                                             for segment in name.split('/')), 'Invalid package file path.')
    return name


def _manifest(recipe):
    expected = {}
    for step in recipe['fetch']:
        name = file_name(step['name'])
        token(step['sha256'], SHA256)
        require(name not in expected, f'Duplicate package file {name}.')
        expected[name] = step['sha256']
    require(expected and not any(str(part) in expected for name in expected for part in Path(name).parents),
            'Empty package or conflicting file and directory names.')
    return expected


def _empty(parent, name):
    with suppress(OSError):
        os.rmdir(name, dir_fd=parent)


@contextmanager
def _parent(directory, name, *, create=False, prune=False):
    """Pin each directory, including the source path, without following links."""
    base = directory.absolute().parts
    require('..' not in base, 'Invalid package directory.')
    *folders, leaf = name.split('/')
    with ExitStack() as stack:
        parent = None
        for i, part in enumerate((*base, *folders)):
            if i >= len(base) and create:
                try:
                    os.mkdir(part, 0o700, dir_fd=parent)
                    os.fsync(parent)
                except FileExistsError:
                    pass
            if i >= len(base) and prune:
                stack.callback(_empty, parent, part)
            flags = os.O_PATH if i < len(base) - 1 else os.O_RDONLY
            parent = os.open(part, flags | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            stack.callback(os.close, parent)
        yield parent, leaf


@contextmanager
def _source(directory, name):
    with _parent(directory, name) as (parent, leaf):
        info = os.stat(leaf, dir_fd=parent, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode):
            raise OSError('Expected a regular file.')
        fd = os.open(leaf, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        if not os.path.samestat(info, os.fstat(fd)):
            os.close(fd)
            raise OSError('Package file changed during transfer.')
        with os.fdopen(fd, 'rb') as stream:
            yield stream


def _hash(stream, check, name):
    digest = hashlib.sha256()
    advance = transfers.meter('Verifying', name, os.fstat(stream.fileno()).st_size)
    for chunk in _chunks(stream, check):
        digest.update(chunk)
        advance(len(chunk))
    return digest


def _digest(stream, check, name='wheel'):
    return _hash(stream, check, name).hexdigest()


def _inspect_file(directory, name, check, *, label=None):
    with ExitStack() as stack:
        try:
            stream = stack.enter_context(_source(directory, name))
        except OSError:
            return '', None
        info = os.fstat(stream.fileno())
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o400:
            return '', None
        return _digest(stream, check, label or name), info


def checksum(path, check=None):
    if path.is_symlink() or not path.is_file():
        return ''
    with path.open('rb') as stream:
        return _digest(stream, check, path.name)


def verify(generation, receipt, check=None):
    directory = root(generation, receipt)
    if receipt['recipe'].get('kind') == 'files':
        return (receipt['files'] == _manifest(receipt['recipe'])
                and all(_inspect_file(directory, name, check)[0] == digest for name, digest in receipt['files'].items()))
    for filename, expected in receipt['files'].items():
        token(filename, FILE)
        token(expected, SHA256)
        if checksum(directory / filename, check) != expected:
            return False
    entry = receipt['recipe'].get('entry')
    return not entry or os.access(directory / entry, os.X_OK)


class _Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        blocked = 'Redirect blocked outside the approved upstream domains.'
        try:
            parsed = urlsplit(newurl)
            require(parsed.scheme == 'https' and parsed.hostname and parsed.username is None
                    and parsed.password is None and parsed.port in (None, 443), blocked)
        except ValueError:
            raise ShooError(blocked) from None
        ollama = getattr(req, 'host', None) == 'registry.ollama.ai' and parsed.hostname == OLLAMA_CDN
        require(ollama or any(parsed.hostname == domain or parsed.hostname.endswith('.' + domain)
                              for domain in ('githubusercontent.com', 'github.com', 'huggingface.co', 'hf.co')), blocked)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _response(step, offset):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _Redirect())
    if offset:
        # Keep the header on redirects to approved CDNs. The immutable digest
        # binds both segments, even if a CDN changes its ETag or signed URL.
        opener.addheaders.append(('Range', f'bytes={offset}-'))
    return opener.open(step['url'], timeout=30)


def _offset(response, requested, total):
    headers = getattr(response, 'headers', {})
    require(headers.get('Content-Encoding', 'identity').lower() == 'identity', 'Unsupported download encoding.')
    if response.status == 206:
        expected = f'bytes {requested}-{total - 1}/{total}'
        require(requested and headers.get('Content-Range') == expected, 'Unexpected download Content-Range.')
    else:
        require(response.status == 200 and 'Content-Range' not in headers, 'Expected a complete download.')
        requested = 0  # Range unsupported. Never append a full response.
    if 'Content-Length' in headers:
        require(headers['Content-Length'] == str(total - requested), 'Size or SHA-256 mismatch in download headers.')
    return requested


def _receive(step, out, check, source, directory):
    name, total = step['name'], step['size']
    offset = os.fstat(out.fileno()).st_size
    if offset > total:
        offset = 0
    digest = _hash(out, check, name) if offset else hashlib.sha256()
    if offset == total:
        if digest.hexdigest() == step['sha256']:
            return
        offset = 0
    deadline = time.monotonic() + 7200
    while True:
        if not offset:
            out.seek(0)
            out.truncate()
            digest = hashlib.sha256()
        require(total - offset <= shutil.disk_usage(directory).free, f'Not enough disk space for {name}.')
        stage = 'Copying' if source is not None else 'Downloading'
        advance = transfers.meter(stage, name, total, offset)
        try:
            stream = _source(source, name) if source is not None else _response(step, offset)
        except urllib.error.HTTPError as error:
            error.close()
            if error.code == 416 and offset:
                offset = 0
                continue
            raise
        with stream as response, transfers.interruptible(response):
            if source is None and _offset(response, offset, total) != offset:
                offset = 0
                out.seek(0)
                out.truncate()
                digest = hashlib.sha256()
                require(total <= shutil.disk_usage(directory).free, f'Not enough disk space for {name}.')
                advance = transfers.meter(stage, name, total)
            size = offset
            for chunk in _chunks(response, check):
                size += len(chunk)
                require(time.monotonic() < deadline and size <= total, 'Download exceeded the time or size limit.')
                out.write(chunk)
                digest.update(chunk)
                advance(len(chunk))
        require(size == total, f'Incomplete file · size or SHA-256 mismatch for {name}.')
        if digest.hexdigest() == step['sha256']:
            return
        # A stale or damaged prefix is never published. Retry once from zero.
        out.seek(0)
        out.truncate()
        require(offset, f'Size or SHA-256 mismatch for {name}.')
        offset = 0


def _check_partial(info):
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o600, 'Unsafe partial download.')


def _publish(step, check, directory, source):
    """The package lock serializes writers. Keep only private HTTP prefixes on failure."""
    key = step['sha256']
    part = key + '.part' if source is None else uuid.uuid4().hex + '.copy'
    with _parent(directory, part) as (cache, name):
        info = os.fstat(cache)
        require(info.st_uid == os.getuid() and not info.st_mode & 0o077, 'Expected a private cache directory.')
        flags = os.O_RDWR | os.O_NONBLOCK | os.O_NOFOLLOW
        try:
            fd = os.open(name, flags | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=cache)
        except FileExistsError:
            require(source is None, 'Unexpected local copy target.')
            _check_partial(os.stat(name, dir_fd=cache, follow_symlinks=False))
            fd = os.open(name, flags, dir_fd=cache)
        with os.fdopen(fd, 'r+b') as out:
            info = os.fstat(fd)
            _check_partial(info)
            try:
                _receive(step, out, check, source, directory)
                out.flush()
                os.fsync(fd)
                transfers.check()
                current = os.stat(name, dir_fd=cache, follow_symlinks=False)
                require(os.path.samestat(info, current) and current.st_nlink == 1 and current.st_size == step['size'],
                        'Download changed before publication.')
                os.replace(name, key, src_dir_fd=cache, dst_dir_fd=cache)
                os.fchmod(fd, 0o400)
                os.fsync(cache)
            except BaseException:
                # A failed local move must leave no copy. Never remove a replacement path.
                with suppress(OSError):
                    out.flush()
                with suppress(OSError):
                    current = os.stat(name, dir_fd=cache, follow_symlinks=False)
                    if os.path.samestat(info, current) and (source is not None or not current.st_size):
                        os.unlink(name, dir_fd=cache)
                raise


def _download(step, check, directory, source=None, *, nested=False):
    if nested:
        file_name(step['name'])
    else:
        token(step['name'], FILE)
    token(step['sha256'], SHA256)
    require(type(step['size']) is int and 0 < step['size'] <= 2**40, 'Invalid download size.')
    transfers.check()
    directory = directory / 'cache'
    require(not directory.is_symlink(), 'The cache directory cannot be a symlink.')
    directory.mkdir(mode=0o700, exist_ok=True)
    blob = directory / step['sha256']
    require(not blob.is_symlink(), 'The cache file cannot be a symlink.')
    if blob.exists() and blob.stat().st_size == step['size']:
        cached = _inspect_file(directory, blob.name, check, label=step['name'])[0]
        if cached == step['sha256']:
            if nested and source is not None:
                # A local move still requires a regular file at the approved source.
                try:
                    with _source(source, step['name']) as original:
                        require(os.fstat(original.fileno()).st_size == step['size'], 'Source file size changed.')
                except OSError:
                    raise ShooError(f"Cannot access source file {step['name']}.") from None
            return blob
    try:
        _publish(step, check, directory, source)
    except (OSError, http.client.HTTPException) as error:
        transfers.check()
        action = 'copy' if source is not None else 'download'
        raise ShooError(f"Could not {action} {step['name']} ({type(error).__name__}).") from None
    return blob


def _extract(blob, directory, entry, check):
    # No extractall, tar paths, symlinks or archive-supplied permissions on the host.
    links = {}
    total = 0
    with tarfile.open(blob, mode='r|gz') as archive:
        for i, member in enumerate(archive):
            transfers.check()
            if check:
                check()
            path = Path(member.name)
            total += member.size
            require(i < 4096 and 0 <= member.size <= total <= 4 * 1024**3
                    and not path.is_absolute() and '..' not in path.parts, 'Invalid tar entry.')
            name = path.name
            if name != entry and not re.fullmatch(r'lib[\w+.-]+\.so(?:\.\d+)*', name):
                continue
            token(name, FILE)
            target = directory / name
            require(not target.exists() and name not in links, f'Duplicate archive entry {name}.')
            if member.issym() and name != entry:
                token(member.linkname, FILE)
                links[name] = member.linkname
                continue
            require(member.isfile() and not member.issparse(), f'Expected a regular file named {name}.')
            require(member.size <= shutil.disk_usage(directory).free, f'Not enough disk space for {name}.')
            with archive.extractfile(member) as src, target.open('xb') as dst:
                advance = transfers.meter('Extracting', name, member.size)
                for chunk in _chunks(src, check):
                    dst.write(chunk)
                    advance(len(chunk))
                dst.flush()
                os.fchmod(dst.fileno(), 0o500 if name == entry else 0o400)
                os.fsync(dst.fileno())
    # Materialise only local library aliases after validating the whole archive.
    for name in links:
        seen = set()
        target = name
        while target in links:
            require(target not in seen, 'Symlink loop in archive.')
            seen.add(target)
            target = links[target]
        require(target != entry and (directory / target).is_file(), 'Library target missing from archive.')
        os.link(directory / target, directory / name)


def program_files(directory, receipt):
    """Only original, private executable and library files listed in the receipt."""
    entry = receipt['recipe']['entry']
    require(entry in receipt['files'], 'The receipt has no executable.')
    for name in receipt['files']:
        token(name, FILE)
        path = directory / name
        info = path.lstat()
        mode = 0o500 if name == entry else 0o400
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == mode,
                f'Unexpected owner, type or permissions for {name}.')
        yield path, info


def copy_program(source, receipt):
    """Move extracted files offline, preserving library aliases within this build."""
    generation = uuid.uuid4().hex
    directory = root(generation, receipt)
    directory.mkdir(mode=0o700)
    try:
        aliases = {}
        for file, info in program_files(source, receipt):
            target = directory / file.name
            identity = info.st_dev, info.st_ino
            if identity in aliases:
                os.link(aliases[identity], target)
                continue
            require(info.st_size <= shutil.disk_usage(directory).free, f'Not enough disk space for {file.name}.')
            fd = os.open(file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, 'rb') as src, target.open('xb') as dst:
                require(os.path.samestat(info, os.fstat(fd)), f'Source changed during transfer of {file.name}.')
                advance = transfers.meter('Copying', file.name, info.st_size)
                for chunk in _chunks(src, None):
                    dst.write(chunk)
                    advance(len(chunk))
                dst.flush()
                os.fchmod(dst.fileno(), stat.S_IMODE(info.st_mode))
                os.fsync(dst.fileno())
            aliases[identity] = target
        _sync(directory)
        require(verify(generation, receipt), 'File verification failed. Check disk integrity and execute permissions.')
        _sync(directory.parent)
        return generation
    except BaseException:
        shutil.rmtree(directory)
        raise


def stage(recipe, artifacts, check=None, *, location=None, source=None):
    nested = recipe['kind'] == 'files'
    data_only = nested or recipe['kind'] == 'models'
    require(source is None or data_only, 'Use the offline program copier for executable packages.')
    generation = uuid.uuid4().hex
    directory = root(generation, location)
    if nested:
        expected = _manifest(recipe)
    else:
        selected = {name for item in recipe.get('artifacts', []) if item['id'] in artifacts for name in item['files']}
        expected = {s['name']: s['sha256'] for s in recipe['fetch'] if s['name'] in selected}
    directory.mkdir(mode=0o700)
    try:
        for step in recipe['fetch']:
            if nested:
                blob = _download(step, check, directory.parent, source, nested=True)
                with _parent(directory, step['name'], create=True) as (parent, leaf):
                    os.link(blob, leaf, dst_dir_fd=parent, follow_symlinks=False)
                    os.fsync(parent)
            elif data_only:
                if step['name'] in expected:
                    os.link(_download(step, check, directory.parent, source), directory / step['name'])
            else:
                _extract(_download(step, check, DATA), directory, recipe['entry'], check)
        if not data_only:
            binary = directory / recipe['entry']
            require(binary.is_file() and os.access(binary, os.X_OK), f"Missing or inaccessible executable {recipe['entry']}.")
        _sync(directory)
        files = ({name: _inspect_file(directory, name, check)[0] for name in expected} if nested else
                 {path.name: checksum(path, check) for path in directory.iterdir()})
        require(files and all(files.values()), 'Could not read all package files.')
        if data_only:
            require(files == expected, 'Weight integrity check failed after transfer.')
        _sync(directory.parent)
        return generation, files
    except BaseException as error:
        if source is not None:
            discard(generation, dict(location or {}, files=expected, recipe=recipe), prune=True)
        else:
            shutil.rmtree(directory)
        if isinstance(error, (tarfile.TarError, EOFError)):
            raise ShooError(f"Corrupt archive for {recipe['id']}.") from None
        raise


def _discard_file(directory, name, expected, prune):
    digest, info = _inspect_file(directory, name, None)
    if digest != expected:
        return
    with _parent(directory, name, prune=True) as (parent, leaf):
        if not os.path.samestat(info, os.stat(leaf, dir_fd=parent, follow_symlinks=False)):
            return
        if prune and info.st_nlink == 2:
            with suppress(FileNotFoundError, NotADirectoryError), \
                    _parent(directory.parent, 'cache/' + expected) as (cache, blob):
                if os.path.samestat(info, os.stat(blob, dir_fd=cache, follow_symlinks=False)):
                    os.unlink(blob, dir_fd=cache)
        os.unlink(leaf, dir_fd=parent)


@transfers.suspended()
def discard(generation, receipt, *, prune=False):
    directory = root(generation, receipt)
    if not directory.exists():
        return
    nested = receipt.get('recipe', {}).get('kind') == 'files'
    if nested:
        require(receipt['files'] == _manifest(receipt['recipe']), 'Receipt differs from package file manifest.')
    for name, expected in receipt['files'].items():
        if nested:
            _discard_file(directory, name, expected, prune)
            continue
        token(name, FILE)
        token(expected, SHA256)
        file = directory / name
        if checksum(file) == expected:
            blob = directory.parent / 'cache' / expected
            if (prune and not blob.parent.is_symlink() and not blob.is_symlink() and blob.exists()
                    and blob.samefile(file) and blob.stat().st_nlink == 2):
                blob.unlink()
            file.unlink()
    if not any(directory.iterdir()):
        directory.rmdir()
