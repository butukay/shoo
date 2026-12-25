"""Read-only, volume-aware disk accounting for the Dependencies tab."""

from pathlib import Path

import shutil
import stat
import json
import os
import re

from . import registry_store as store
from . import ShooError, registry

FILESYSTEMS = store.LOCAL | {'tmpfs', 'overlay'}
LIMIT = 4096
PROGRAM_LIMIT = 300_000
ERRORS = (OSError, ShooError, ValueError, LookupError, TypeError, AttributeError, RecursionError)


def _mount(path, table):
    """Reject remote mounts and autofs ancestors before any filesystem lookup."""
    if not path.is_absolute() or '..' in path.parts:
        raise ValueError
    found = None
    for parent in (*reversed(path.parents), path):
        if parent in table:
            if table[parent][0] not in FILESYSTEMS:
                raise ValueError
            found = parent
    if not found:
        raise ValueError
    return found


def _lookup(path, table, *, follow=True):
    # HF snapshots and virtualenv launchers commonly link to another local file.
    # Check every link destination against mountinfo before touching it.
    for _ in range(40):
        mount = _mount(path, table)
        for part in (*reversed(path.parents), path):
            info = part.lstat()
            if stat.S_ISLNK(info.st_mode):
                if not follow:
                    raise ValueError
                path = Path(os.path.normpath(part.parent / os.readlink(part) / path.relative_to(part)))
                break
        else:
            return path, info, mount
    raise ValueError


def volumes(paths=()):
    """Prefer the default and installed stores, then the remaining local disks."""
    try:
        table = store.mounts()
    except ERRORS:
        return []
    candidates = {}
    local = [p for p, (kind, _) in table.items() if kind in store.LOCAL]
    for path in (store.DATA, *paths, *local):
        if not path:
            continue
        try:
            candidates[_mount(Path(path), table)] = None
        except ERRORS:
            continue
    seen, rows = set(), []
    for path in candidates:
        try:
            _, info, _ = _lookup(path, table, follow=False)
            if info.st_dev in seen or not stat.S_ISDIR(info.st_mode):
                continue
            usage = shutil.disk_usage(path)
        except ERRORS:
            rows.append(dict(path=str(path), total=None, used=None, free=None))
            continue
        seen.add(info.st_dev)
        rows.append(dict(path=str(path), total=usage.total, used=usage.used, free=usage.free))
    return rows


def _snapshot(folder, table):
    # Only descend through the actual snapshot, never a linked directory.
    root, info, mount = _lookup(folder, table, follow=False)
    if root == mount or not stat.S_ISDIR(info.st_mode):
        raise ValueError
    pending = [root]
    count = 0
    while pending:
        parent = pending.pop()
        with os.scandir(parent) as entries:
            for entry in entries:
                count += 1
                path = Path(entry.path)
                if count > LIMIT or path in table:
                    raise ValueError
                if entry.is_dir(follow_symlinks=False):
                    pending.append(path)
                else:
                    yield path


def _gguf(model, table):
    source = model.source
    parts = re.search(r'-00001-of-(\d{5})\.gguf$', source.name, re.I)
    count = int(parts[1]) if parts else 1
    if not 1 <= count <= LIMIT:
        raise ValueError
    for i in range(1, count + 1):
        yield source.with_name(source.name.replace('-00001-of-', f'-{i:05d}-of-'))
    specified = model.settings.get('mmproj')
    if specified:
        yield Path(specified).expanduser()
    if specified and model.engine != 'Glimmer':
        return
    projectors, drafts = [], []
    folder, _, _ = _lookup(source.parent, table, follow=False)
    with os.scandir(folder) as entries:
        for i, entry in enumerate(entries):
            if i >= LIMIT:
                raise ValueError
            name = entry.name.lower()
            if not name.endswith('.gguf'):
                continue
            if 'dflash' in name and model.engine == 'Glimmer':
                drafts.append(Path(entry.path))
            if not specified and 'mmproj' in name:
                token = re.sub(r'^mmproj[-.]|[-.]mmproj.*$', '', name[:-5])
                if token and source.stem.lower().startswith(token):
                    projectors.append(Path(entry.path))
    if len(projectors) == 1:
        yield projectors[0]
    if drafts:
        yield min(drafts)


def _local_files(item, table):
    if item['kind'] == 'Engine':
        yield Path(item['id'])
        return
    model = item['variants'][0]
    if model.engine == 'Ollama':
        manifest = model.source / model.manifest
        path, _, _ = _lookup(manifest, table)
        if not path.is_relative_to(model.source):
            raise ValueError
        data = json.loads(registry.read_limited(path))
        yield manifest
        for layer in [data['config'], *data['layers']]:
            digest = layer['digest']
            if not re.fullmatch('sha256:[a-f0-9]{64}', digest):
                raise ValueError
            yield model.source / 'blobs' / digest.replace(':', '-')
    elif model.source.suffix.lower() == '.gguf':
        yield from _gguf(model, table)
    elif model.engine in ('ImageGen', 'Whisper', 'vLLM'):
        yield from _snapshot(model.source, table)
    else:
        yield model.source


def _private(name):
    name = name.lower()
    return (name.startswith('.') and name != '.venv' or name in {
        'data', 'cache', 'credentials', 'secrets', 'private', 'logs', 'state', 'weights', 'models',
    } or name.endswith(('.env', '.key', '.pem', '.gguf', '.safetensors', '.db', '.sqlite'))
            or re.search(r'(?:^|[_.-])(?:secret|token|key|password)(?:[_.-]|$)', name))


def _payload(path, table, remaining):
    """Measure an explicit file or program tree using metadata only and no linked directories."""
    files, mount, partial = {}, '', False

    def add(info):
        files[info.st_dev, info.st_ino] = info.st_blocks * 512

    def walk(folder, parent, depth):
        nonlocal partial, remaining
        if depth > 48:
            raise ValueError
        flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
        fd = os.open(folder.name if parent is not None else folder, flags, dir_fd=parent)
        try:
            with os.scandir(fd) as entries:
                for entry in entries:
                    if remaining <= 0:
                        raise ValueError
                    remaining -= 1
                    if _private(entry.name) or folder / entry.name in table:
                        partial = True
                        continue
                    try:
                        info = entry.stat(follow_symlinks=False)
                        if stat.S_ISDIR(info.st_mode):
                            walk(folder / entry.name, fd, depth + 1)
                        elif stat.S_ISREG(info.st_mode):
                            add(info)
                        else:
                            partial = True
                    except OSError:
                        partial = True
        finally:
            os.close(fd)

    try:
        parts = path.relative_to(store.DATA).parts if path.is_relative_to(store.DATA) else path.parts
        if path.is_relative_to(Path.home() / '.local/share/uv/python') and path.parent.name == 'bin':
            parts = (path.name,)
        if remaining <= 0 or any(_private(part) for part in parts):
            raise ValueError
        remaining -= 1
        _, info, root = _lookup(path, table, follow=False)
        mount = str(root)
        if stat.S_ISREG(info.st_mode):
            add(info)
        elif stat.S_ISDIR(info.st_mode) and path not in (root, Path.home()):
            walk(path, None, 0)
        else:
            raise ValueError
    except ERRORS:
        partial = True
    return (files, mount, partial), remaining


def _program_sizes(table):
    """Cache per scan only. A shared environment is charged once in component order."""
    cache, charged = {}, set()
    remaining = PROGRAM_LIMIT

    def measure(item):
        nonlocal remaining
        files, mounts, partial = {}, set(), False
        for raw in item.get('payload') or ():
            path = Path(raw)
            if path not in cache:
                cache[path], remaining = _payload(path, table, remaining)
            blocks, mount, incomplete = cache[path]
            if blocks:
                mounts.add(mount)
                files.update(blocks)
            partial |= incomplete
        shared = sum(size for key, size in files.items() if key in charged)
        charged.update(files)
        return dict(path=item.get('path', ''), mount=next(iter(mounts)) if len(mounts) == 1 else '',
                    bytes=sum(files.values()) - shared if files else None, shared_bytes=shared,
                    partial=partial or not files)

    return measure


def _managed_files(item, records, table):
    for generation, receipt in records.items():
        if receipt['recipe']['id'] != item['id']:
            continue
        base = Path(receipt['storage']) / store.WEIGHTS if receipt.get('storage') else store.DATA
        _mount(base / generation, table)
        _mount(base / '.id', table)
        folder = store.root(generation, receipt)
        for name in receipt['files']:
            if receipt['recipe'].get('kind') == 'files':
                store.file_name(name)
            else:
                registry.token(name, registry.FILE)
            yield folder / name


def _measure(item, records, table, charged):
    local = item['local']
    offer = item['package'] or {}
    if not local and not offer.get('installed'):
        return dict(bytes=None, path='', mount='', partial=False)
    if local:
        path = item['id'] if item['kind'] == 'Engine' else item['variants'][0].source
    else:
        path = offer.get('installed_storage') or store.DATA
    partial = local and item['kind'] == 'Engine'
    seen, mounts = set(), set()
    size = shared = 0
    files = _local_files(item, table) if local else _managed_files(item, records, table)
    try:
        for file in files:
            try:
                _, info, mount = _lookup(file, table, follow=local)
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError
            except ERRORS:
                partial = True
                continue
            key = info.st_dev, info.st_ino
            if key not in seen:
                seen.add(key)
                mounts.add(str(mount))
                if local and item['kind'] == 'Weights' and key in charged:
                    shared += info.st_blocks * 512
                else:
                    size += info.st_blocks * 512
                if local and item['kind'] == 'Weights':
                    charged.add(key)
    except ERRORS:
        partial = True
    return dict(bytes=size if seen else None, path=str(path), mount=next(iter(mounts)) if len(mounts) == 1 else '',
                partial=partial or not seen, **({'shared_bytes': shared} if shared else {}))


def footprints(components):
    """Allocated file blocks, including rollback versions, counted once per package."""
    table, records = {}, {}
    try:
        table = store.mounts()
        if any((item.get('package') or {}).get('installed') for item in components):
            _mount(store.DATA / 'index.json', table)
            store._local(store.DATA, table)
            records = store.read()['records']
    except ERRORS:
        pass
    program = _program_sizes(table)
    charged = set()
    return [program(item) if item['local'] and (item['kind'] in ('MCP', 'Dependencies') or item['kind'] == 'Engine' and item.get('payload'))
            else _measure(item, records, table, charged) for item in components]
