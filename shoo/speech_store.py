"""Install the pinned Whisper worker dependencies without importing any wheel on the host."""

from contextlib import contextmanager, nullcontext
from pathlib import Path

import platform
import tempfile
import hashlib
import zipfile
import tomllib
import base64
import shutil
import zlib
import stat
import json
import csv
import os
import re
import io

from . import dependencies, registry_sandbox, registry, catalog, ShooError
from .registry import require, digest, fields, token, SHA256
from . import registry_store as store

PACKAGES = Path('.venv/lib/python3.14/site-packages')
CUDA = {'nvidia_cublas_cu12', 'nvidia_cudnn_cu12', 'nvidia_cuda_runtime_cu12', 'nvidia_cuda_nvrtc_cu12'}
LIMIT = 8 << 30
MAX_FILES = 65536


def _wheels(cuda):
    folder = registry.ROOT / 'runtimes'
    require(not folder.is_symlink() and not registry.ROOT.is_symlink(), 'Invalid runtime registry.')
    name = 'whisper-cuda12' if cuda else 'whisper-cp314'
    spec = tomllib.loads(registry.read_limited(folder / (name + '.toml')).decode())
    fields(spec, ['fetch'])
    locked = {}
    if not cuda:
        contents = registry.read_limited(folder / (name + '.lock')).decode()
        for line in contents.replace('\\\n', ' ').splitlines():
            requirement, *pins = line.split()
            key, version = requirement.split('==')
            locked[key.replace('-', '_')] = version, set(pins)
    names = set()
    for entry in registry.records(spec['fetch'], 'name'):
        fields(entry, ['name', 'url', 'size', 'sha256'])
        filename = entry['name']
        key, version, tag = filename.split('-', 2)
        token(entry['sha256'], SHA256)
        require(key not in names and type(entry['size']) is int and 0 < entry['size'] <= 1 << 30,
                'Invalid or duplicate speech dependency.')
        names.add(key)
        require(re.fullmatch(r'https://files\.pythonhosted\.org/packages/[a-f0-9]{2}/[a-f0-9]{2}/[a-f0-9]{60}/'
                             + re.escape(filename), entry['url']), 'Expected a direct PyPI wheel URL.')
        require(re.fullmatch(r'(?:py(?:2\.py)?3-none-any|(?:py3-none|cp314-cp314|cp3(?:[89]|1[0-4])-abi3)-'
                             r'manylinux[\w.]+x86_64)\.whl', tag), 'Wrong speech wheel platform.')
        if not cuda:
            require(key in locked and version == locked[key][0] and '--hash=sha256:' + entry['sha256'] in locked[key][1],
                    'Speech wheel does not match the reviewed Python lock.')
    require(names == (CUDA if cuda else set(locked)), 'Incomplete speech distribution.')
    return spec['fetch']


def _pointer(steps, runtime='speech'):
    require(runtime in ('speech', 'vllm', 'image'), 'Unknown wheel store.')
    return store.DATA / runtime / (digest([runtime + '-v1', steps]) + '.json')


def _active(steps, runtime='speech'):
    path = _pointer(steps, runtime)
    if not os.path.lexists(path):
        return None, ''
    _private(store.DATA)
    _private(path.parent)
    record = json.loads(registry.read_limited(path, 1024))
    fields(record, ['name', 'stamp'])
    token(record['name'], SHA256)
    token(record['stamp'], SHA256)
    root = path.parent / record['name']
    _private(root)
    return root, record['stamp']


def _stamp(root):
    # Only for detecting repair requests in explicit plans. Launch rechecks the full contents.
    metadata = []
    for folder, dirs, files in os.walk(root, followlinks=False, onerror=_fail):
        for name in dirs + files:
            path = Path(folder) / name
            info = path.lstat()
            metadata.append((str(path.relative_to(root)), info.st_ino, info.st_size, info.st_mode, info.st_mtime_ns))
    return digest(sorted(metadata))


def _ready(steps, runtime='speech'):
    root, stamp = _active(steps, runtime)
    return root is not None and _stamp(root) == stamp


def _private(path):
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077,
            'Invalid private wheel directory.')


def current():
    """Only inspect the installed generation. Never probe a sandbox or select Python during discovery."""
    try:
        if not (store.DATA / 'speech').is_dir():
            return None
        root, _ = _active(_wheels(False))
        if root and (root / '.venv/bin/python').is_file() and (root / 'python.json').is_file():
            return root
    except (OSError, ValueError, TypeError, KeyError, ShooError):
        return None


def _pending(cuda):
    settings = catalog.config().get('whisper', {})
    active = current()
    if settings.get('root') and catalog.path(settings['root']) != active:
        return None
    libraries = _wheels(True) if cuda and not settings.get('cuda_runtime') else []
    if libraries and _ready(libraries):
        libraries = []
    if active:
        try:
            dependencies.validate(json.loads(registry.read_limited(active / 'python.json')), full=False)
            if not _ready(_wheels(False)):
                active = None
        except (ShooError, OSError, KeyError, TypeError, ValueError):
            active = None
    if active and not libraries:
        return None
    libc, version = platform.libc_ver()
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64' and libc == 'glibc'
            and tuple(map(int, version.split('.')[:2])) >= (2, 28), 'Whisper wheels need Linux x86_64 and glibc 2.28+.')
    return dict(python=None if active else dependencies.resolve('shoo/python3.14'),
                wheels=[] if active else _wheels(False), libraries=libraries, cuda=cuda)


def extend(operation, device=None):
    """Add missing dependencies to the caller's review. Existing local environments stay private."""
    target = getattr(device, 'uuid', device) or 'cpu'
    cuda = target != 'cpu'
    try:
        binding = _pending(cuda)
        if binding and cuda:
            driver = getattr(device, 'cuda', '')
            require(getattr(device, 'vendor', 'nvidia') == 'nvidia', 'Select a supported NVIDIA GPU or CPU.')
            if driver and driver.split('.')[0].isdigit():
                require(int(driver.split('.')[0]) >= 12, 'Whisper GPU wheels require CUDA 12 support.')
    except (OSError, ValueError, TypeError, KeyError, ShooError) as exc:
        return dict(operation, dependency_error=f'Whisper runtime unavailable · {exc}')
    if not binding:
        return operation
    sources = []
    deps = [r for r in operation.get('dependencies', []) if r['id'] != registry.WHISPER]
    code = dict(operation.get('code', {}))
    if python := binding['python']:
        deps.append(dependencies.summary(python))
        if not python['reused']:
            sources.extend(python['spec']['fetch'])
            code[python['id']] = python['version']
    for group in ('wheels', 'libraries'):
        for step in binding[group]:
            key, version, _ = step['name'].split('-', 2)
            code[key] = version
            sources.append(step)
            deps.append(dict(id=key, version=version, provider='pypi', reused=False))
    error = operation.get('dependency_error', '')
    if error in ('Set the runtime root in [whisper].', 'Missing Python environment in [whisper].',
                 'Install faster-whisper in the [whisper] environment.'):
        error = ''
    permissions = 'Whisper · pinned wheels · bubblewrap · private loopback · read-only weights · 24 h'
    permissions += ' · selected NVIDIA GPU' if cuda else ' · CPU only'
    binding.update(base=operation['fingerprint'], device=target)
    op = dict(operation, speech=binding, dependencies=deps, sources=operation.get('sources', []) + sources,
              bytes=operation.get('bytes', 0) + sum(s['size'] for s in sources), trust=digest(binding),
              data_only=False, dependency_error=error, permissions=permissions, code=code)
    if 'review' in op:
        op['review'] = '\n'.join(line for line in op['review'].splitlines()
                                 if line != operation.get('permissions') and 'Uses configured Whisper' not in line)
        versions = ', '.join(f'{name}@{version}' for name, version in code.items())
        op['review'] += f'\n{permissions}\nTrust these versions   {versions}\nTotal   {op["bytes"] / 2**20:.1f} MiB'
    del op['fingerprint']
    op['fingerprint'] = digest(op)
    return op


def _destination(item, cuda, runtime='speech'):
    name = item.orig_filename
    parts = name.removesuffix('/').split('/')
    require(name == item.filename and name.isprintable() and '\\' not in name and len(name) < 1024
            and len(parts) < 32 and not set(parts).intersection({'', '.', '..'}), 'Unsafe wheel path.')
    mode = stat.S_IFMT(item.external_attr >> 16)
    if item.is_dir():
        require(mode in (0, stat.S_IFDIR) and not item.file_size, 'Invalid wheel directory.')
        return None
    require(mode in (0, stat.S_IFREG) and not item.flag_bits & 1
            and item.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED), 'Unsafe wheel file.')
    if parts[0].endswith('.data'):
        if len(parts) < 3 or parts[1] not in ('purelib', 'platlib'):
            return None
        parts = parts[2:]
    if cuda:
        if (len(parts) == 4 and parts[0] == 'nvidia' and parts[2] == 'lib'
                and re.fullmatch(r'lib[\w.-]+\.so(?:\.\d+)*', parts[3])):
            return Path(*parts)
        return None
    if parts[0].split('.')[0] in ('sitecustomize', 'usercustomize') or name.endswith('.egg-link'):
        return None
    if name.endswith('.pth') and runtime != 'vllm':
        return None
    packages = Path('.venv/lib/python3.12/site-packages') if runtime == 'vllm' else PACKAGES
    return packages.joinpath(*parts)


def _records(archive, name):
    record = '-'.join(name.split('-')[:2]) + '.dist-info/RECORD'
    require(archive.getinfo(record).file_size <= 8 << 20, 'Wheel RECORD is too large.')
    data = archive.read(record)
    hashes = {record: hashlib.sha256(data).hexdigest()}
    for key, value, _ in csv.reader(io.StringIO(data.decode())):
        if key == record:
            continue
        require(key not in hashes and re.fullmatch(r'sha256=[A-Za-z0-9_-]{43}', value), 'Invalid wheel RECORD.')
        hashes[key] = base64.urlsafe_b64decode(value[7:] + '=').hex()
    return hashes


@contextmanager
def _wheel(directory, step, check):
    path = directory / 'wheels' / step['sha256']
    _private(path.parent)
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, 'rb') as stream:
        info = os.fstat(descriptor)
        require(stat.S_ISREG(info.st_mode) and info.st_size == step['size']
                and store._digest(stream, check) == step['sha256'], 'Wheel checksum mismatch.')
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            yield archive
        after = path.lstat()
        require(os.path.samestat(info, after) and info.st_ctime_ns == after.st_ctime_ns,
                'Wheel changed during verification.')


def _payload(directory, steps, cuda, write=False, check=None, runtime='speech'):
    """Verify every importable path using the RECORD inside the pinned, retained wheel."""
    expected, total, count = {}, 0, 0
    for step in steps:
        with _wheel(directory, step, check) as wheel:
            hashes = _records(wheel, step['name'])
            for item in wheel.infolist():
                count += 1
                total += item.file_size
                factor = 1 if runtime == 'speech' else 4
                require(count <= MAX_FILES * factor and total <= LIMIT * factor, 'Runtime exceeds extraction limits.')
                name = _destination(item, cuda, runtime)
                if name is None:
                    continue
                require(item.filename in hashes, 'Unverified wheel file.')
                if name in expected:
                    require(runtime != 'speech' and expected[name] == hashes[item.filename], 'Conflicting wheel files.')
                    continue
                expected[name] = hashes[item.filename]
                if write:
                    path = directory / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with wheel.open(item) as src, path.open('xb') as out:
                        for chunk in store._chunks(src, check):
                            out.write(chunk)
                        out.flush()
                        executable = runtime != 'speech' and (item.external_attr >> 16) & 0o111
                        os.fchmod(out.fileno(), 0o500 if executable else 0o400)
                        os.fsync(out.fileno())
    if cuda:
        require({'libcublas.so.12', 'libcudnn.so.9', 'libcudart.so.12', 'libnvrtc.so.12'} <= {p.name for p in expected},
                'CUDA libraries are missing from the selected wheels.')
    elif runtime == 'speech':
        require(PACKAGES / 'faster_whisper/__init__.py' in expected, 'Missing faster-whisper in pinned wheels.')
    elif runtime == 'image':
        from .image_store import MODULES
        require(all(PACKAGES / name / '__init__.py' in expected for name in MODULES),
                'Missing libraries in the ImageGen runtime.')
    elif runtime == 'vllm':
        require(Path('.venv/lib/python3.12/site-packages/vllm/entrypoints/cli/main.py') in expected,
                'Missing vLLM CLI module in pinned wheels.')
    tree = directory / ('nvidia' if cuda else '.venv')
    require(tree.is_dir() and not tree.is_symlink(), 'Invalid managed runtime.')
    for folder, dirs, files in os.walk(tree, followlinks=False, onerror=_fail):
        require(not any((Path(folder) / d).is_symlink() for d in dirs), 'Unexpected link in managed runtime.')
        for part in files:
            path = Path(folder) / part
            key = path.relative_to(directory)
            if key.as_posix() in ('.venv/pyvenv.cfg', '.venv/bin/python'):
                continue
            require(key in expected and store.checksum(path, check) == expected.pop(key),
                    'Runtime file verification failed.')
        if write:
            store._sync(folder)
    require(not expected, 'Missing managed runtime files.')


def _fail(exc):
    raise exc


def _venv(directory, python, write=False):
    path = Path(python['path'])
    home = '/usr/bin' if path.parent == Path('/usr/bin') else '/python/bin'
    env = directory / '.venv'
    config = env / 'pyvenv.cfg'
    target = env / 'bin/python'
    content = f'home = {home}\ninclude-system-site-packages = false\n'
    if write:
        target.parent.mkdir(parents=True)
        shutil.copyfile(path, target)
        target.chmod(0o500)
        config.write_text(content)
        config.chmod(0o400)
        (directory / 'python.json').write_text(json.dumps(python))
        for filename in (config, target, directory / 'python.json'):
            with filename.open('rb') as stream:
                os.fsync(stream.fileno())
    require(registry.read_limited(config).decode() == content and store.checksum(target) == store.checksum(path)
            and os.access(target, os.X_OK), 'Managed interpreter changed.')


def _publish(steps, python, check, runtime='speech'):
    if not steps:
        return
    pointer = _pointer(steps, runtime)
    pointer.parent.mkdir(mode=0o700, exist_ok=True)
    _private(pointer.parent)
    previous = _active(steps, runtime)
    with tempfile.TemporaryDirectory(dir=pointer.parent) as temp:
        folder = Path(temp)
        wheels = folder / 'wheels'
        wheels.mkdir(mode=0o700)
        for step in steps:
            blob = store._download(step, check, store.DATA)
            os.link(blob, wheels / step['sha256'], follow_symlinks=False)
        store._sync(wheels)
        if python:
            _venv(folder, python, write=True)
        _payload(folder, steps, python is None, write=True, check=check, runtime=runtime)
        store._sync(folder)
        if check:
            check()
        require(previous == _active(steps, runtime), 'The wheel store changed.')
        record = dict(name=os.urandom(32).hex(), stamp=_stamp(folder))
        generation = pointer.parent / record['name']
        require(not os.path.lexists(generation), 'Runtime generation conflict.')
        with tempfile.TemporaryDirectory(dir=pointer.parent) as pending:
            marker = Path(pending) / 'active.json'
            with marker.open('x') as out:
                json.dump(record, out)
                out.flush()
                os.fsync(out.fileno())
            folder.rename(generation)
            store._sync(pointer.parent)
            marker.replace(pointer)
            store._sync(pointer.parent)


ERRORS = (OSError, EOFError, ValueError, TypeError, KeyError, csv.Error, zlib.error, zipfile.BadZipFile)


def prepare(operation, trust, *, locked=False, check=None):
    """Re-resolve the exact approved plan before downloading any executable dependency."""
    if not (binding := operation.get('speech')):
        return
    require(operation['trust'] == trust == digest(binding)
            and operation.get('device', binding['device']) == binding['device'],
            'Review and approve the pinned Whisper code first.')
    try:
        registry_sandbox.probe()
        with nullcontext() if locked else store.locked(check):
            pending = _pending(binding['cuda'])
            require(pending and dict(pending, base=binding['base'], device=binding['device']) == binding,
                    'The speech plan changed. Review it again.')
            python = dependencies.prepare(binding['python'], locked=True, check=check) if binding['python'] else None
            _publish(binding['libraries'], None, check)
            _publish(binding['wheels'], python, check)
    except ERRORS as exc:
        raise ShooError(f'Cannot prepare Whisper · {exc}') from None


def bind(settings, mounts, variables):
    """Verify managed files before use. Add only the selected interpreter and GPU libraries."""
    root = catalog.path(settings['root'])
    if not root.is_relative_to(store.DATA / 'speech'):
        return
    try:
        require(root == current(), 'The Whisper runtime changed. Review the installation again.')
        python = json.loads(registry.read_limited(root / 'python.json'))
        receipt = dict(python=python, recipe=dict(dependencies=['shoo/python3.14']))
        dependencies.sandbox(receipt, mounts, variables)
        _payload(root, _wheels(False), False)
        _venv(root, python)
        libs = []
        if variables['PYTHON'].startswith('/python/'):
            libs.append('/python/lib')
        if variables['WHISPER_DEVICE'] == 'cuda' and not settings.get('cuda_runtime'):
            steps = _wheels(True)
            location, _ = _active(steps)
            require(location, 'Install the Whisper recipe for a GPU to add CUDA libraries.')
            _payload(location, steps, True)
            for path in sorted(location.glob('nvidia/*/lib')):
                target = '/cuda/' + path.parent.name
                mounts[path] = target
                libs.append(target)
        if libs:
            if extra := variables.get('LD_LIBRARY_PATH'):
                libs.append(extra)
            variables['LD_LIBRARY_PATH'] = os.pathsep.join(libs)
    except ERRORS as exc:
        raise ShooError(f'Cannot verify Whisper · {exc}') from None
