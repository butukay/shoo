"""Private CPython and wheel generations for the bundled ImageGen worker."""

from pathlib import Path

import platform
import hashlib
import tomllib
import json
import os
import re

from . import dependencies, registry_sandbox, registry, catalog, ShooError
from .registry import require, digest, fields, token, SHA256
from . import registry_store as store, speech_store as wheels

LOCK = '6a1e9055d36607dde48803eca48d1c1634708c230dfb9e91b5c8e70c762e7492'
TORCH = 'torch-2.14.1+cu130-cp314-cp314-manylinux_2_28_x86_64.whl'
MODULES = ('torch', 'diffusers', 'transformers', 'accelerate', 'PIL', 'sdnq', 'orbitquant')


def _wheels():
    folder = registry.ROOT / 'runtimes'
    require(not folder.is_symlink() and not registry.ROOT.is_symlink(), 'Invalid runtime registry.')
    raw = registry.read_limited(folder / 'imagegen-cp314.toml')
    require(hashlib.sha256(raw).hexdigest() == LOCK, 'ImageGen runtime lock changed.')
    spec = tomllib.loads(raw.decode())
    fields(spec, ['fetch'])
    names = set()
    for entry in registry.records(spec['fetch'], 'name'):
        fields(entry, ['name', 'url', 'size', 'sha256'])
        name = entry['name']
        key, version, tag = name.split('-', 2)
        token(entry['sha256'], SHA256)
        require(key not in names and type(entry['size']) is int and 0 < entry['size'] <= 1 << 30,
                'Invalid or duplicate image runtime dependency.')
        if key == 'torch':
            require(name == TORCH and entry['url'] == 'https://download-r2.pytorch.org/whl/cu130/' +
                    name.replace('+', '%2B'), 'Expected the PyTorch CUDA 13 release.')
        else:
            require(re.fullmatch(r'https://files\.pythonhosted\.org/packages/[a-f0-9]{2}/[a-f0-9]{2}/[a-f0-9]{60}/'
                                 + re.escape(name), entry['url']), 'Expected a direct PyPI wheel URL.')
        require(re.fullmatch(r'(?:py(?:2\.py)?3-none-any|(?:py3-none|cp314-cp314|cp3(?:6|8|10)-abi3)-'
                             r'manylinux[\w.]+x86_64)\.whl', tag), 'Wrong image wheel platform.')
        names.add(key)
    require({'torch', 'diffusers', 'sdnq', 'orbitquant', 'accelerate', 'transformers', 'pillow'} <= names,
            'Incomplete ImageGen runtime.')
    return spec['fetch']


def _complete(root):
    return ((root / '.venv/bin/python').is_file() and (root / 'python.json').is_file()
            and all((root / wheels.PACKAGES / name / '__init__.py').is_file() for name in MODULES))


def current():
    """Fast discovery without executing the interpreter or importing third-party code."""
    try:
        if (store.DATA / 'image').is_dir():
            root, _ = wheels._active(_wheels(), runtime='image')
            if root and _complete(root):
                return root
    except (OSError, ValueError, TypeError, KeyError, ShooError):
        pass
    return None


def _configured():
    root = catalog.config().get('imagegen', {}).get('root')
    return root and not catalog.path(root).is_relative_to(store.DATA / 'image')


def _pending():
    if _configured():
        return None
    libc, version = platform.libc_ver()
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64' and libc == 'glibc'
            and tuple(map(int, version.split('.')[:2])) >= (2, 28), 'ImageGen requires Linux x86-64 and glibc 2.28+.')
    steps = _wheels()
    if (active := current()) and wheels._ready(steps, runtime='image'):
        try:
            dependencies.validate(json.loads(registry.read_limited(active / 'python.json')), full=False)
            return None
        except (ShooError, OSError, KeyError, ValueError, TypeError):
            pass
    return dict(python=dependencies.resolve('shoo/python3.14'), wheels=steps)


def extend(operation, device):
    try:
        if _configured():
            return operation
        require(device.vendor == 'nvidia' and re.fullmatch(r'\d+\.\d+', device.cuda)
                and int(device.cuda.split('.')[0]) >= 13, 'ImageGen requires an NVIDIA GPU and CUDA 13 driver support.')
        binding = _pending()
        if binding is None:
            return operation
    except (ShooError, OSError, KeyError, TypeError, ValueError) as exc:
        return dict(operation, dependency_error=f'ImageGen runtime unavailable · {exc}')
    python = binding['python']
    deps = [*operation.get('dependencies', []), dependencies.summary(python)]
    code = dict(operation.get('code', {}))
    sources = []
    if not python['reused']:
        sources.extend(python['spec']['fetch'])
        code[python['id']] = python['version']
    for step in binding['wheels']:
        name, version, _ = step['name'].split('-', 2)
        deps.append(dict(id=name, version=version, provider='pytorch' if name == 'torch' else 'pypi', reused=False))
        code[name] = version
        sources.append(step)
    binding.update(base=operation['fingerprint'], device=device.uuid)
    permissions = 'ImageGen · pinned wheels · bubblewrap · private loopback · read-only weights · selected NVIDIA GPU · 6 h'
    op = dict(operation, image=binding, dependencies=deps, sources=operation.get('sources', []) + sources,
              bytes=operation.get('bytes', 0) + sum(s['size'] for s in sources), trust=digest(binding),
              data_only=False, permissions=permissions, code=code)
    if 'review' in op:
        review = [line for line in op['review'].splitlines()
                  if line != operation.get('permissions') and 'Uses configured ImageGen' not in line]
        versions = ', '.join(f'{name}@{v}' for name, v in code.items())
        review.extend([permissions, f'Trust these versions   {versions}', f'Total   {op["bytes"] / 2**20:.1f} MiB'])
        op['review'] = '\n'.join(review)
    op.pop('fingerprint')
    op['fingerprint'] = digest(op)
    return op


def prepare(operation, trust, *, check=None):
    if not (binding := operation.get('image')):
        return
    require(trust == operation['trust'] == digest(binding) and operation['device'] == binding['device'],
            'Review and approve this ImageGen runtime first.')
    try:
        registry_sandbox.probe()
        with store.locked(check):
            pending = _pending()
            require(pending and dict(pending, base=binding['base'], device=binding['device']) == binding,
                    'The ImageGen installation changed. Review it again.')
            python = dependencies.prepare(binding['python'], locked=True, check=check)
            wheels._publish(binding['wheels'], python, check, runtime='image')
            require(current(), 'Missing required ImageGen modules.')
    except wheels.ERRORS as exc:
        raise ShooError(f'Cannot prepare ImageGen · {exc}') from None


def bind(settings, mounts, variables):
    """Check all records before exposing the interpreter and its dependency tree."""
    active = current()
    root = catalog.path(settings['root']) if settings.get('root') else active
    if root and not settings.get('managed_image') and not root.is_relative_to(store.DATA / 'image'):
        return
    require(active and root == active, 'Install the ImageGen recipe to prepare its runtime.')
    try:
        python = json.loads(registry.read_limited(root / 'python.json'))
        receipt = dict(python=python, recipe=dict(dependencies=['shoo/python3.14']))
        dependencies.sandbox(receipt, mounts, variables)
        wheels._venv(root, python)
        wheels._payload(root, _wheels(), False, runtime='image')
        mounts[root / '.venv'] = '/venv'
        libraries = ['/python/lib'] if variables['PYTHON'].startswith('/python/') else []
        packages = root / wheels.PACKAGES
        for path in [packages / 'torch/lib', *sorted(packages.glob('nvidia/*/lib'))]:
            if path.is_dir():
                libraries.append('/venv/' + str(path.relative_to(root / '.venv')))
        if extra := variables.get('LD_LIBRARY_PATH'):
            libraries.append(extra)
        variables.update(LD_LIBRARY_PATH=os.pathsep.join(libraries), HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                         DO_NOT_TRACK='1', TRITON_CACHE_DIR='/tmp/triton', TORCHINDUCTOR_CACHE_DIR='/tmp/inductor')
    except wheels.ERRORS as exc:
        raise ShooError(f'Cannot verify ImageGen · {exc}') from None
