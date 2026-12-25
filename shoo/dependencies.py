"""A dependency names a capability. A reviewed provider supplies the concrete files."""

from pathlib import Path

import platform
import tomllib
import re

from . import ShooError, python_store, interpreters, registry, catalog
from .registry import require, digest, token

PYTHON = re.compile(r'(shoo|local|pacman|apt|dnf)/(python(3\.1[1-4]))')


def standalone(key):
    folder = registry.ROOT / 'runtimes'
    require(not folder.is_symlink() and not registry.ROOT.is_symlink(), 'Invalid runtime registry.')
    token(key, r'python3\.1[1-4]')
    try:
        spec = tomllib.loads(registry.read_limited(folder / (key + '.toml')).decode())
        python_store.validate(spec)
        require(key == spec['id'], 'Runtime ID mismatch.')
        return spec
    except (OSError, ValueError, TypeError, RecursionError, KeyError) as exc:
        raise ShooError(f'Cannot resolve {key} · {exc}') from None


def in_environment(environment):
    """Describe an existing venv without replacing its interpreter or importing modules."""
    binary = environment / 'bin/python'
    if not binary.is_file():
        return None
    for folder in (environment / 'lib').glob('python3.1[1-4]'):
        version = folder.name[6:]
        provider = interpreters.find(version, environment=environment)
        if provider and binary.samefile(provider['path']):
            return dict(provider, reference='shoo/' + folder.name, id=folder.name, reused=True)
    return None


def _installed(version, provider, environment=None):
    selected = '' if provider == 'shoo' else provider
    found = interpreters.find(version, environment=environment, provider=selected)
    if found or selected not in ('', 'local'):
        return found
    # Some local launchers point to a Python outside the system and uv directories.
    config = catalog.config()
    roots = []
    if launcher := config.get('hyperqwen', {}).get('launcher'):
        path = catalog.path(launcher)
        if len(path.parents) >= 2:
            roots.append(path.parents[1] / 'venv')
    for section in ('imagegen', 'whisper'):
        if root := config.get(section, {}).get('root'):
            roots.append(catalog.path(root) / '.venv')
    for root in roots:
        found = interpreters.find(version, environment=root, provider=selected)
        if found:
            return found
    return None


def resolve(reference, *, environment=None):
    match = PYTHON.fullmatch(reference)
    require(match, 'Expected a Python dependency such as shoo/python3.12.')
    provider, key, version = match.groups()
    found = _installed(version, provider, environment)
    if found:
        return dict(found, reference=reference, id=key, reused=True)
    require(provider == 'shoo', f'No matching installed provider for {reference}.')
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64' and platform.libc_ver()[0] == 'glibc',
            'The portable Python build requires Linux x86_64 with glibc.')
    spec = standalone(key)
    installed = python_store.resolve(spec)
    return dict(reference=reference, id=key, version=spec['version'], provider='shoo', stamp=digest(spec),
                reused=bool(installed), path=str(python_store.path(spec)), spec=spec)


def summary(provider):
    return {k: provider[k] for k in ('id', 'version', 'provider', 'reused')}


def prepare(choice, *, locked=False, check=None):
    require(resolve(choice['reference']) == choice, 'The Python provider changed. Review the plan again.')
    if not choice['reused']:
        python_store.install(choice['spec'], locked=locked, check=check)
    pinned = dict(choice, reused=True)
    validate(pinned, check=check)
    return pinned


def validate(choice, *, check=None, full=True):
    ref = PYTHON.fullmatch(choice['reference'])
    require(ref and choice['id'] == ref[2] and choice.get('reused'), 'Invalid Python binding.')
    if choice['provider'] == 'shoo':
        spec = choice['spec']
        require(ref[1] == 'shoo' and spec['id'] == ref[2] and digest(spec) == choice['stamp']
                and str(python_store.resolve(spec)) == choice['path'], 'Portable Python changed. Reinstall it.')
        if full:
            python_store.verify(spec, check=check)
    else:
        found = _installed(ref[3], choice['provider'])
        require(found and all(choice.get(k) == v for k, v in found.items()),
                'The installed Python provider changed. Review the package again.')


def sandbox(receipt, mounts, env, *, full=True):
    """Expose the selected interpreter inside this sandbox only."""
    dep = receipt.get('python')
    if not dep:
        require(not receipt['recipe'].get('dependencies'), 'Missing Python binding.')
        return
    require(receipt['recipe'].get('dependencies') == [dep['reference']], 'Python dependency mismatch.')
    validate(dep, full=full)
    path = Path(dep['path'])
    name = dep['id']
    if dep['provider'] == 'shoo':
        mounts[path.parents[1]] = '/python'
        python = '/python/bin/' + name
    elif path.parent == Path('/usr/bin'):
        python = str(path)
    else:
        # Keep the user's home, configuration, virtualenv and package cache outside the namespace.
        python = '/python/bin/' + name
        mounts[path] = python
        folder = path.parents[1] / 'lib'
        stdlib = folder / name
        require(path.parent.name == 'bin' and stdlib.is_dir() and not stdlib.is_symlink() and not folder.is_symlink(),
                'The local Python standard library is unavailable.')
        mounts[stdlib] = '/python/lib/' + name
        for library in folder.glob(f'lib{name}.so*'):
            if library.is_file() and not library.is_symlink():
                mounts[library] = '/python/lib/' + library.name
    env.update(PYTHON=python, PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               PATH=str(Path(python).parent) + ':/usr/bin:/bin')


def plan(reference):
    choice = resolve(reference)
    step = [] if choice['reused'] else choice['spec']['fetch']
    binding = choice['provider'] + '/' + choice['id']
    trust = '' if choice['reused'] else digest(choice)
    lines = [reference, 'Provider   ' + binding, 'Version    ' + choice['version']]
    if step:
        lines.extend([f'Download   {step[0]["size"] / 2**20:.1f} MiB', step[0]['url'], step[0]['sha256'],
                      'Trust this Python build for sandboxed packages. No change to system Python or PATH.'])
    else:
        lines.extend(['Reuse      ' + choice['path'], 'Download   0 B'])
    op = dict(reference=reference, kind='runtime', id=choice['id'], version=choice['version'],
              provider=choice['provider'], python=choice, recipe='', sources=step, bytes=sum(s['size'] for s in step),
              dependency_error='', review='\n'.join(lines), trust=trust, local=choice['reused'])
    return op | dict(fingerprint=digest(op))
