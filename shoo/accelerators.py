"""Pinned CUDA server components. Only the private launch namespace unpacks or runs them."""

from functools import lru_cache
from pathlib import Path

import platform
import hashlib
import tarfile
import tomllib
import zipfile
import shutil
import stat
import json
import sys
import os
import re


ADAPTERS = ('Strata', 'Basalt')
LOCAL = {
    'strata': dict(id='strata', kind='local', adapter='Strata', version='v0.2.42',
                   lock='5d939736fa57901187c0e89b7bd923858b421295540f6d209d27225ed2a36da0',
                   requirements=dict(arch='x86_64', device='cuda', min_cc='7.5', min_cuda='13.0')),
    'basalt': dict(id='basalt', kind='local', adapter='Basalt', version='v0.11.0',
                   lock='01bb7922a92474f793076da80a3e7ac5363c420de85a9a5784abfdad9fd9d68c',
                   requirements=dict(arch='x86_64', device='cuda', min_cc='12.0', min_cuda='13.0')),
}
ORIGINS = {'strata': 'Niko1221/Strata', 'basalt': 'jesdga95/basalt'}
PYTHON = '/usr/bin/python3'
SCRIPT = '/accelerators.py'
CAP = 3 * 2**30


def accepts(artifact):
    from .registry import require

    engines = artifact.get('engines')
    if not isinstance(engines, dict) or not LOCAL.keys() & engines.keys():
        return False
    key = next(iter(LOCAL.keys() & engines.keys()))
    require(engines == {key: LOCAL[key]['version']} and 'projector' not in artifact,
            f'Use the pinned {key} build as the only engine for this artifact.')
    files = artifact['files']
    pattern = r'(?i)muse[-_]glimmer[-_.].*\.gguf' if key == 'strata' else r'.+\.basalt'
    require(len(files) == 1 and isinstance(files[0], str) and re.fullmatch(pattern, files[0]),
            'Strata needs one Muse Glimmer GGUF. Basalt needs one .basalt pack.')
    return True


def model(recipe, variant, info, directory):
    from . import catalog

    key = info['engine']
    adapter = LOCAL[key]['adapter']
    package = dict(info, data_only=True)
    file = variant['files'][0]
    source = directory / file if key == 'strata' else directory
    name = f"pkg/{recipe['id']}/{variant['id']}/{key}"
    return catalog.Model(name, recipe['label'], adapter, source, dict(binary=PYTHON, package=package),
                         ('LLM',), quant=('GGUF' if key == 'strata' else 'Basalt', variant['quant']))


def fields(model, device):
    from .model_settings import Field

    result = {'context': Field('Context, tokens', 8192, minimum=512, maximum=1048576)}
    if model.engine == 'Strata':
        result['kv_cache'] = Field('KV cache', 'auto', choices=('auto', 'fp16', 'q8_0', 'q5_0', 'q4_0', 'q4_1'))
        result['cpu_ffn'] = Field('FFNs on CPU (-1 auto)', -1, minimum=-1, maximum=78)
    elif model.settings.get('package', {}).get('id') == 'qwen4-basalt':
        result['kv_cache'] = Field('KV cache', 'int8', choices=('int8', 'fp16', 'nvfp4'))
    return result


@lru_cache(maxsize=1)
def _cpu_flags():
    try:
        with Path('/proc/cpuinfo').open() as stream:
            return set(next(line for line in stream if line.startswith('flags')).split())
    except (OSError, StopIteration):
        return set()


def _abi():
    # The system interpreter runs the sandbox bridge too. Never search an ambient venv.
    match = re.fullmatch('python3[.](12|13|14)', Path(PYTHON).resolve().name)
    return 'cp3' + match[1] if match else ''


@lru_cache(maxsize=1)
def _libstdcpp():
    for path in ('/usr/lib/libstdc++.so.6', '/usr/lib/x86_64-linux-gnu/libstdc++.so.6', '/usr/lib64/libstdc++.so.6'):
        try:
            if b'GLIBCXX_3.4.32' in Path(path).read_bytes():
                return True
        except OSError:
            pass
    return False


def _system_cublas():
    # These are the read-only library paths exposed by registry_sandbox.
    for folder in ('/opt/cuda/targets/x86_64-linux/lib', '/usr/local/cuda/lib64',
                   '/usr/lib', '/usr/lib/x86_64-linux-gnu'):
        root = Path(folder)
        try:
            for name in ('libcublas.so.13', 'libcublasLt.so.13'):
                lib = (root / name).resolve(strict=True)
                info = lib.stat()
                if (not lib.is_relative_to(root.resolve()) or info.st_uid or info.st_mode & 0o022
                        or not stat.S_ISREG(info.st_mode)):
                    break
            else:
                return folder
        except (OSError, RuntimeError):
            continue
    return ''


def dependency_error(key):
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        return 'These server builds require Linux x86-64.'
    flags = {'avx2', 'fma', 'f16c'} if key == 'strata' else {'avx2'}
    missing = flags - _cpu_flags()
    if missing:
        return 'Missing CPU features · ' + ', '.join(sorted(missing))
    if key == 'basalt':
        if not _abi():
            return 'Basalt requires system CPython 3.12, 3.13 or 3.14.'
        library, version = platform.libc_ver()
        if library != 'glibc' or not re.fullmatch(r'\d+\.\d+', version) or tuple(map(int, version.split('.'))) < (2, 38):
            return 'The Basalt release needs glibc 2.38 or newer.'
        if not _libstdcpp():
            return 'The Basalt release needs libstdc++ with GLIBCXX_3.4.32.'
    return ''


def check_device(model, device):
    from .registry import require

    key = model.engine.lower()
    require(device.vendor == 'nvidia' and device.total, f'{model.engine} requires an NVIDIA GPU.')
    capabilities = ('12.0',) if key == 'basalt' else ('7.5', '8.0', '8.6', '8.9', '9.0', '12.0')
    require(device.cc in capabilities, f'{model.engine} · CC {device.cc or "unknown"} · supported ' + ', '.join(capabilities))
    require(re.fullmatch(r'\d+\.\d+', device.cuda) and int(device.cuda.split('.')[0]) >= 13,
            f'{model.engine} needs CUDA 13 driver support.')
    minimum = (580, 95, 5) if key == 'basalt' else (580,)
    require(re.fullmatch(r'\d+(?:\.\d+){1,2}', device.driver) and tuple(map(int, device.driver.split('.'))) >= minimum,
            f'{model.engine} needs NVIDIA driver ' + '.'.join(map(str, minimum)) + ' or newer.')
    error = dependency_error(key)
    require(not error, error)


def _sources(key):
    from .registry import require, read_limited, token, SHA256, FILE
    from . import registry

    build = LOCAL[key]
    folder = registry.ROOT / 'accelerators'
    require(not folder.is_symlink() and not registry.ROOT.is_symlink(), 'Invalid runtime registry.')
    raw = read_limited(folder / f'{key}.toml')
    require(hashlib.sha256(raw).hexdigest() == build['lock'], f'The {key} runtime lock changed.')
    steps = []
    for row in tomllib.loads(raw.decode())['fetch']:
        url = row['url']
        name = url.rsplit('/', 1)[-1]
        token(name, FILE)
        token(row['sha256'], SHA256)
        if name.endswith('.whl'):
            require(key == 'basalt' and re.fullmatch(r'https://files\.pythonhosted\.org/packages/[a-f0-9]{2}/'
                    r'[a-f0-9]{2}/[a-f0-9]{60}/' + re.escape(name), url), 'Invalid wheel origin.')
            abi = name.rsplit('-', 3)[1]
            if abi not in ('py3', 'cp36', _abi()) or name.startswith('nvidia_cublas-') and _system_cublas():
                continue
        else:
            require(url == f"https://github.com/{ORIGINS[key]}/releases/download/{build['version']}/{name}"
                    and name.endswith('.tar.gz'), 'Invalid upstream release.')
        steps.append(dict(row, name=name))
    return steps


def _approved_steps(assembly):
    from .registry import digest, require

    key = assembly['id']
    steps = _sources(key)
    require(assembly['identity'] == digest([LOCAL[key], steps]), 'Runtime changed. Review the installation again.')
    return steps


def _cached(path, size):
    try:
        info = path.lstat()
        return stat.S_ISREG(info.st_mode) and info.st_size == size and info.st_uid == os.getuid()
    except OSError:
        return False


def plan(key):
    from .registry import digest
    from . import registry_store as store

    error = dependency_error(key)
    steps = _sources(key)
    identity = digest([LOCAL[key], steps])
    cache = store.DATA / 'cache'
    approved = cache / ('approved-' + identity)
    reused = (not cache.is_symlink() and _cached(approved, 0)
              and all(_cached(cache / row['sha256'], row['size']) for row in steps))
    return dict(id=key, version=LOCAL[key]['version'], identity=identity, error=error,
                sources=[] if reused else steps, reused=reused)


def prepare(assembly, check=None):
    """Called under the package store lock after the exact code plan has been approved."""
    from . import registry_sandbox, registry_store as store
    from .registry import require

    key = assembly['id']
    require(not assembly['error'] and assembly == plan(key), 'Runtime changed. Review the installation again.')
    registry_sandbox.probe()
    # A same-size damaged cache entry is repaired on explicit reinstall.
    for step in _approved_steps(assembly):
        store._download(step, check, store.DATA)
    cache = store.DATA / 'cache'
    marker = cache / ('approved-' + assembly['identity'])
    if not _cached(marker, 0):
        with marker.open('xb') as approved:
            os.fchmod(approved.fileno(), 0o400)
            os.fsync(approved.fileno())
        store._sync(cache)


def check_data(candidate, directory, recipe):
    from .registry import digest, require
    from . import registry_store as store

    info = candidate.settings['package']
    key = info['engine']
    variant = next((v for v in recipe['artifacts'] if v['id'] == info['artifact']), None)
    require(variant and accepts(variant) and variant['engines'] == {key: LOCAL[key]['version']}
            and info['engine_digest'] == digest(LOCAL[key]) and info['files'] == variant['files']
            and candidate == model(recipe, variant, info, directory), 'Accelerator package changed.')
    row = next(item for item in recipe['fetch'] if item['name'] == variant['files'][0])
    require(row['sha256'] == info['digest'], 'Model digest changed.')
    assembly = plan(key)
    require(not assembly['error'], assembly['error'])
    require(assembly['reused'], f'Install {recipe["id"]} again to approve this version of {key}.')
    for step in _approved_steps(assembly):
        require(store.checksum(store.DATA / 'cache' / step['sha256']) == step['sha256'],
                f'Corrupt {key} cache. Reinstall {recipe["id"]}.')


def launch(candidate, device, port, values):
    from . import registry_sandbox, registry_store as store
    from .registry import require

    info = candidate.settings['package']
    key = info['engine']
    check_device(candidate, device)
    assembly = plan(key)
    require(assembly['reused'], f'Unapproved or missing runtime · {key}.')
    name, = info['files']
    weight = '/weights/' + name
    mounts = {Path(__file__).resolve(): SCRIPT, candidate.weight_directory / name: weight}
    checks = {weight: info['digest']}
    for step in _approved_steps(assembly):
        target = '/packages/' + step['name']
        mounts[store.DATA / 'cache' / step['sha256']] = target
        checks[target] = step['sha256']
    payload = dict(key=key, model=weight, alias=candidate.id, port=port, options=values)
    args = [PYTHON, '-ISB', SCRIPT, json.dumps(payload)]
    variables = dict(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1',
                     STRATA_NO_ACQUIRE='1', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
    return registry_sandbox.wrap(args, variables, '/tmp', port=port, mounts=mounts,
                                 device=device, checks=checks, temporary_bytes=CAP)


def _member(root, name):
    path = Path(name)
    if path.is_absolute() or '..' in path.parts or not path.parts or '\\' in name or len(name) > 1024:
        raise ValueError('Unsafe archive path.')
    return root / path


def _copy(src, dest, mode, size):
    if not 0 <= size <= CAP:
        raise ValueError('Invalid member size.')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('xb') as out:
        shutil.copyfileobj(src, out, length=1 << 20)
        if out.tell() != size:
            raise ValueError('Truncated runtime file.')
        os.fchmod(out.fileno(), mode)


def _unpack(archive, root):
    """Expand a preverified release into its own empty directory in the sandbox tmpfs."""
    root.mkdir()
    links = []
    with tarfile.open(archive, mode='r|gz') as stream:
        for i, member in enumerate(stream):
            if i >= 50000:
                raise ValueError('Too many files in the release.')
            if member.isdir():
                continue
            path = _member(root, member.name)
            if member.issym() or member.islnk():
                # No archive links exist while any member is being written.
                target = path.parent / member.linkname if member.issym() else _member(root, member.linkname)
                if Path(member.linkname).is_absolute() or not target.resolve().is_relative_to(root):
                    raise ValueError('Unsafe runtime link.')
                links.append((path, target))
            elif member.isfile() and not member.issparse():
                with stream.extractfile(member) as src:
                    _copy(src, path, 0o500 if member.mode & 0o111 else 0o400, member.size)
            else:
                raise ValueError('Unsupported runtime file.')
    for path, target in links:
        if path.parent.resolve() != path.parent or not target.resolve().is_relative_to(root):
            raise ValueError('Unsafe linked directory.')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target)


def _wheels(packages, site):
    """The release lock contains plain packages and shared libraries. Ignore installation hooks."""
    site.mkdir()
    for path in sorted(packages.glob('*.whl')):
        with zipfile.ZipFile(path) as wheel:
            for entry in wheel.infolist():
                if entry.is_dir():
                    continue
                dest = _member(site, entry.filename)
                if stat.S_ISLNK(entry.external_attr >> 16) or dest.suffix == '.pth':
                    raise ValueError('Unsupported wheel member.')
                with wheel.open(entry) as src:
                    _copy(src, dest, 0o400, entry.file_size)


def _single(root, pattern):
    matches = [path for path in root.rglob(pattern) if path.is_file()]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one {pattern} in the release.')
    return matches[0]


def _server(config, packages, work):
    """The two APIs get the same alias Shoo passes through its gateway."""
    options = config['options']
    host = ['--host', '127.0.0.1', '--port', str(config['port'])]
    name, file = config['alias'], config['model']
    args = ['--model', file, '--max-context', str(options['context'])]
    if 'kv_cache' in options:
        args += ['--kv', options['kv_cache']]
    if config['key'] == 'basalt':
        root = work / 'basalt'
        site = work / 'site'
        _unpack(_single(packages, 'basalt-*.tar.gz'), root)
        _wheels(packages, site)
        binary = _single(root, 'bin/basalt')
        server = binary.parent.parent / 'serve/server.py'
        libraries = _single(site, 'libcublas.so.13').parent if list(packages.glob('nvidia_cublas-*.whl')) else ''
        env = dict(LD_LIBRARY_PATH=str(libraries), PYTHONPATH=str(site))
        return [PYTHON, '-BS', str(server), '--engine-bin', str(binary), '--alias', name, *host, *args], env
    engine = work / 'glimmer'
    control = work / 'control'
    _unpack(_single(packages, 'strata-glimmer-*.tar.gz'), engine)
    _unpack(_single(packages, 'strata-control-*.tar.gz'), control)
    binary = _single(engine, 'strata-glimmer')
    python = _single(control, 'python/bin/python3.12')
    server = python.parents[2] / 'serve/server.py'
    profile = work / 'strata.json'
    offload = options['cpu_ffn']
    args += ['--gpus', '1', '--cpu-ffn', 'auto' if offload == -1 else str(offload)]
    # The GGUF tokenizer is exported by the engine into a private, disposable directory.
    profile.write_text(json.dumps(dict(arch='muse-glimmer', exe=str(binary), args=args, backend='cuda',
                                       model_name=name, tokenizer=str(work / 'tokenizer'), cwd=str(work))))
    return [str(python), '-IB', str(server), '--engine', 'strata', '--offline',
            '--config', str(profile), *host], dict(LD_LIBRARY_PATH=str(binary.parent))


if __name__ == '__main__':
    if Path(__file__) != Path(SCRIPT) or not Path('/bridge.py').is_file():
        raise SystemExit('Start this worker through Shoo.')
    command, environment = _server(json.loads(sys.argv[1]), Path('/packages'), Path('/tmp'))
    environment['LD_LIBRARY_PATH'] = ':'.join(filter(None, (environment['LD_LIBRARY_PATH'], os.getenv('LD_LIBRARY_PATH'))))
    os.execve(command[0], command, dict(os.environ) | environment)
