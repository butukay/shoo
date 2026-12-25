"""Portable vLLM for the bundled Qwen Safetensors recipes. All inference runs inside bubblewrap."""

from functools import lru_cache
from pathlib import Path

import platform
import tomllib
import shlex
import json
import re
import os

from . import dependencies, registry_sandbox, registry, catalog, ShooError
from .registry import require, fields, digest, token, SHA256
from . import registry_store as store
from . import speech_store as wheels

SUPPORTED = {'qwen-fast', 'qwen-original', 'qwen-uncensored'}
VERSION = '0.31.0'
SITE = 'lib/python3.12/site-packages'
PACKAGES = '/venv/' + SITE


@lru_cache(maxsize=2)
def _parse(payload):
    data = tomllib.loads(payload.decode())
    fields(data, ['fetch'])
    versions = {}
    for step in registry.records(data['fetch'], 'name'):
        fields(step, ['name', 'url', 'size', 'sha256'])
        name = step['name']
        key, version, tag = name.split('-', 2)
        token(step['sha256'], SHA256)
        require(key not in versions and type(step['size']) is int and 0 < step['size'] <= 1 << 30,
                'Invalid or duplicate vLLM wheel.')
        require(re.fullmatch(r'https://files\.pythonhosted\.org/packages/[a-f0-9]{2}/[a-f0-9]{2}/[a-f0-9]{60}/'
                             + re.escape(name), step['url']), 'Expected a direct PyPI URL for vLLM.')
        require(re.fullmatch(r'(?:(?:py2\.)?py3[0-9]?-none-any|(?:py3-none|cp312-cp312|cp3(?:[6-9]|1[0-2])-abi3)-'
                             r'manylinux[\w.]+x86_64)\.whl', tag), 'Wrong vLLM wheel platform.')
        versions[key] = version
    require(len(versions) == 199 and versions.get('vllm') == VERSION and versions.get('torch') == '2.13.0'
            and versions.get('compressed_tensors') == '0.17.0' and versions.get('cuda_toolkit') == '13.0.3.0',
            'Incomplete vLLM 0.31.0 runtime.')
    return data['fetch']


def _wheels():
    path = registry.ROOT / 'runtimes/vllm-cp312.toml'
    require(not path.parent.is_symlink() and not registry.ROOT.is_symlink(), 'Invalid vLLM registry path.')
    try:
        return [entry.copy() for entry in _parse(registry.read_limited(path))]
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise ShooError(f'Cannot read the vLLM runtime · {exc}') from None


def model(recipe, directory, *, preview=False):
    key, spec = recipe['id'], recipe['recipe']
    require(key in SUPPORTED and spec['adapter'] == 'vLLM', 'Select a supported Qwen recipe.')
    steps = _wheels()
    root, _ = wheels._active(steps, runtime='vllm')
    program = (root or store.DATA / 'preview') / '.venv/bin/python'
    require(preview or root and program.is_file(), 'Install the vLLM recipe before launch.')
    files = {f['name']: f['sha256'] for f in recipe['fetch']}
    info = dict(id=key, label=recipe['label'], version=recipe['version'], revision=recipe['version'],
                identity=recipe['repo'], files=list(files), digest=digest(files), data_only=True, snapshot=True,
                engine='vllm', engine_version=VERSION, artifact='snapshot', requirements=dict(device='cuda'),
                profiles=[], engine_digest=digest([VERSION, steps]))
    if preview:
        info['preview'] = True
    settings = dict(managed_vllm=True, launcher=str(program), package=info, env={'MAX_LEN': 8192})
    return catalog.Model(spec['model'], recipe['label'], 'vLLM', directory, settings, ('LLM', 'Vision'),
                         quant=tuple(spec['quant']))


def _check(device):
    require(device.uuid != 'cpu' and device.vendor == 'nvidia', 'The vLLM runtime needs an NVIDIA GPU.')
    if device.cuda and device.cuda.split('.')[0].isdigit():
        require(int(device.cuda.split('.')[0]) >= 13, 'The bundled vLLM runtime needs a CUDA 13 capable driver.')
    libc, version = platform.libc_ver()
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64' and libc == 'glibc'
            and tuple(map(int, version.split('.')[:2])) >= (2, 34), 'vLLM wheels need Linux x86_64 and glibc 2.34+.')


def _pending(target, base):
    steps = _wheels()
    if wheels._ready(steps, runtime='vllm'):
        root, _ = wheels._active(steps, runtime='vllm')
        try:
            dependencies.validate(json.loads(registry.read_limited(root / 'python.json')), full=False)
            return None
        except (ShooError, OSError, ValueError, TypeError, KeyError):
            pass
    return dict(python=dependencies.resolve('shoo/python3.12'), wheels=steps, device=target, base=base)


def extend(operation, device):
    _check(device)
    binding = _pending(device.uuid, operation['fingerprint'])
    if not binding:
        return operation
    python = binding['python']
    sources = [] if python['reused'] else python['spec']['fetch'].copy()
    code = {} if python['reused'] else {python['id']: python['version']}
    sources.extend(binding['wheels'])
    code.update(step['name'].split('-', 2)[:2] for step in binding['wheels'])
    deps = [dependencies.summary(python), dict(id='vllm', version=VERSION, provider='pypi', reused=False)]
    total = sum(s['size'] for s in sources) + operation['bytes']
    permissions = 'vLLM · bubblewrap · private loopback · one NVIDIA GPU · read-only weights · 24 h'
    lines = [line for line in operation['review'].splitlines()
             if line != operation['permissions'] and 'Uses configured vLLM' not in line]
    lines += [permissions, f'Python     {python["provider"]}/{python["id"]} · {python["version"]}',
              f'Trust      vLLM {VERSION} · {len(binding["wheels"])} pinned PyPI wheels · CUDA 13',
              'Lock       registry/runtimes/vllm-cp312.toml', 'SHA-256    ' + digest(binding['wheels']),
              f'Total      {total / 2**30:.2f} GiB before cache reuse']
    op = dict(operation, vllm=binding, dependencies=deps, sources=operation['sources'] + sources, data_only=False,
              trust=digest(binding), code=code, bytes=total, permissions=permissions, review='\n'.join(lines))
    del op['fingerprint']
    return op | dict(fingerprint=digest(op))


def prepare(operation, trust, *, check=None):
    binding = operation.get('vllm')
    if not binding:
        return
    require(operation['trust'] == trust == digest(binding) and operation['device'] == binding['device'],
            'Review and approve this exact vLLM build.')
    registry_sandbox.probe()
    try:
        with store.locked(check):
            require(_pending(operation['device'], binding['base']) == binding, 'The vLLM plan changed. Review it again.')
            python = dependencies.prepare(binding['python'], locked=True, check=check)
            wheels._publish(binding['wheels'], python, check, runtime='vllm')
    except wheels.ERRORS as exc:
        raise ShooError(f'Cannot install the vLLM runtime · {exc}') from None


def _arguments(model, env, port):
    # The local HyperQwen adapter supports extra flags. Never pass them through to the portable server.
    require(env.get('VISION_OFFLOAD') != '1', 'Portable vLLM supports vision on GPU only.')
    args = ['/venv/bin/python', '-IB', '-m', 'vllm.entrypoints.cli.main', 'serve', '/weights',
            '--host', '127.0.0.1', '--port', str(port), '--served-model-name', model.id,
            '--load-format', 'safetensors', '--enforce-eager', '--max-model-len', str(env['MAX_LEN']),
            '--max-num-seqs', str(env['MAX_SEQS']), '--gpu-memory-utilization', str(env['GPU_UTIL'])]
    if env.get('VISION') != '1':
        args.append('--language-model-only')
    parts = shlex.split(env.get('EXTRA_ARGS', ''))
    if '--cpu-offload-gb' in parts:
        pos = parts.index('--cpu-offload-gb') + 1
        require(pos < len(parts) and re.fullmatch(r'[0-9]{1,6}', parts[pos]), 'Invalid CPU offload amount.')
        args += ['--cpu-offload-gb', parts[pos]]
    return args


def bind(model, env, mounts, variables, port):
    """Populate the existing private snapshot sandbox. No model or wheel code runs here."""
    steps = _wheels()
    root, _ = wheels._active(steps, runtime='vllm')
    require(root and model.binary == root / '.venv/bin/python'
            and model.settings['package']['engine_digest'] == digest([VERSION, steps]), 'vLLM runtime changed.')
    try:
        python = json.loads(registry.read_limited(root / 'python.json'))
        receipt = dict(python=python, recipe=dict(dependencies=['shoo/python3.12']))
        dependencies.sandbox(receipt, mounts, variables)
        wheels._payload(root, steps, False, runtime='vllm')
        wheels._venv(root, python)
    except wheels.ERRORS as exc:
        raise ShooError(f'Cannot verify vLLM · {exc}') from None
    mounts[root / '.venv'] = '/venv'
    if Path('/usr/include').is_dir():
        mounts[Path('/usr/include')] = '/usr/include'
    if variables['PYTHON'].startswith('/python/'):
        include = Path(python['path']).parents[1] / 'include'
        if include.is_dir() and not include.is_symlink() and python['provider'] != 'shoo':
            mounts[include] = '/python/include'
    cuda = PACKAGES + '/nvidia/cu13'
    libraries = ['/python/lib', cuda + '/lib', PACKAGES + '/torch/lib']
    for path in sorted((root / '.venv' / SITE).glob('nvidia/*/lib')):
        if path.is_dir() and re.fullmatch(r'[A-Za-z0-9_]+', path.parent.name):
            libraries.append(PACKAGES + '/nvidia/' + path.parent.name + '/lib')
    variables.update(VLLM_HOST_IP='127.0.0.1', VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1', VLLM_USE_FLASHINFER_SAMPLER='0',
                     HF_HOME='/tmp/hub', HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TRANSFORMERS_OFFLINE='1',
                     XDG_CACHE_HOME='/tmp/cache', VLLM_CACHE_ROOT='/tmp/cache', VLLM_CONFIG_ROOT='/tmp/config',
                     TORCHINDUCTOR_CACHE_DIR='/tmp/inductor', TRITON_CACHE_DIR='/tmp/triton', USER='shoo', LOGNAME='shoo',
                     PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', CUDA_HOME=cuda,
                     PATH=f'/venv/bin:{cuda}/bin:{PACKAGES}/ninja/data/bin:/usr/bin:/bin',
                     LD_LIBRARY_PATH=os.pathsep.join(dict.fromkeys(libraries)))
    return _arguments(model, env, port), '/tmp'
