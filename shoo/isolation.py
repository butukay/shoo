"""ImageGen loaders shipped inside model snapshots are executable dependencies."""

from pathlib import Path

import hashlib
import secrets
import json
import os
import re

from . import ShooError, registry_sandbox, registry_store

FORMATS = {'.json', '.safetensors', '.py', '.txt', '.model', '.tiktoken', '.jinja'}


def custom(model):
    if model.engine != 'ImageGen':
        return False
    if model.preset.get('custom_pipeline') or model.preset.get('loader'):
        return True
    if package := model.settings.get('package'):
        return any(registry_store.file_name(name).endswith('.py') for name in package.get('files', ()))
    return any(model.source.rglob('*.py'))


def required(model):
    """Every managed model runs in a private namespace, including data-only snapshots."""
    return bool(model.settings.get('package')) or model.engine == 'Whisper' or custom(model)


def _revision(model):
    package = model.settings.get('package')
    if package:
        revision = package.get('revision', '')
        if not isinstance(revision, str) or not re.fullmatch(r'[0-9a-f]{40}', revision):
            raise ShooError('A pinned ImageGen revision is required.')
        if package.get('identity', model.preset.get('repo')) != model.preset.get('repo'):
            raise ShooError('The ImageGen preset and package repositories differ.')
        return revision
    revision = model.source.name
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', revision):
        raise ShooError('Invalid ImageGen revision.')
    return revision


def _managed_files(model, package):
    names = package.get('files')
    if not isinstance(names, list) or not names:
        raise ShooError('ImageGen requires a complete package manifest.')
    declared = {registry_store.file_name(name) for name in names}
    needed = {model.preset.get('cache_index', 'model_index.json'), *model.preset.get('extra_files', ())}
    if pipeline := model.preset.get('custom_pipeline'):
        needed.add(f'{pipeline}.py')
    if model.preset.get('loader') == 'orbitquant':
        needed.add('moss_orbitquant.py')
    if not needed <= declared or len(declared) != len(names):
        raise ShooError('Incomplete or ambiguous ImageGen package manifest.')
    root = model.source
    if not root.is_dir() or root.resolve() != root.absolute():
        raise ShooError('Invalid ImageGen package directory.')
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ShooError('Managed ImageGen files cannot be symbolic links.')
        if path.is_dir():
            continue
        name = path.relative_to(root)
        if not path.is_file() or name.as_posix() not in declared:
            raise ShooError('Unexpected file in ImageGen package.')
        if name.suffix not in FORMATS and name.as_posix() != 'SHA256SUMS':
            raise ShooError('Unsupported file type in ImageGen package.')
        declared.remove(name.as_posix())
        yield name, path
    if declared:
        raise ShooError('Missing files in ImageGen package.')


def files(model):
    if package := model.settings.get('package'):
        yield from _managed_files(model, package)
        return
    root = model.source.resolve(strict=True)
    blobs = root.parent.parent / 'blobs'
    for path in sorted(root.rglob('*')):
        if path.is_dir() and not path.is_symlink():
            continue
        target = path.resolve(strict=True)
        if not target.is_file() or not (target.is_relative_to(root) or target.parent == blobs):
            raise ShooError(f'Unsafe link in snapshot · {path.name}')
        if path.suffix.lower() not in FORMATS and path.name != 'SHA256SUMS':
            continue
        if path.name.startswith('.') or any(part.startswith('.') for part in path.relative_to(root).parts):
            continue
        yield path.relative_to(root), target


def fingerprint(model, device):
    return manifest(model, device)[0] if custom(model) else ''


def manifest(model, device):
    checks = {}
    paths = []
    digest = hashlib.sha256(json.dumps([model.id, model.preset, _revision(model), device.uuid],
                                       sort_keys=True).encode())
    if package := model.settings.get('package'):
        digest.update(json.dumps([package['id'], package.get('digest')]).encode())
    for name, path in files(model):
        paths.append(name)
        stamp = path.stat()
        digest.update(json.dumps([str(name), path.name, stamp.st_size, stamp.st_mtime_ns]).encode())
        if path.suffix == '.py' or name.suffix != '.safetensors':
            with path.open('rb') as stream:
                checksum = hashlib.file_digest(stream, 'sha256')
                digest.update(checksum.digest())
                checks[name] = checksum.hexdigest()
    return digest.hexdigest(), paths, checks


def key_path(root, unit, engine='ImageGen'):
    if not re.fullmatch(r'shoo-model-[-a-zA-Z0-9]+\.service', unit):
        raise ShooError('Invalid model unit.')
    return root / unit / ('speech.key' if engine == 'Whisper' else 'image.key')


def create_key(path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'w') as stream:
        stream.write(secrets.token_hex(32))


def speech_plan(model, device, port, values, key):
    env = Path(model.settings['root']).expanduser() / '.venv'
    mounts = {env: '/venv', Path(__file__).with_name('transcriber.py'): '/transcriber.py', key: '/run/speech.key'}
    names = model.settings.get('package', {}).get('files') or (
        'model.bin', 'config.json', 'tokenizer.json', 'preprocessor_config.json', 'vocabulary.json', 'vocabulary.txt')
    for name in names:
        path = model.source / name
        if path.is_file():
            mounts[path.resolve()] = '/weights/' + name
    variables = dict(TRANSCRIBE_API_KEY_FILE='/run/speech.key', WHISPER_MODEL='/weights',
                     WHISPER_DEVICE='cpu' if device.uuid == 'cpu' else 'cuda',
                     WHISPER_COMPUTE_TYPE=values['compute_type'], WHISPER_BEAM_SIZE=str(values['beam_size']),
                     WHISPER_CONCURRENCY=str(values['parallel']), HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    if device.uuid != 'cpu':
        libraries = []
        if runtime := model.settings.get('cuda_runtime'):
            for path in sorted(Path(runtime).expanduser().glob('nvidia/*/lib')):
                target = '/cuda/' + path.parent.name
                mounts[path] = target
                libraries.append(target)
        libraries.extend('/venv/' + str(p.relative_to(env)) for p in sorted(env.glob('lib/python*/site-packages/nvidia/*/lib')))
        variables['LD_LIBRARY_PATH'] = os.pathsep.join(libraries)
    from . import speech_store
    speech_store.bind(model.settings, mounts, variables)
    args = ['/venv/bin/python', '-IB', '/transcriber.py', '--host', '127.0.0.1', '--port', str(port)]
    return registry_sandbox.wrap(args, variables, '/tmp', port=port, mounts=mounts, device=device)


def image_plan(model, device, port, env, key, *, expected=None):
    root = Path(model.settings['root']).expanduser().resolve()
    builtin = model.settings.get('managed_image')
    if builtin:
        mounts = {Path(__file__).with_name('image_worker.py'): '/image_worker.py'}
    else:
        if not (root / '.venv/bin/python').is_file():
            raise ShooError('ImageGen environment not found.')
        mounts = {root / name: '/app/plugins/imagegen-mcp/' + name
                  for name in ('imagegen_mcp', 'models.json', '.venv')}
        mounts[root.parent / 'common'] = '/app/plugins/common'
    mounts[key] = '/run/image.key'
    revision = _revision(model)
    repo = model.preset['repo']
    if not re.fullmatch(r'[\w.-]+/[\w.-]+', repo):
        raise ShooError('A pinned Hugging Face snapshot is required.')
    snapshot = '/weights/models--' + repo.replace('/', '--') + '/snapshots/' + revision
    actual, names, hashes = manifest(model, device)
    if expected is not None and (actual if custom(model) else '') != expected:
        raise ShooError('The ImageGen snapshot or code changed.')
    checks = {f'{snapshot}/{name}': checksum for name, checksum in hashes.items()}
    for name in names:
        mounts[model.source / name] = f'{snapshot}/{name}'
    variables = {name: env[name] for name in ('IMAGEGEN_MODEL', 'IMAGEGEN_GPU', 'IMAGEGEN_OFFLOAD',
                                               'IMAGEGEN_VRAM_GB', 'IMAGEGEN_STEPS', 'IMAGEGEN_GUIDANCE')
                 if name in env}
    variables.update(YUKI_API_KEY_FILE='/run/image.key', IMAGEGEN_CACHE_DIR='/weights', IMAGEGEN_OUTPUT_DIR='/tmp/images',
                     HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', IMAGEGEN_REVISION=revision,
                     PYTHONPATH='/app', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
    if model.preset.get('loader') == 'orbitquant' and Path('/usr/include').is_dir():
        mounts[Path('/usr/include')] = '/usr/include'
    if builtin:
        from . import image_store
        image_store.bind(model.settings, mounts, variables)
        variables['SHOO_IMAGE_KEY_FILE'] = variables.pop('YUKI_API_KEY_FILE')
        variables.pop('PYTHONPATH')
        if custom(model) and expected and actual == expected:
            variables['SHOO_IMAGE_APPROVED_REVISION'] = revision
        cwd = Path('/tmp')
        args = ['/venv/bin/python', '-IB', '/image_worker.py']
    else:
        cwd = Path('/app/plugins/imagegen-mcp')
        args = [str(cwd / '.venv/bin/python'), '-m', 'imagegen_mcp']
    args.extend(['--host', '127.0.0.1', '--port', str(port)])
    return registry_sandbox.wrap(args, variables, cwd, port=port, mounts=mounts, device=device, timeout=21600,
                                 checks=checks)


def _qwen_runtime(model, env, mounts, variables):
    """Expose the installed HyperQwen entry points, never its checkout, key or model cache."""
    root = model.binary.parents[1]
    venv = root / 'venv'
    link = venv / 'bin/python'
    interpreter = link.resolve()
    visible = link.readlink() if link.is_symlink() else interpreter
    if not visible.is_absolute():
        visible = interpreter
    if not interpreter.is_file() or not (venv / 'bin/vllm').is_file():
        raise ShooError('A HyperQwen environment with vLLM is required.')
    # The vLLM console script and uv Python links use absolute interpreter paths.
    mounts[venv] = str(venv)
    if Path('/usr/include').is_dir():
        mounts[Path('/usr/include')] = '/usr/include'
    if not interpreter.is_relative_to('/usr/bin') and not interpreter.is_relative_to(venv):
        if not re.fullmatch('python3[.]1[1-4]', interpreter.name) or interpreter.parent.name != 'bin':
            raise ShooError('Unsupported HyperQwen interpreter layout.')
        prefix = interpreter.parents[1]
        if visible.resolve() != interpreter or '..' in visible.parts:
            raise ShooError('Unsafe Python interpreter path.')
        mounts[interpreter] = str(visible)
        mounts[prefix / 'lib'] = str(visible.parents[1] / 'lib')
        if (prefix / 'include').is_dir():
            mounts[prefix / 'include'] = str(visible.parents[1] / 'include')
    for name in ('launcher_common.sh', 'resolve_config.sh', 'resolve_api_key.sh', 'single-user/select_model.sh'):
        path = root / name
        if not path.is_file() or path.is_symlink():
            raise ShooError(f'Missing HyperQwen component · {name}')
        mounts[path] = str(path)
    mounts[model.binary] = str(model.binary)
    allowed = ('HOST', 'PORT', 'MAX_LEN', 'MAX_SEQS', 'GPU_UTIL', 'CTX', 'SPEC', 'PTH_FA', 'FA2_FP8KV',
               'VLLM_USE_FLASHINFER_SAMPLER', 'EXTRA_ARGS', 'VISION', 'VISION_OFFLOAD', 'MTP_DRAFT_VOCAB',
               'VLLM_OFFLOAD_KEEP_SHM', 'VLLM_HOST_IP', 'CC', 'CXX', 'NVCC_CCBIN', 'CUDA_HOME')
    variables.update({k: env[k] for k in allowed if k in env})
    variables.update(MODEL='/weights', HF_HOME='/tmp/hub', VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1',
                     TRANSFORMERS_OFFLINE='1', VLLM_CACHE_ROOT='/tmp/cache', VLLM_CONFIG_ROOT='/tmp/config',
                     XDG_CACHE_HOME='/tmp/cache', PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
                     TORCHINDUCTOR_CACHE_DIR='/tmp/inductor', TRITON_CACHE_DIR='/tmp/triton',
                     FLASHINFER_WORKSPACE_BASE='/tmp/flashinfer', USER='shoo', LOGNAME='shoo')
    return root


def snapshot_plan(model, args, env, device, port, extra_devices=()):
    """Treat managed data as untrusted even when the engine came from local configuration."""
    from . import packages

    info = model.settings['package']
    data = registry_store.read()
    key = info['id']
    if key not in data['active'] or model.weight_directory != packages._weights(data, key):
        raise ShooError('The selected files changed. Refresh the catalog.')
    files = packages._receipt(data, key)['files']
    mounts, checks = {}, {}
    for name in info['files']:
        path = model.weight_directory / registry_store.file_name(name)
        if path.is_symlink() or not path.is_file() or name not in files:
            raise ShooError('Invalid managed weight path.')
        mounts[path] = '/weights/' + name
        checks[mounts[path]] = files[name]
    variables = dict(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    writable = ()
    if model.engine == 'vLLM':
        if model.settings.get('managed_vllm'):
            from . import vllm_store
            args, cwd = vllm_store.bind(model, env, mounts, variables, port)
        else:
            cwd = _qwen_runtime(model, env, mounts, variables)
        writable = ('/dev/shm',)
    elif model.engine in ('llama.cpp', 'PrismML', 'Glimmer'):
        cwd = '/runtime'
        mounts[model.binary] = '/runtime/llama-server'
        for path in model.binary.parent.glob('lib*.so*'):
            if (path.is_file() and path.resolve().parent == model.binary.parent.resolve()
                    and re.fullmatch(r'lib[\w.+-]+\.so(?:\.\d+)*', path.name)):
                mounts[path] = '/runtime/' + path.name
        variables['LD_LIBRARY_PATH'] = '/runtime'
        if model.engine == 'Glimmer':
            variables.update({k: env[k] for k in ('LLAMA_ARG_BATCH', 'SPEC_TREE_N', 'SPEC_TREE_GROW') if k in env})
    else:
        raise ShooError('No sandbox for this model adapter.')
    mapping = {str(p): dst for p, dst in mounts.items()}
    return registry_sandbox.wrap([mapping.get(arg, arg) for arg in args], variables, cwd, port=port,
                                 mounts=mounts, device=device, extra_devices=extra_devices,
                                 writable=writable, checks=checks, temporary_bytes=3 * 2**30 if writable else 536870912)
