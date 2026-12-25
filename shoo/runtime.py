from contextlib import contextmanager, ExitStack
from pathlib import Path

import urllib.error
import http.client
import subprocess
import threading
import socket
import shlex
import fcntl
import json
import uuid
import time
import sys
import os
import io
import re

from . import ShooError, model_settings, transports, isolation, catalog, gpu
from . import split as splitting
from . import accelerators

BIN = Path(__file__).resolve().parents[1] / 'bin/shoo'
STATE = Path(os.environ.get('XDG_STATE_HOME', Path.home() / '.local/state')) / 'shoo'
RUNTIME = Path(os.environ.get('XDG_RUNTIME_DIR', f'/run/user/{os.getuid()}')) / 'shoo'
_held = threading.local()
ACTIVE = {'active', 'activating', 'reloading', 'deactivating'}
PORTS = {'PrismML': 8085, 'Glimmer': 8088, 'vLLM': 8000, 'Ollama': 11434, 'llama.cpp': 8090,
         'ImageGen': 5006, 'Whisper': 5012, 'Strata': 8130, 'Basalt': 8140}


def unit_paths():
    # A user manager can outlive a login and have different XDG paths.
    names = ('HOME', 'XDG_CONFIG_HOME', 'XDG_DATA_HOME', 'XDG_CACHE_HOME', 'XDG_STATE_HOME', 'XDG_RUNTIME_DIR')
    return [f'--setenv={name}={os.environ[name]}' for name in names if os.environ.get(name)]


def command(args, timeout=30, check=True):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ShooError(str(exc)) from None
    if check and result.returncode:
        raise ShooError((result.stderr or result.stdout).strip() or f'{args[0]}: exit code {result.returncode}')
    return result


def read_json(path, default):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def write_json(path, value):
    from .power import durable
    durable(path, value)


@contextmanager
def locked(name):
    # A preset rechecks the reviewed units and uses the ordinary start/stop
    # paths in the same critical section. Other threads still take flock.
    path = RUNTIME / (name + '.lock')
    token = (os.getpid(), path)
    if token in getattr(_held, 'locks', ()):
        yield
        return
    RUNTIME.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _held.locks = getattr(_held, 'locks', set()) | {token}
        try:
            yield
        finally:
            _held.locks.remove(token)


def model_options(model, device=None):
    if device:
        specific = read_json(catalog.CONFIG.with_name('device-settings.json'), {})
        if model.id in specific.get(device.uuid, {}):
            return specific[device.uuid][model.id].copy()
    if device is None or device.uuid != 'cpu':
        legacy = read_json(catalog.CONFIG.with_name('model-settings.json'), {})
        if model.id in legacy:
            return legacy[model.id].copy()
    if device is not None:
        from . import selection
        return selection.defaults(model, device)
    return {}


def save_model_options(model, device, changes, *, expected=None, reset=False):
    file = catalog.CONFIG.with_name('device-settings.json' if device else 'model-settings.json')
    with locked('model-settings'):
        data = read_json(file, {})
        models = data.setdefault(device.uuid, {}) if device else data
        original = model_options(model, device)
        if expected is not None and original != expected:
            raise ShooError('Settings changed in another window. Reopen them.')
        options = {} if reset else original
        for key, value in changes.items():
            if value is None:
                options.pop(key, None)
            else:
                options[key] = value
        model_settings.validate(model_settings.fields(model, device), options)
        models[model.id] = options
        write_json(file, data)


def port_for(model, device):
    base = int(model.settings.get('port', PORTS[model.engine]))
    primary = model.settings.get('primary_gpu')
    if device.uuid == 'cpu':
        return base + 100
    if model.engine in {'PrismML', 'Glimmer', 'vLLM', 'Ollama'} and primary and device.uuid != primary:
        return base + 1
    if not primary and model.engine == 'llama.cpp':
        return base + device.index
    return base


def _records():
    # Keep a projection for pre-upgrade clients, import legacy records by unit id.
    result = {}
    files = [*RUNTIME.glob('GPU-*.json'), *sorted((RUNTIME / 'instances').glob('*.json'))]
    for file in files:
        record = read_json(file, {})
        if not record:
            continue
        if not re.fullmatch(r'shoo-model-[-a-zA-Z0-9]+\.service', record['unit']):
            raise ShooError(f'Invalid unit name in {file.name}.')
        record.setdefault('instance', record['unit'].removesuffix('.service'))
        if not re.fullmatch(r'[A-Za-z0-9-]+', record['instance']):
            raise ShooError('Invalid instance.')
        record.setdefault('owner', None)
        result[record['unit']] = record
    return result


def instances(*, health=False):
    records = _records()
    if not records:
        return []
    result = command(['systemctl', '--user', 'show', '-p', 'Id,ActiveState,Result,MainPID,ControlGroup,LoadState,InvocationID',
                      *records], timeout=4, check=False)
    units = {}
    for block in result.stdout.strip().split('\n\n'):
        values = dict(line.split('=', 1) for line in block.splitlines() if '=' in line)
        if 'Id' in values:
            units[values['Id']] = values
    legacy = None
    for record in records.values():
        values = units.get(record['unit'], {})
        state = values.get('ActiveState', 'unknown')
        record.update(state=state, pid=int(values.get('MainPID', 0) or 0) or None,
                      result=values.get('Result', ''), cgroup=values.get('ControlGroup', ''),
                      invocation=values.get('InvocationID', ''))
        record['label'] = catalog.MODEL_LABELS.get(record['model'], record['label'])
        engine = record['engine']
        if 'capabilities' not in record:
            if legacy is None:
                legacy = catalog.discover(include_alternates=True)
            model = legacy.get(record['model'])
            record['capabilities'] = (catalog.capabilities(model, record.get('options')) if model else
                                      [{'Whisper': 'speech', 'ImageGen': 'image'}.get(engine, 'chat')])
        active = state == 'active'
        record.update(ready=None if state == 'unknown' else active, loaded=None, busy=None)
        if active and engine in {'Whisper', 'Ollama'}:
            record['loaded'] = True
        if health and active:
            probe(record)
    return list(records.values())


def status_records(*, health=False):
    # The first live unit keeps the legacy GPU key. Extra units retain their instance IDs.
    result = {}
    records = sorted(instances(health=health), key=lambda r: (r['state'] not in ACTIVE, r.get('created', 0)))
    for record in records:
        key = record['gpu'] if record['gpu'] not in result else record['instance']
        result[key] = record
    return result


def on_device(records, device, *, live=False):
    return [r for r in records.values() if (not live or r['state'] in ACTIVE)
            and (r['gpu'] == device.uuid or r.get('split') and r['split'][0] == device.uuid)]


def selected_record(records, device, instance=None):
    rows = on_device(records, device)
    if instance:
        return next((r for r in rows if instance in (r['instance'], r['unit'])), None)
    live = [r for r in rows if r['state'] in ACTIVE]
    if len(live) > 1:
        raise ShooError('Several models share this device. Choose --instance ID from shoo instances.')
    return next(iter(live or rows), None)


def key_file(model, record):
    if record.get('isolated') and model.engine in ('ImageGen', 'Whisper'):
        return str(isolation.key_path(RUNTIME, record['unit'], model.engine))
    if key := model.settings.get('key_file'):
        return str(catalog.path(key))
    return None


def probe(record):
    engine = record['engine']
    record.pop('image_offload', None)
    record.pop('ollama_memory', None)
    route = {'Ollama': '/api/ps'}.get(engine, '/health')
    try:
        key = None
        if engine == 'ImageGen' or engine == 'Whisper' and record.get('isolated'):
            model = catalog.discover(include_alternates=True)[record['model']]
            key = key_file(model, record)
        body = request(record['port'], route, key_file=key, timeout=1, cgroup=record['cgroup'])
        data = json.loads(body or b'{}')
        if engine in accelerators.ADAPTERS:
            record.update(ready=data.get('loaded') is True, loaded=data.get('loaded') is True)
        elif engine == 'vLLM':
            record['loaded'] = True
        elif engine == 'ImageGen' or engine == 'Whisper' and record.get('isolated'):
            for field in ('loaded', 'busy'):
                record[field] = data.get(field) if type(data.get(field)) is bool else None
            if engine == 'ImageGen' and data.get('offload') in ('model', 'sequential'):
                record['image_offload'] = data['offload']
        elif engine == 'Ollama':
            tag = record['model'].removeprefix('ollama/')
            models = data.get('models')
            active = next((m for m in models if isinstance(m, dict) and tag in (m.get('name'), m.get('model'))),
                          None) if isinstance(models, list) else None
            record['loaded'] = active is not None
            if active:
                size, vram = active.get('size'), active.get('size_vram')
                if type(size) is int and type(vram) is int and 0 <= vram <= size < 2**63 and size:
                    record['ollama_memory'] = (size, vram)
        elif engine in {'llama.cpp', 'Glimmer', 'PrismML'} and data.get('status') == 'ok':
            record['loaded'] = not data.get('sleeping') if 'sleeping' in data else None
    except (OSError, ValueError, KeyError, AttributeError, ShooError, http.client.HTTPException) as exc:
        if isinstance(exc, urllib.error.HTTPError):
            exc.close()
        record.update(ready=False, loaded=None, health_error=str(exc))


def endpoint(model, port):
    return f'http://127.0.0.1:{port}' + {'ImageGen': '/mcp', 'Whisper': '/transcribe'}.get(model.engine, '/v1')


def request(port, route, payload=None, key_file=None, timeout=2, *, cgroup=None):
    headers = {'Content-Type': 'application/json'}
    if key_file:
        if not cgroup:
            raise ShooError('Cannot verify which instance owns the port.')
        headers['Authorization'] = 'Bearer ' + transports.read_key(catalog.path(key_file))
    data = json.dumps(payload).encode() if payload is not None else None
    with transports.connection(port, timeout, cgroup=cgroup) as conn:
        conn.request('POST' if data is not None else 'GET', route, data, headers)
        with conn.getresponse() as response:
            result = response.read(4 * 1024 * 1024)
            if not 200 <= response.status < 300:
                raise urllib.error.HTTPError(route, response.status, response.reason, response.headers, io.BytesIO(result))
            return result


def launch_plan(model, device, port, options=None, *, unit=None, trust_code=None, split=None):
    settings = model.settings
    options = {} if options is None else options
    schema = model_settings.fields(model, device)
    model_settings.validate(schema, options)
    values = {key: field.default for key, field in schema.items()} | options
    if not 1 <= port <= 65535:
        raise ShooError(f'Invalid port {port}.')
    cpu = device.uuid == 'cpu'
    model_settings.check_device(model, device, values)
    if split is not None:
        splitting.check(model, device, split, options, {})
    if not model.source.exists():
        raise ShooError(f'Weights not found · {model.source}')
    package = model.settings.get('package', {})
    if package.get('data_only'):
        from . import packages
        packages.check_data(model)
    binary = model.binary
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ShooError(f'Engine {model.engine} unavailable: {binary}')
    env = gpu.environment().copy()
    env.update(CUDA_VISIBLE_DEVICES='' if cpu else device.uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID',
               PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
               TRANSFORMERS_OFFLINE='1', DO_NOT_TRACK='1')
    for key in ('IMAGEGEN_CUSTOM_PIPELINE', 'IMAGEGEN_REVISION', 'EXTRA_ARGS', 'PYTHON', 'PRINT_ARGV'):
        env.pop(key, None)
    cwd = binary.parent
    args = [str(binary)]
    key_file = None
    timeout = 600 if model.engine in accelerators.ADAPTERS else 480 if model.engine == 'vLLM' else 240
    if model.engine in {'llama.cpp', 'PrismML'}:
        extra = []
        if split is not None:
            second, percent = split
            for key in ('LLAMA_ARG_DEVICE', 'LLAMA_ARG_SPLIT_MODE', 'LLAMA_ARG_TENSOR_SPLIT', 'LLAMA_ARG_MAIN_GPU',
                        'LLAMA_ARG_N_GPU_LAYERS', 'LLAMA_ARG_RPC'):
                env.pop(key, None)
            # CUDA numbers visible devices from zero, in UUID order. Naming
            # both devices explicitly also rejects a CPU-only llama.cpp binary.
            env['CUDA_VISIBLE_DEVICES'] = f'{device.uuid},{second.uuid}'
            extra += ['--device', 'CUDA0,CUDA1', '--split-mode', 'layer', '--tensor-split', f'{100 - percent},{percent}']
        if model.engine == 'PrismML':
            long = device.uuid == settings.get('long_gpu')
            reasoning = json.dumps({'reasoning_effort': values.get('reasoning_effort', 'medium')})
            extra = ['--min-p', '0', '--chat-template-kwargs', reasoning,
                     '--spec-type', 'draft-mtp', '--spec-draft-n-min', '0', '--spec-draft-n-max', '3',
                     '--spec-draft-p-min', '0.1', '--sleep-idle-seconds', '120']
            if long:
                extra += ['--fit', 'off', '--cache-type-k', 'q8_0', '--cache-type-v', 'q8_0',
                          '--spec-draft-type-k', 'q8_0', '--spec-draft-type-v', 'q8_0']
        for key, flag in (('temperature', '--temp'), ('top_p', '--top-p'), ('top_k', '--top-k')):
            if key in options or model.engine == 'PrismML':
                extra += [flag, str(values[key])]
        if values.get('vision', 'off') != 'off':
            extra += ['--mmproj', str(catalog.projector(model))]
            if values['vision'] == 'cpu':
                extra.append('--no-mmproj-offload')
        if 'kv_cache' in values:
            extra += ['--cache-type-k', values['kv_cache'], '--cache-type-v', values['kv_cache']]
        layers = values.get('layers', -1)
        layers = '0' if cpu else 'auto' if layers == -1 else str(layers)
        alias = model.id if model.engine == 'PrismML' else model.label
        args += ['--model', str(model.source), '--alias', alias, '--host', '127.0.0.1', '--port', str(port),
                 '--no-webui', '--n-gpu-layers', layers, '--flash-attn', 'auto' if cpu else 'on', '--ctx-size', str(values['context']),
                 '--parallel', str(values.get('parallel', 1)), '--jinja', *extra]
        if model.engine == 'PrismML':
            args[args.index('--n-gpu-layers') + 1] = '99'
    elif model.engine == 'Glimmer':
        env['LD_LIBRARY_PATH'] = os.pathsep.join(filter(None, (str(binary.parent), env.get('LD_LIBRARY_PATH'))))
        env['LLAMA_ARG_BATCH'] = str(settings.get('batch', 1536))
        if values['spec_tree'] == 'on':
            env.update(SPEC_TREE_N='32', SPEC_TREE_GROW='0.01,0.5,0.8')
        extra = [
            '--cache-type-k', str(values['kv_cache']),
            '--cache-type-v', str(values['kv_cache']),
            '--temp', str(values['temperature']),
            '--top-p', str(values['top_p']),
            '--top-k', str(values['top_k']),
            '--chat-template-kwargs', json.dumps({'reasoning_effort': values['reasoning_effort']}),
        ]
        drafts = [file for file in sorted(model.source.parent.glob('*.gguf'))
                  if 'dflash' in file.name.lower() and file.is_file()]
        if drafts:
            extra += ['--model-draft', str(drafts[0]), '-ngld', '999',
                      '--spec-type', 'draft-dflash', '--spec-draft-n-max', '15']
        if values.get('vision', 'off') != 'off':
            extra += ['--mmproj', str(catalog.projector(model)), '--image-max-tokens', '4096']
            if values['vision'] == 'cpu':
                extra += ['--no-mmproj-offload']
        args += ['--model', str(model.source), '--alias', model.id, '--host', '127.0.0.1', '--port', str(port),
                 '--no-webui', '--n-gpu-layers', '999', '--flash-attn', 'on',
                 '--ctx-size', str(values['context']), '--parallel', '1', '--jinja', *extra]
    elif model.engine == 'vLLM':
        large = (device.total or 0) >= 22000
        shoo_cache = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'shoo'
        toolkits = sorted((binary.parents[1] / 'venv/lib').glob('python*/site-packages/nvidia/cu13'))
        if toolkits:
            env['CUDA_HOME'] = str(toolkits[-1])
        env.update(HF_HOME=str(shoo_cache / 'huggingface'),
                   CTX='long' if large else 'fast', SPEC='mtp' if large else 'off',
                   PTH_FA='1' if device.uuid == settings.get('primary_gpu') else '0', FA2_FP8KV='0',
                   VLLM_USE_FLASHINFER_SAMPLER='0', VLLM_NO_USAGE_STATS='1', HF_HUB_OFFLINE='1',
                   CC='/usr/bin/gcc', CXX='/usr/bin/g++', NVCC_CCBIN='/usr/bin/gcc',
                   VLLM_OFFLOAD_KEEP_SHM='1')
        env.update({str(key): str(value) for key, value in settings.get('env', {}).items()})
        # Weights and the launcher are shared. Compiled kernels and writable
        # workspaces belong to a card and follow its UUID across index changes.
        paths = {'FLASHINFER_WORKSPACE_BASE': 'flashinfer', 'TORCHINDUCTOR_CACHE_DIR': 'inductor',
                 'TRITON_CACHE_DIR': 'triton', 'VLLM_CACHE_ROOT': 'vllm'}
        for key, name in paths.items():
            root = settings.get('env', {}).get(key) or shoo_cache / name
            env[key] = str(Path(root) / device.uuid)
        # vLLM chooses internal ports independently of the HTTP listener.
        env.pop('VLLM_PORT', None)
        env['VLLM_HOST_IP'] = '127.0.0.1'
        extra = shlex.split(env.get('EXTRA_ARGS', ''))
        forbidden = ('--host', '--port', '--trust-remote-code', '--middleware', '--model', '--served-model-name',
                     '--gpu-memory-utilization', '--max-model-len', '--max-num-seqs', '--cpu-offload-gb',
                     '--no-language-model-only', '--allowed-local-media-path', '--worker-cls', '--load-format')
        for part in extra:
            if part.replace('_', '-').split('=', 1)[0] in forbidden:
                raise ShooError(f'EXTRA_ARGS · conflicting argument {part.split("=", 1)[0]}')
        if package.get('snapshot'):
            extra += ['--load-format', 'safetensors']
            env['MTP_DRAFT_VOCAB'] = '0'
            if package['id'] != 'qwen-fast' or not large:
                env.update(SPEC='off', CTX='fast', PTH_FA='0', FA2_FP8KV='0')
                if '--enforce-eager' not in extra:
                    extra.append('--enforce-eager')
        if values['cpu_offload']:
            extra += ['--cpu-offload-gb', str(values['cpu_offload'])]
        if not large and '--enforce-eager' not in extra:
            extra.append('--enforce-eager')
        vision = values.get('vision', 'off')
        env.update(EXTRA_ARGS=' '.join(extra), VISION='0' if vision == 'off' else '1',
                   VISION_OFFLOAD='1' if vision == 'cpu' else '0', VLLM_NO_USAGE_STATS='1',
                   HF_HUB_OFFLINE='1', VLLM_OFFLOAD_KEEP_SHM='1')
        env.update(HOST='127.0.0.1', PORT=str(port), MODEL=str(model.source),
                   MAX_LEN=str(values['context']), MAX_SEQS=str(values['parallel']), GPU_UTIL=str(values['gpu_memory']),
                   CUDA_VISIBLE_DEVICES=device.uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID')
    elif model.engine in accelerators.ADAPTERS:
        args, env, cwd = accelerators.launch(model, device, port, values)
    elif model.engine == 'Ollama':
        catalog.ollama_store(model)
        args += ['serve']
        env.update(OLLAMA_HOST=f'127.0.0.1:{port}', OLLAMA_KEEP_ALIVE='-1', OLLAMA_NOPRUNE='1',
                   OLLAMA_CONTEXT_LENGTH=str(values['context']), OLLAMA_FLASH_ATTENTION='1',
                   OLLAMA_KV_CACHE_TYPE=values['kv_cache'], OLLAMA_NUM_PARALLEL=str(values['parallel']),
                   OLLAMA_MAX_LOADED_MODELS='1',
                   OLLAMA_NO_CLOUD='1')
    elif model.engine == 'ImageGen':
        cwd = catalog.path(settings['root'])
        env.update(IMAGEGEN_REVISION=package.get('revision', model.source.name), IMAGEGEN_MODEL=model.id.removeprefix('image/'),
                   IMAGEGEN_GPU='0',
                   IMAGEGEN_OFFLOAD=str(values['offload']), IMAGEGEN_VRAM_GB=str(values['vram_gb']),
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                   HF_HUB_OFFLINE='1', PYTHONPATH=str(cwd.parents[1]))
        for key, variable in (('steps', 'IMAGEGEN_STEPS'), ('guidance', 'IMAGEGEN_GUIDANCE')):
            if key in options:
                env[variable] = str(options[key])
        args += ['--host', '127.0.0.1', '--port', str(port)]
        if isolation.required(model) or trust_code:
            key = isolation.key_path(RUNTIME, unit or 'shoo-model-plan.service')
            args, env, cwd = isolation.image_plan(model, device, port, env, key, expected=trust_code)
            key_file = str(key)
        else:
            key_file = str(catalog.path(settings['key_file']))
            env.update(YUKI_API_KEY_FILE=key_file, IMAGEGEN_CACHE_DIR=str(catalog.path(settings['cache'])))
    elif model.engine == 'Whisper':
        key = isolation.key_path(RUNTIME, unit or 'shoo-model-plan.service', model.engine)
        args, env, cwd = isolation.speech_plan(model, device, port, values, key)
        key_file = str(key)
    else:
        raise ShooError(f'Unsupported adapter {model.engine}.')
    if package.get('snapshot') and model.engine != 'ImageGen':
        args, env, cwd = isolation.snapshot_plan(model, args, env, device, port, (split[0],) if split else ())
    elif package and not package.get('data_only'):
        from . import packages
        devices = {'extra_devices': (split[0],)} if split is not None else {}
        args, env, cwd = packages.sandbox(model, args, env, cwd, device, **devices)
    return args, env, cwd, key_file, timeout


def available(port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(('127.0.0.1', port))
        except OSError:
            return False
        return True


def _forget(record):
    (RUNTIME / 'instances' / (record['instance'] + '.json')).unlink(missing_ok=True)
    file = RUNTIME / (record['gpu'] + '.json')
    if read_json(file, {}).get('unit') == record['unit']:
        file.unlink(missing_ok=True)


def _stop(record):
    if record['state'] == 'unknown':
        raise ShooError('Unknown unit state. Stop cancelled.')
    if record['state'] in ACTIVE:
        command(['systemctl', '--user', 'stop', record['unit']])
    if record['state'] == 'failed':
        command(['systemctl', '--user', 'reset-failed', record['unit']], check=False)
    _forget(record)


def _version(model):
    package = model.settings.get('package', {})
    return {name: package.get(name) for name in ('id', 'version', 'digest', 'engine', 'engine_version', 'engine_digest')} if package else {}


def reusable(record, model, options, *, split=None):
    return (record and record['model'] == model.id and record['state'] in {'active', 'activating'}
            and record.get('options', {}) == options and record.get('package', {}) == _version(model)
            and (not isolation.required(model) or record.get('isolated') is True)
            and not record.get('owner') and record.get('split') == split)


def _planned_port(model, device, records, previous):
    port = port_for(model, device)
    if not 1 <= port <= 65535:
        raise ShooError(f'Invalid port {port}.')
    conflicts = {r['port'] for r in records if r is not previous
                 and r['state'] in ACTIVE | {'unknown'}}
    # Default ports stay stable. Fixed legacy protocols can use a second slot on another device.
    if port in conflicts:
        port = next((p for p in range(port + 1, min(port + 100, 65536))
                     if p not in conflicts and p not in PORTS.values()
                     and ((previous and p == previous['port']) or available(p))), None)
        if not port:
            raise ShooError('No free port for a second instance.')
    return port


def _check_split_owner(live):
    if any(r.get('split') for r in live):
        raise ShooError('This GPU belongs to a split instance. Stop it on its primary GPU first.')


def preview_port(model, device, records, replace=None, options=None):
    """Preview the same port selection as start, without sending a request to a service."""
    live = on_device(records, device, live=True)
    _check_split_owner(live)
    previous = next((r for r in live if r['unit'] == replace), None)
    if replace and not previous:
        raise ShooError('The instance changed. Select it again.')
    if not replace:
        for record in live:
            if reusable(record, model, options or {}):
                return record['port']
    return _planned_port(model, device, records.values(), previous)


def launch_port(model, device, records, previous=None):
    port = _planned_port(model, device, records, previous)
    same_port = previous is not None and previous['port'] == port
    if same_port and previous.get('cgroup') and previous['state'] == 'active':
        transports.check_peer(port, previous['cgroup'])
    if not same_port and not available(port):
        raise ShooError(f'An external process owns port {port}.')
    return port


def start(model, device, *, options=None, owner=None, replace=None, trust_code='', alongside=False,
          preset_name='', expected_port=None, split=None):
    from . import registry_sandbox, gateway, power

    targets = [device.uuid]
    if split is not None:
        if replace or alongside or owner:
            raise ShooError('Layer splitting cannot replace, share or benchmark a running instance.')
        second, percent = splitting.pair(device, split)
        targets.append(second.uuid)
    with ExitStack() as locks:
        for target in sorted(targets):
            locks.enter_context(power.guard(target))
        locks.enter_context(locked('models'))
        if device.uuid != 'cpu':
            devices = gpu.read()[0]
            device = gpu.choose(devices, device.uuid)
            if split is not None:
                split = gpu.choose(devices, second.uuid), percent
        current = catalog.discover(include_alternates=True).get(model.id)
        if current != model:
            raise ShooError('The model, build or configuration changed. Refresh the catalog.')
        if options is None:
            options = model_options(model, device)
        records = status_records()
        rows = on_device(records, device)
        live = on_device(records, device, live=True)
        if split is not None:
            splitting.check(model, device, split, options, records)
        _check_split_owner(live)
        if any(r['state'] == 'unknown' for r in rows):
            raise ShooError('Previous service state unknown. Launch cancelled.')
        if alongside and (replace or owner):
            raise ShooError('Additional placement cannot replace an instance or run a benchmark.')
        previous = next((r for r in live if r['unit'] == replace), None)
        if replace and not previous:
            raise ShooError('The instance changed. Select it again.')
        if live and (owner or any(r.get('owner') for r in live)):
            raise ShooError('The device is reserved. Benchmarks cannot share or replace a running instance.')
        if not replace:
            for current_record in live:
                if reusable(current_record, model, options):
                    if not owner:
                        gateway.ensure(backend_port=current_record['port'])
                    return current_record
        if live and not (alongside or replace):
            names = ', '.join(f'{r["label"]} ({r["unit"]})' for r in live)
            raise ShooError(f'{device.label} is busy · {names}. Use --alongside or --replace UNIT.')
        remaining = [r for r in live if r is not previous]
        if remaining:
            from . import resources
            resources.check_shared(model, device, options, remaining)
        digest = isolation.fingerprint(model, device)
        package = model.settings.get('package', {})
        if digest and digest != trust_code:
            revision = package.get('revision', model.source.name)
            raise ShooError(f'Third-party Python · {revision} · isolated on {device.uuid}. '
                            f'After review, use --trust-code {digest}')
        isolated = bool(digest) or isolation.required(model)
        if isolated or package and not package.get('data_only'):
            registry_sandbox.probe()
        port = launch_port(model, device, records.values(), previous)
        if expected_port is not None and port != expected_port:
            raise ShooError('Port assignment changed. Review the preset again.')
        same_port = previous is not None and previous['port'] == port
        instance = uuid.uuid4().hex
        unit = f'shoo-model-{device.index if device.uuid != "cpu" else "cpu"}-{instance[:12]}.service'
        _, _, _, key, timeout = launch_plan(model, device, port, options, unit=unit, trust_code=digest, split=split)
        if key and not isolated:
            transports.read_key(key)
        if not owner:
            gateway.ensure(backend_port=port)
        properties = []
        if model.engine == 'Ollama' or isolated:
            properties.append(f'--property=RuntimeDirectory=shoo/{unit}')
        if digest or model.settings.get('package'):
            properties += ['--property=TasksMax=1024', '--property=MemoryMax=90%', '--property=LimitCORE=0']
        record = dict(instance=instance, unit=unit, gpu=device.uuid, model=model.id, label=model.label,
                      display_name=preset_name or package.get('label', model.label), preset_name=preset_name,
                      engine=model.engine, owner=owner,
                      port=port, endpoint=endpoint(model, port),
                      state='activating', options=options, capabilities=catalog.capabilities(model, options),
                      created=time.time(), package=_version(model), isolated=isolated,
                      ready=False, loaded=None, busy=None)
        payload = [json.dumps(options), digest, json.dumps(record['package'])]
        if split is not None:
            record['split'] = [split[0].uuid, split[1]]
            payload.append(json.dumps(record['split']))
        for stale in rows:
            if stale['state'] in {'failed', 'inactive'}:
                _forget(stale)
        if previous:
            _stop(previous)
        if same_port and not available(port):
            raise ShooError(f'Port {port} is still in use.')
        # Write the identity before dispatch. A worker killed during systemd-run can still be recovered.
        write_json(RUNTIME / 'instances' / (instance + '.json'), record)
        if device.uuid.startswith('GPU-') and not owner:
            projected = RUNTIME / f'{device.uuid}.json'
            if not projected.exists():
                write_json(projected, record)
        command(['systemd-run', '--user', '--no-block', '--unit', unit,
                 '--description', f'Shoo · {model.label} · {device.label}', '--service-type=notify',
                 '--property=NotifyAccess=main', '--property=NoNewPrivileges=yes', '--property=UMask=0077',
                 '--property=TimeoutStopSec=15s', f'--property=TimeoutStartSec={timeout + 20}s',
                 *properties, *unit_paths(), str(BIN), '_run', model.id, device.uuid, str(port), unit, *payload])
        return record


def stop(device, *, expected=None, owner=None):
    with locked('models'):
        records = status_records()
        record = selected_record(records, device, expected)
        if expected and (not record or record['unit'] != expected):
            raise ShooError('The instance changed. Stop cancelled.')
        if record:
            if record['gpu'] != device.uuid:
                raise ShooError(f'Stop this split instance on its primary GPU · {record["gpu"]}')
            if record.get('owner') != owner:
                raise ShooError('A job owns this instance. Cancel it in Benchmarks.')
            _stop(record)
            projected = RUNTIME / f'{device.uuid}.json'
            if device.uuid.startswith('GPU-') and not projected.exists():
                survivor = next((r for r in on_device(records, device, live=True)
                                 if r is not record and not r.get('owner')), None)
                if survivor:
                    write_json(projected, survivor)


def notify(message):
    address = os.environ.get('NOTIFY_SOCKET')
    if address:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.sendto(message.encode(), '\0' + address[1:] if address.startswith('@') else address)


def serve(model_id, device_id, port, unit, options=None, trust_code='', package=None, split=None):
    model = catalog.discover(include_alternates=True).get(model_id)
    if model is None:
        raise ShooError(f'Model no longer in the catalog: {model_id}')
    devices = gpu.read()[0] if device_id != 'cpu' else []
    device = gpu.choose(devices, device_id)
    if split is not None:
        second, percent = splitting.pair(device, split)
        split = gpu.choose(devices, second.uuid), percent
    if package != _version(model) and (package or _version(model)):
        raise ShooError('The package version changed after confirmation.')
    if isolation.fingerprint(model, device) != trust_code:
        raise ShooError('The model code changed after confirmation.')
    args, env, cwd, key_file, timeout = launch_plan(model, device, port, options, unit=unit, trust_code=trust_code,
                                                   split=split)
    cgroup = next((line[3:] for line in Path('/proc/self/cgroup').read_text().splitlines()
                   if line.startswith('0::')), '')
    isolated = isolation.required(model) and key_file is not None
    if isolated:
        isolation.create_key(isolation.key_path(RUNTIME, unit, model.engine))
    env.pop('NOTIFY_SOCKET', None)
    child = None
    ollama_path = RUNTIME / unit
    try:
        if model.engine == 'Ollama':
            catalog.ollama_store(model, ollama_path)
            env['OLLAMA_MODELS'] = str(ollama_path)
        child = subprocess.Popen(args, env=env, cwd=cwd)
        route = '/api/tags' if model.engine == 'Ollama' else '/health'
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if child.poll() is not None:
                raise ShooError(f'{model.engine} exited with code {child.returncode}.')
            try:
                health = request(port, route, key_file=key_file, cgroup=cgroup)
                if model.engine in accelerators.ADAPTERS and json.loads(health).get('loaded') is not True:
                    time.sleep(.5)
                    continue
                break
            except (OSError, ShooError, http.client.HTTPException) as exc:
                if isinstance(exc, urllib.error.HTTPError):
                    exc.close()
                time.sleep(0.5)
        else:
            raise ShooError(f'{model.engine} did not respond to {route} within {timeout} s.')
        if model.engine == 'Ollama':
            try:
                preload = {'model': model.ollama_tag, 'keep_alive': -1, 'stream': False}
                if options and 'context' in options:
                    preload['options'] = {'num_ctx': options['context']}
                request(port, '/api/generate', preload, cgroup=cgroup, timeout=max(2, deadline - time.monotonic()))
                loaded = json.loads(request(port, '/api/ps', cgroup=cgroup))['models']
                if not any(item.get('size_vram', 0) > 0 for item in loaded):
                    raise ShooError(f'Ollama did not load {model.label} on {device.label}.')
            except urllib.error.HTTPError as exc:
                with exc:
                    raise ShooError(f'Ollama: {exc.read().decode(errors="replace")}') from None
        notify(f'READY=1\nSTATUS={endpoint(model, port)}')
        return child.wait()
    finally:
        if isolated:
            isolation.key_path(RUNTIME, unit, model.engine).unlink(missing_ok=True)
        if child and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def wait(record, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        current = next((r for r in instances() if r['unit'] == record['unit']), None)
        if current is None:
            raise ShooError('Launch cancelled or replaced by another model.')
        if current['state'] == 'active':
            return current
        if current['state'] not in ACTIVE:
            raise ShooError(f'{current["label"]}: launch failed. See journalctl --user -u {current["unit"]}')
        time.sleep(0.5)
    raise ShooError('The model is still loading. Check shoo status or shoo logs.')


def limit(device, watts):
    from . import power
    with power.guard(device.uuid), locked('power'):
        devices, _ = gpu.read()
        actual = gpu.choose(devices, device.uuid)
        requested = actual.default if watts == 'default' else watts
        if requested is None:
            raise ShooError(f'{device.label}: default power limit unavailable.')
        gpu.set_power(actual, requested)
        file = STATE / 'power.json'
        values = read_json(file, {})
        if watts == 'default':
            values.pop(device.uuid, None)
        else:
            values[device.uuid] = requested
        write_json(file, values)
        (STATE / 'temporary-power' / (device.uuid + '.intervention')).unlink(missing_ok=True)
        return requested


def restore_power(*, exclude=()):
    with locked('power'):
        values = read_json(STATE / 'power.json', {})
        if not values:
            return
        devices, error = gpu.read()
        if error:
            raise ShooError(error)
        for device in devices:
            if device.uuid in values and device.uuid not in exclude:
                from . import power
                with power.guard(device.uuid):
                    gpu.set_power(device, values[device.uuid])


def session_init():
    from . import bench, mcp
    recovering = {p.stem for p in (STATE / 'temporary-power').glob('*') if p.suffix in {'.json', '.intervention'}}
    warnings = bench.recover()
    if warnings:
        print(*warnings, sep='\n', file=sys.stderr)
    else:
        restore_power(exclude=recovering)
    mcp.start_all(autostart_only=True, wait_seconds=2.0)
    assignments = catalog.config().get('autostart', {})
    if not assignments:
        return
    devices, error = gpu.read()
    if error:
        raise ShooError(error)
    from . import selection
    for selector, model_id in assignments.items():
        device = gpu.choose(devices, selector)
        if not on_device(status_records(), device, live=True):
            start(selection.resolve(model_id, device, installed_only=True), device)
