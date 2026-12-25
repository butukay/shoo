"""Plan, execute, resume and compare local experiments. Workers never evict existing services."""

from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta
from collections import Counter
from pathlib import Path

import subprocess
import statistics
import itertools
import platform
import hashlib
import random
import signal
import select
import fcntl
import json
import math
import time
import sys
import os
import re

from . import ShooError, model_settings, bench_load, resources, selection, isolation, runtime, catalog, gateway, power, gpu

DEFAULTS = dict(matrix={}, repeats=3, budget=0, until='', timeout=600, warmup=1, stabilize=0,
                max_temp=82, max_load=20, wait=0, watts=[], refine=True, seed=42, workloads=[{}])
MAX_TRIALS = 10000


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False, default=str).encode()).hexdigest()


def _device(selector):
    if selector == 'cpu':
        return gpu.cpu()
    return gpu.choose(gpu.read()[0], str(selector))


def _machine(device):
    machine = {k: getattr(device, k) for k in ('uuid', 'name', 'total', 'driver', 'vendor', 'cuda', 'cc')}
    machine.update(os=platform.release(), arch=platform.machine(), threads=os.cpu_count(),
                   ram=resources.memory()['total'])
    text = Path('/proc/cpuinfo').read_text(errors='replace')
    machine['cpu'] = next((line.split(':')[-1].strip() for line in text.splitlines()
                           if line.startswith('model name')), '')
    return machine


def _files(model):
    source = model.source
    package = model.settings.get('package', {})
    if files := package.get('files'):
        directory = model.weight_directory
        for name in files:
            yield directory / name
    elif model.engine == 'Ollama':
        catalog.ollama_store(model)
        manifest = source / model.manifest
        info = json.loads(manifest.read_text())
        yield manifest
        for part in [info['config'], *info['layers']]:
            yield source / 'blobs' / part['digest'].replace(':', '-')
    elif source.is_file():
        parts = re.search(r'-00001-of-(\d{5})\.gguf$', source.name, re.I)
        if parts:
            for i in range(1, int(parts[1]) + 1):
                yield source.with_name(source.name.replace('-00001-of-', f'-{i:05d}-of-'))
        else:
            yield source
        for file in sorted(source.parent.glob('*.gguf')):
            if re.search(r'mmproj|dflash', file.name, re.I):
                yield file
    else:
        yield from sorted(p for p in source.rglob('*') if p.is_file())


def _versions(model):
    if model.engine not in {'vLLM', 'Whisper', 'ImageGen'}:
        return []
    env = model.binary.parents[1] / 'venv' if model.engine == 'vLLM' else catalog.path(model.settings['root']) / '.venv'
    wanted = {'vllm', 'torch', 'ctranslate2', 'faster_whisper', 'transformers', 'diffusers'}
    return sorted(item.name.removesuffix('.dist-info') for item in env.glob('lib/python*/site-packages/*.dist-info')
                  if item.name.split('-')[0] in wanted)


def _stamp(model):
    def info(path):
        stat = path.stat()
        return [str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]

    if package := model.settings.get('package'):
        # Adding another quant can move an unchanged artifact to a new managed generation.
        # The sandbox re-verifies the receipt's SHA-256 for each mounted file on launch.
        stamp = [info(file)[2:5] for file in itertools.chain(_files(model), (model.binary,))]
        # Keep older saved results valid when the catalog adds display labels or defaults.
        # Each trial already freezes its effective settings.
        binding = {key: value for key, value in package.items() if key not in ('label', 'defaults')}
        return _digest([binding, stamp, _versions(model)])
    files = [info(path) for path in _files(model)]
    if not files:
        raise ShooError(f'No weights found for {model.id}.')
    return _digest([files, info(model.binary), model.settings, model.preset, _versions(model)])


def _identity(model):
    package = model.settings.get('package', {})
    return dict(model=model.id, engine=model.engine, quant=list(model.quant), libraries=_versions(model),
                version=package.get('version'), engine_version=package.get('engine_version'),
                revision=package.get('revision') or (model.source.name if re.fullmatch('[a-f0-9]{40}', model.source.name)
                                                      else None), manifest_sha256=package.get('digest'))


def _artifacts(model, check):
    def digest(paths):
        parts = []
        for path in paths:
            token = hashlib.sha256()
            with path.open('rb') as file:
                while data := file.read(4 << 20):
                    check()
                    token.update(data)
            parts.append(token.hexdigest())
        return parts[0] if len(parts) == 1 else _digest(parts)

    before = _stamp(model)
    result = dict(stamp=before, weights_sha256=digest(_files(model)), engine_sha256=digest([model.binary]))
    if before != _stamp(model):
        raise ShooError(f'{model.id}: files changed during checksum calculation.')
    return result


def _grid(matrix):
    if not isinstance(matrix, dict) or not all(isinstance(v, list) and v for v in matrix.values()):
        raise ShooError('Each matrix field needs a nonempty list of values.')
    for values in itertools.product(*matrix.values()):
        yield dict(zip(matrix, values))


def _missing(name):
    from . import packages
    parts = name.split('/')
    if len(parts) != 4 or parts[0] != 'pkg':
        raise ShooError(f'Missing model or engine · {name}.')
    _, key, artifact, engine = parts
    plan = packages.plan(key, artifact=artifact, engine=engine)
    if plan.get('dependency_error'):
        raise ShooError(plan['dependency_error'])
    model = packages.preview(key, artifact=artifact, engine=engine)
    return model, dict(id=key, artifact=artifact, engine=engine, trust=plan['trust'], version=plan['version'],
                       packages=plan['packages'], bytes=plan['bytes'], fingerprint=plan['fingerprint'],
                       permissions=plan['permissions'], code=plan['code'], sources=plan['sources'],
                       dependencies=plan.get('dependencies', []), revision=model.settings['package']['revision'])


def _case_model(case, device, models, installs):
    # Resolve a short name only during preview. A worker always uses the concrete ID.
    name = case['model']
    artifact, engine = case.get('artifact', ''), case.get('engine', '')
    if not all(isinstance(value, str) for value in (name, artifact, engine)) or not name:
        raise ShooError('Specify a model ID and optional artifact and engine IDs as strings.')
    model = models.get(name)
    if model is not None or name.startswith('pkg/'):
        if artifact or engine:
            raise ShooError('Use artifact or engine with a short package ID.')
    else:
        model = selection.resolve(name, device, artifact=artifact, engine=engine, models=models)
        name = model.id
    if model is None or model.settings.get('package', {}).get('preview'):
        if name not in installs:
            models[name], installs[name] = _missing(name)
        model = models[name]
    return name, model


def _installation_summary(installs, approvals):
    # Keep every version-bound grant for resume. Charge shared files only once.
    seen, dependencies = set(), {}
    for item in installs:
        additional = 0
        for source in item['sources']:
            digest = source['sha256']
            if digest not in seen:
                additional += source['size']
                seen.add(digest)
        item['download_bytes'] = additional
        variant = f"{item['id']}/{item['artifact']}"
        for dep in item['dependencies']:
            key = dep['id'], dep['version']
            shared = dependencies.setdefault(key, dict(dep, required_by=[]))
            if variant not in shared['required_by']:
                shared['required_by'].append(variant)
        approvals.append(f"Install {variant} · {item['version']} · {additional} new bytes · {item['permissions']}")
    for dep in dependencies.values():
        action = 'Reuse' if dep['reused'] else 'Install and trust'
        approvals.append(f"{action} {dep['id']} {dep['version']} · {', '.join(dep['required_by'])}")
    return list(dependencies.values())


def _settings(spec):
    unknown = spec.keys() - DEFAULTS.keys() - {'gpu', 'cases'}
    if unknown:
        raise ShooError('Unknown plan fields · ' + ', '.join(sorted(unknown)))
    if not isinstance(spec.get('cases'), list) or not spec['cases']:
        raise ShooError('Select at least one model variant.')
    p = DEFAULTS | spec
    for name, lo, hi in (('budget', 0, 604800), ('repeats', 1, 1000), ('timeout', 1, 86400),
                         ('wait', 0, 86400), ('warmup', 0, 100), ('stabilize', 0, 1800),
                         ('max_temp', 30, 95), ('max_load', 0, 100), ('seed', 0, 2**63 - 1)):
        if type(p[name]) is not int or not lo <= p[name] <= hi:
            raise ShooError(f'{name}: enter an integer from {lo} to {hi}.')
    if not isinstance(p['until'], str) or p['until'] and not re.fullmatch(r'(?:[01]\d|2[0-3]):[0-5]\d', p['until']):
        raise ShooError('Enter a local time in HH:MM format for until.')
    if not isinstance(p['workloads'], list) or not p['workloads']:
        raise ShooError('Add at least one workload.')
    if (not isinstance(p['watts'], list) or len(p['watts']) > 64 or type(p['refine']) is not bool
            or any(type(w) is not int for w in p['watts'])):
        raise ShooError('Use up to 64 integers for watts and true or false for refine.')
    return p


def prepare(spec):
    """Read-only preview. Never start, install, run a benchmark or ask sudo on selection."""
    try:
        return _prepare(spec)
    except (TypeError, AttributeError, KeyError, ValueError, OverflowError) as exc:
        raise ShooError(f'Invalid plan · {exc}') from None


def _prepare(spec):
    p = _settings(spec)
    device = _device(p['gpu'])
    watts = sorted(set(p['watts']))
    fine, approvals = [], []
    if watts:
        power.validate(device, watts)
        if p['refine']:
            fine = [(a + b) // 2 for a, b in zip(watts, watts[1:]) if b - a > 1]
        approvals.append(f'{device.uuid} · {watts + fine} W · restore original limit · sudo -n {gpu.POWER}')
    models = dict(catalog.discover(include_alternates=True))
    records = runtime.status_records()
    cases, installs, conflicts, kinds, seen = [], {}, set(), set(), set()
    if device.vendor == 'nvidia':
        try:
            _background(device, strict=bool(watts))
        except Conflict as exc:
            conflicts.add(str(exc))
        if device.utilization is not None and device.utilization > p['max_load']:
            conflicts.add(f'Background GPU load {device.utilization:g}%.')
        if device.temperature is not None and device.temperature >= p['max_temp']:
            conflicts.add(f'Temperature {device.temperature:g} °C.')
    for case in p['cases']:
        if not isinstance(case, dict) or case.keys() - {'model', 'preset', 'options', 'matrix', 'artifact', 'engine'}:
            raise ShooError('Each case needs a model. Optional fields are preset, options, matrix, artifact and engine.')
        name, model = _case_model(case, device, models, installs)
        kinds.add({'Whisper': 'speech', 'ImageGen': 'image'}.get(model.engine, 'chat'))
        schema = model_settings.fields(model, device)
        package = model.settings.get('package', {})
        port = runtime.port_for(model, device)
        for record in records.values():
            if record['state'] in runtime.ACTIVE | {'unknown'} and (
                    record['gpu'] == device.uuid or record['port'] == port
                    or record.get('split') and record['split'][0] == device.uuid):
                conflicts.add(f"{record['model']} · {record['state']} · :{record['port']}")
        if not runtime.available(port):
            conflicts.add(f'port {port} in use')
        stamp = None if name in installs else _stamp(model)
        options = case.get('options')
        if 'preset' in case:
            options = model_settings.preset(model, device, case['preset']) | (options or {})
        elif options is None:
            options = selection.options(model, device)
        matrix = p['matrix'] | case.get('matrix', {})
        if {'temperature', 'top_p'} & matrix.keys():
            raise ShooError('Set temperature and top_p per workload. Request settings take precedence.')
        if math.prod(len(v) for v in matrix.values()) > MAX_TRIALS:
            raise ShooError('Too many parameter combinations.')
        for combination in _grid(matrix):
            chosen = options | combination
            selection.check(model, device, chosen)
            if any(w.get('image') for w in p['workloads']) and 'vision' not in catalog.capabilities(model, chosen):
                raise ShooError(f'Vision support unconfirmed for {name}.')
            if stamp:
                runtime.launch_plan(model, device, port, chosen)
            entry = _identity(model) | dict(label=selection.label(model), package=package.get('id'),
                                            engine_digest=package.get('engine_digest'), stamp=stamp,
                                            options=chosen, port=port, code=isolation.fingerprint(model, device),
                                            settings={k: v.default for k, v in schema.items()} | chosen)
            key = _digest(entry)
            if key not in seen:
                cases.append(entry)
                seen.add(key)
            if len(cases) > MAX_TRIALS:
                raise ShooError('Plan too large.')
    if len(kinds) != 1:
        raise ShooError('Use separate plans for different workload types.')
    kind = kinds.pop()
    workloads = [bench_load.workload(kind, w) for w in p['workloads']]
    count = len(cases) * len(workloads) * p['repeats'] * (len(watts + fine) or 1)
    if count > MAX_TRIALS:
        raise ShooError(f'Each plan supports up to {MAX_TRIALS} trials.')
    dependencies = _installation_summary(installs.values(), approvals)
    code = sorted(set(c['code'] for c in cases if c['code']))
    approvals.extend(f'Python bundled with weights · {value} · bubblewrap · selected GPU, read-only weights and '
                     'environment · no external network or user keys · up to 6 h' for value in code)
    bounds = dict(minimum=device.minimum, maximum=device.maximum, original=device.limit) if watts else {}
    download_bytes = sum(item['download_bytes'] for item in installs.values())
    plan = p | dict(code=code, gpu=device.uuid, machine=_machine(device), cases=cases, workloads=workloads, watts=watts,
                    power_limits=bounds, dependencies=dependencies, download_bytes=download_bytes,
                    refine_watts=fine, kind=kind, installs=list(installs.values()), approvals=approvals, count=count,
                    seconds=min(count * p['timeout'], p['budget'] or count * p['timeout']), format=1)
    # Live conflicts are informational and never part of permission to replace a service.
    return plan | dict(id=_digest(plan), conflicts=sorted(conflicts))


def _check(plan):
    if _digest({k: v for k, v in plan.items() if k not in ('id', 'conflicts')}) != plan['id']:
        raise ShooError('The plan changed after preview.')


def _trials(plan, measure_only=False):
    rng = random.Random(plan['seed'])
    for stage, grid in [('coarse', [None] if measure_only else (plan['watts'] or [None])),
                        ('fine', [] if measure_only else plan['refine_watts'])]:
        cells = list(itertools.product(range(len(plan['cases'])), range(len(plan['workloads'])), grid))
        for repeat in range(plan['repeats']):
            rng.shuffle(cells)
            for case, load, watts in cells:
                yield dict(case=case, load=load, watts=watts, repeat=repeat, stage=stage)


def _folder(job):
    if not re.fullmatch('[a-f0-9]{16}', job):
        raise ShooError('Invalid job ID.')
    return runtime.STATE / 'bench' / job


def _read(path):
    return json.loads(path.read_text())


def _plan(folder):
    plan = _read(folder / 'plan.json')
    _check(plan)
    return plan


def job_plan(job):
    return _plan(_folder(job))


def _rows(folder):
    return [_read(path) for path in sorted((folder / 'rows').glob('*.json'))]


@contextmanager
def _exclusive(folder):
    with (folder / 'worker.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        except BlockingIOError:
            raise power.Busy('Job already running.') from None
        yield


def jobs():
    items = []
    for path in (runtime.STATE / 'bench').glob('*/status.json'):
        try:
            item = _read(path)
            if item['status'] in {'running', 'queued'}:
                try:
                    with _exclusive(path.parent):
                        if item['status'] == 'running' or time.time() - path.stat().st_mtime > 15:
                            item['status'] = 'interrupted'
                except power.Busy:
                    pass
            items.append(item)
        except (OSError, KeyError, ValueError):
            continue
    return sorted(items, key=lambda x: x['created'], reverse=True)


def cancel(job):
    folder = _folder(job)
    (folder / 'cancel').touch(mode=0o600)
    try:
        with _exclusive(folder):
            status = _read(folder / 'status.json')
            if status['status'] in {'running', 'queued', 'failed', 'interrupted'}:
                _cleanup(_device(status['gpu']), 'bench-' + job)
                power.durable(folder / 'status.json', status | dict(status='cancelled'))
    except power.Busy:
        pass


def _start(folder, plan, status, power_consent, install_consent, code_consent):
    _check(plan)
    for required, given, action in ((plan['code'], code_consent, 'code'), (plan['watts'], power_consent, 'power'),
                                    (plan['installs'], install_consent, 'install')):
        if required and given != plan['id']:
            raise ShooError(f"Explicit approval required · --approve-{action} {plan['id']}")
    with _exclusive(folder):
        current = folder / 'status.json'
        if current.exists():
            status = _read(current)
            if status['status'] == 'complete':
                raise ShooError('All trials have finished.')
            if status['status'] == 'queued' and time.time() - current.stat().st_mtime < 15:
                raise ShooError('The worker is still starting.')
        (folder / 'cancel').unlink(missing_ok=True)
        status.update(status='queued', error='', consent=plan['id'])
        power.durable(current, status)
        try:
            with (folder / 'worker.log').open('ab') as log:
                # The worker acquires the same lock only after this context releases it.
                subprocess.Popen([sys.executable, str(runtime.BIN), 'bench', '_worker', folder.name],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                                 cwd=runtime.BIN.parents[1], close_fds=True)
        except OSError:
            power.durable(current, status | dict(status='failed', error='Could not start the worker.'))
            raise
    return folder.name


def submit(plan, *, power_consent=None, install_consent=None, code_consent=None):
    _check(plan)
    if any(plan[k] and value != plan['id'] for k, value in (
            ('watts', power_consent), ('installs', install_consent), ('code', code_consent))):
        raise ShooError(f"Review plan {plan['id']} and approve each requested install, code or power action.")
    job = os.urandom(8).hex()
    folder = _folder(job)
    folder.mkdir(mode=0o700, parents=True)
    power.durable(folder / 'plan.json', plan)
    deadline = None
    if plan['until']:
        now = datetime.now()
        hour, minute = map(int, plan['until'].split(':'))
        end = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        deadline = (end if end > now else end + timedelta(days=1)).timestamp()
    if plan['budget']:
        deadline = min(deadline or float('inf'), time.time() + plan['budget'])
    status = dict(id=job, gpu=plan['gpu'], created=time.time(), total=plan['count'], done=0, deadline=deadline)
    return _start(folder, plan, status, power_consent, install_consent, code_consent)


def resume(job, *, power_consent=None, install_consent=None, code_consent=None):
    folder = _folder(job)
    status = _read(folder / 'status.json')
    return _start(folder, _plan(folder), status, power_consent, install_consent, code_consent)


class Abort(ShooError):
    """Stop the job without recording a partially completed cell."""


class TrialFailure(ShooError):
    """Failed inference after which a confirmed, successful power restore allows the next trial."""


class Conflict(ShooError):
    """A competing workload must not be stopped."""


def _on_device(uuid):
    return [rec for key, rec in runtime.status_records().items() if rec.get('gpu', key) == uuid
            or rec.get('split') and rec['split'][0] == uuid]


def _cleanup(device, owner):
    for current in _on_device(device.uuid):
        if current.get('owner') == owner:
            runtime.stop(device, expected=current['unit'], owner=owner)


def recover():
    warnings = power.recover()
    # A worker keeps its job lock even between trials, when the device lock is free.
    for item in jobs():
        if item['status'] not in {'failed', 'interrupted'}:
            continue
        try:
            job = item['id']
            folder = _folder(job)
            with _exclusive(folder):
                status = _read(folder / 'status.json')
                if status['status'] not in {'failed', 'running', 'interrupted'}:
                    continue
                owner = 'bench-' + job
                plan = _plan(folder)
                uuid = plan['gpu']
                if any(rec.get('owner') == owner for rec in _on_device(uuid)):
                    with power.guard(uuid):
                        _cleanup(_device(uuid), owner)
                if status['status'] == 'running':
                    power.durable(folder / 'status.json', status | dict(status='interrupted', done=len(_rows(folder))))
        except power.Busy:
            continue
        except (ShooError, OSError, ValueError, TypeError, KeyError) as exc:
            warnings.append(f'{job}: {exc}')
    return warnings


def _own(record, owner):
    records = _on_device(record['gpu'])
    now = next((rec for rec in records if rec.get('unit') == record['unit'] and rec.get('owner') == owner), None)
    if now is None:
        raise Abort('Another process replaced or stopped the instance.')
    if any(rec is not now and rec['state'] in runtime.ACTIVE | {'unknown'} for rec in records):
        raise Conflict('Another service started on the benchmark device.')
    if now['state'] not in runtime.ACTIVE:
        reason = now.get('result') or now['state']
        if now['state'] == 'failed' and re.fullmatch(r'shoo-model-[-a-zA-Z0-9]+\.service', now['unit']):
            try:
                tail = runtime.command(['journalctl', '--user', '-u', now['unit'], '-n', '60', '--no-pager'],
                                       timeout=2, check=False).stdout
                if re.search(r'out of memory|cuda oom|oom[-_ ]kill|cuda_error_out_of_memory', tail, re.I):
                    reason = 'OOM'
            except ShooError:
                pass
        raise ShooError(f'Engine exited · {reason}.')
    return now


def _background(device, record=None, *, strict=False):
    if device.vendor == 'cpu':
        return {}
    snap = resources.snapshot([device], [record] if record else [])
    card = snap['gpus'][0]
    outside = [p for p in card['processes'] if record is None or p.get('unit') != record['unit']]
    if outside and (strict or any(p['kind'] != 'G' for p in outside)):
        raise Conflict(f'GPU in use · other processes {len(outside)}')
    if strict and (card['errors'] or snap['errors']):
        raise Conflict('Could not verify exclusive GPU access.')
    return dict(graphics=len(outside), external_mib=sum(p['mib'] or 0 for p in outside),
                incomplete=bool(card['errors'] or snap['errors']), cpu=snap['cpu'])


def _idle(device, plan, sweep):
    for rec in _on_device(device.uuid):
        if rec.get('state') in runtime.ACTIVE | {'unknown'}:
            raise Conflict(f"{rec['model']} is already running on this device.")
    fresh = _device(device.uuid)
    if fresh.utilization is not None and fresh.utilization > plan['max_load']:
        raise Conflict(f'Background GPU load {fresh.utilization:g}%.')
    if sweep and (fresh.utilization is None or fresh.temperature is None):
        raise Conflict('Missing load or temperature data.')
    if sweep and any(getattr(fresh, 'limit' if k == 'original' else k) != v
                     for k, v in plan['power_limits'].items()):
        raise Abort('The power limit or driver range changed after approval.')
    if fresh.temperature is not None and fresh.temperature >= plan['max_temp']:
        raise Abort('Temperature limit reached.')
    return _background(fresh, strict=sweep) | dict(utilization=fresh.utilization, limit=fresh.limit)


def _batch(target, item, tick):
    env = {k: v for k, v in os.environ.items() if k.startswith('XDG_') or k in ('HOME', 'LANG', 'PATH')}
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    with subprocess.Popen([sys.executable, '-m', 'shoo.bench_load'], cwd=runtime.BIN.parents[1],
                          env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            pending = memoryview(json.dumps([target, item]).encode() + b'\n')
            while pending:
                if select.select([], [child.stdin], [], .25)[1]:
                    sent = os.write(child.stdin.fileno(), pending[:4096])
                    pending = pending[sent:]
                else:
                    tick()
            while not select.select([child.stdout], [], [], .25)[0]:
                tick()
            if child.stdout.readline().strip() != b'ready':
                raise ShooError('Could not start the workload runner.')
            points = [tick()]
            child.stdin.write(b'go\n')
            while True:
                try:
                    output, _ = child.communicate(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    points.append(tick())
            points.append(tick())
            result = json.loads(output)
            if 'error' in result:
                raise ShooError(result['error'])
            return result | power.metrics(points)
        finally:
            if child.poll() is None:
                child.kill()


def _trial(plan, trial, model, device, owner, sensor, check):
    case = plan['cases'][trial['case']]
    load = plan['workloads'][trial['load']]
    watts = trial['watts']
    strict = watts is not None
    background = _idle(device, plan, strict)
    samples = []
    record = None
    next_scan = time.monotonic() + 4
    expected = watts if strict else background['limit']

    def tick():
        nonlocal next_scan
        check()
        point = sensor.sample()
        samples.append(point)
        if expected is not None and (point['limit'] is None or abs(point['limit'] - expected) >= 0.01):
            raise Abort('Power limit changed or became unavailable.')
        if strict and point['temperature'] is None:
            raise Abort('Temperature readings unavailable.')
        if point['temperature'] is not None and point['temperature'] >= plan['max_temp']:
            raise Abort('Temperature limit reached.')
        # NVML SW/HW thermal slowdown and HW power brake. Software power capping is expected.
        if (point.get('throttle_mask') or 0) & 0xE0:
            raise Abort('NVML detected thermal throttling or a hardware power brake.')
        if record and time.monotonic() >= next_scan:
            _background(device, _own(record, owner), strict=strict)
            next_scan = time.monotonic() + 4
        return point

    def idle():
        check()
        return _idle(device, plan, strict)

    if not runtime.available(case['port']) and not any(
            r['gpu'] != device.uuid and r['port'] == case['port'] and r['state'] in runtime.ACTIVE
            for r in runtime.status_records().values()):
        raise Conflict(f"Port {case['port']} in use.")
    probe = power.temporary(device.uuid, watts, plan['id'], idle, job=owner.removeprefix('bench-'))
    with probe if strict else nullcontext():
        tick()
        started = time.monotonic()
        try:
            record = runtime.start(model, device, options=case['options'], owner=owner, trust_code=case['code'])
            while (current := _own(record, owner))['state'] != 'active':
                tick()
                time.sleep(0.25)
            cold = time.monotonic() - started
            target = dict(kind=plan['kind'], port=current['port'], record=current, timeout=plan['timeout'])
            if plan['kind'] == 'chat':
                target.update(alias=gateway._upstream_model_id(model, current))
            elif plan['kind'] == 'speech':
                target['key_file'] = str(runtime.key_file(model, current) or '')
            warm = [_batch(target, load, tick) for _ in range(plan['warmup'])]
            settle_start = time.monotonic()
            temps = []
            while time.monotonic() - settle_start < plan['stabilize']:
                _batch(target, load, tick)
                t = tick()['temperature']
                if t is not None:
                    temps.append((time.monotonic(), t))
                    if len(temps) >= 3 and temps[-1][0] - temps[0][0] >= 5 and (
                            max(x[1] for x in temps[-3:]) - min(x[1] for x in temps[-3:]) <= 1):
                        break
            settle = time.monotonic() - settle_start
            _background(device, _own(record, owner), strict=strict)
            measured = _batch(target, load, tick)
            _own(record, owner)
            info = power.metrics(samples)
            return dict(measured=measured, full=info, background=background, cold_s=cold,
                        warmup_s=[r['duration_s'] for r in warm], settle_s=settle,
                        cache='warmed' if warm or plan['stabilize'] else 'first request',
                        actual_watts=expected, elapsed_s=time.monotonic() - started)
        except (Conflict, Abort, TimeoutError):
            raise
        except (OSError, ValueError, ShooError) as exc:
            raise TrialFailure(str(exc)) from exc
        finally:
            try:
                _cleanup(device, owner)
            except (OSError, ShooError) as exc:
                raise Abort(f'Could not stop the benchmark instance · {exc}') from exc


def _install(plan, check):
    if not plan['installs']:
        return
    from . import packages
    for item in plan['installs']:
        check()
        packages.install(item['id'], artifact=item['artifact'], engine=item['engine'], trust=item['trust'],
                         expected=item['fingerprint'], check=check)
        check()


def _execute(folder, plan, status):
    device = _device(plan['gpu'])
    owner = 'bench-' + folder.name
    if status['consent'] != plan['id'] or _machine(device) != plan['machine']:
        raise Abort('Approval or hardware changed. Create a new plan.')
    start = time.monotonic()
    expires = plan['budget'] - status.get('spent', 0) if plan['budget'] else float('inf')
    deadline = start + expires
    if status['deadline']:
        deadline = min(deadline, start + status['deadline'] - time.time())
    cutoff = float('inf')

    def check():
        if (folder / 'cancel').exists():
            raise Abort('cancelled')
        if time.monotonic() >= deadline:
            raise Abort('budget')
        if time.monotonic() >= cutoff:
            raise TimeoutError('Trial timed out.')

    _cleanup(device, owner)
    check()
    _install(plan, check)
    if 'measure_only' not in status:
        grid = plan['watts'] + plan['refine_watts']
        if grid:
            power.validate(device, grid)
        only = bool(grid and not power.Driver().permitted(device.uuid, grid + [device.limit], check=check))
        status.update(measure_only=only, total=plan['count'] // (len(grid) if only else 1))
        power.durable(folder / 'status.json', status)
    proofs_path = folder / 'artifacts.json'
    proofs = runtime.read_json(proofs_path, {})
    sensor = power.Sensor(device.uuid)
    try:
        for index, trial in enumerate(_trials(plan, status['measure_only'])):
            path = folder / 'rows' / f'{index:06d}.json'
            if path.exists():
                if any(_read(path).get(k) != v for k, v in trial.items()):
                    raise Abort('Trial log out of sequence.')
                continue
            check()
            case = plan['cases'][trial['case']]
            model = catalog.discover(include_alternates=True).get(case['model'])
            if not model or any(case[k] != v for k, v in _identity(model).items()):
                raise Abort('The model, engine or revision changed.')
            if 'engine_digest' in case and case['engine_digest'] != model.settings.get('package', {}).get('engine_digest'):
                raise Abort('The engine build changed after preview.')
            stamp = _stamp(model)
            if stamp != (case['stamp'] or stamp) or isolation.fingerprint(model, device) != case['code']:
                raise Abort('Model files, launcher or code changed after preview.')
            if model.id not in proofs:
                proofs[model.id] = _artifacts(model, check)
                power.durable(proofs_path, proofs)
            if proofs[model.id]['stamp'] != stamp:
                raise Abort('Source files changed since the previous trial.')
            cutoff = time.monotonic() + plan['timeout']
            wait_until = time.monotonic() + plan['wait']
            row = trial | dict(time=time.time(), status='ok')
            while True:
                try:
                    check()
                    with power.guard(device.uuid):
                        row.update(_trial(plan, trial, model, device, owner, sensor, check))
                    break
                except Abort:
                    raise
                except (Conflict, power.Busy) as exc:
                    if time.monotonic() < min(wait_until, cutoff):
                        time.sleep(0.5)
                        continue
                    row.update(status='skipped', error=str(exc))
                    break
                except (OSError, ValueError, ShooError) as exc:
                    if trial['watts'] is not None and not isinstance(exc, (TimeoutError, TrialFailure)):
                        raise Abort(f'Power sweep interrupted · {exc}') from exc
                    reason = str(exc)
                    row.update(status='timeout' if isinstance(exc, TimeoutError) else
                               'oom' if re.search('oom|out of memory', reason, re.I) else 'error', error=reason)
                    break
            row.setdefault('elapsed_s', time.monotonic() - (cutoff - plan['timeout']))
            cutoff = float('inf')
            power.durable(path, row)
            status['done'] = index + 1
            power.durable(folder / 'status.json', status)
    finally:
        sensor.close()


def worker(job):
    folder = _folder(job)
    # Popen may exec before the submitter drops the short enqueue lock.
    for attempt in range(10):
        try:
            with _exclusive(folder):
                status = _read(folder / 'status.json')
                if status['status'] != 'queued':
                    raise ShooError('Job is not queued.')
                status.update(status='running', done=len(_rows(folder)))
                power.durable(folder / 'status.json', status)
                started = time.monotonic()
                try:
                    warnings = power.recover()
                    if warnings:
                        raise Abort(' '.join(warnings))
                    _execute(folder, _plan(folder), status)
                    status['status'] = 'complete'
                except Abort as exc:
                    if str(exc) in ('cancelled', 'budget'):
                        status['status'] = str(exc)
                    else:
                        status.update(status='failed', error=str(exc))
                except Exception as exc:
                    status.update(status='failed', error=str(exc))
                finally:
                    status.update(done=len(_rows(folder)), spent=status.get('spent', 0) + time.monotonic() - started)
                    power.durable(folder / 'status.json', status)
                return 1 if status['status'] == 'failed' else 0
        except power.Busy:
            if attempt == 9:
                raise
            time.sleep(0.1)


def _stats(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {}
    count = len(values)
    stats = dict(n=count, median=statistics.median(values), low=values[0], high=values[-1])
    if count >= 3:
        stats['p50'] = stats['median']
    if count >= 20:
        stats['p95'] = values[math.ceil(0.95 * count) - 1]
    return stats


def _stale(plan, proofs):
    try:
        if _machine(_device(plan['gpu'])) != plan['machine']:
            return True
        models = catalog.discover(include_alternates=True)
        return any(_stamp(models[name]) != info['stamp'] for name, info in proofs.items())
    except (OSError, KeyError, ValueError, ShooError):
        return True


def compare(job):
    folder = _folder(job)
    plan = _plan(folder)
    proofs = runtime.read_json(folder / 'artifacts.json', {})
    groups = {}
    errors = []
    for row in _rows(folder):
        if row['status'] != 'ok':
            errors.append((row['status'], row['error']))
            continue
        key = row['case'], row['load'], row['actual_watts']
        groups.setdefault(key, []).append(row)
    summaries = []
    for (index, load, watts), rows in groups.items():
        case = plan['cases'][index]
        proof = proofs[case['model']]
        measured = [r['measured'] for r in rows]
        metrics = {k: _stats(v.get(k) for v in measured) for k in (
            'throughput', 'latency_s', 'ttft_s', 'prefill_tps', 'prompt_over_ttft', 'decode_tps', 'intertoken_s',
            'delta_s', 'rtf', 'wer', 'cer', 'rgb_mae', 'joules', 'duration_s')}
        metrics['j_unit'] = _stats(m['joules'] / m['units'] for m in measured if m['joules'] and m['units'])
        metrics['cold_s'] = _stats(r['cold_s'] for r in rows)
        metrics['warmup_s'] = _stats(sum(r['warmup_s']) for r in rows if r['warmup_s'])
        metrics['settle_s'] = _stats(r['settle_s'] for r in rows if plan['stabilize'])
        metrics['elapsed_s'] = _stats(r['elapsed_s'] for r in rows)
        metrics['full_joules'] = _stats(r['full']['joules'] for r in rows)
        for k in ('peak_vram_mib', 'peak_ram_mib', 'max_c'):
            metrics[k] = _stats(r['full'][k] for r in rows)
        passed = all(m.get('passed') is True for m in measured)
        power_sources = sorted({m['source'] for m in measured})
        score = metrics['throughput'].get('median') or 0
        clean = all(not r['background'].get('incomplete') for r in rows)
        eligible = passed and clean and score > 0 and metrics['throughput'].get('n') == plan['repeats']
        energy = metrics['j_unit'].get('median') if metrics['j_unit'].get('n') == plan['repeats'] else None
        cohort = (proof['weights_sha256'], tuple(case['quant']), load)
        summaries.append(dict(case=index, load=load, watts=watts, n=len(rows), eligible=eligible,
                              passed=passed, speed=score, energy=energy, metrics=metrics, sources=power_sources,
                              cohort=cohort, profiles=[]))
    for cohort in {item['cohort'] for item in summaries}:
        valid = [item for item in summaries if item['cohort'] == cohort and item['eligible']]
        if not valid:
            continue
        fast = max(valid, key=lambda x: x['speed'])
        fast['profiles'].append('Speed')
        for label, floor in [('Efficiency', 0), ('Balanced', fast['speed'] * 0.95)]:
            candidates = [s for s in valid if s['energy'] and s['speed'] >= floor]
            if candidates:
                min(candidates, key=lambda x: x['energy'])['profiles'].append(label)
    summaries.sort(key=lambda x: (x['cohort'], not x['eligible'], -x['speed']))
    return dict(results=summaries, errors=errors, stale=_stale(plan, proofs),
                status=_read(folder / 'status.json'), plan=plan, proofs=proofs)


def _fmt(number):
    return '—' if number is None else f'{number:.4g}'


def report(job):
    data = compare(job)
    status, plan = data['status'], data['plan']
    unit = {'chat': 'tok/s', 'speech': 'audio s/s', 'image': 'images/s'}[plan['kind']]
    statuses = {'queued': 'Queued', 'running': 'Running', 'complete': 'Complete', 'interrupted': 'Interrupted',
                'cancelled': 'Cancelled', 'budget': 'Time limit reached', 'failed': 'Failed'}
    state = statuses.get(status['status'], status['status'])
    lines = [f"{job} · {state} · {status['done']}/{status['total']} · {plan['machine']['name']}"]
    if not data['results']:
        lines.append('No completed measurements yet.')
    if data['stale']:
        lines.append('Stale results · hardware, driver, model or build changed.')
    if status.get('measure_only'):
        lines.append('Insufficient permissions for the full range. Measuring at the current limit.')
    if status.get('error'):
        lines.append(status['error'])
    previous = None
    for rank, item in enumerate(data['results'], 1):
        case = plan['cases'][item['case']]
        digest, quant, load = item['cohort']
        if previous != item['cohort']:
            lines.append(f"Weights {digest[:12]} · {' '.join(quant)} · workload {load + 1}")
            previous = item['cohort']
        quality = '✓' if item['passed'] else 'quality unconfirmed'
        device = f" · {_fmt(item['watts'])} W" if item['watts'] is not None else ''
        profiles = ' · ' + ', '.join(item['profiles']) if item['profiles'] else ''
        label = case.get('label', case['model'])
        lines.append(f"{rank}. {label} · {case['engine']}{device} · n={item['n']} · {quality}{profiles}")
        lines.append('   ' + json.dumps(case['options'], ensure_ascii=False))
        speed = item['metrics']['throughput']
        if speed:
            tail = f" · p95 {_fmt(speed['p95'])}" if 'p95' in speed else ''
            lines.append(f"   {_fmt(speed['median'])} {unit} [{_fmt(speed['low'])}–{_fmt(speed['high'])}]{tail}")
        else:
            lines.append('   Throughput unavailable · backend omitted the output count.')
        if item['energy'] is not None:
            lines.append(f"   {_fmt(item['energy'])} J/unit · GPU {', '.join(item['sources'])} · uncertainty unknown")
        metrics = []
        for key, stats in item['metrics'].items():
            if not stats or key in ('throughput', 'j_unit'):
                continue
            tail = f"/p95 {_fmt(stats['p95'])}" if 'p95' in stats else ''
            value = stats['high'] if key in ('peak_vram_mib', 'peak_ram_mib', 'max_c') else stats['median']
            metrics.append(f"{key} {_fmt(value)}{tail}")
        lines.append('   ' + ' · '.join(metrics))
    for (state, reason), count in Counter(data['errors']).items():
        lines.append(f'{state} ×{count} · {reason}')
    return '\n'.join(lines)


def _best_path(model, device):
    return runtime.STATE / 'bench' / 'best' / (_digest([model.id, device.uuid]) + '.json')


def best_info(model, device):
    if device is None:
        return None
    try:
        item = _read(_best_path(model, device))
        if item['machine'] == _machine(device) and item['stamp'] == _stamp(model):
            model_settings.validate(model_settings.fields(model, device), item['options'])
            return item
    except (OSError, KeyError, ValueError, ShooError):
        pass
    return None


def best(model, device):
    return (best_info(model, device) or {}).get('options')


def save(job, rank=1):
    data = compare(job)
    if data['stale'] or not 1 <= rank <= len(data['results']):
        raise ShooError('Check the result number and make sure the report is current.')
    item = data['results'][rank - 1]
    if not item['eligible']:
        raise ShooError('Complete all repeats with throughput data, background checks and a passing quality score.')
    plan = data['plan']
    case = plan['cases'][item['case']]
    device = _device(plan['gpu'])
    model = catalog.discover(include_alternates=True)[case['model']]
    metrics = item['metrics']
    power.durable(_best_path(model, device), dict(options=case['options'], machine=plan['machine'], job=job,
                                                  stamp=data['proofs'][model.id]['stamp'], rank=rank,
                                                  peak_vram_mib=metrics['peak_vram_mib'].get('high'),
                                                  peak_ram_mib=metrics['peak_ram_mib'].get('high'),
                                                  watts=item['watts']))
    return model.id


def preview(job):
    """Allowlist: no prompts, paths, identifiers, workload hashes or error strings."""
    data = compare(job)
    groups = {}
    rows = []
    for item in data['results']:
        group = groups.setdefault(item['cohort'], len(groups) + 1)
        rows.append(dict(group=group, n=item['n'], eligible=item['eligible'], metrics=item['metrics'],
                         sources=item['sources'], profiles=item['profiles']))
    return {'format': 1, 'kind': data['plan']['kind'], 'rows': rows, 'stale': data['stale']}


def add_cli(commands):
    bench = commands.add_parser('bench', help='Run local and overnight benchmarks')
    sub = bench.add_subparsers(dest='operation', metavar='ACTION')
    descriptions = {'plan': 'Check trial count, approvals and plan SHA-256',
                    'run': 'Start a background worker', 'resume': 'Resume an interrupted job',
                    'status': 'List jobs', 'report': 'Show the local report', 'cancel': 'Cancel a job',
                    'save': 'Save the local best preset', 'export': 'Preview anonymized results',
                    'recover': 'Restore temporary limits and clean up abandoned trials'}
    for action in (*descriptions, '_worker'):
        cmd = sub.add_parser(action) if action == '_worker' else sub.add_parser(action, help=descriptions[action])
        if action in ('plan', 'run'):
            cmd.add_argument('file', help='JSON plan or - for stdin')
        elif action not in ('status', 'recover'):
            cmd.add_argument('job')
        if action in ('run', 'resume'):
            for kind in ('power', 'install', 'code'):
                cmd.add_argument('--approve-' + kind, metavar='SHA256')
        if action == 'save':
            cmd.add_argument('--rank', type=int, default=1)
        if action == 'report':
            cmd.add_argument('--json', action='store_true')
        if action == 'export':
            cmd.add_argument('--write', metavar='NEW_FILE')
            cmd.add_argument('--approve', metavar='SHA256')


def run_cli(args):
    op = args.operation or 'status'
    if op == '_worker':
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: (_folder(args.job) / 'cancel').touch(mode=0o600))
        return worker(args.job)
    if op in ('plan', 'run'):
        plan = prepare(json.load(sys.stdin) if args.file == '-' else _read(Path(args.file)))
    if op in ('run', 'resume'):
        consent = dict(power_consent=args.approve_power, install_consent=args.approve_install,
                       code_consent=args.approve_code)
        output = submit(plan, **consent) if op == 'run' else resume(args.job, **consent)
    elif op == 'plan':
        output = plan
    elif op == 'status':
        output = jobs()
    elif op == 'recover':
        warnings = recover()
        if warnings:
            raise ShooError('\n'.join(warnings))
        output = 'Recovery check complete.'
    elif op == 'cancel':
        cancel(args.job)
        output = 'Cancellation requested.'
    elif op == 'save':
        output = f'Saved best profile for {save(args.job, args.rank)} · power limit unchanged.'
    elif op == 'export':
        data = preview(args.job)
        if args.write:
            if args.approve != _digest(data):
                raise ShooError('Preview the export and approve its SHA-256 first.')
            with Path(args.write).open('x') as file:
                json.dump(data, file, ensure_ascii=False, indent=2)
            output = args.write
        else:
            output = dict(sha256=_digest(data), preview=data)
    elif op == 'report':
        output = compare(args.job) if args.json else report(args.job)
    print(output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, indent=2))
    return 0
