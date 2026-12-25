"""Presets capture the models running together on a set of devices."""

from dataclasses import dataclass
from contextlib import ExitStack
from operator import itemgetter
from itertools import groupby

import uuid

from . import ShooError, registry_sandbox, model_settings, transports, selection, isolation, runtime, presets
from . import catalog, power, split, gpu
from .registry import require, digest

CHANGED = 'The preset or running instances changed. Review the plan again.'


def _path():
    return catalog.CONFIG.with_name('device-presets.json')


def _read():
    data = runtime.read_json(_path(), {'schema': 1, 'presets': {}})
    require(isinstance(data, dict) and data.get('schema') == 1 and isinstance(data.get('presets'), dict),
            'Invalid device preset file.')
    for key, row in data['presets'].items():
        require(isinstance(row, dict) and presets._key(row.get('name')) == key
                and isinstance(row.get('revision'), str) and isinstance(row.get('models'), list) and row['models'],
                'Invalid device preset.')
        for entry in row['models']:
            require(isinstance(entry, dict) and isinstance(entry.get('options'), dict)
                    and all(isinstance(entry.get(k), str) for k in ('label', 'model', 'device', 'engine', 'recipe')),
                    'Invalid device assignment.')
        _targets(row)
    return data['presets']


def items():
    return sorted(_read().values(), key=lambda row: presets._key(row['name']))


def _get(name):
    row = _read().get(presets._key(name))
    require(row, f'Preset {name} not found.')
    return row


def _targets(row):
    primary = [entry['device'] for entry in row['models']]
    targets = set(primary)
    for entry in row['models']:
        if 'split' in entry:
            pair = entry['split']
            require(isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str)
                    and pair[0] not in targets and primary.count(entry['device']) == 1
                    and type(pair[1]) is int and 0 < pair[1] < 100, 'Invalid or overlapping layer assignment.')
            targets.add(pair[0])
    return targets


def _devices(targets):
    cards, error = gpu.read() if targets - {'cpu'} else ([], '')
    devices = {d.uuid: d for d in [gpu.cpu(), *cards]}
    missing = targets - devices.keys()
    if missing:
        raise ShooError(f'Original device unavailable · {", ".join(sorted(missing))}. {error}'.strip())
    return devices


def _label(device):
    return 'CPU' if device.uuid == 'cpu' else f'GPU {device.index} · {device.label}'


def _live():
    active = [r for r in runtime.instances() if r['state'] in runtime.ACTIVE | {'unknown'}]
    return sorted(active, key=lambda r: (r['gpu'], r.get('created', 0), r['unit']))


def _identity(record):
    return digest({key: record.get(key) for key in ('unit', 'instance', 'invocation', 'pid', 'state', 'gpu',
                                                    'port', 'owner', 'model', 'package', 'options', 'preset_name', 'split')})


def _state(records, targets):
    return {r['unit']: _identity(r) for r in records if split.touches(r, targets)}


def _binding(model, device):
    # Keep explicit options separate. Passing every default as an option changes
    # adapter behavior (for example llama.cpp sampling flags).
    defaults = {k: v.default for k, v in model_settings.fields(model, device).items()}
    return digest([presets._package(model), presets._stamp(model), defaults])


def capture(name):
    presets._key(name)
    records = [r for r in _live() if not r.get('owner')]
    require(records, 'Start at least one model before saving a preset.')
    targets = {r['gpu'] for r in records} | {r['split'][0] for r in records if r.get('split')}
    devices = _devices(targets)
    models = catalog.discover(include_alternates=True)
    entries = []
    for record in records:
        require(record['state'] == 'active', f'{record["label"]} is {record["state"]}. Wait for a stable state.')
        model = models.get(record['model'])
        device = devices[record['gpu']]
        require(model and model.engine == record['engine'] and runtime._version(model) == record.get('package', {}),
                f'{record["label"]} changed or is no longer installed.')
        options = record.get('options', {})
        selection.check(model, device, options)
        options = options.copy()
        entries.append(dict(label=record.get('display_name', record['label']), model=model.id,
                            recipe=record.get('preset_name', ''), engine=model.engine, options=options,
                            device=device.uuid, device_label=_label(device), binding=_binding(model, device)))
        if pair := record.get('split'):
            split.check(model, device, (devices[pair[0]], pair[1]), options, {})
            entries[-1]['split'] = pair.copy()
    _targets(dict(models=entries))
    return dict(name=name, revision=uuid.uuid4().hex, models=entries, source=digest(_state(records, targets)))


def save(snapshot, expected=None):
    with runtime.locked('device-presets'), runtime.locked('models'):
        data = _read()
        key = presets._key(snapshot['name'])
        require(data.get(key) == expected, 'Preset changed or already exists. Review it before overwriting.')
        fresh = capture(snapshot['name'])
        require(fresh['source'] == snapshot['source'] and fresh['models'] == snapshot['models'], CHANGED)
        fresh.pop('source')
        data[key] = fresh
        runtime.write_json(_path(), dict(schema=1, presets=data))
        return fresh


def remove(name, *, expected):
    with runtime.locked('device-presets'):
        data = _read()
        key = presets._key(name)
        require(key in data and data[key] == expected, CHANGED)
        del data[key]
        runtime.write_json(_path(), dict(schema=1, presets=data))


def plan(name):
    return _prepare(_get(name))[0]


@dataclass(frozen=True)
class _Change:
    action: dict
    device: gpu.GPU
    entry: dict | None = None
    model: catalog.Model | None = None
    code: str = ''
    key_file: str | None = None
    timeout: int = 0
    placement: tuple | None = None

    def check_access(self):
        if self.model is None:
            return
        package = self.model.settings.get('package', {})
        isolated = bool(self.code) or isolation.required(self.model)
        if isolated or package and not package.get('data_only'):
            registry_sandbox.probe()
        if self.key_file and not isolated:
            transports.read_key(self.key_file)


def _action(kind, device, entry, previous=None):
    old = previous or {}
    return dict(action=kind, device=_label(device) if device else entry['gpu'],
                label=entry.get('display_name', entry['label']), model=entry['model'],
                unit=old.get('unit', ''), previous=old.get('display_name', old.get('label', '')))


def _prepare(row):
    """Match all survivors first. A reordering must never displace a matching instance."""
    targets = _targets(row)
    devices = _devices(targets)
    catalog_models = catalog.discover(include_alternates=True)
    records = _live()
    simulated = records.copy()
    actions, approvals, steps = [], [], []
    device_key = itemgetter('device')
    for target, entries in groupby(sorted(row['models'], key=device_key), key=device_key):
        device = devices[target]
        entries = list(entries)
        pair = entries[0].get('split')
        group = {target, pair[0]} if pair else {target}
        candidates = [r for r in records if split.touches(r, group)]
        if pair or any(r.get('split') for r in candidates):
            require(not candidates or pair and len(candidates) == 1 and candidates[0]['gpu'] == target
                    and candidates[0].get('split') == pair, 'Layer split conflict. Free both GPUs before applying.')
        require(not any(r.get('owner') for r in candidates), f'{_label(device)} is reserved for a benchmark.')
        require(all(r['state'] == 'active' for r in candidates), f'{_label(device)} has an unstable service state.')
        pending = []
        seen = set()
        for entry in entries:
            model = catalog_models.get(entry['model'])
            require(model and model.engine == entry['engine'] and _binding(model, device) == entry.get('binding'),
                    f'{entry["label"]} is missing or changed. Review the installed recipe.')
            options = entry['options']
            selection.check(model, device, options)
            key = digest([model.id, options])
            require(key not in seen, f'Duplicate assignment on {_label(device)}.')
            seen.add(key)
            placement = (devices[pair[0]], pair[1]) if pair else None
            if placement:
                split.check(model, device, placement, options, {})
            same = next((r for r in candidates if runtime.reusable(r, model, options, split=pair)), None)
            require(not pair or same or not candidates, 'Stop the previous split before changing the assignment.')
            if same:
                candidates.remove(same)
                actions.append(_action('keep', device, entry, same))
                if pair:
                    actions[-1]['device'] += f' + {_label(devices[pair[0]])} · {100 - pair[1]}/{pair[1]}'
            else:
                pending.append((entry, model))
        for entry, model in pending:
            previous = candidates.pop(0) if candidates else None
            action = _action('replace' if previous else 'start', device, entry, previous)
            port = runtime.launch_port(model, device, simulated, previous)
            code = isolation.fingerprint(model, device)
            if code:
                approvals.append(dict(label=entry['label'], device=_label(device), digest=code))
            placement = (devices[pair[0]], pair[1]) if pair else None
            if pair:
                action['device'] += f' + {_label(devices[pair[0]])} · {100 - pair[1]}/{pair[1]}'
            _, _, _, key_file, timeout = runtime.launch_plan(model, device, port, entry['options'], trust_code=code,
                                                            split=placement)
            action.update(port=port, options=entry['options'])
            actions.append(action)
            steps.append(_Change(action, device, entry, model, code, key_file, timeout, placement))
            if previous:
                simulated.remove(previous)
            simulated.append(dict(state='active', port=port))
        for previous in candidates:
            action = _action('stop', device, previous, previous)
            actions.append(action)
            steps.append(_Change(action, device))
            simulated.remove(previous)
    for record in records:
        if record['gpu'] not in targets:
            actions.append(_action('skip', devices.get(record['gpu']), record, record))
    state = _state(records, targets)
    fingerprint = digest([row, state, actions, approvals])
    return dict(name=row['name'], revision=row['revision'], actions=actions, approvals=approvals,
                fingerprint=fingerprint), steps, state


def apply(name, *, expected, trust_codes=()):
    require(bool(expected), 'Review the preset plan before applying it.')
    row = _get(name)
    targets = _targets(row)
    with ExitStack() as locks:
        for target in sorted(targets):
            locks.enter_context(power.guard(target))
        review, steps, state = _prepare(row)
        require(review['fingerprint'] == expected, CHANGED)
        require(set(trust_codes) == {approval['digest'] for approval in review['approvals']},
                'Review the model code. Approve each exact revision with --trust-code.')
        # Check every launch before the first replacement. Never put keys in a plan or preset.
        for step in steps:
            step.check_access()
        for step in steps:
            action, device, entry, model = step.action, step.device, step.entry, step.model
            with runtime.locked('device-presets'), runtime.locked('models'):
                require(_get(name) == row and _state(_live(), targets) == state, CHANGED)
                unit = action['unit']
                if action['action'] == 'stop':
                    runtime.stop(device, expected=unit)
                    del state[unit]
                    continue
                require(_binding(model, device) == entry['binding'], CHANGED)
                result = runtime.start(model, device, options=entry['options'], preset_name=entry['recipe'],
                                       replace=unit or None, alongside=not unit and not step.placement, trust_code=step.code,
                                       expected_port=action['port'], split=step.placement)
                if unit:
                    del state[unit]
            # Do not keep the global model lock while waiting for a long load.
            ready = runtime.wait(result, step.timeout + 20)
            require(ready['gpu'] == device.uuid and runtime.reusable(ready, model, entry['options'],
                                                               split=entry.get('split')), CHANGED)
            state[ready['unit']] = _identity(ready)
        with runtime.locked('device-presets'), runtime.locked('models'):
            require(_get(name) == row and _state(_live(), targets) == state, CHANGED)
    return f'{row["name"]} · {len(row["models"])} running'
