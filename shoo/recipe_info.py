"""Presentation data for the recipe browser and the installed recipe view."""

from dataclasses import dataclass
from pathlib import Path

from . import model_settings, resources, isolation, catalog, runtime, ShooError
from .cli import state_label


@dataclass(frozen=True)
class Info:
    title: str
    subtitle: str
    status: str
    sections: list
    warning: str = ''


def size(amount):
    if amount is None:
        return '—'
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB'):
        if amount < 1024 or unit == 'PiB':
            return f'{amount:.0f} {unit}' if amount >= 100 or unit == 'B' else f'{amount:.1f} {unit}'
        amount /= 1024


def _join(*parts):
    return ' · '.join(str(v) for v in parts if v)


def _path(value):
    path = Path(value)
    return '~/' + str(path.relative_to(Path.home())) if path.is_relative_to(Path.home()) else str(path)


def _setting(key, value):
    if key == 'context':
        return 'Context', f'{value:,} tokens' if value else 'Automatic'
    if key == 'gpu_memory':
        return 'VRAM share', f'{value * 100:g}%'
    if key in ('cpu_offload', 'vram_gb'):
        return ('CPU offload' if key == 'cpu_offload' else 'VRAM budget'), f'{value:g} GiB'
    labels = {'kv_cache': 'KV cache', 'layers': 'GPU layers', 'cpu_ffn': 'CPU FFNs', 'compute_type': 'Precision',
              'top_p': 'Top P', 'top_k': 'Top K', 'reasoning_effort': 'Reasoning', 'offload': 'Offload'}
    text = 'Automatic' if key in ('layers', 'cpu_ffn') and value == -1 else str(value)
    return labels.get(key, key.replace('_', ' ').capitalize()), text


def _settings(values):
    rows = []
    for key, value in values.items():
        if value is not None:
            try:
                rows.append(_setting(key, value))
            except (TypeError, ValueError):
                rows.append((key, str(value)))
    return rows


def _device(device, stats):
    if device.uuid == 'cpu':
        rows = [('Target', 'CPU')]
        available = stats.get('ram', {}).get('available')
        if available is not None:
            rows.append(('Available RAM', size(available * 2**20)))
        return rows
    rows = [('Target', f'GPU {device.index} · {device.label}')]
    if device.total and device.used is not None:
        rows.append(('Free VRAM', f'{(device.total - device.used) / 1024:.1f} of {device.total / 1024:.1f} GiB'))
    return rows


def _engine(name, version):
    if version in ('configured', 'local', ''):
        return name or 'Automatic'
    return f'{name}  {version}'


def _record(record, devices):
    labels = {d.uuid: 'CPU' if d.uuid == 'cpu' else f'GPU {d.index}' for d in devices}
    where = labels.get(record['gpu'], record['gpu'])
    if split := record.get('split'):
        where += ' + ' + labels.get(split[0], split[0])
    rows = [('Status', _join(state_label(record).capitalize(), where)), ('Endpoint', record['endpoint']),
            ('Unit', record['unit'])]
    if record.get('health_error'):
        rows.append(('Health', record['health_error']))
    return rows


def installed(item, device, devices, records, stats):
    if server := item.get('server'):
        transport = server['transport']
        healthy = server.get('healthy') and transport != 'process'
        state = 'Ready' if healthy else server['state'].capitalize()
        service = [('Recipe', server.get('recipe') or 'service/' + server['name']), ('Transport', transport)]
        if server.get('endpoint'):
            service.append(('Endpoint', server['endpoint']))
        process = [('State', state), ('Unit', server.get('unit'))]
        if 'autostart' in server:
            process.append(('Autostart', 'On' if server['autostart'] else 'Off'))
        sections = [('Connection', service), ('Lifecycle', process)]
        if server.get('description') and not server.get('error'):
            sections.append(('About', [('', server['description'])]))
        return Info(item['label'], _join(item['kind'], transport), state, sections, server.get('error', ''))

    model = item['model']
    package = model.settings.get('package', {})
    schema = model_settings.fields(model, device)
    values = {k: v.default for k, v in schema.items()} | item['options']
    warning = ''
    try:
        model_settings.validate(schema, item['options'])
        model_settings.check_device(model, device, values)
    except ShooError as exc:
        warning = str(exc)
    try:
        memory = resources.estimate(model, device, item['options'])
    except (OSError, ValueError, KeyError, ShooError):
        memory = {}
    engine = _engine(model.engine, package.get('engine_version', ''))
    basics = [('Engine', engine), ('Format', ' '.join(model.quant)), ('Model ID', model.id)]
    if memory.get('weights_mib') is not None:
        basics.insert(2, ('Weight files', size(memory['weights_mib'] * 2**20)))
    placement = _device(device, stats)
    placement.append(('Isolation', 'Sandbox' if isolation.required(model) else 'Local launcher'))
    for key, label in [('budget_mib', 'VRAM budget'), ('local_peak_mib', 'Peak VRAM'), ('local_ram_peak_mib', 'Peak RAM')]:
        if memory.get(key) is not None:
            placement.append((label, size(memory[key] * 2**20)))
    if memory.get('recommended'):
        placement.append(('Profile', 'Local benchmark'))
    sections = [('Model', basics), ('Placement', placement)]
    state = 'Installed'
    for index, record in enumerate(records):
        if not index:
            state = state_label(record).capitalize()
        sections.append(('Instance' if len(records) == 1 else f'Instance {index + 1}', _record(record, devices)))
    sections.append(('Launch settings', _settings(values)))
    source = [('Location', _path(model.source)), ('Repository', package.get('identity')),
              ('Revision', package.get('revision')), ('Digest', package.get('digest'))]
    sections.append(('Source', source))
    capabilities = ' / '.join(catalog.capabilities(model, item['options']))
    return Info(item['label'], _join(item['kind'], capabilities), state, sections, warning)


def preview(item, device, stats):
    tool = item['kind'] == 'MCP'
    version = item['engine_version']
    label = 'Server' if tool else 'Model'
    if tool:
        basics = [('Transport', item['engine']), ('Version', version), ('Archive', size(item['size']))]
        placement = [('Endpoint', '/mcp/' + item['model_id']), ('Isolation', 'Sandbox')]
    else:
        basics = [('Engine', _engine(item['engine'], version)), ('Format', item['quant']),
                  ('Weight files', size(item['size']) if item['size'] else 'Check on review'),
                  ('Profile', item['profile'] or 'Default')]
        placement = _device(device, stats)
        requirements = item['requirements']
        for field, name in [('min_vram', 'Min VRAM'), ('min_cuda', 'Min CUDA'), ('min_cc', 'Min CC')]:
            if value := requirements.get(field):
                placement.append((name, size(value * 2**20) if field == 'min_vram' else str(value)))
    if arch := item['requirements'].get('arch'):
        placement.append(('Platform', 'Linux · ' + arch))
    sections = [(label, basics), ('Connection' if tool else 'Placement', placement)]
    settings = _settings(item['settings'])
    if item['profiles']:
        settings.append(('Profiles', ', '.join(item['profiles'])))
    if settings:
        sections.append(('Launch settings', settings))
    origin = item['source'] if item['id'].startswith('catalog/') or tool else 'registry/recipes/' + item['id'] + '.toml'
    source = [('Repository', item['identity']), ('Weights', item['weights']), ('Revision', item['revision']),
              ('Recipe', origin), ('SHA-256', item['sha256'])]
    sections.append(('Source', source))
    return Info(item['label'], _join(item['kind'], item['id'], 'Installed' if item['installed'] and
                item['state'] != 'Installed' else ''), item['state'], sections, item['issue'])
