"""Offline views of installed recipes and the components available to build them."""

import os

from . import accelerators, ShooError, local_packages, selection, packages, presets, runtime, catalog

CATEGORIES = ('LLM', 'Vision', 'Image', 'Speech', 'MCP', 'Service')
KINDS = {'models': 'Weights', 'engines': 'Engine', 'mcp': 'MCP', 'runtimes': 'Dependencies'}


def category(model):
    if model.engine in ('ImageGen', 'Whisper'):
        return 'Image' if model.engine == 'ImageGen' else 'Speech'
    return 'Vision' if 'Vision' in model.tags or catalog.vision_weights(model) else 'LLM'


def component_id(model):
    info = model.settings.get('package', {})
    return info.get('artifact', 'Local'), info.get('engine', model.engine)


def installed(model):
    """Fast presence check. The runtime verifies the full receipt before execution."""
    try:
        if not model.binary.is_file() or not os.access(model.binary, os.X_OK) or not model.source.exists():
            return False
        info = model.settings.get('package', {})
        if info:
            folder = model.weight_directory
            if not all((folder / name).is_file() for name in info['files']):
                return False
            if model.engine in accelerators.ADAPTERS and not accelerators.plan(info['engine'])['reused']:
                return False
            if model.engine == 'Whisper' and info.get('data_only') and packages._dependency_error(model.settings):
                return False
        return True
    except (OSError, KeyError):
        return False


def read():
    entries, offers, error = selection.inventory(components=True)
    by_name = {item['id']: item['variants'] for item in entries if not item['local']}
    components = [dict(id=name, label=row['label'], kind=KINDS[row.get('component', row['kind'])], package=row,
                       variants=by_name.get(name, []), local=False) for name, row in offers.items()]

    # Only explicit bindings can pair an existing local file with another engine.
    local = {}
    engines = {}
    models = {}
    for entry in entries:
        for model in entry['variants']:
            if not model.settings['package'].get('preview'):
                models[model.id] = model
        if not (model := entry['local']):
            continue
        models[model.id] = model
        key = model.settings.get('origin_model', model.id)
        weights = local.setdefault(key, dict(id=key, label=model.label, kind='Weights',
                                             package=None, variants=[], local=True))
        weights['variants'].append(model)
        try:
            path = str(model.binary)
            if not os.path.isfile(path):
                continue
        except KeyError:
            path = model.engine
        engines.setdefault((model.engine, path), dict(id=path, label=model.engine, kind='Engine',
                                                      package=None, variants=[], local=True))
    try:
        bindings = local_packages.inventory(models)
    except (OSError, ValueError, ShooError) as exc:
        bindings, error = {}, str(exc)
    for row in bindings.values():
        key = row['binding']
        if row['kind'] == 'models':
            component = local.get(key)
            if component:
                component['binding'] = row
            continue
        if row['kind'] == 'engines':
            component = engines.setdefault((key, row['path']), dict(id=row['path'], label=row['label'],
                                                                     kind='Engine', package=None, variants=[], local=True))
        else:
            component = dict(id=row['id'], label=row['label'], kind=KINDS[row['kind']], package=None, variants=[], local=True)
            components.append(component)
        component.update(binding=row, path=row['path'], payload=row['payload'])
        if row.get('library'):
            component.update(label=row['library'], payload=row['library_files'], path=row['library_files'][0],
                             kind='Dependencies')
    for row in bindings.values():
        if link := row.get('origin'):
            key = link['reference'].partition('@')[0].removeprefix('shoo/')
            if key in offers:
                offers[key].setdefault('aliases', []).append(row['reference'])
    components.extend([*local.values(), *engines.values()])
    components.sort(key=lambda c: list(KINDS.values()).index(c['kind']))
    try:
        saved = presets.items()
    except (OSError, ValueError, ShooError) as exc:
        saved, error = [], str(exc)
    incomplete = {row['binding'] for row in bindings.values() if row['kind'] == 'models' and row['error']}
    models = {key: model for key, model in models.items() if key not in incomplete and installed(model)}
    inventory = [c for c in components if in_inventory(c)]
    installable = [c for c in components if can_install(c)]
    return dict(models=models, saved=saved, entries=entries, components=components, inventory=inventory,
                installable=installable, error=error)


def can_install(item):
    offer = item['package']
    if not offer:
        return False
    return (not offer.get('installed') or offer['installed'] != offer['version']
            or any(model.settings['package'].get('preview') for model in item['variants']))


def in_inventory(item):
    if item['local']:
        return not item.get('binding', {}).get('error')
    return bool(item['package'].get('installed'))


def search(components, query):
    """Search the in-memory catalog without inspecting paths or contacting providers."""
    query = query.casefold().strip()
    terms = query.split()
    if not terms:
        return components
    groups = {}
    for item in components:
        key = '' if os.path.isabs(item['id']) else item['id'].casefold()
        reference = item.get('binding', {}).get('reference', '') if item['local'] else 'shoo/' + key
        names = (item['label'].casefold(), key, reference.casefold())
        offer = item['package'] or {}
        origin = item.get('binding', {}).get('origin') or offer.get('origin', {})
        fallback = item.get('binding', {}).get('fallback', {}).get('reference', '')
        text = ' '.join((*names, item['kind'], fallback, *offer.get('aliases', ()), origin.get('project', ''),
                         origin.get('reference', ''), origin.get('source', ''))).casefold()
        if all(term in text for term in terms):
            rank = 0 if query in names else 1 if any(s.startswith(query) for s in names) else 2
            groups.setdefault(item['kind'], []).append((rank, item))
    # Keep one heading per kind, putting the closest matches first.
    ranked = [sorted(group, key=lambda pair: pair[0]) for group in groups.values()]
    return [item for group in sorted(ranked, key=lambda g: g[0][0]) for _, item in group]


def ready(shelf, device):
    """Only installed combinations can appear in the launch list for this target."""
    rows = []
    named = set()
    for row in shelf['saved']:
        try:
            model, _, options = presets.resolve(row, [device], models=shelf['models'], target=device.uuid)
            selection.check(model, device, options)
        except (ShooError, OSError, ValueError, KeyError):
            continue
        named.add(model.id)
        rows.append(dict(id='recipe/' + row['name'], label=row['name'], model=model,
                         kind=category(model), preset=row, options=options))
    launchable = []
    for entry in shelf['entries']:
        variants = [m for m in entry['variants'] if m.id in shelf['models']]
        if variants or entry['local'] and entry['id'] in shelf['models']:
            launchable.append(dict(entry, variants=variants))
    for item in selection.for_device(launchable, device):
        model = item['model']
        if item['error'] or not model or model.id in named:
            continue
        rows.append(dict(id=item['id'], label=item['label'], model=model, kind=category(model),
                         preset=None, options=selection.options(model, device)))
    rows.sort(key=lambda row: CATEGORIES.index(row['kind']))
    return rows


def choices(component, device):
    if issue := component.get('binding', {}).get('error'):
        raise ShooError(issue)
    candidates, issues = [], []
    for model in component['variants']:
        try:
            selection.check(model, device)
            candidates.append(model)
        except ShooError as exc:
            issues.append(str(exc))
    if not candidates:
        offer = component.get('package') or {}
        raise ShooError(' '.join(dict.fromkeys(issues)) or offer.get('dependency_error') or 'No compatible build.')
    if not component['local']:
        default = selection.choose(candidates, device)
        candidates.remove(default)
        candidates.insert(0, default)
    return candidates


def assemble(name, model, device, options, install=None, expected=None):
    """Installation is separately approved. Never save a preview, changed build or path."""
    if install:
        install()
        actual = selection.resolve(model.id, device, installed_only=True)
        if runtime._version(actual) != runtime._version(model):
            raise ShooError('The installed build changed. Review it before saving.')
        model = actual
    selection.check(model, device, options)
    if not installed(model):
        raise ShooError('The weights or engine are missing. Check the component in Dependencies.')
    row = presets.save(name, model, device, options, expected=expected)
    return dict(saved=row)


def install_plan(model, device, storage):
    info = model.settings['package']
    plan = selection.plan(info['id'], device, artifact=info['artifact'], engine=info['engine'], storage=storage)
    if plan['model'] != model.id or plan['version'] != info['version'] or plan['binding'] != runtime._version(model):
        raise ShooError('Package manifest changed. Refresh Dependencies before continuing.')
    return plan
