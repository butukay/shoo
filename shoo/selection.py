"""Resolve a model package for a device. All selection and previews stay offline."""

import platform

from . import ShooError, model_settings, packages, registry, runtime, catalog, gpu


def default_devices():
    devices, _ = gpu.read()
    candidates = [d for d in devices if d.vendor == 'nvidia' and d.total]
    return sorted(candidates, key=lambda d: d.total - (d.used or 0), reverse=True) + [gpu.cpu()]


def default_device():
    return default_devices()[0]


def target(device):
    return 'cpu' if device.uuid == 'cpu' else 'cuda'


def package_id(model):
    return model.settings.get('package', {}).get('id', model.id)


def label(model):
    return model.settings.get('package', {}).get('label', model.label)


def preferred(model, device):
    return model.settings.get('package', {}).get('defaults', {}).get(target(device), {})


def defaults(model, device):
    from . import bench

    best = bench.best(model, device)
    if best is not None:
        return best.copy()
    if not model.settings.get('package'):
        return {}
    profiles = model_settings.profiles(model, device)
    verified = next((p for p in profiles if p.get('recommended')), None)
    if verified:
        return verified['options'].copy()
    preset = preferred(model, device).get('preset')
    return next((p['options'].copy() for p in profiles if p['id'] == preset), {})


def options(model, device):
    return runtime.model_options(model, device)


def check(model, device, overrides=None):
    req = model.settings.get('package', {}).get('requirements', {})
    if req.get('arch') and (platform.system() != 'Linux' or req['arch'] != platform.machine()):
        raise ShooError(f'This package requires Linux on {req["arch"]}.')
    fields = model_settings.fields(model, device)
    values = {k: v.default for k, v in fields.items()}
    if overrides is not None:
        model_settings.validate(fields, overrides)
        values.update(overrides)
    model_settings.check_device(model, device, values)


def remember(name, device, model):
    """Only explicit advanced selections pin an artifact. Never pin a generation path."""
    file = catalog.CONFIG.with_name('variants.json')
    with runtime.locked('variants'):
        data = runtime.read_json(file, {})
        settings = data.setdefault(device.uuid, {})
        if model is None:
            settings.pop(name, None)
        else:
            if package_id(model) != name or 'package' not in model.settings:
                raise ShooError('The selected variant is from another package.')
            check(model, device)
            settings[name] = model.id
        runtime.write_json(file, data)


def variants(recipe, recipes, artifact='', engine=''):
    """Build previews directly from one immutable snapshot of the recipe catalog."""
    placeholder = packages.store.DATA / 'not-installed'
    for variant in recipe.get('artifacts', []):
        if artifact and variant['id'] != artifact:
            continue
        for key, version in variant['engines'].items():
            if engine and key != engine:
                continue
            build = registry.build(recipes, key, version)
            yield packages._model(recipe, variant, build, placeholder, placeholder, preview=True)


def choose(candidates, device, *, saved=None):
    """Prefer a compatible installed variant, then package defaults in declaration order."""
    from . import bench

    viable, issues = [], []
    for model in candidates:
        info = model.settings['package']
        try:
            check(model, device)
        except ShooError as exc:
            issues.append(str(exc))
            continue
        rules = preferred(model, device)
        installed = not info.get('preview')
        score = (saved == model.id, installed, installed and bench.best(model, device) is not None,
                 rules.get('artifact') == info['artifact'], rules.get('engine') == info['engine'])
        viable.append((score, model))
    if not viable:
        if issues:
            issues.sort(key=lambda text: 'CPU build' in text or 'requires an NVIDIA' in text)
            raise ShooError(' '.join(dict.fromkeys(issues)))
        raise ShooError('No matching variant. Check the package, artifact and device.')
    return max(viable, key=lambda item: item[0])[1]


def resolve(name, device, *, artifact='', engine='', installed_only=False, models=None, recipes=None):
    """Exact legacy IDs take priority over package aliases."""
    from . import weight_recipes

    if models is None:
        models = catalog.discover(include_alternates=True)
    if model := models.get(name) or weight_recipes.match(models, name):
        if artifact or engine:
            raise ShooError('Use a package ID to override the artifact or engine.')
        return model
    if name.startswith(('shoo/', 'local/')):
        from . import local_packages
        if local_packages.definition(name):
            return local_packages.resolve(name, device, models=models, engine=engine, artifact=artifact)
    if (name.startswith(('shoo/', 'hf/', 'github/')) or ('@' in name and '/' not in name)
            or engine.startswith(('shoo/', 'github/')) or '@' in engine):
        from . import refs
        return refs.cached_model(name, device, artifact, engine, installed_only, models, recipes)
    if name.startswith('pkg/'):
        parts = name.split('/')
        if len(parts) != 4 or artifact or engine:
            raise ShooError('Use pkg/<package>/<artifact>/<build> or the package ID.')
        _, name, artifact, engine = parts
    candidates = {m.id: m for m in models.values() if 'package' in m.settings and package_id(m) == name
                  and (not artifact or m.settings['package']['artifact'] == artifact)
                  and (not engine or m.settings['package']['engine'] == engine)}
    if not installed_only:
        if recipes is None:
            recipes = registry.load()
        if name in recipes and recipes[name]['kind'] == 'models':
            for model in variants(recipes[name], recipes, artifact, engine):
                candidates.setdefault(model.id, model)
    if not candidates:
        raise ShooError(f'No matching model for {name}. Check shoo list and shoo package list.')
    saved = runtime.read_json(catalog.CONFIG.with_name('variants.json'), {}).get(device.uuid, {}).get(name)
    return choose(candidates.values(), device, saved=saved if not (artifact or engine) else None)


def plan(name, device, *, artifact='', engine='', storage=''):
    """Installation always targets the current recipe, including upgrades."""
    recipes = registry.load()
    recipe = recipes.get(name)
    if not recipe or recipe['kind'] != 'models':
        return packages.plan(name, artifact=artifact, engine=engine, storage=storage)
    candidates = variants(recipe, recipes, artifact, engine)
    saved = runtime.read_json(catalog.CONFIG.with_name('variants.json'), {}).get(device.uuid, {}).get(name)
    model = choose(candidates, device, saved=saved)
    info = model.settings['package']
    result = packages.plan(name, artifact=info['artifact'], engine=info['engine'], storage=storage, device=device)
    device_label = 'RAM · CPU' if device.uuid == 'cpu' else f'GPU {device.index} · {device.label}'
    return result | dict(device=device.uuid, device_label=device_label, model=model.id, binding=runtime._version(model),
                         preset=preferred(model, device).get('preset', 'default'))


def install(operation):
    return packages.install(operation['id'], operation['trust'], artifact=operation['artifact'],
                            engine=operation['engine'], expected=operation['fingerprint'], storage=operation.get('storage', ''), device=operation.get('device'))


def inventory(*, components=False):
    """Keep installed entries usable if a registry source fails validation."""
    models = catalog.discover(include_alternates=True) if components else catalog.discover()
    if components and catalog.GPT_OSS_UNCENSORED in models and catalog.GPT_OSS_HERETIC_ALIAS in models:
        main, alias = models[catalog.GPT_OSS_UNCENSORED], models[catalog.GPT_OSS_HERETIC_ALIAS]
        try:
            if (main.source / main.manifest).samefile(alias.source / alias.manifest):
                models = {k: v for k, v in models.items() if k != alias.id}
        except OSError:
            pass
    error = ''
    try:
        recipes = registry.load()
        rows = {r['id']: r for r in packages.items()}
    except (OSError, ValueError, ShooError) as exc:
        recipes, rows, error = {}, {}, str(exc)
    entries = {}
    for model in models.values():
        name = package_id(model)
        if 'package' not in model.settings:
            entries[model.id] = dict(id=model.id, label=model.label, local=model, variants=[], package=None)
            continue
        key = ('managed', name) if components else name
        entry = entries.setdefault(key, dict(id=name, label=label(model), local=None, variants=[], package=rows.get(name)))
        if not entry['local']:
            entry['variants'].append(model)
    for name, row in rows.items():
        if row['kind'] != 'models':
            continue
        key = ('managed', name) if components else name
        entry = entries.setdefault(key, dict(id=name, label=row['label'], local=None, variants=[], package=row))
        if entry['local'] or name not in recipes:
            continue
        installed = {m.id for m in entry['variants']}
        entry['variants'].extend(m for m in variants(recipes[name], recipes) if m.id not in installed)
    if components:
        return list(entries.values()), rows, error
    tools = {name: row for name, row in rows.items() if row['kind'] == 'mcp'}
    return list(entries.values()), tools, error


def for_device(entries, device):
    saved = runtime.read_json(catalog.CONFIG.with_name('variants.json'), {}).get(device.uuid, {})
    result = []
    for item in entries:
        model = item['local']
        error = ''
        try:
            if model is None:
                model = choose(item['variants'], device, saved=saved.get(item['id']))
            else:
                check(model, device)
        except ShooError as exc:
            error = str(exc)
            model = model or next(iter(item['variants']), None)
        info = model.settings.get('package', {}) if model else {}
        missing = bool(info.get('preview'))
        if missing and item['package'].get('dependency_error'):
            error = item['package']['dependency_error']
        result.append(dict(item, model=model, error=error, missing=missing,
                           vision=bool(model and catalog.vision_weights(model))))
    return result
