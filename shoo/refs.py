"""Resolve a short source reference into an ordinary, reviewable package transaction."""

from pathlib import Path

import platform
import json
import sys

from . import ShooError, local_packages, model_settings, dependencies, selection, packages, registry, presets
from .registry import require, digest, token, FILE, ID
from . import downloads, sources, runtime, catalog, hub, gpu


def parse(text):
    """Only explicit provider prefixes can trigger network metadata lookup."""
    require(isinstance(text, str) and 0 < len(text) <= 384, 'Expected a package reference.')
    if dependencies.PYTHON.fullmatch(text):
        return (*text.split('/'), '')
    ref, sep, version = text.partition('@')
    provider, slash, key = ref.partition('/')
    if not slash:
        provider, key = '', ref
    require(provider in ('', 'shoo', 'local', 'hf', 'github'), 'Unknown source. Use shoo/, local/, hf/ or github/.')
    if provider in ('hf', 'github'):
        token(key, f'{FILE}/{FILE}')
    else:
        token(key, ID)
    if sep:
        token(version, rf'{FILE}(?:/{FILE})*' if provider == 'hf' else FILE)
        require('..' not in version, 'Invalid revision.')
    return provider, key, version


def _members(recipes, key, version):
    """A family exposes alternative builds. A version always means exact equality."""
    keys = registry.families(recipes).get(key, [key])
    matches = []
    for name in keys:
        item = recipes.get(name)
        if item and version and version != item['version']:
            item = getattr(recipes, 'versions', {}).get((name, version))
        if item:
            matches.append(item)
    require(matches, f'No package for {key}' + (f'@{version}' if version else '') + ' in this registry.')
    return matches


def _local(reference, *, alternatives=False):
    provider, key, version = parse(reference)
    require(provider in ('', 'shoo'), 'Use a registry engine ID or a shoo/ reference.')
    recipes = registry.bundled() if provider == 'shoo' else registry.load()
    members = _members(recipes, key, version)
    if alternatives and not version and members[0]['kind'] == 'engines':
        ids = {item['id'] for item in members}
        members.extend(item for (name, _), item in recipes.versions.items()
                       if name in ids and item != recipes[name])
    return members


def _check_build(build, device):
    requirements = build['requirements']
    require(platform.system() == 'Linux' and platform.machine() == requirements['arch'],
            f'This build requires Linux on {requirements["arch"]}.')
    if build['kind'] == 'engines':
        # Reuse the same CUDA, compute capability and VRAM checks as launch.
        model = catalog.Model(build['id'], build['label'], build['adapter'], packages.store.DATA,
                              {'requirements': requirements})
        model_settings.check_device(model, device, {})


def _compatible(candidates, select):
    problems = []
    for candidate in candidates:
        try:
            return select(candidate), candidate
        except ShooError as exc:
            problems.append(str(exc))
    raise ShooError(' '.join(dict.fromkeys(problems)))


def _build(items, device):
    _, build = _compatible(items, lambda item: _check_build(item, device))
    return build


def _hub_builds(builds):
    if len(builds) == 1 and next(iter(builds)) in ('strata', 'basalt'):
        return {key: value['version'] for key, value in builds.items()}
    # A provider manifest describes all supported builds. Picking CPU instead
    # of CUDA must not publish a second version of the same weight package.
    members = {r['id']: r['version'] for r in registry.bundled().values()
               if r['kind'] == 'engines' and r['adapter'] == 'llama.cpp'}
    for build in builds.values():
        require(build['adapter'] == 'llama.cpp', 'Automatic GGUF import requires a llama.cpp adapter.')
        members[build['id']] = build['version']
    return members


def _remote(reference, builds, package):
    provider, key, version = parse(reference)
    if provider == 'hf':
        # A known immutable revision needs no network round trip.
        known = [row for row in registry.bundled().values() if row.get('identity') == key
                 and version and row['revision'] == version]
        if len(known) == 1:
            return known[0], version
        manifest = hub.manifest(key, version, engines=_hub_builds(builds))
        return manifest, manifest['revision']
    return sources.github_manifest(key, version, package=package)


def _import(manifest, source, recipes, incoming):
    """A short link must never replace a different source's package by ID."""
    name = manifest['id']
    current = recipes.get(name)
    if current == manifest:
        return
    if current:
        previous = next((e['source'] for e in sources.entries()
                         if e['current'] and e['recipe']['id'] == name), '')
        require(current['kind'] == manifest['kind'] and previous.rsplit('@', 1)[0] == source.rsplit('@', 1)[0],
                f'{name} belongs to another source. Review the conflict in the registry first.')
    recipes.add(manifest)
    incoming.append(dict(recipe=manifest, current=True, source=source))


def _engines(reference, recipes, incoming):
    if not reference:
        return {}, ''
    provider, key, version = parse(reference)
    if provider == 'github':
        build, commit = _remote(reference, {}, '')
        require(build['kind'] == 'engines', 'Expected a GitHub engine manifest.')
        _import(build, f'github {key}@{commit}', recipes, incoming)
        return {build['id']: build}, commit
    if provider == 'shoo' and key in registry.LOCAL:
        build = registry.LOCAL[key]
        require(not version or build['version'] == version, 'Unknown adapter version.')
        return {key: build}, ''
    members = _local(reference)
    require(all(b['kind'] == 'engines' for b in members), 'The requested engine must be an engine package.')
    return {b['id']: b for b in members}, ''


def _accepts(engine, builds, key, version):
    if not engine:
        return True
    exact = '@' in engine or engine.startswith('github/')
    return key in builds and (not exact or builds[key]['version'] == version)


def _cached(reference, recipes, kind):
    provider, key, version = parse(reference)
    if provider == 'shoo' and kind == 'engines' and key in registry.LOCAL:
        return [registry.build(recipes, key, version or registry.LOCAL[key]['version'])]
    if provider == 'hf':
        candidates = [m for m in recipes.values() if m.get('identity') == key
                      and (not version or m['revision'] == version)]
        if len(candidates) > 1:
            candidates = [m for m in candidates if m['id'] == hub.package_id(key)]
    elif provider == 'github':
        candidates = [e['recipe'] for e in sources.entries() if e['current']
                      and e['source'].rsplit('@', 1)[0] == 'github ' + key
                      and (not version or e['source'].endswith('@' + version))]
    else:
        candidates = _members(registry.bundled() if provider == 'shoo' else recipes, key, version)
    matches = [r for r in candidates if r['kind'] == kind]
    require(matches and (kind == 'engines' or len(matches) == 1),
            f'No unique local match for {reference}. Install it first or use its exact package ID.')
    return matches


def cached_model(name, device, artifact, engine, installed_only, models, recipes):
    """Client selection, launch, recipe creation and benchmarks must stay offline."""
    recipes = registry.load() if recipes is None else recipes
    manifest, = _cached(name, recipes, 'models')
    require(recipes.get(manifest['id']) == manifest, 'This version differs from the active package manifest.')
    builds = {b['id']: b for b in _cached(engine, recipes, 'engines')} if engine else {}
    info = dict(reference=name, device=device, manifest=manifest, engine=engine, builds=builds, catalog=recipes)
    saved = runtime.read_json(catalog.CONFIG.with_name('variants.json'), {}).get(device.uuid, {})
    return _model(info, artifact, models=models, installed_only=installed_only, saved=saved.get(manifest['id']))


def _existing(reference, device, recipe, engine, quant, artifact, storage, *, fallback=False):
    models = catalog.discover(include_alternates=True)
    provider, key, version = parse(reference)
    items = local_packages.inventory(models, include_managed=provider == 'shoo')
    if fallback and provider == 'shoo' and key not in items and not recipe:
        link = downloads.links(local_packages.definitions()).get(key)
        if link:
            target = link['reference']
            require(not version or version == target.partition('@')[2], f'No public build for {reference}.')
            return inspect(target, device, engine=engine, quant=quant, artifact=artifact, storage=storage)
    require(not storage, 'Local files stay on their original disk.')
    item = local_packages.find(reference, items)
    kind = item['kind']
    options, model_id, stamp = {}, '', item['stamp']
    dependencies = []
    build = item
    if kind == 'models':
        from . import bench

        targets = [device] if device else selection.default_devices()
        model, device = _compatible(targets, lambda d: local_packages.resolve(
            reference, d, engine=engine, artifact=artifact, quant=quant, models=models, items=items))
        model_id = model.id
        if recipe:
            options = selection.options(model, device) | recipe.get('settings', {})
            selection.check(model, device, options)
        build = items[item['dependencies'][0]]
        dependencies = [dict(id=build['id'], version=build['version'], reused=True)]
        stamp = digest([stamp, bench._stamp(model), build['stamp']])
    else:
        require(not (engine or quant or artifact or recipe), 'Use a model package for weights and settings.')
        if kind == 'engines' and device:
            adapter = item['binding']
            model = catalog.Model('', adapter, adapter, Path(item['path']), {})
            values = {k: v.default for k, v in model_settings.fields(model, device).items()}
            model_settings.check_device(model, device, values)
    if build.get('python'):
        dependencies.append(build['python'])
    return dict(local=item, reference=reference, device=device, recipe=recipe, engine=engine, kind=kind,
                stamp=stamp, choices=[], installed_storage=item['path'], variant=artifact, quant=quant,
                settings=options, model=model_id, dependencies=dependencies)


def _reuse_plan(info):
    item, device = info['local'], info['device']
    recipe = info['recipe'].get('name', '')
    op = dict(local=True, reference=info['reference'], id=item['id'], version=item['version'],
              kind=item['kind'], stamp=info['stamp'], libraries=item['libraries'], model=info['model'],
              engine_reference=info['engine'], quant=info['quant'], artifact=info['variant'],
              device=device.uuid if device else '', recipe=recipe, settings=info['settings'],
              dependencies=info['dependencies'], sources=[], trust='', dependency_error='', bytes=0)
    lines = [op['reference'], 'Reuse      ' + item['label'] + ' · ' + item['version']]
    for dep in op['dependencies']:
        if dep.get('provider'):
            lines.append(f'Python     {dep["provider"]}/{dep["id"]} · reuse')
        else:
            lines.append('Engine     ' + dep['id'] + '@' + dep['version'])
    if device and item['kind'] == 'models':
        lines.append('Target     ' + ('CPU' if device.uuid == 'cpu' else f'GPU {device.index} · {device.label}'))
    if recipe:
        lines.extend(['Recipe     ' + recipe, 'Settings   ' + json.dumps(info['settings'], ensure_ascii=False)])
    if source := item.get('origin'):
        op['origin'] = source
        lines += ['', source['url'], 'Public     ' + source['reference'], source['note']]
    lines.extend(['', 'Reuse files · no download, ownership change or launch.'])
    op['review'] = '\n'.join(lines)
    op['fingerprint'] = digest(op)
    return op


def _reuse(operation):
    uuid = operation['device']
    device = (gpu.cpu() if uuid == 'cpu' else gpu.choose(gpu.read()[0], uuid)) if uuid else None
    recipe = dict(name=operation['recipe'], settings=operation['settings']) if operation['recipe'] else {}
    info = _existing(operation['reference'], device, recipe, operation['engine_reference'],
                     operation['quant'], operation['artifact'], '')
    require(_reuse_plan(info) == operation, 'The local installation changed. Review it again.')
    if recipe:
        model = catalog.discover(include_alternates=True)[operation['model']]
        presets.save(recipe['name'], model, device, operation['settings'])
        return f'Recipe saved · {recipe["name"]}'
    return f'Already available · {operation["reference"]}'


def inspect(reference, device=None, *, engine='', quant='', artifact='', storage='', package=''):
    """An explicit metadata request. No package writes, downloads of weights or execution."""
    recipe = {}
    if isinstance(reference, dict):
        recipe = reference
    elif reference.endswith('.toml') and not reference.startswith(('hf/', 'github/', 'shoo/')):
        from . import recipes
        recipe, _ = recipes.profile(recipes.parse(registry.read_limited(Path(reference).expanduser().absolute())),
                                    device or selection.default_device())
        presets.validate_name(recipe['name'])
    if recipe:
        require(not (engine or quant or artifact), 'Choose components in the recipe file.')
        reference = recipe['weights']
        engine, quant, artifact = (recipe.get(k, '') for k in ('engine', 'quant', 'artifact'))
    provider, key, version = parse(reference)
    require(not package or provider == 'github', 'Use --package only for a GitHub catalog.')
    if dependencies.PYTHON.fullmatch(reference):
        require(not (engine or quant or artifact or recipe or storage), 'Use a model for these options.')
        return dict(kind='runtime', reference=reference, choices=[], installed_storage='')
    if local_packages.definition(reference):
        return _existing(reference, device, recipe, engine, quant, artifact, storage, fallback=True)
    if provider in ('', 'shoo', 'hf'):
        files = downloads.catalog()
        source = files.get(key) if provider != 'hf' else next(
            (s for s in files.values() if s['provider'] == 'hf' and s['repo'] == key and s['version'] == version), None)
        if source and not (provider == 'hf' and (engine or recipe)):
            require(not version or version == source['version'], f'No such revision of {key}.')
            require(not (engine or quant or artifact or recipe), 'This is a file set. No launch adapter is configured.')
            data = packages.store.read()
            return dict(reference=reference, kind='files', manifest=source, choices=[], storage=storage,
                        installed_storage=packages._installed_storage(data, source['id']))
    commit = ''
    recipes, incoming = registry.load(), []
    builds, engine_commit = _engines(engine, recipes, incoming)
    if provider in ('github', 'hf'):
        manifest, commit = _remote(reference, builds, package)
        _import(manifest, f'{provider} {key}@{commit}', recipes, incoming)
        members = [manifest]
    else:
        members = _local(reference, alternatives=True)
        manifest = members[0]
    kind = manifest['kind']
    targets = [gpu.cpu()] if kind == 'mcp' else ([device] if device else selection.default_devices())
    device = targets[0]
    choices = []
    if kind == 'models':
        for variant in manifest['artifacts']:
            if artifact and variant['id'] != artifact:
                continue
            if quant and variant['quant'].casefold() != quant.casefold():
                continue
            keys = variant['engines']
            if not any(_accepts(engine, builds, k, v) for k, v in keys.items()):
                continue
            description = f'{variant["id"]}   {variant["quant"]}   {variant["files"][0]}'
            choices.append(dict(id=variant['id'], label=description))
        require(choices, 'No matching weights for this quantization, artifact and engine.')
    else:
        require(not (engine or quant or artifact or recipe or storage), 'Use a model package for weights and settings.')
        manifest, device = _compatible(targets, lambda target: _build(members, target))
    update = sources._review(incoming[-1]['source'], incoming)[0] if incoming else None
    current = packages._installed_storage(packages.store.read(), manifest['id'])
    return dict(reference=reference, device=device, manifest=manifest, kind=kind, choices=choices, update=update,
                catalog=recipes, targets=targets, engine_commit=engine_commit,
                recipe=recipe, builds=builds, engine=engine, storage=storage, installed_storage=current, commit=commit)


def _pick(info, artifact):
    choices = info['choices']
    allowed = [v['id'] for v in choices]
    if artifact:
        require(artifact in allowed, 'Unknown artifact selection.')
        return artifact
    manifest = info['manifest']
    default = manifest.get('defaults', {}).get(selection.target(info['device']), {}).get('artifact')
    if default in allowed:
        return default
    require(len(allowed) == 1, 'Select one variant with --artifact · ' + ', '.join(allowed))
    return allowed[0]


def _model(info, artifact, *, models=None, installed_only=False, saved=None):
    manifest, device = info['manifest'], info['device']
    recipes = info['catalog']
    desired = info['builds']
    official = info['engine'].startswith('shoo/') or (info['reference'].startswith('shoo/') and not desired)
    automatic = info['reference'].startswith('hf/') and not desired
    bundled = registry.bundled() if official or automatic else None
    candidates = []
    for model in selection.variants(manifest, recipes, artifact):
        binding = model.settings['package']
        key, version = binding['engine'], binding['engine_version']
        if not _accepts(info['engine'], desired, key, version):
            continue
        installed = models.get(model.id) if models is not None else None
        matching = installed and runtime._version(installed) == runtime._version(model)
        if official or (automatic and not matching):
            expected = registry.LOCAL.get(key) or bundled.versions.get((key, version))
            if not expected or digest(expected) != binding['engine_digest']:
                continue
        if matching:
            candidates.append(installed)
        elif not installed_only:
            candidates.append(model)
    return selection.choose(candidates, device, saved=saved)


def _review(operation):
    kind = 'Build' if operation['kind'] == 'engines' else 'Package'
    lines = [f'Source     {operation["reference"]}', f'{kind:<11}{operation["id"]}@{operation["version"]}']
    if operation['commit']:
        lines.append('Revision   ' + operation['commit'])
    if operation['engine_reference']:
        lines.append('Engine     ' + operation['engine_reference'])
    if operation['engine_commit']:
        lines.append('Revision   ' + operation['engine_commit'])
    if operation['kind'] != 'mcp':
        lines.append('Target     ' + operation['device_label'])
    if operation.get('storage'):
        lines.append('Storage    ' + operation['storage'])
    if operation['recipe']:
        lines.append('Recipe     ' + operation['recipe'])
        lines.append('Settings   ' + json.dumps(operation['settings'], ensure_ascii=False))
    if operation['artifact']:
        lines.append('Weights    ' + operation['artifact'])
    for dep in operation['dependencies']:
        action = 'Reuse' if dep['reused'] else 'Install'
        prefix = dep['provider'] + '/' if dep.get('provider') else ''
        lines.append(f'{action:<11}{prefix}{dep["id"]}@{dep["version"]}')
    if operation.get('inferred'):
        lines.append('Detected from file metadata · compatibility unverified.')
    if update := operation.get('_update'):
        lines.extend(update['conflicts'])
    lines.extend(['', f'Download   {operation["bytes"] / 2**20:.1f} MiB'])
    lines.extend(step['url'] for step in operation['sources'])
    if operation['trust']:
        code = ', '.join(f'{key}@{v}' for key, v in operation['code'].items())
        lines += ['', f'Trust this code version   {code}', operation['permissions']]
    return '\n'.join(lines)


def plan(info, artifact='', *, storage=''):
    """Build the same installation graph used by local packages, without importing it."""
    if info['kind'] == 'files':
        require(not artifact, 'Choose a complete file set.')
        return downloads.plan(info['manifest'], info['reference'], storage or info['storage'])
    if info['kind'] == 'runtime':
        return dependencies.plan(info['reference'])
    if info.get('local'):
        require(not storage and (not artifact or artifact == info['variant']), 'Local components are fixed.')
        return _reuse_plan(info)
    manifest, device = info['manifest'], info['device']
    recipe = info['recipe']
    variant, build = None, manifest
    binding, options, model_id = {}, {}, ''
    if info['kind'] == 'models':
        chosen = _pick(info, artifact)
        model, device = _compatible(info['targets'], lambda d: _model(info | {'device': d}, chosen))
        model_id, binding = model.id, runtime._version(model)
        variant = next(v for v in manifest['artifacts'] if v['id'] == chosen)
        build = registry.build(info['catalog'], binding['engine'], binding['engine_version'])
        if recipe:
            options = selection.defaults(model, device) | recipe.get('settings', {})
            selection.check(model, device, options)
    else:
        require(not artifact, 'Choose an artifact only for a model.')
    op = packages._plan(packages.store.read(), manifest, variant, build, storage or info['storage'], device)
    label = 'CPU' if device.uuid == 'cpu' else f'GPU {device.index} · {device.label}'
    op.update(reference=info['reference'], engine_reference=info['engine'], commit=info['commit'],
              engine_commit=info['engine_commit'],
              device=device.uuid, device_label=label,
              recipe=recipe.get('name', ''), settings=options, model=model_id, binding=binding,
              inferred=manifest['id'].startswith('hf-') and info['reference'].startswith('hf/'),
              _update=info['update'], package_fingerprint=op.pop('fingerprint'))
    op['review'] = _review(op)
    op['fingerprint'] = digest(op)
    return op


def install(operation, *, expected):
    """Consent covers the exact metadata, package graph, disk, device and recipe."""
    require(expected and expected == operation['fingerprint'] == digest(
        {k: v for k, v in operation.items() if k != 'fingerprint'}), 'Plan changed. Review it again.')
    require(not operation['dependency_error'], operation['dependency_error'])
    if operation['kind'] == 'files':
        path = downloads.install(operation)
        return f'Files verified · {path}'
    name = operation['recipe']
    if name:
        presets.validate_name(name)
    if operation['kind'] == 'runtime':
        binding = dependencies.prepare(operation['python'])
        return f'Available · {binding["provider"]}/{binding["id"]} · {binding["version"]}'
    if operation.get('local'):
        return _reuse(operation)
    if update := operation['_update']:
        sources.apply(update, expected=update['id'])
    packages.install(operation['id'], operation['trust'], version=operation['version'],
                     engine=operation['engine'], artifact=operation['artifact'], storage=operation.get('storage', ''),
                     expected=operation['package_fingerprint'], device=operation['device'])
    if name:
        device = gpu.cpu() if operation['device'] == 'cpu' else gpu.choose(gpu.read()[0], operation['device'])
        model = selection.resolve(operation['model'], device, installed_only=True)
        require(runtime._version(model) == operation['binding'], 'Installed components changed. Review the recipe.')
        presets.save(name, model, device, operation['settings'])
        return f'Recipe saved · {name}'
    return f'Installed · {operation["id"]}@{operation["version"]}'


def add_cli(commands):
    cli = commands.add_parser('install', help='Install a package reference or a recipe.toml file')
    cli.add_argument('reference', help='shoo/ID, local/ID, hf/OWNER/MODEL, github/OWNER/REPO, ID or recipe.toml')
    cli.add_argument('--device', help='CPU, GPU index or GPU UUID')
    cli.add_argument('--artifact', default='', help='Exact artifact ID')
    cli.add_argument('--quant', default='', help='Quantization such as Q4_K_M')
    cli.add_argument('--engine', default='', help='Compatible engine reference')
    cli.add_argument('--package', default='', help='Select one package from a GitHub catalog')
    cli.add_argument('--storage', default='', help='Existing directory for model weights')
    action = cli.add_mutually_exclusive_group()
    action.add_argument('--dry-run', action='store_true', help='Show the plan as JSON without installing')
    action.add_argument('--confirm', default='', metavar='SHA256', help='Approve exactly the reviewed installation plan')


def _prompt(message):
    try:
        return input(message).strip()
    except EOFError:
        return ''


def run_cli(args):
    from .cli import output

    device = None
    if args.device:
        device = gpu.cpu() if args.device.lower() == 'cpu' else gpu.choose(gpu.read()[0], args.device)
    info = inspect(args.reference, device, engine=args.engine, quant=args.quant, artifact=args.artifact,
                   package=args.package, storage=args.storage)
    artifact = args.artifact
    interactive = sys.stdin.isatty() and sys.stdout.isatty() and not args.dry_run and not args.confirm
    if interactive and len(info['choices']) > 1:
        for i, choice in enumerate(info['choices'], 1):
            print(f'{i:3}   {choice["label"]}')
        answer = _prompt('Weights number (Enter to cancel)  ')
        if not answer:
            return 0
        require(answer.isdecimal() and 1 <= int(answer) <= len(info['choices']), 'Invalid selection.')
        artifact = info['choices'][int(answer) - 1]['id']
    operation = plan(info, artifact)
    if args.dry_run or not (args.confirm or interactive):
        output({k: v for k, v in operation.items() if not k.startswith('_')})
        if not args.dry_run:
            print('Preview only. Review and supply --confirm FINGERPRINT to install.', file=sys.stderr)
        return 0
    expected = args.confirm
    if interactive and operation.get('local') and not operation['recipe']:
        print(operation['review'])
        return 0
    if interactive:
        require(not operation['dependency_error'], operation['dependency_error'])
        print(operation['review'])
        print('Plan SHA-256   ' + operation['fingerprint'])
        prompt = 'Trust and install' if operation['trust'] else 'Save recipe' if operation.get('local') else 'Install'
        if operation['kind'] == 'files':
            prompt = 'Download files'
        if _prompt(prompt + ' [y/N]  ').lower() not in ('y', 'yes'):
            return 0
        expected = operation['fingerprint']
    print(install(operation, expected=expected))
    return 0
