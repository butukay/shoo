"""Install declarative packages and expose only activated builds to the adapters."""

from contextlib import contextmanager
from pathlib import Path

import platform
import shutil
import json
import os

from . import registry_sandbox, weight_recipes, accelerators, downloads, registry, catalog, ShooError
from .registry import digest, require, token, FILE, SHA256
from . import dependencies as providers
from . import registry_store as store

LARGE_CT2 = registry.WHISPER_V3_FILES


def _recipes():
    recipes = registry.load()
    validate_profiles(recipes)
    return recipes


def validate_profiles(recipes):
    from . import model_settings, gpu

    placeholder = store.DATA / 'not-installed'
    for recipe in recipes.values():
        for variant in recipe.get('artifacts', []):
            for engine, version in variant['engines'].items():
                build = registry.build(recipes, engine, version)
                candidate = _model(recipe, variant, build, placeholder, placeholder, preview=True)
                cpu = build['requirements']['device'] == 'cpu'
                schema = model_settings.fields(candidate, gpu.cpu() if cpu else None)
                for profile in candidate.settings['package']['profiles']:
                    model_settings.validate(schema, profile['options'])


def _receipt(data, name):
    return data['records'][data['active'][name]]


def _build(data, key, version):
    generation = data['builds'].get(key, {}).get(version)
    if generation:
        recipe = data['records'][generation]['recipe']
        require(recipe['kind'] == 'engines' and (recipe['id'], recipe['version']) == (key, version),
                f'Invalid build binding for {key} {version}.')
    return generation


def _installed(data, recipe):
    if recipe['kind'] == 'engines':
        return _build(data, recipe['id'], recipe['version'])
    return data['active'].get(recipe['id'])


def _candidate(data, recipe):
    current = _installed(data, recipe)
    if current or recipe['kind'] != 'engines':
        return current
    # A legacy rollback snapshot may already carry the exact requested build.
    # Only an explicit install can activate it, after verifying the stored files.
    for snapshot in data['previous'].values():
        generation = snapshot.get(recipe['id'])
        if generation and data['records'][generation]['recipe'] == recipe:
            return generation
    return None


def _resolve(recipes, name, artifact, engine, version=''):
    require(name in recipes, f'Package {name} not found.')
    recipe = recipes[name]
    if version and version != recipe['version']:
        require(recipe['kind'] == 'engines', f'{name}@{version} is not available.')
        recipe = registry.build(recipes, name, version)
    if recipe['kind'] != 'models':
        require(not artifact and not engine, 'Only model packages accept --artifact and --engine.')
        return recipe, None, recipe
    selection = next((row for row in recipe['artifacts'] if not artifact or row['id'] == artifact), None)
    require(selection, f'Unknown artifact {artifact}.')
    engine = engine or next(iter(selection['engines']))
    require(engine in selection['engines'], f'Artifact {selection["id"]} has no build for {engine}.')
    return recipe, selection, registry.build(recipes, engine, selection['engines'][engine])


def _dependency_error(settings):
    if not settings.get('root'):
        return 'Set the runtime root in [whisper].'
    root = catalog.path(settings['root'])
    python = root / '.venv/bin/python'
    if not python.is_file() or not os.access(python, os.X_OK):
        return 'Missing Python environment in [whisper].'
    if not any((root / '.venv/lib').glob('python*/site-packages/faster_whisper/__init__.py')):
        return 'Install faster-whisper in the [whisper] environment.'
    return ''


def _graph(recipe, build):
    if recipe['kind'] == 'models' and build['kind'] == 'engines':
        return [build, recipe]
    return [recipe]


def volumes():
    return store.volumes()


def _installed_storage(data, name):
    if name in data['active']:
        return _receipt(data, name).get('storage', str(store.DATA))
    return ''


def _plan(data, recipe, selection, build, storage='', device=None):
    name = recipe['id']
    require(not storage or selection, 'Only model weights support --storage.')
    installed_storage = _installed_storage(data, name)
    disk = None
    if selection:
        storage, disk = store.destination(storage or installed_storage)
        if installed_storage:
            require(installed_storage == storage, f'Use shoo package move {name} to relocate the installed package.')
            store.base_for(_receipt(data, name))
    requires = build['requirements']
    local = build['kind'] == 'local'
    graph = _graph(recipe, build)
    sources = []
    code = {}
    program_locations = {}
    for item in graph:
        key = item['id']
        if key in data['active'] and item['kind'] != 'models':
            active = _receipt(data, key)
            if active.get('storage'):
                store.base_for(active)
                program_locations[key] = [active['storage'], active['storage_id']]
        previous = data['records'].get(_candidate(data, item), {})
        require(key not in data['active'] or _receipt(data, key)['recipe']['kind'] == item['kind'],
                'Use a new ID when changing the package type.')
        unchanged = previous.get('recipe') == item
        if item['kind'] == 'engines' and previous:
            require(unchanged, f"{key} {item['version']} already has a different manifest. Publish a new version.")
        if item['kind'] != 'models' and (not unchanged or previous.get('consent') != digest(item)):
            code[item['id']] = item['version']
        if not unchanged or (item['kind'] == 'models' and selection['id'] not in previous['artifacts']):
            sources.extend(step for step in item['fetch']
                           if item['kind'] != 'models' or step['name'] in selection['files'])
    approval = [graph, selection, disk] if disk else [graph, selection]
    python = None
    if requirements := build.get('dependencies'):
        python = providers.resolve(requirements[0])
        previous = data['records'].get(_candidate(data, build), {})
        pinned = dict(python, reused=True)
        if previous.get('python') != pinned:
            code[build['id']] = build['version']
        if not python['reused']:
            sources.extend(python['spec']['fetch'])
            code[python['id']] = python['version']
        approval.append(pinned)
    if program_locations:
        approval.append(program_locations)
    assembly = None
    if local and build['id'] in accelerators.LOCAL:
        assembly = accelerators.plan(build['id'])
        approval.append(assembly)
        if not assembly['reused']:
            sources.extend(assembly['sources'])
            code[build['id']] = assembly['version']
    fingerprint = digest(approval)
    gpu = 'selected NVIDIA GPU only' if requires['device'] == 'cuda' else 'no GPU'
    access = 'stdio' if build['kind'] == 'mcp' else 'local API'
    permissions = f'bubblewrap · {access} · {gpu} · read-only files · no external network or keys · 24 h'
    dependency_error = ''
    if assembly:
        dependency_error = assembly['error']
    elif local:
        dependency_error = _dependency_error(catalog.config().get('whisper', {}))
        permissions = 'CTranslate2 data only · the Shoo speech worker uses the [whisper] environment.'
        if dependency_error:
            permissions += ' ' + dependency_error
    dependencies = []
    if selection:
        reused = not dependency_error if local else build['id'] not in code
        dependencies.append(dict(id=build['id'], version=build['version'], reused=reused))
    if python:
        dependencies.append(providers.summary(python))
    operation = dict(id=name, version=recipe['version'], kind=recipe['kind'], label=recipe['label'],
                storage=storage, installed_storage=installed_storage, disk=disk,
                installed=_receipt(data, name)['recipe']['version'] if name in data['active'] else '',
                previous=name in data['previous'], packages=[item['id'] for item in graph],
                dependencies=dependencies, defaults=recipe.get('defaults', {}),
                artifacts=[item['id'] for item in recipe.get('artifacts', [])],
                engines=list(selection['engines']) if selection else [],
                artifact=selection['id'] if selection else '', engine=build['id'] if selection else '',
                fingerprint=fingerprint, trust=fingerprint if code else '', code=code, requirements=requires,
                permissions=permissions, dependency_error=dependency_error, data_only=local,
                sources=sources, bytes=sum(step['size'] for step in sources), **({'python': python} if python else {}))
    if assembly:
        operation.update(assembly=assembly, data_only=False)
        dependencies[0]['reused'] = assembly['reused']
    if build['id'] == registry.WHISPER and device is not None:
        from . import speech_store
        return speech_store.extend(operation, device)
    return operation


def plan(name, *, artifact='', engine='', storage='', version='', device=None):
    if source := downloads.catalog().get(name):
        require(not (artifact or engine) and (not version or version == source['version']),
                'Choose the exact file set without an engine or artifact.')
        return downloads.plan(source, 'shoo/' + name, storage)
    return _plan(store.read(), *_resolve(_recipes(), name, artifact, engine, version), storage, device)


def items():
    data = store.read()
    recipes = _recipes()
    files = downloads.catalog()
    require(not files.keys() & recipes.keys(), 'File set conflicts with a package ID.')
    rows = []
    for key in dict.fromkeys([*recipes, *files, *data['active']]):
        installed = _receipt(data, key)['recipe'] if key in data['active'] else {}
        if key in files or installed.get('kind') == 'files':
            rows.append(downloads.offer(files.get(key) or installed, data))
            continue
        recipe = recipes.get(key)
        if recipe:
            try:
                row = _plan(data, *_resolve(recipes, key, '', ''))
                row['origin'] = downloads.origin(installed or recipe)
                rows.append(row)
                continue
            except (ShooError, OSError) as exc:
                error = str(exc)
        else:
            error = 'Manifest unavailable. Import the original manifest to update or reinstall this package.'
        # A missing or conflicting recipe must not hide installed models or unrelated tools.
        item = installed or recipe
        rows.append(dict(id=key, kind=item['kind'], label=item['label'], version=recipe['version'] if recipe else 'no manifest',
                         installed=installed.get('version', ''), previous=key in data['previous'], trust='', bytes=0,
                         storage=_installed_storage(data, key) if item['kind'] == 'models' else '',
                         installed_storage=_installed_storage(data, key),
                         permissions='', sources=[], dependencies=[], defaults=item.get('defaults', {}),
                         artifacts=[], engines=[], dependency_error=error))
    return rows


def _variants(data):
    for name in data['active']:
        receipt = _receipt(data, name)
        recipe = receipt['recipe']
        if recipe['kind'] == 'files':
            # Only the existing speech adapter can consume this exact opaque file layout.
            if (name == 'whisper-large-ct2' and recipe['provider'] == 'hf'
                    and recipe['repo'] == 'Systran/faster-whisper-large-v3' and set(receipt['files']) == LARGE_CT2):
                variant = dict(id='ct2', files=sorted(LARGE_CT2), quant='FP16')
                yield (dict(recipe, identity=recipe['repo'], revision=recipe['version']), variant,
                       [registry.LOCAL[registry.WHISPER]])
            continue
        for variant in recipe.get('artifacts', []):
            if variant['id'] not in receipt['artifacts']:
                continue
            builds = []
            for key, version in variant['engines'].items():
                if key in registry.LOCAL:
                    builds.append(registry.LOCAL[key])
                elif generation := _build(data, key, version):
                    builds.append(data['records'][generation]['recipe'])
            yield recipe, variant, builds


def _check_dependents(data):
    for recipe, variant, builds in _variants(data):
        require(builds, f"This would leave {recipe['id']} / {variant['id']} without a compatible engine.")


def _rollback_set(data, name):
    previous = {name: data['active'][name]}
    for recipe, _, builds in _variants(data):
        if recipe['id'] == name and builds and builds[0]['kind'] != 'local':
            key = builds[0]['id']
            previous[key] = _installed(data, builds[0])
    return previous


def _switch(data, generations, kind):
    """Resolve the candidate index before publishing it under the runtime lock."""
    changed = set()
    repaired = set()
    for key, generation in generations.items():
        recipe = data['records'][generation]['recipe']
        require(key == recipe['id'], f'Invalid receipt for {key}.')
        current = _installed(data, recipe)
        if recipe['kind'] == 'engines':
            version = recipe['version']
            if current and current != generation:
                require(data['records'][current]['recipe'] == recipe,
                        f'{key} {version} is already bound to another manifest.')
                repaired.add((key, version))
            data['builds'].setdefault(key, {})[version] = generation
        elif current and current != generation:
            changed.add(key)
        # The default alias is only for direct package management and legacy readers.
        # A model always resolves the version pinned in its own installed recipe.
        data['active'][key] = generation
    _check_dependents(data)
    return _activation(kind, changed, repaired)


@contextmanager
def _activation(kind, changed, repaired=()):
    """Serialize activation with start. Downloads never hold a runtime lock."""
    if not changed and not repaired:
        yield
        return
    from . import mcp, runtime

    with runtime.locked('mcp' if kind == 'mcp' else 'models'):
        if kind == 'mcp':
            units = [f'shoo-mcp-{name}.service' for name in changed]
            states = mcp._unit_states(units)
            for unit in units:
                require(states.get(unit, {}).get('ActiveState') in ('inactive', 'failed'),
                        f'{unit} is running or its state is unknown.')
        else:
            # A worker started before a weight import can still use the same files.
            previous_models = set()
            if kind == 'files':
                data = store.read()
                for key in changed & data['active'].keys():
                    recipe = _receipt(data, key)['recipe']
                    if launch := recipe.get('recipe'):
                        previous_models.add(launch['model'])
                    elif key == 'whisper-large-ct2':
                        previous_models.add('whisper/large-v3')
            for instance in runtime.instances():
                package = instance.get('package') or {}
                matches = any(package.get('engine') == key and package.get('engine_version', version) == version
                              for key, version in repaired)
                if not package and instance.get('model') in previous_models:
                    matches = True
                if matches or changed.intersection({package.get('id'), package.get('engine')}):
                    require(instance['state'] in ('inactive', 'failed'),
                            f"Stop {instance['unit']} first.")
        yield


def install(name, trust='', *, artifact='', engine='', expected='', check=None, storage='', version='', device=None):
    if name in downloads.catalog():
        operation = plan(name, artifact=artifact, engine=engine, storage=storage, version=version)
        require(expected == operation['fingerprint'], 'Review and confirm this exact download plan.')
        downloads.install(operation)
        return operation
    with store.locked(check) as data:
        recipe, selected, build = _resolve(_recipes(), name, artifact, engine, version)
        operation = _plan(data, recipe, selected, build, storage, device)
        require(not expected or expected == operation['fingerprint'],
                'The package manifest or disk changed after approval. Review the plan again.')
        require(not operation['trust'] or trust == operation['trust'],
                f"Third-party code {operation['code']} · {operation['permissions']}. "
                f"Review the package plan and approve with --trust {operation['trust']}")
        require(not operation['dependency_error'], operation['dependency_error'])
        if operation.get('assembly'):
            accelerators.prepare(operation['assembly'], check)
        elif operation.get('speech'):
            from . import speech_store
            speech_store.prepare(operation, trust, locked=True, check=check)
        elif not operation['data_only']:
            require(platform.system() == 'Linux' and platform.machine() == build['requirements']['arch'],
                    f"This build requires Linux on {build['requirements']['arch']}.")
            registry_sandbox.probe()
        pinned = providers.prepare(operation['python'], locked=True, check=check) if operation.get('python') else None
        prepared = {}
        selected_builds = {}
        snapshots = {}
        committing = False
        try:
            for item in _graph(recipe, build):
                key = item['id']
                current = _candidate(data, item)
                old = data['records'].get(current, {})
                alias = data['active'].get(key)
                artifacts = {selected['id']} if item['kind'] == 'models' else set()
                if old.get('recipe') == item:
                    artifacts.update(old['artifacts'])
                valid = current and store.verify(current, old, check)
                consent = digest(item) if item['kind'] != 'models' else ''
                binding = pinned if item.get('dependencies') else None
                if (valid and old.get('python') == binding and old['recipe'] == item and artifacts == set(old['artifacts'])
                        and old.get('consent') == consent):
                    if not _installed(data, item) or (key == name and alias != current):
                        snapshots[key] = _rollback_set(data, key)
                        selected_builds[key] = current
                    continue
                if alias and (alias != current or valid):
                    snapshots[key] = _rollback_set(data, key)
                location = {}
                if item['kind'] == 'models' and operation['disk']:
                    location = store.location(operation['storage'], operation['disk'])
                    if old:
                        require(location['storage_id'] == old.get('storage_id'), 'The weight storage changed.')
                elif item['kind'] != 'models' and alias:
                    # An upgrade or a new pinned build follows this engine's own disk.
                    active = _receipt(data, key)
                    if active.get('storage'):
                        location = {field: active[field] for field in ('storage', 'storage_id')}
                if location:
                    generation, files = store.stage(item, artifacts, check, location=location)
                else:
                    generation, files = store.stage(item, artifacts, check)
                prepared[key] = generation
                data['records'][generation] = dict(recipe=item, files=files, artifacts=sorted(artifacts),
                                                   consent=consent, **location)
                if binding:
                    data['records'][generation]['python'] = binding
            with _switch(data, prepared | selected_builds, recipe['kind']):
                data['previous'].update(snapshots)
                if check:
                    check()
                committing = True
                store.save(data)
        finally:
            if not committing:
                for generation in prepared.values():
                    shutil.rmtree(store.root(generation, data['records'][generation]))
        return operation


def _move_plan(data, name, storage):
    installed = _installed_storage(data, name)
    require(installed, f'No managed installation of {name} found.')
    kind = _receipt(data, name)['recipe']['kind']
    destination, disk = store.destination(storage)
    require(installed != destination, 'This package is already in the selected directory.')
    files = {}
    generations = []
    for key, entry in data['records'].items():
        if entry['recipe']['id'] != name:
            continue
        require(entry['recipe']['kind'] == kind, f'Conflicting package type for {name}.')
        directory = store.root(key, entry)
        generations.append(key)
        if kind in ('models', 'files'):
            for step in entry['recipe']['fetch']:
                if step['name'] in entry['files']:
                    files[step['sha256']] = step['size']
        else:
            require(entry.get('consent') == digest(entry['recipe']), f'Unapproved code in {name}.')
            for _, info in store.program_files(directory, entry):
                files[key, info.st_dev, info.st_ino] = info.st_size
    fingerprint = digest([name, data['active'][name], installed, destination, disk, generations])
    return dict(id=name, kind=kind, label=_receipt(data, name)['recipe']['label'], storage=destination,
                installed_storage=installed, disk=disk, generations=generations, bytes=sum(files.values()),
                fingerprint=fingerprint)


def move_plan(name, storage):
    return _move_plan(store.read(), name, storage)


def move(name, storage, *, expected=''):
    """Copy locally, verify, then atomically move all managed versions and their rollback bindings."""
    with store.locked() as data:
        operation = _move_plan(data, name, storage)
        require(not expected or expected == operation['fingerprint'], 'The move plan changed. Review it again.')
        kind = operation['kind']
        with _activation(kind, {name}):
            location = store.location(operation['storage'], operation['disk'])
        original = {key: data['records'][key] for key in operation['generations']}
        prepared = {}
        committing = False
        try:
            for key, entry in original.items():
                source = store.root(key, entry)
                require(store.verify(key, entry), f'File verification failed for {name}.')
                receipt = {k: v for k, v in entry.items() if k not in ('storage', 'storage_id')} | location
                if kind in ('models', 'files'):
                    generation, files = store.stage(entry['recipe'], entry['artifacts'], location=location, source=source)
                else:
                    generation = store.copy_program(source, receipt)
                prepared[key] = generation
                data['records'][generation] = receipt
                if kind in ('models', 'files'):
                    require(files == entry['files'], f'Weight files changed during transfer of {name}.')
                del data['records'][key]
            with _activation(kind, {name}):
                data['active'][name] = prepared[data['active'][name]]
                if kind == 'engines':
                    versions = data['builds'][name]
                    data['builds'][name] = {version: prepared[key] for version, key in versions.items()}
                for snapshot in data['previous'].values():
                    if name in snapshot:
                        snapshot[name] = prepared[snapshot[name]]
                store.base_for(location)
                committing = True
                store.save(data)
        finally:
            if not committing:
                for generation in prepared.values():
                    store.discard(generation, data['records'][generation], prune=True)
        for key, entry in original.items():
            store.discard(key, entry, prune=True)
        return operation


def rollback(name):
    with store.locked() as data:
        require(name in data['previous'], f'No previous version of {name} is available.')
        previous = data['previous'][name]
        reverse = _rollback_set(data, name)
        kind = _receipt(data, name)['recipe']['kind']
        with _switch(data, previous, kind):
            _verify(data, name, all_versions=False)
            data['previous'][name] = reverse
            store.save(data)


def remove(name):
    with store.locked() as data:
        require(name in data['active'], f'No managed installation of {name} found.')
        with _activation(_receipt(data, name)['recipe']['kind'], {name}):
            del data['active'][name]
            data['builds'].pop(name, None)
            _check_dependents(data)
            data['previous'] = {key: old for key, old in data['previous'].items() if name not in old}
            removed = {key: value for key, value in data['records'].items() if value['recipe']['id'] == name}
            for generation in removed:
                store.root(generation, removed[generation])
                del data['records'][generation]
            store.save(data)
        for generation, receipt in removed.items():
            store.discard(generation, receipt)


def verify(name):
    _verify(store.read(), name)


def _verify(data, name, *, all_versions=True):
    require(name in data['active'], f'No managed installation of {name} found.')
    generations = {data['active'][name]}
    if all_versions:
        generations.update(data['builds'].get(name, {}).values())
    for recipe, _, builds in _variants(data):
        if recipe['id'] == name:
            require(builds, f'{name} has no compatible engine.')
            generations.update(_installed(data, build) for build in builds if build['kind'] != 'local')
    for generation in generations:
        entry = data['records'][generation]
        recipe = entry['recipe']
        if recipe.get('dependencies'):
            require(entry.get('python'), 'Missing Python binding.')
            providers.validate(entry['python'])
        trusted = recipe['kind'] in ('models', 'files') or entry.get('consent') == digest(recipe)
        require(trusted and store.verify(generation, entry),
                f"File verification failed. Reinstall {recipe['id']} {recipe['version']}.")


def _model(recipe, variant, build, directory, binaries, *, preview=False):
    files = {step['name']: step['sha256'] for step in recipe['fetch'] if step['name'] in variant['files']}
    name, artifact, engine = recipe['id'], variant['id'], build['id']
    profiles = [profile for profile in recipe.get('profiles', [])
                if profile.get('artifact', artifact) == artifact and profile.get('engine', engine) == engine]
    info = dict(id=name, version=recipe['version'], identity=recipe['identity'], revision=recipe['revision'],
                label=recipe['label'], defaults=recipe.get('defaults', {}),
                artifact=artifact, files=variant['files'], digest=next(iter(files.values())) if len(files) == 1 else digest(files),
                engine=engine, engine_version=build['version'], engine_digest=digest(build),
                profiles=profiles, requirements=build['requirements'])
    if preview:
        info['preview'] = True
    if engine in accelerators.LOCAL:
        return accelerators.model(recipe, variant, info, directory)
    if build['kind'] == 'local':
        info['data_only'] = True
        options = dict(catalog.config().get('whisper', {}), package=info)
        model_id = 'whisper/large-v3' if name == 'whisper-large-ct2' else f'pkg/{name}/{artifact}/{engine}'
        return catalog.Model(model_id, recipe['label'], build['adapter'],
                             directory, options, ('Speech',), quant=('CTranslate2', variant['quant']))
    options = dict(binary=str(binaries / build['entry']), package=info)
    if 'projector' in variant:
        options['mmproj'] = str(directory / variant['projector'])
    label = f"{recipe['label']} · {variant['quant']} · {build['requirements']['device'].upper()}"
    tags = ('LLM', 'Vision') if 'projector' in variant else ('LLM',)
    return catalog.Model(f'pkg/{name}/{artifact}/{engine}', label, build['adapter'],
                         directory / variant['files'][0], options, tags, quant=('GGUF', variant['quant']))


def preview(name, *, artifact='', engine=''):
    recipe, selected, build = _resolve(_recipes(), name, artifact, engine)
    require(selected, 'Select a model to preview.')
    placeholder = store.DATA / 'not-installed'
    return _model(recipe, selected, build, placeholder, placeholder, preview=True)


def _weights(data, key):
    return store.root(data['active'][key], _receipt(data, key))


def models():
    data = store.read()
    result = {}
    for key in data['active']:
        recipe = _receipt(data, key)['recipe']
        if recipe['kind'] == 'files' and 'recipe' in recipe:
            try:
                model = weight_recipes.build(recipe, _weights(data, key), catalog.config())
                result[model.id] = model
            except (OSError, KeyError, ValueError, ShooError):
                # Missing local adapters must not disable unrelated recipes.
                continue
    for recipe, variant, builds in _variants(data):
        if recipe['kind'] == 'files' and _dependency_error(catalog.config().get('whisper', {})):
            continue
        try:
            folder = _weights(data, recipe['id'])
        except (ShooError, OSError):
            # A disconnected weight disk must not hide unrelated installed models.
            continue
        for build in builds:
            binaries = None
            if build['kind'] != 'local':
                generation = _installed(data, build)
                try:
                    binaries = store.root(generation, data['records'][generation])
                except (ShooError, OSError):
                    continue
            model = _model(recipe, variant, build, folder, binaries)
            result[model.id] = model
    return result


def check_data(model):
    """Revalidate the selected weights and configured adapter before a launch."""
    info = model.settings['package']
    data = store.read()
    key = info['id']
    if model.engine in accelerators.ADAPTERS:
        verify(key)
        return accelerators.check_data(model, _weights(data, key), _receipt(data, key)['recipe'])
    if info.get('snapshot'):
        require(key in data['active'], 'Weight package is no longer installed.')
        recipe = _receipt(data, key)['recipe']
        require(recipe['kind'] == 'files' and 'recipe' in recipe, 'The launch receipt changed.')
        _verify(data, key)
        weight_recipes.check(model, recipe, _weights(data, key))
        return
    require(model.engine == 'Whisper' and info['engine'] == registry.WHISPER and key in data['active']
            and model.source == _weights(data, key), 'Whisper changed. Refresh the model catalog.')
    error = _dependency_error(model.settings)
    require(not error, error)
    receipt = _receipt(data, key)
    recipe = receipt['recipe']
    expected = LARGE_CT2 if recipe['kind'] == 'files' else set(recipe['artifacts'][0]['files'])
    require(expected in (registry.WHISPER_FILES, LARGE_CT2) and {path.name for path in model.source.iterdir()} == expected
            and set(receipt['files']) == expected and set(info['files']) == expected,
            'The Whisper directory has missing or unexpected files.')
    verify(key)


def _mount(data, key, target, files=None, *, generation=None):
    generation = generation or data['active'][key]
    entry = data['records'][generation]
    if entry['recipe']['kind'] != 'models':
        require(entry['consent'] == digest(entry['recipe']), f'This version of {key} has not been approved.')
    directory = store.root(generation, entry)
    mounts, checks = {}, {}
    for name in files or entry['files']:
        token(name, FILE)
        expected = entry['files'][name]
        token(expected, SHA256)
        source = directory / name
        require(source.is_file() and not source.is_symlink(), f'{key} is missing {name}.')
        mounts[source] = f'{target}/{name}'
        checks[mounts[source]] = expected
    return mounts, checks


def sandbox(model, args, env, cwd, device, *, extra_devices=()):
    data = store.read()
    metadata = model.settings['package']
    key, engine = metadata['id'], metadata['engine']
    generation = _build(data, engine, metadata['engine_version'])
    require(key in data['active'] and generation
            and model.binary.parent == store.root(generation, data['records'][generation])
            and metadata['engine_digest'] == digest(data['records'][generation]['recipe'])
            and model.source.parent == _weights(data, key), 'Package versions changed. Refresh the catalog.')
    recipe = _receipt(data, key)['recipe']
    variant = next(item for item in recipe['artifacts'] if item['id'] == metadata['artifact'])
    weights, checks = _mount(data, key, '/weights', variant['files'])
    binaries, libraries = _mount(data, engine, '/runtime', generation=generation)
    mounts = weights | binaries
    mapping = {str(path): local for path, local in mounts.items()}
    require(args[0] in mapping and str(model.source) in mapping, 'Invalid package launch plan.')
    variables = {key: env[key] for key in ('LLAMA_ARG_BATCH', 'SPEC_TREE_N', 'SPEC_TREE_GROW')
                 if key in env and model.engine == 'Glimmer'}
    variables.update(LD_LIBRARY_PATH='/runtime', HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    providers.sandbox(data['records'][generation], mounts, variables)
    port = int(args[args.index('--port') + 1])
    return registry_sandbox.wrap([mapping.get(arg, arg) for arg in args], variables, '/runtime', port=port,
                                 mounts=mounts, device=device, extra_devices=extra_devices, checks=checks | libraries)


def servers():
    from .mcp import MCPServer

    data = store.read()
    result = {}
    for key in data['active']:
        recipe = _receipt(data, key)['recipe']
        if recipe['kind'] != 'mcp':
            continue
        unavailable = ''
        try:
            mounts, checks = _mount(data, key, '/runtime')
            args = ['/runtime/' + recipe['entry'], *recipe.get('args', [])]
            variables = {'LD_LIBRARY_PATH': '/runtime'}
            providers.sandbox(_receipt(data, key), mounts, variables, full=False)
            command, env, cwd = registry_sandbox.wrap(args, variables, '/tmp',
                                                      port=None, mounts=mounts, checks=checks)
        except (ShooError, OSError) as exc:
            unavailable = str(exc)
            command, env, cwd = ['/usr/bin/false'], {}, Path('/')
        result[key] = MCPServer(key, tuple(command), cwd, env=env, transport='stdio',
                                description=recipe['label'], autostart=False, unavailable=unavailable)
    return result


def add_cli(commands):
    cli = commands.add_parser('package', help='Browse, install, and manage packages')
    sub = cli.add_subparsers(dest='operation', required=True)
    for action in ('list', 'sources', 'validate', 'plan', 'install', 'update', 'move', 'verify', 'rollback', 'remove'):
        cmd = sub.add_parser(action)
        if action == 'sources':
            cmd.add_argument('name', nargs='?', default='')
            cmd.add_argument('--json', action='store_true')
            continue
        if action in ('list', 'validate'):
            if action == 'list':
                cmd.add_argument('--json', action='store_true')
                cmd.add_argument('--local', action='store_true', help='Show existing local packages and shared builds')
            continue
        cmd.add_argument('name')
        if action in ('plan', 'install', 'update', 'move'):
            cmd.add_argument('--storage', default='', required=action == 'move',
                             help='Existing local directory for a managed package' if action == 'move' else
                             'Existing local directory for managed model weights')
        if action == 'move':
            cmd.add_argument('--expected', default='', help='Require the fingerprint from a move preview')
            cmd.add_argument('--dry-run', action='store_true')
        elif action in ('plan', 'install', 'update'):
            cmd.add_argument('--device', help='GPU index, UUID or cpu. The package chooses a compatible build.')
            cmd.add_argument('--artifact', default='')
            cmd.add_argument('--engine', default='')
            if action != 'plan':
                cmd.add_argument('--trust', default='', help='Approve this exact code version for sandboxed execution')
                cmd.add_argument('--expected', default='', help='Require the fingerprint from the reviewed plan')


def _cli_plan(args):
    from . import selection, gpu

    options = dict(artifact=args.artifact, engine=args.engine, storage=args.storage)
    if (args.engine and not args.device) or registry.load().get(args.name, {}).get('kind') != 'models':
        return plan(args.name, **options)
    if args.device:
        device = gpu.cpu() if args.device == 'cpu' else gpu.choose(gpu.read()[0], args.device)
        return selection.plan(args.name, device, **options)
    device = selection.default_device()
    try:
        return selection.plan(args.name, device, **options)
    except ShooError:
        if device.uuid == 'cpu':
            raise
        return selection.plan(args.name, gpu.cpu(), **options)


def run_cli(args):
    from . import local_packages

    op = args.operation
    if op == 'sources':
        links = downloads.links(local_packages.definitions())
        if args.name:
            name = args.name.removeprefix('shoo/').removeprefix('local/')
            require(name in links, f'No public distribution for {name}.')
            links = {name: links[name]}
        if args.json:
            print(json.dumps(links, ensure_ascii=False, indent=2))
        else:
            for name, link in links.items():
                print(f'{name:<27} {link["reference"]}  {link["variant"]}')
                print(' ' * 28 + link['url'])
                if link['note']:
                    print(' ' * 28 + link['note'])
        return 0
    if op == 'list' and getattr(args, 'local', False):
        rows = list(local_packages.inventory().values())
        if args.json:
            fields = ('reference', 'kind', 'label', 'binding', 'version', 'libraries', 'dependencies', 'used_by',
                      'library', 'library_version', 'fallback', 'error')
            print(json.dumps([{k: row[k] for k in (*fields, 'python', 'origin') if k in row} for row in rows],
                             ensure_ascii=False, indent=2))
        else:
            for row in rows:
                detail = row['error'] or ', '.join(row['dependencies'] or row['used_by'])
                if link := row.get('origin'):
                    detail = link['reference'] + '  ' + detail
                if python := row.get('python'):
                    detail = f'{python["provider"]}/{python["id"]}  {detail}'
                print(f'{row["reference"]:<34} {row["kind"]:<9} {row["version"]:<12} {detail}')
        return 0
    if op == 'plan' and (args.name.startswith('shoo/') or providers.PYTHON.fullmatch(args.name)
                         or local_packages.definition(args.name)):
        from . import refs, gpu

        target = gpu.choose([] if args.device == 'cpu' else gpu.read()[0], args.device) if args.device else None
        info = refs.inspect(args.name, target, artifact=args.artifact, engine=args.engine, storage=args.storage)
        print(json.dumps(refs.plan(info), ensure_ascii=False, indent=2))
        return 0
    if op == 'verify' and providers.PYTHON.fullmatch(args.name):
        choice = providers.resolve(args.name)
        require(choice['reused'], 'Python dependency is not installed.')
        providers.validate(choice)
        print(f'{args.name} · {choice["provider"]} · verified')
        return 0
    if op == 'verify' and local_packages.definition(args.name):
        print(f'{args.name} · {local_packages.verify(args.name)}')
        return 0
    if op == 'list':
        rows = items()
        if args.json:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
        else:
            for row in rows:
                print(f"{row['id']:<18} {row['kind']:<8} {row['version']:<12} {row['installed'] or '—':<12} {row['label']}")
    elif op == 'validate':
        bindings = local_packages.definitions()
        for path in (registry.ROOT / 'runtimes').glob('python*.toml'):
            providers.standalone(path.stem)
        require(not bindings.keys() & registry.bundled().keys(), 'Conflicting local and managed package IDs.')
        links = downloads.links(bindings)
        print(f'Validated {len(_recipes())} packages and {len(bindings)} local bindings'
              f' · {len(downloads.catalog())} file sets · {len(links)} upstream links')
    elif op == 'plan':
        print(json.dumps(_cli_plan(args), ensure_ascii=False, indent=2))
    elif op == 'move' and args.dry_run:
        print(json.dumps(move_plan(args.name, args.storage), ensure_ascii=False, indent=2))
    else:
        if op in ('install', 'update'):
            operation = _cli_plan(args)
            if operation['kind'] == 'files':
                require(args.expected, 'Use shoo install shoo/ID or confirm the package plan with --expected.')
            install(args.name, args.trust, artifact=operation['artifact'], engine=operation['engine'],
                    expected=args.expected or operation['fingerprint'], storage=operation['storage'], device=operation.get('device'))
        elif op == 'move':
            move(args.name, args.storage, expected=args.expected)
        else:
            {'rollback': rollback, 'remove': remove, 'verify': verify}[op](args.name)
        print(f'{args.name} · done')
    return 0
