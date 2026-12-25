"""Portable recipe documents. Search uses only the bundled and explicitly refreshed snapshots."""

from pathlib import Path

import hashlib
import tomllib
import math
import sys

from . import recipe_sources, registry_sandbox, local_packages, weight_recipes, speech_store, accelerators
from . import ShooError, selection, downloads, packages, isolation, registry, presets, runtime, catalog, refs, gpu
from .registry import require, fields, digest, token, FILE


def _options(settings):
    require(isinstance(settings, dict), 'Use a [settings] table.')
    for key, value in settings.items():
        token(key)
        require(type(value) in (str, int, float) and
                (0 < len(value) <= 128 and value.isprintable() if isinstance(value, str) else math.isfinite(value)),
                'Use a short setting or a finite number.')


def parse(data):
    require(0 < len(data) <= recipe_sources.MAX_FILE, 'Empty or oversized recipe.')
    try:
        row = tomllib.loads(data.decode())
    except (ValueError, RecursionError, OverflowError):
        raise ShooError('Invalid UTF-8 recipe TOML.') from None
    fields(row, ['name', 'weights'], ['schema', 'engine', 'artifact', 'quant', 'settings', 'profiles'])
    require(type(row.get('schema', 1)) is int and row.get('schema', 1) == 1, 'Unknown recipe schema.')
    presets._key(row['name'])
    _options(row.get('settings', {}))
    for key in ('weights', 'engine'):
        if key in row:
            refs.parse(row[key])
    for key in ('artifact', 'quant'):
        if key in row:
            token(row[key], FILE)
    if 'profiles' in row:
        require(isinstance(row['profiles'], list) and len(row['profiles']) <= 64
                and all(isinstance(p, dict) and 'id' in p for p in row['profiles']), 'Invalid recipe profiles.')
        for p in registry.records(row['profiles']):
            fields(p, ['id', 'device'], ['min_vram', 'gpu', 'quant', 'artifact', 'engine', 'settings'])
            require(p['device'] in ('cuda', 'cpu'), 'Choose cpu or cuda.')
            if 'gpu' in p:
                require(isinstance(p['gpu'], str) and p['gpu'].isprintable() and 0 < len(p['gpu']) <= 80,
                        'Invalid GPU match.')
            vram = p.get('min_vram', 0)
            require(type(vram) is int and vram >= 0, 'Use MiB for min_vram.')
            if 'engine' in p:
                refs.parse(p['engine'])
            for key in ('quant', 'artifact'):
                if key in p:
                    token(p[key], FILE)
            _options(p.get('settings', {}))
    return row


def profile(row, device, requested=''):
    choices = row.get('profiles', [])
    if requested:
        selected = next((p for p in choices if p['id'] == requested), None)
        require(selected, f'No such profile · {requested}')
    else:
        matches = [p for p in choices if p['device'] == selection.target(device)
                   and (device.total or 0) >= p.get('min_vram', 0)
                   and p.get('gpu', '').casefold() in device.name.casefold()]
        selected = max(matches, key=lambda p: (bool(p.get('gpu')), p.get('min_vram', 0)), default={})
    result = {k: v for k, v in row.items() if k not in ('profiles', 'schema')}
    if 'quant' in selected or 'artifact' in selected:
        result.pop('quant', None)
        result.pop('artifact', None)
    for k in ('engine', 'quant', 'artifact'):
        if k in selected:
            result[k] = selected[k]
    result['settings'] = row.get('settings', {}) | selected.get('settings', {})
    return result, selected.get('id', '')


def _file(path):
    data = registry.read_limited(path, recipe_sources.MAX_FILE)
    return dict(data=data, sha256=hashlib.sha256(data).hexdigest(), source=str(path))


def _entry(key, item):
    return dict(id=key, source=item['source'], sha256=item['sha256'], recipe=parse(item['data']))


def _mcp_entry(manifest):
    key = manifest['id']
    return dict(id='mcp/' + key, kind='mcp', sha256=digest(manifest), source=manifest['fetch'][0]['url'],
                recipe=dict(name=manifest['label']), manifest=manifest)


def _check_service(manifest):
    refs._check_build(manifest, gpu.cpu())
    require(manifest['id'] not in ('all', 'imagegen'), 'Reserved MCP service name.')
    path = catalog.CONFIG.with_name('recipes') / (manifest['id'] + '.toml')
    require(not path.exists() and not path.is_symlink(), 'A personal service already uses this name.')


def _mcp_plan(entry, launch):
    manifest = entry['manifest']
    key, version = manifest['id'], manifest['version']
    require(entry == _mcp_entry(manifest) and manifest['kind'] == 'mcp' and registry.load().get(key) == manifest,
            'MCP recipe changed. Review it again.')
    _check_service(manifest)
    op = packages._plan(packages.store.read(), manifest, None, manifest)
    require(not op['dependency_error'], op['dependency_error'])
    review = [manifest['label'], entry['source'], '', f'Server     {key}@{version}', 'Transport  stdio',
              'Endpoint   /mcp/' + key, 'Sandbox    ' + op['permissions'], 'Manifest   ' + entry['sha256']]
    if manifest.get('args'):
        review.append('Arguments  ' + repr(manifest['args']))
    if op['trust']:
        review.append('Trust      ' + ', '.join(f'{name}@{v}' for name, v in op['code'].items()))
    review.append(f'Download   {op["bytes"] / 2**20:.1f} MiB' if op['sources'] else 'Reuse installed components')
    review.append('Start after installation' if launch else 'Install only')
    op.update(package_fingerprint=op.pop('fingerprint'), engine=manifest['adapter'], review='\n'.join(review), source=entry['source'],
              recipe=manifest['label'], document=entry['sha256'], start=launch, device='cpu', profile='', settings={})
    op['fingerprint'] = digest(op)
    return op


def _mcp_execute(op):
    from . import mcp

    key = op['id']
    entry = load('mcp/' + key, op['document'])
    require(_mcp_plan(entry, op['start']) == op, 'The MCP plan changed. Review it again.')
    packages.install(key, op['trust'], version=op['version'], expected=op['package_fingerprint'])
    state = 'installed'
    if op['start']:
        # Pin the receipt across the handoff so the name cannot resolve to a personal command.
        with packages.store.locked() as data:
            require(key in data['active'] and packages._receipt(data, key)['recipe'] == entry['manifest'],
                    'The installed MCP version changed. Review it again.')
            state = mcp.start(key)['state']
    return dict(service=key, message=f'{op["recipe"]} · {state}', endpoint='/mcp/' + key, state=state)


def _mcp_rows():
    data = packages.store.read()
    for key, manifest in registry.load().items():
        if manifest['kind'] != 'mcp':
            continue
        entry = _mcp_entry(manifest)
        installed = key in data['active'] and packages._receipt(data, key)['recipe'] == manifest
        issue = ''
        try:
            _check_service(manifest)
            state = 'Installed' if installed else 'Compatible'
        except (ShooError, OSError) as exc:
            state, issue = 'Unavailable', str(exc)
        yield dict(id=entry['id'], label=manifest['label'], weights='', engine=manifest['adapter'],
                   size=sum(f['size'] for f in manifest['fetch']), state=state, installed=installed,
                   issue=issue, profile='', source=entry['source'], sha256=entry['sha256'], kind='MCP',
                   quant='', identity='', revision=manifest['version'], engine_version=manifest['version'],
                   settings={}, requirements=manifest['requirements'], profiles=[], model_id=key,
                   description=f'Sandboxed stdio server · /mcp/{key}')


def inventory():
    entries = {}
    for path in sorted((registry.ROOT / 'recipes').glob('*.toml')):
        token(path.stem)
        entries[path.stem] = _entry(path.stem, _file(path))
    for item in recipe_sources.cached():
        if item['id'] in entries and item['sha256'] == entries[item['id']]['sha256']:
            continue
        key = 'catalog/' + item['id']
        entries[key] = _entry(key, item)
    return entries


def load(reference, sha256=''):
    if reference.startswith('mcp/'):
        manifest = registry.load().get(reference.removeprefix('mcp/'))
        require(manifest and manifest['kind'] == 'mcp', 'No such MCP recipe.')
        entry = _mcp_entry(manifest)
    elif recipe_sources.is_remote(reference):
        entry = _entry('', recipe_sources.fetch(reference, sha256=sha256))
    elif reference.endswith('.toml'):
        entry = _entry('', _file(Path(reference).expanduser().absolute()))
    elif reference.startswith(('hf/', 'shoo/')):
        provider, key, version = refs.parse(reference)
        manifest = registry.bundled().get(key) if provider == 'shoo' else None
        if manifest and manifest['kind'] == 'mcp':
            require(not version or version == manifest['version'], 'MCP version unavailable.')
            entry = _mcp_entry(manifest)
        else:
            label = key.split('/')[-1][:64]
            entry = dict(id='', source=reference, sha256='', recipe=dict(name=label, weights=reference))
    else:
        entry = inventory().get(reference)
        require(entry, 'No such recipe. Try shoo recipe search.')
    require(not sha256 or entry['sha256'] == sha256, 'Recipe SHA-256 mismatch.')
    return entry


def _snapshot(source):
    name = source['id']
    folder = packages.store.DATA / 'preview'
    if name == 'whisper-large-ct2':
        variant = dict(id='ct2', files=sorted(packages.LARGE_CT2), quant='FP16')
        model = packages._model(dict(source, identity=source['repo'], revision=source['version']),
                                variant, registry.LOCAL[registry.WHISPER], folder, None, preview=True)
    else:
        require('recipe' in source, 'This file set has no launch adapter.')
        model = weight_recipes.build(source, folder, catalog.config(), preview=True)
    return model


def _file_plan(source, row, device, storage):
    model = _snapshot(source)
    selection.check(model, device, row['settings'])
    require(not any(k in row for k in ('engine', 'artifact', 'quant')),
            'This file set already pins its exact engine and format.')
    base = downloads.plan(source, row['weights'], storage)
    op = dict(base, recipe=row['name'], device=device.uuid, model=model.id, settings=row['settings'],
              binding=runtime._version(model), _files=base, engine=model.engine)
    if base['installed'] == source['version']:
        op.update(sources=[], bytes=0)
        op['review'] = f"{source['label']} · use installed weights\n{source['repo']}@{source['version']}"
    op['review'] += '\nSandbox    Read-only weights · private loopback · no external network'
    if model.engine == 'Whisper':
        op = speech_store.extend(op, device)
    elif model.settings.get('managed_vllm'):
        from . import vllm_store
        op = vllm_store.extend(op, device)
    elif model.settings.get('managed_image'):
        from . import image_store
        op = image_store.extend(op, device)
    else:
        op['review'] += '\nEngine     ' + str(model.binary)
    return op


def _variant(info, device):
    if len(info['choices']) < 2:
        return ''
    manifest = info['manifest']
    default = manifest.get('defaults', {}).get(selection.target(device), {}).get('artifact')
    allowed = {c['id'] for c in info['choices']}
    if default in allowed:
        return default
    sizes = {s['name']: s['size'] for s in manifest['fetch']}
    free = max(0, (device.total or 0) - (device.used or 0)) * 2**20

    def score(a):
        size = sum(sizes[n] for n in a['files'])
        preferred = ['Q4_K_M', 'Q4_K_S', 'Q5_K_M', 'Q8_0']
        rank = preferred.index(a['quant']) if a['quant'] in preferred else len(preferred)
        fits = device.uuid == 'cpu' or size <= free * .85
        return (not fits, rank if fits else size, size)

    return min((a for a in manifest['artifacts'] if a['id'] in allowed), key=score)['id']


def _matching_snapshot(manifest, files, installed, bundled):
    """Reuse a configured adapter only when the exact selected distribution already exists."""
    if not manifest or len(manifest.get('artifacts', ())) != 1:
        return None
    artifact = manifest['artifacts'][0]
    adapters = {registry.build(bundled, k, v)['adapter'] for k, v in artifact['engines'].items()}
    wanted = {f['name']: f['sha256'] for f in manifest['fetch']}
    for source in files.values():
        spec = source.get('recipe', {})
        if (spec.get('adapter') not in adapters or spec.get('model') not in installed
                or source['repo'] != manifest['identity'] or source['version'] != manifest['revision']):
            continue
        model = installed[spec['model']]
        if (model.settings.get('package', {}).get('id') == source['id']
                and {f['name']: f['sha256'] for f in source['fetch']} == wanted):
            return source


def _automatic(row):
    # Private launchers are optional. A fresh checkout can use a published engine for the same model.
    if row['weights'] not in ('shoo/muse-gguf', 'shoo/hyperqwen'):
        return row
    settings = catalog.config()
    if row['weights'] == 'shoo/muse-gguf' and not row.get('engine') and not settings.get('glimmer', {}).get('binary'):
        return dict(row, weights='shoo/muse-strata')
    if (row['weights'] == 'shoo/hyperqwen' and not settings.get('hyperqwen', {}).get('launcher')
            and row.get('engine') in ('shoo/vllm@0.31.0', 'shoo/vllm', None)):
        return {k: v for k, v in dict(row, weights='shoo/qwen-fast').items() if k != 'engine'}
    return row


def _resolve(row, device, storage, files):
    provider, key, revision = refs.parse(row['weights'])
    source = files.get(key) if provider == 'shoo' else None
    if not source and provider == 'shoo' and not revision and not any(k in row for k in ('engine', 'artifact', 'quant')):
        bundled = registry.bundled()
        if manifest := bundled.get(key):
            source = _matching_snapshot(manifest, files, catalog.discover(include_alternates=True), bundled)
    if provider == 'hf' and revision and not row.get('engine'):
        source = next((f for f in files.values() if f['repo'] == key and f['version'] == revision
                       and f.get('recipe', {}).get('adapter') in ('vLLM', 'ImageGen')), None)
    if source and (source.get('recipe') or source['id'] == 'whisper-large-ct2'):
        require(not revision or source['version'] == revision, 'Weight revision mismatch.')
        return _file_plan(source, row, device, storage)
    info = refs.inspect(row, device, storage=storage)
    require(info['kind'] == 'models', 'A launch recipe requires model weights.')
    if info.get('local'):
        model = catalog.discover(include_alternates=True)[info['model']]
        require(model.settings.get('package') and isolation.required(model),
                'Portable recipes can only use sandboxed models.')
    return refs.plan(info, _variant(info, device))


def _device(value):
    return gpu.cpu() if value.lower() == 'cpu' else gpu.choose(gpu.read()[0], value)


def plan(entry, device=None, *, requested='', storage='', launch=True, replace='', alongside=False):
    """Bind the plan to the source, selected hardware, settings, dependencies and placement."""
    if entry.get('kind') == 'mcp':
        require(not (requested or storage or replace or alongside), 'Model placement options do not apply to MCP recipes.')
        return _mcp_plan(entry, launch)
    files = downloads.catalog()
    problems = []
    for target in [device] if device else selection.default_devices():
        row, selected = profile(entry['recipe'], target, requested)
        try:
            op = _resolve(_automatic(row), target, storage, files)
            require(not op['dependency_error'], op['dependency_error'])
            break
        except ShooError as exc:
            problems.append(f'{target.label} · {exc}')
    else:
        raise ShooError(' '.join(dict.fromkeys(problems)))
    name = op['recipe']
    existing = presets._read().get(presets._key(name))
    if existing:
        require(existing['model'] == op['model'] and (launch or existing['options'] == op['settings']),
                f'{name} already exists with different settings or weights. Choose another name.')
        m, _, _ = presets.resolve(existing, [target], target=target.uuid)
        require(runtime._version(m) == op.get('binding', runtime._version(m)), 'The recipe has a different revision.')
    if launch and op.get('weight_recipe', {}).get('adapter') == 'ImageGen':
        op['model_code'] = [step['name'] for step in op['_files']['sources'] if step['name'].endswith('.py')]
    source = entry['source']
    if entry['id'] and not entry['id'].startswith('catalog/'):
        source = 'registry/recipes/' + entry['id'] + '.toml'
    if op.get('model_code'):
        op['code_approval'] = digest([op['binding'], op['device'], op['model_code'], entry['sha256']])
    summary = [name, source, '', 'Device     ' + target.label + (' · ' + selected if selected else ''),
               'Weights    ' + op['id'] + '@' + op['version'] + (' · ' + op['artifact'] if op['artifact'] else ''),
               'Engine     ' + (op.get('engine') or op.get('engine_reference') or 'Configured')]
    if op.get('storage'):
        path = Path(op['storage'])
        summary.append('Storage    ' + ('~/' + str(path.relative_to(Path.home()))
                                      if path.is_relative_to(Path.home()) else str(path)))
    if op.get('commit'):
        summary.append('Revision   ' + op['commit'])
    if op.get('engine_commit'):
        summary.append('Build      ' + op['engine_commit'])
    if op.get('_update'):
        summary.extend(op['_update']['conflicts'])
    if op.get('inferred'):
        summary.append('Detected from metadata · compatibility unverified.')
    size = op['bytes']
    summary.append('Download   ' + (f'{size / 2**20:.1f} MiB · {len(op["sources"])} files before cache reuse'
                                     if size else 'Reuse installed components'))
    if op['trust']:
        if op.get('vllm') or op.get('image'):
            summary.append('Platform   CUDA 13 · Linux x86-64')
        code = op['code']
        if len(code) > 5:
            main = [f'{k}@{v}' for k, v in code.items() if k in
                    ('vllm', 'torch', 'diffusers', 'faster_whisper', 'ctranslate2', 'transformers', 'orbitquant')]
            summary.append(f'Trust      {len(code)} pinned dependencies · ' + ', '.join(main))
            summary.append('Code lock  ' + digest(code))
        else:
            summary.append('Trust      ' + ', '.join(f'{k}@{v}' for k, v in code.items()))
    if entry['sha256']:
        summary.append('Recipe SHA ' + entry['sha256'])
    summary.extend(['', 'Sandbox    Read-only inputs · no external network · private temporary files',
                    'Access     ' + ('CPU only' if target.uuid == 'cpu' else f'GPU {target.index} · {target.label}')
                    + ' · loopback API'])
    if op['settings']:
        summary.append('Launch     ' + ' · '.join(f'{k}={v}' for k, v in op['settings'].items()))
    if op.get('model_code'):
        summary.append('Separate approval required for model code · ' + ', '.join(op['model_code']))
        summary.append('--trust-code ' + op['code_approval'])
    if replace:
        summary.append('Replace    ' + replace)
    if launch:
        summary.append('Start after installation' + (' · share device' if alongside else ''))
    base = op.copy()
    op.update(document=entry['sha256'], source=entry['source'], profile=selected, start=launch,
              replace=replace, alongside=alongside, saved_revision=existing['revision'] if existing else '',
              review='\n'.join(summary), _operation=base)
    op.pop('fingerprint')
    op['fingerprint'] = digest(op)
    return op


def execute(op, expected, *, trust_code=''):
    require(expected and op['fingerprint'] == expected == digest({k: v for k, v in op.items() if k != 'fingerprint'}),
            'The recipe or installation plan changed. Review it again.')
    if op['kind'] == 'mcp':
        require(not trust_code, 'Model Python approval does not apply to MCP recipes.')
        return _mcp_execute(op)
    if op.get('code_approval'):
        require(trust_code == op['code_approval'], 'Model Python needs a separate --trust-code approval for this revision and GPU.')
    device = _device(op['device'])
    name = op['recipe']
    existing = presets._read().get(presets._key(name))
    require((existing or {}).get('revision', '') == op['saved_revision'], 'Saved recipe changed. Review it again.')
    registry_sandbox.probe()
    if op['start'] and op['replace']:
        current = runtime.on_device(runtime.status_records(), device, live=True)
        require(any(r['unit'] == op['replace'] and not r.get('owner') for r in current),
                'Replacement target changed. Review placement again.')
    if existing and op.get('assembly') and not op['assembly']['reused']:
        with packages.store.locked():
            accelerators.prepare(op['assembly'])
    if op.get('vllm'):
        from . import vllm_store
        vllm_store.prepare(op, op['trust'])
    if op.get('image'):
        from . import image_store
        image_store.prepare(op, op['trust'])
    if existing and op.get('speech'):
        speech_store.prepare(op, op['trust'])
    if not existing:
        if op.get('_files'):
            if op.get('speech'):
                speech_store.prepare(op, op['trust'])
            downloads.install(op['_files'])
        else:
            base = op['_operation']
            refs.install(base, expected=base['fingerprint'])
            existing = presets._get(name)
            require(existing['model'] == op['model'] and existing['options'] == op['settings'], 'Saved recipe changed.')
    model = selection.resolve(op['model'], device, installed_only=True)
    require(model.settings.get('package') and isolation.required(model),
            'Only sandboxed packages can start from a portable recipe.')
    require(runtime._version(model) == op.get('binding', runtime._version(model)), 'Installed components changed.')
    if not existing:
        existing = presets.save(name, model, device, op['settings'])
    if not op['start']:
        return dict(saved=existing)
    pin = isolation.fingerprint(model, device)
    if op.get('code_approval'):
        require(pin and runtime._version(model) == op['binding'], 'The approved model code changed.')
        trust_code = pin
    if pin and pin != trust_code:
        raise ShooError(f'Saved {name}. Model code needs separate approval · {pin}. Review it in Recipes.')
    return runtime.start(model, device, options=op['settings'], replace=op['replace'] or None,
                         alongside=op['alongside'], trust_code=trust_code, preset_name=name)


def _metadata(model, row, name, revision, request):
    info = model.settings.get('package', {}) if model else {}
    engine = model.engine if model else ''
    kind = {'Whisper': 'Speech', 'ImageGen': 'Image'}.get(engine, 'Vision' if model and 'Vision' in model.tags else 'LLM')
    requirements = info.get('requirements', {}).copy()
    if model:
        if model.engine in ('ImageGen', 'vLLM', 'Glimmer', 'PrismML'):
            requirements.setdefault('device', 'cuda')
        if model.settings.get('managed_vllm') or model.settings.get('managed_image'):
            requirements['min_cuda'] = '13.0'
        if model.engine == 'Glimmer' or model.id == 'hyperqwen-uncensored':
            requirements['min_vram'] = max(requirements.get('min_vram', 0), 22000)
        if model.preset.get('loader') == 'orbitquant':
            requirements['min_cc'] = '8.0'
    return dict(kind=kind, quant=' '.join(model.quant) if model else row.get('quant', ''),
                identity=info.get('identity', name), revision=info.get('revision', revision),
                engine_version=info.get('engine_version', row.get('engine', '').partition('@')[2]),
                settings=row['settings'], requirements=requirements, profiles=[p['id'] for p in request.get('profiles', ())],
                description='', model_id=model.id if model else '')


def _recommend(rows, device, entries):
    """Offer one starting point per workload. Keep profile selection stable across launches."""
    if device.uuid == 'cpu' or not device.total or device.used is None:
        return
    free = max(0, device.total - device.used) * 2**20
    candidates = {}
    for row in rows:
        if row['state'] != 'Compatible' or not row['profile'] or not 0 < row['size'] <= free * .75:
            continue
        if row['id'].startswith('catalog/'):
            continue
        # Prefer a device-specific preset, then leave room for KV cache and activations.
        profiles = entries[row['id']]['recipe']['profiles']
        specific = any(p.get('gpu') and p['id'] == row['profile'] for p in profiles)
        key = (specific, -abs(row['size'] - free * .6), row['id'])
        kind = row['kind']
        if kind not in candidates or key > candidates[kind][0]:
            candidates[kind] = key, row
    for _, row in candidates.values():
        row['state'] = 'Recommended'


def search(device, entries=None):
    """Match known artifacts locally. Never resolve a remote reference from search."""
    recipes, files = registry.bundled(), downloads.catalog()
    rows = list(_mcp_rows()) if entries is None else []
    entries = inventory() if entries is None else entries
    installed = catalog.discover(include_alternates=True)
    for key, entry in entries.items():
        row, selected = profile(entry['recipe'], device)
        row = _automatic(row)
        if key == 'hyperqwen' and 'qwen-fast' in entries:
            continue
        if key == 'muse' and row['weights'] == 'shoo/muse-strata' and 'muse-strata' in entries:
            continue
        ref = row['weights']
        provider, name, revision = refs.parse(ref)
        label, size, issue, engine = row['name'], 0, '', row.get('engine', '')
        managed = False
        state = 'Check on review'
        model = None
        identity = name if provider == 'hf' else ''
        try:
            manifest = recipes.get(name) if provider == 'shoo' else None
            if provider == 'hf' and revision:
                manifest = next((r for r in recipes.values() if r.get('identity') == name
                                 and r['revision'] == revision), None)
            if manifest and manifest['kind'] == 'models' and not engine.startswith('github/'):
                require(provider != 'shoo' or not revision or revision == manifest['version'], 'Revision unavailable.')
                identity, revision = manifest['identity'], manifest['revision']
                variants = manifest['artifacts']
                choices = [v for v in variants if ('quant' not in row or v['quant'].casefold() == row['quant'].casefold())
                           and ('artifact' not in row or v['id'] == row['artifact'])]
                builds = {}
                if engine:
                    builds, _ = refs._engines(engine, recipes, [])
                candidates = [m for v in choices for m in selection.variants(manifest, recipes, v['id'])
                              if refs._accepts(engine, builds, m.settings['package']['engine'],
                                               m.settings['package']['engine_version'])]
                if candidates:
                    model = candidates[0]
                    engine = model.engine
                    size = sum(f['size'] for f in manifest['fetch']
                               if f['name'] in candidates[0].settings['package']['files'])
                model = selection.choose(candidates, device)
                engine = model.engine
                selection.check(model, device, row['settings'])
                allowed = model.settings['package']['files']
                size = sum(f['size'] for f in manifest['fetch'] if f['name'] in allowed)
                managed = model.id in installed and runtime._version(installed[model.id]) == runtime._version(model)
                if not managed and not row.get('engine') and not row.get('artifact') and not row.get('quant'):
                    if snapshot := _matching_snapshot(manifest, files, installed, recipes):
                        managed = True
                        model = installed[snapshot['recipe']['model']]
                state = 'Compatible'
            elif provider == 'shoo' and name in files:
                source = files[name]
                engine = source.get('recipe', {}).get('adapter', 'Whisper')
                size = sum(f['size'] for f in source['fetch'])
                identity, revision = source['repo'], source['version']
                model = _snapshot(source)
                selection.check(model, device, row['settings'])
                active = installed.get(model.id)
                managed = active and active.settings.get('package', {}).get('id') == name
                state = 'Compatible'
            elif selected and provider in ('hf', 'github'):
                # New catalog entries have no local manifest yet. A device profile
                # can guide selection, but engine and weight support still need review.
                if engine.startswith('shoo/'):
                    builds, _ = refs._engines(engine, recipes, [])
                    build = refs._build(list(builds.values()), device)
                    engine = build['adapter']
                    if engine in accelerators.ADAPTERS:
                        candidate = catalog.Model(key, label, engine, Path('/'), {})
                        accelerators.check_device(candidate, device)
            if state == 'Compatible':
                if managed:
                    state = 'Installed'
                elif device.uuid != 'cpu' and device.total:
                    if size > device.total * 2**20:
                        state = 'Needs RAM'
                    elif device.used is not None and size > (device.total - device.used) * 2**20:
                        state = 'Low VRAM'
        except (ShooError, OSError, KeyError, ValueError) as exc:
            state, issue = 'Unavailable', str(exc)
        rows.append(dict(id=key, label=label, weights=ref, engine=engine, size=size, state=state,
                         installed=bool(managed), issue=issue, profile=selected, source=entry['source'], sha256=entry['sha256'],
                         **_metadata(model, row, identity, revision, entry['recipe'])))
    _recommend(rows, device, entries)
    order = ['Recommended', 'Installed', 'Compatible', 'Low VRAM', 'Needs RAM', 'Check on review', 'Unavailable']
    return sorted(rows, key=lambda r: (order.index(r['state']), r['label'].casefold()))


def filter_rows(rows, query):
    words = query.casefold().split()
    if not words:
        return rows
    result = []
    for row in rows:
        text = ' '.join(row.get(k, '') for k in ('id', 'label', 'weights', 'engine', 'kind', 'quant', 'identity')).casefold()
        if all(word in text for word in words):
            result.append(row)
    return result


def add_cli(commands):
    run = commands.add_parser('run', help='Install and start a reviewed recipe')
    run.add_argument('source', help='Recipe ID, TOML file, HTTPS URL, github/OWNER/REPO or hf/OWNER/MODEL')
    run.add_argument('--device', help='GPU index, UUID or cpu')
    run.add_argument('--profile', default='')
    run.add_argument('--storage', default='')
    run.add_argument('--sha256', default='', help='Pin the recipe document')
    run.add_argument('--trust-code', default='', help='Approve model-supplied code for this exact revision and device')
    run.add_argument('--wait', nargs='?', const=500., type=float)
    placement = run.add_mutually_exclusive_group()
    placement.add_argument('--replace', default='', metavar='UNIT')
    placement.add_argument('--alongside', action='store_true')
    action = run.add_mutually_exclusive_group()
    action.add_argument('--dry-run', action='store_true')
    action.add_argument('--confirm', default='', metavar='SHA256')


def add_catalog(commands):
    search_cmd = commands.add_parser('search', help='Find portable recipes offline')
    search_cmd.add_argument('query', nargs='?', default='')
    search_cmd.add_argument('--device')
    search_cmd.add_argument('--json', action='store_true')
    refresh = commands.add_parser('refresh', help='Refresh a public recipe catalog')
    refresh.add_argument('source')
    refresh.add_argument('--sha256', default='')
    index = commands.add_parser('index', help='Print a public recipe catalog')
    index.add_argument('directory', nargs='?', default='.')


def run_cli(args, *, launch=True):
    from .cli import output, state_label
    from . import gateway

    if args.action == 'recipe':
        if args.operation == 'index':
            text = recipe_sources.index(args.directory)
            for item in tomllib.loads(text)['recipes']:
                parse(registry.read_limited(Path(args.directory) / item['path'], recipe_sources.MAX_FILE))
            print(text, end='')
        elif args.operation == 'refresh':
            rows = recipe_sources.refresh(args.source, sha256=args.sha256, validate=parse)
            print(f'Updated {len(rows)} recipes.')
        else:
            devices = [_device(args.device)] if args.device else selection.default_devices()
            rows = [dict(r, device='CPU' if r['kind'] == 'MCP' else dev.label)
                    for dev in devices for r in filter_rows(search(dev), args.query)
                    if r['kind'] != 'MCP' or args.device or dev.uuid == 'cpu']
            if args.json:
                output(rows)
            else:
                for r in rows:
                    print(f"{r['device']:<15} {r['id']:<23} {r['label']:<32} {r['engine']:<12} {r['state']}"
                          + (f" · {r['issue']}" if r['issue'] else ''))
        return 0
    source = args.source if launch else args.reference
    entry = load(source, getattr(args, 'sha256', ''))
    op = plan(entry, _device(args.device) if args.device else None, storage=args.storage,
              requested=getattr(args, 'profile', ''), launch=launch, replace=getattr(args, 'replace', ''),
              alongside=getattr(args, 'alongside', False))
    expected = args.confirm
    if args.dry_run or not expected and not (sys.stdin.isatty() and sys.stdout.isatty()):
        output({k: v for k, v in op.items() if not k.startswith('_')})
        if not args.dry_run:
            print('Preview only. Use --confirm FINGERPRINT after review.', file=sys.stderr)
        return 0
    if not expected:
        print(op['review'])
        if op['trust']:
            print('Plan SHA-256   ' + op['fingerprint'])
            if refs._prompt('Show files and hashes? [y/N]  ').lower() in ('y', 'yes'):
                for item in op['sources']:
                    print(item['sha256'], item['url'])
        verb = 'Trust and ' if op['trust'] else ''
        if refs._prompt(verb + ('install and start' if launch else 'install') + ' [y/N]  ').lower() not in ('y', 'yes'):
            return 0
        expected = op['fingerprint']
        if op.get('code_approval') and not args.trust_code:
            if refs._prompt('Trust model Python for this revision and GPU once? [y/N]  ').lower() not in ('y', 'yes'):
                return 0
            args.trust_code = op['code_approval']
    result = execute(op, expected, trust_code=getattr(args, 'trust_code', ''))
    if op['kind'] == 'mcp':
        print(result['message'])
    elif launch:
        if args.wait is not None:
            result = runtime.wait(result, args.wait)
        print(f"{op['recipe']} · {state_label(result)} · {result['endpoint']}")
        if gateway.automatic():
            print(f'API · {gateway.gateway_endpoint()}')
    else:
        print('Recipe saved · ' + op['recipe'])
    return 0


def portable_file(reference):
    data = parse(_file(Path(reference).expanduser().absolute())['data'])
    return not local_packages.definition(_automatic(data)['weights'])
