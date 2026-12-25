"""Read-only local packages. Manifests may name a configured binding, never supply paths or code."""

from pathlib import Path

import tomllib
import os
import re

from . import ShooError, registry_store, dependencies, python_store, downloads, services, registry, catalog
from .registry import require, fields, digest, token, FILE, ID

SECTIONS = {'llama.cpp': 'llama', 'PrismML': 'bonsai', 'Glimmer': 'glimmer', 'vLLM': 'hyperqwen',
            'Whisper': 'whisper', 'ImageGen': 'imagegen', 'Ollama': 'ollama'}


def definitions():
    root = registry.ROOT / 'local'
    require(not root.is_symlink() and not registry.ROOT.is_symlink(), 'Invalid local registry directory.')
    result, seen = {}, set()
    for path in sorted(root.glob('*.toml')):
        try:
            row = tomllib.loads(registry.read_limited(path).decode())
            fields(row, ['schema', 'id', 'kind', 'source', 'binding'],
                   ['engine', 'files', 'identity', 'revision', 'fetch'] if row.get('kind') == 'models' else [])
            key, kind, binding = row['id'], row['kind'], row['binding']
            token(key)
            require(type(row['schema']) is int and row['schema'] == 1 and row['source'] == 'local'
                    and path.stem == key and kind in ('models', 'engines'), 'Invalid local package.')
            token(binding, r'[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,255}')
            require((kind, binding) not in seen, 'Duplicate local binding.')
            if kind == 'engines':
                require(binding in SECTIONS, 'Unknown local engine adapter.')
            if kind == 'models':
                token(row.get('engine'), rf'shoo/{ID}')
                files = row.get('files', [])
                require(isinstance(files, list) and len(set(files)) == len(files), 'Invalid local file list.')
                for name in files:
                    token(name, FILE)
                if {'identity', 'revision', 'fetch'} & row.keys():
                    token(row['identity'], f'{FILE}/{FILE}')
                    token(row['revision'], r'[a-f0-9]{40}')
                    require([f['name'] for f in registry.records(row['fetch'], 'name')] == files,
                            'Reference files do not match the local artifact.')
                    for part in row['fetch']:
                        fields(part, ['name', 'url', 'sha256', 'size'])
                        token(part['sha256'], registry.SHA256)
                        require(type(part['size']) is int and part['size'] > 0, 'Invalid file size.')
                        registry.source(part['url'], row, part['name'])
            result[key] = row
            seen.add((kind, binding))
        except (ShooError, OSError, ValueError, TypeError, RecursionError, KeyError) as exc:
            raise ShooError(f'Invalid local package {path.name} · {exc}') from None
    for row in result.values():
        if row['kind'] == 'models':
            dep = result.get(row['engine'].split('/')[1], {})
            require(dep.get('kind') == 'engines', f'Missing engine for {row["id"]}.')
    return result


def definition(reference):
    name = reference.partition('@')[0]
    provider, _, key = name.partition('/')
    if provider not in ('local', 'shoo'):
        return None
    row = definitions().get(key)
    require(row or provider != 'local', f'Unknown local package {key}.')
    return row


def _python(env):
    names = {}
    for folder in env.glob('lib/python*/site-packages/*.dist-info'):
        name, _, version = folder.name.removesuffix('.dist-info').partition('-')
        if name in ('vllm', 'torch', 'triton', 'ctranslate2', 'faster_whisper', 'diffusers', 'transformers'):
            if re.fullmatch(FILE, version):
                names[name] = version
    return names


def _engine(adapter, settings):
    model = catalog.Model('', adapter, adapter, Path(), settings)
    binary = model.binary
    payload, versions, version = [binary], {}, 'local'
    if adapter in ('vLLM', 'Whisper', 'ImageGen'):
        env = binary.parents[1] / 'venv' if adapter == 'vLLM' else catalog.path(settings['root']) / '.venv'
        versions = _python(env)
        if adapter == 'vLLM':
            version = versions.get('vllm', 'local')
            payload.append(env)
        elif adapter == 'ImageGen':
            payload.extend([env, binary.parent / 'imagegen_mcp'])
        elif settings.get('cuda_runtime'):
            payload.append(catalog.path(settings['cuda_runtime']))
    if adapter in ('PrismML', 'llama.cpp', 'Glimmer'):
        payload.extend(binary.parent.glob('lib*.so*'))
        if adapter == 'llama.cpp':
            try:
                release = registry.read_limited(binary.with_name('.release'), 80).decode().strip()
                if re.fullmatch(r'b[0-9]+', release):
                    version = release
            except (OSError, ValueError, ShooError):
                pass
        elif adapter == 'PrismML' and re.fullmatch(r'prism-b\d+-[a-f0-9]+-cuda\d+', binary.parent.name):
            version = binary.parent.name.split('-cuda')[0]
    return binary, payload, version, versions


def _stamp(path):
    try:
        info = path.stat()
        return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
    except OSError:
        return None


def _item(row, path, payload, version, libraries, label, error=''):
    return dict(id=row['id'], kind=row['kind'], reference='shoo/' + row['id'], binding=row['binding'],
                label=label, version=version, libraries=libraries, error=error, path=str(path),
                payload=list(map(str, payload)), dependencies=[], used_by=[],
                stamp=digest([row, libraries, [(str(p), _stamp(p)) for p in payload]]))


def _runtime(binding):
    path = Path(binding['path'])
    provider, key = binding['provider'], binding['id']
    managed = provider == 'shoo'
    fallback = {}
    if (registry.ROOT / 'runtimes' / f'{key}.toml').is_file():
        spec = dependencies.standalone(key)
        fallback = dict(reference='shoo/' + key, version=spec['version'], url=spec['fetch'][0]['url'])
    label = f'Python {binding["version"]}' + ('' if provider == 'local' else ' · ' + provider)
    return dict(id=key + '-' + binding['stamp'][:12], reference=f'{provider}/{key}', binding=provider,
                label=label, kind='runtimes', version=binding['version'], fallback=fallback,
                path=str(path), payload=[str(path.parents[2])] if managed else [str(path)], managed=managed,
                used_by=[], libraries={}, dependencies=[], error='', stamp=binding['stamp'])


def inventory(models=None, *, include_managed=False):
    """No daemon probes, shell commands, environment files or API keys."""
    specs, cfg = definitions(), catalog.config()
    if models is None:
        models = catalog.discover(include_alternates=True)
    rows, environments = {}, {}
    for key, row in specs.items():
        name = row['binding']
        if row['kind'] == 'engines':
            options = cfg.get(SECTIONS[name])
            if not options:
                continue
            try:
                path, payload, version, libraries = _engine(name, options)
            except (IndexError, KeyError, TypeError, ValueError, OSError):
                continue
            if not path.is_file() and not any(m.engine == name for m in models.values()):
                continue
            error = '' if path.is_file() and os.access(path, os.X_OK) else 'Launcher unavailable.'
            rows[key] = _item(row, path, payload, version, libraries, name, error)
    providers = {}

    def add_python(environment, user):
        if environment not in environments:
            environments[environment] = dependencies.in_environment(environment)
        python = environments[environment]
        if python:
            provider = providers.setdefault(python['path'], _runtime(python))
            provider['used_by'].append(user)
        return python

    for row in rows.values():
        environment = next((Path(p) for p in row['payload'] if Path(p).name in ('.venv', 'venv')), None)
        if row['kind'] == 'engines' and row['binding'] == 'Whisper':
            environment = Path(row['path']).parents[1]
        if environment and (python := add_python(environment, row['id'])):
            row['python'] = dependencies.summary(python)
            row['stamp'] = digest([row['stamp'], python['stamp']])
    for name, service in services.personal()[0].items():
        binary = Path(service.command[0])
        if (binary.is_absolute() and binary.parent.name == 'bin' and binary.parent.parent.name in ('.venv', 'venv')
                and re.fullmatch(r'python(?:3(?:\.[0-9]+)?)?', binary.name)):
            add_python(binary.parent.parent, 'service/' + name)
    if (registry_store.DATA / 'python').is_dir():
        for path in sorted((registry.ROOT / 'runtimes').glob('*.toml')):
            spec = dependencies.standalone(path.stem)
            if binary := python_store.resolve(spec):
                providers[str(binary)] = _runtime(dict(id=spec['id'], version=spec['version'], path=str(binary),
                                                        provider='shoo', stamp=digest(spec)))
    if providers:
        for record in registry_store.read()['records'].values():
            if dependency := record.get('python'):
                runtime = providers.get(dependency['path'])
                if runtime and record['recipe']['id'] not in runtime['used_by']:
                    runtime['used_by'].append(record['recipe']['id'])
        for runtime in providers.values():
            rows[runtime['id']] = runtime
    for key, row in specs.items():
        if row['kind'] != 'models':
            continue
        model = models.get(row['binding'])
        if model is None:
            from . import weight_recipes
            model = weight_recipes.match(models, row['binding'])
        if model is None:
            continue
        if info := model.settings.get('package'):
            if not info.get('data_only'):
                continue
            dep = next((name for name, spec in specs.items() if spec['kind'] == 'engines'
                        and spec['binding'] == model.engine), '')
            if dep in rows:
                rows[dep]['used_by'].append(info['id'])
                if include_managed:
                    payload = [model.weight_directory / name for name in info['files']]
                    item = _item(row, model.source, payload, info['version'], {}, model.label, rows[dep]['error'])
                    item.update(binding=model.id, dependencies=[dep], managed=True,
                                stamp=digest([item['stamp'], info['digest'], info['engine_digest']]))
                    rows[key] = item
            continue
        dep = row['engine'].split('/')[1]
        adapter = specs[dep]['binding']
        if model.engine != adapter:
            continue
        path = model.source
        root = path.parent if path.suffix.lower() == '.gguf' else path
        payload = [root / name for name in row.get('files', [])] or [path / model.manifest]
        missing = [p.name for p in payload if not p.is_file()]
        error = 'Missing files · ' + ', '.join(missing) if missing else ''
        if dep in rows:
            rows[dep]['used_by'].append(key)
            error = error or rows[dep]['error']
        else:
            error = 'Engine unavailable.'
        version = path.name if re.fullmatch(r'[0-9a-f]{40}', path.name) else 'local'
        item = _item(row, path, payload, version, {}, model.label, error)
        item.update(dependencies=[dep], quant=list(model.quant), files=[p.name for p in payload])
        rows[key] = item
    for key, link in downloads.links(specs).items():
        if key in rows:
            row = rows[key]
            row['origin'] = link
            if link['variant'] == 'Library':
                module = link['project'].replace('-', '_')
                if version := row['libraries'].get(module):
                    env = Path(row['path']).parents[1] if key == 'whisper' else Path(row['path']).parent / '.venv'
                    paths = [str(p) for p in env.glob('lib/python*/site-packages/*')
                             if p.name in (module, f'{module}-{version}.dist-info')]
                    if paths:
                        row.update(library=link['project'], library_version=version, library_files=sorted(paths))
    return rows


def find(reference, items):
    key, _, version = reference.split('/', 1)[1].partition('@')
    item = items.get(key)
    require(item, f'{key} is a local package. Its configured installation was not found.')
    require(not item['error'], f'{key} · {item["error"]}')
    require(not version or version == item['version'], f'{key} · found {item["version"]}, requested {version}.')
    return item


def resolve(reference, device, *, engine='', artifact='', quant='', models=None, items=None):
    from . import selection

    if models is None:
        models = catalog.discover(include_alternates=True)
    if items is None:
        items = inventory(models, include_managed=reference.startswith('shoo/'))
    item = find(reference, items)
    require(item['kind'] == 'models', 'A model package is required.')
    model = models[item['binding']]
    expected = item['dependencies'][0]
    if engine:
        require(engine.startswith(('local/', 'shoo/')) and find(engine, items)['id'] == expected,
                f'This installation uses shoo/{expected}.')
    require(artifact in ('', 'local') and (not quant or quant.casefold() in
            {s.casefold() for s in (*model.quant, ' '.join(model.quant))}), 'No matching local artifact.')
    selection.check(model, device)
    return model


def verify(reference):
    """Only explicit verification reads the contents of weights with upstream digests."""
    import hashlib

    from . import bench

    spec = definition(reference)
    require(spec, 'Unknown local package.')
    models = catalog.discover(include_alternates=True)
    item = find(reference, inventory(models, include_managed=reference.startswith('shoo/')))
    if item['kind'] == 'models':
        model = models[item['binding']]
        if item.get('managed'):
            from . import packages
            packages.check_data(model)
            return 'Managed weights and launch adapter verified'
        before = bench._stamp(model)
        parts = spec.get('fetch', [])
        origin = item.get('origin')
        if origin:
            name = origin['reference'][5:].partition('@')[0]
            recipe = downloads.catalog().get(name) or registry.bundled()[name]
            parts = recipe['fetch']
        if origin and origin['variant'] == 'Base':
            return 'Local binding present · upstream is a base model with different preparation'
        if origin and origin['variant'] == 'Alternate':
            return 'Local binding present · upstream is a different distribution'
        root = model.source.parent if model.source.is_file() else model.source
        layers = {p.name: p for p in bench._files(model)} if model.engine == 'Ollama' else {}
        for part in parts:
            path = root / part['name']
            if layers:
                if part['name'].startswith('manifests-v2/'):
                    path = root / model.manifest
                else:
                    path = layers.get('sha256-' + part['sha256'])
                    require(path, 'The Ollama manifest does not reference these weights.')
            require(path.is_file() and path.stat().st_size == part['size'], f'Missing file or size mismatch for {path.name}.')
            with path.open('rb') as stream:
                checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
            require(checksum == part['sha256'], f'SHA-256 mismatch for {path.name}.')
        require(before == bench._stamp(model), 'The local installation changed during verification.')
        if parts:
            return f'Upstream weight hashes verified · {len(parts)} files'
    return 'Local binding present · no upstream hash check'
