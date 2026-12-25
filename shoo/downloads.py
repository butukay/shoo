"""Public, pinned file sets. No installer, archive extraction, imports or execution."""

import tomllib
import shutil
import re

from .registry import require, fields, digest, token, SHA256, FILE, ID
from . import ShooError, weight_recipes, registry
from . import registry_store as store

PROVIDERS = {'hf': 'HuggingFace', 'ollama': 'Ollama', 'pypi': 'PyPI', 'release': 'GitHub', 'git': 'GitHub'}
LIMITS = 'Files only · no execution, environment changes or service registration.'


def _read(path):
    require(not path.parent.is_symlink() and not registry.ROOT.is_symlink(), 'Invalid registry directory.')
    try:
        return tomllib.loads(registry.read_limited(path).decode())
    except (ValueError, RecursionError, OSError) as exc:
        raise ShooError(f'Cannot read {path.name} · {exc}') from None


def _source(provider, repo, revision):
    token(repo, FILE if provider == 'pypi' else f'{FILE}/{FILE}')
    token(revision, '[a-f0-9]{40}' if provider in ('hf', 'git') else FILE)
    if provider == 'hf':
        return f'https://huggingface.co/{repo}/tree/{revision}'
    if provider == 'pypi':
        return f'https://pypi.org/project/{repo}/{revision}/'
    if provider == 'ollama':
        return f'https://ollama.com/{repo}:{revision}'
    tag = 'tree' if provider == 'git' else 'releases/tag'
    return f'https://github.com/{repo}/{tag}/{revision}'


def _url(provider, repo, revision, part):
    name = part['name']
    if provider == 'hf':
        return f'https://huggingface.co/{repo}/resolve/{revision}/{name}'
    if provider == 'git':
        return f'https://raw.githubusercontent.com/{repo}/{revision}/{name}'
    if provider == 'ollama':
        sha = part['sha256']
        require(name in (f'manifests-v2/ollama.com/{repo}/{revision}', f'blobs/sha256-{sha}'),
                'Ollama requires a pinned manifest or a digest-named layer.')
        return f'https://registry.ollama.ai/v2/{repo}/blobs/sha256:{sha}'
    token(name, FILE)
    if provider == 'pypi':
        pattern = r'https://files\.pythonhosted\.org/packages/[a-f0-9]{2}/[a-f0-9]{2}/[a-f0-9]{60}/'
        require(name.startswith(repo.replace('-', '_') + '-' + revision + '-') and name.endswith('.whl'),
                'Wheel project or version mismatch.')
        token(part['url'], pattern + re.escape(name))
        return part['url']
    return f'https://github.com/{repo}/releases/download/{revision}/{name}'


def _parse(key, row):
    fields(row, ['schema', 'component', 'label', 'provider', 'repo', 'revision', 'note', 'files'], ['recipe'])
    token(key)
    require(type(row['schema']) is int and row['schema'] == 1 and row['component'] in ('models', 'engines'),
            'Expected a model or engine file set.')
    provider, repo, revision = row['provider'], row['repo'], row['revision']
    token(provider)
    require(provider in PROVIDERS, 'Unknown file provider.')
    for field, limit in (('label', 120), ('note', 300)):
        text = row[field]
        require(isinstance(text, str) and text.isprintable() and 0 < len(text) <= limit, f'Invalid {field}.')
    url = _source(provider, repo, revision)
    parts = row['files']
    require(isinstance(parts, list) and 0 < len(parts) <= 4096, 'List the files to download.')
    steps = []
    for part in parts:
        fields(part, ['name', 'size', 'sha256'] + (['url'] if provider == 'pypi' else []))
        token(part['sha256'], SHA256)
        require(type(part['size']) is int and 0 < part['size'] <= 2**40, 'Invalid file size.')
        store.file_name(part['name'])
        steps.append(dict(part, url=_url(provider, repo, revision, part)))
    names = store._manifest(dict(fetch=steps))
    if provider == 'ollama':
        require(f'manifests-v2/ollama.com/{repo}/{revision}' in names, 'Missing Ollama manifest.')
    result = dict(id=key, kind='files', version=revision, label=row['label'], component=row['component'],
                  provider=provider, repo=repo, url=url, note=row['note'], fetch=steps)
    if 'recipe' in row:
        require(provider == 'hf' and row['component'] == 'models', 'A weight recipe requires Hugging Face model files.')
        weight_recipes.validate(row['recipe'], names)
        result['recipe'] = row['recipe']
    return result


def catalog():
    root = registry.ROOT / 'downloads'
    require(not root.is_symlink(), 'Invalid downloads directory.')
    items = {path.stem: _parse(path.stem, _read(path)) for path in sorted(root.glob('*.toml'))}
    names = [item['recipe']['model'] for item in items.values() if 'recipe' in item]
    require(len(names) == len(set(names)), 'Duplicate weight recipe name.')
    return items


def origin(recipe):
    if recipe['kind'] == 'files':
        provider, repo, revision = recipe['provider'], recipe['repo'], recipe['version']
        url = recipe['url']
    elif recipe['kind'] == 'models':
        provider, repo, revision = 'hf', recipe['identity'], recipe['revision']
        url = _source(provider, repo, revision)
    else:
        provider, revision = 'release', recipe['version']
        repo = '/'.join(recipe['fetch'][0]['url'].split('/')[3:5])
        url = _source(provider, repo, revision)
    return dict(source=PROVIDERS[provider], project=repo, revision=revision, url=url,
                reference=f'shoo/{recipe["id"]}@{recipe["version"]}', files_only=recipe['kind'] == 'files',
                note=recipe.get('note', ''), variant='')


def links(specs):
    path = registry.ROOT / 'origins.toml'
    if not path.exists():
        return {}
    mappings, recipes, files = _read(path), registry.bundled(), catalog()
    fields(mappings, [], ['models', 'engines', 'variants'])
    require(all(isinstance(value, dict) for value in mappings.values()), 'Invalid source mapping.')
    require(not files.keys() & (recipes.keys() | specs.keys() | registry.families(recipes).keys() | registry.LOCAL.keys()),
            'Duplicate download ID.')
    result = {}
    for kind in ('models', 'engines'):
        for local, value in mappings.get(kind, {}).items():
            require(specs.get(local, {}).get('kind') == kind, f'Unknown {kind} binding {local}.')
            token(value, rf'{ID}(?:@{FILE})?')
            name, _, version = value.partition('@')
            item = files.get(name) or recipes.get(name)
            if version and item and item['version'] != version:
                item = recipes.versions.get((name, version))
            require(item and item.get('component', item['kind']) == kind, f'Missing upstream for {local}.')
            result[local] = origin(item)
    for local, variant in mappings.get('variants', {}).items():
        require(local in result and variant in ('Prepared', 'Base', 'Weights', 'Library', 'Wheel', 'Source', 'Alternate'),
                f'Invalid upstream variant for {local}.')
        result[local]['variant'] = variant
    return result


def offer(recipe, data):
    name = recipe['id']
    current = data['active'].get(name)
    receipt = data['records'][current] if current else {}
    active = receipt.get('recipe', {})
    require(not active or active['kind'] == 'files', f'{name} already belongs to another installation.')
    target = receipt.get('storage', str(store.DATA)) if current else ''
    try:
        directory = str(store.root(current, receipt)) if current else ''
        error = ''
    except (OSError, ShooError) as exc:
        directory, error = '', str(exc)
    adapter = recipe.get('recipe', {}).get('adapter', 'Whisper' if name == 'whisper-large-ct2' else '')
    permissions = ('Weights only · the configured runtime is reused on launch.' if adapter else LIMITS)
    return dict(id=name, kind='files', label=recipe['label'], version=recipe['version'], component=recipe['component'],
                directory=directory, adapter=adapter,
                origin=origin(active or recipe), installed=active.get('version', ''), previous=name in data['previous'],
                installed_storage=target, permissions=permissions, sources=recipe['fetch'], trust='', dependency_error=error,
                bytes=sum(s['size'] for s in recipe['fetch']), dependencies=[], artifacts=[], engines=[])


def plan(recipe, reference, storage='', *, data=None):
    if data is None:
        data = store.read()
    op = offer(recipe, data)
    current = op['installed_storage']
    path, disk = store.destination(storage or current)
    require(not current or current == path, 'Use package move to relocate an existing download.')
    key = recipe['id']
    active = data['active'].get(key)
    if active:
        store.base_for(data['records'][active])
    op.update(reference=reference, storage=path, disk=disk, active=active, recipe='', artifact='', engine='')
    title = op['origin'] = origin(recipe)
    lines = [recipe['label'], title['reference'], title['url'], recipe['note'], '', op['permissions'],
             f'Files      {len(op["sources"])} · {op["bytes"] / 2**20:.1f} MiB before cache reuse',
             f'Storage    {path}', 'SHA-256    Required for every file']
    if op['adapter']:
        lines.insert(4, 'Recipe     Uses configured ' + op['adapter'] + ' on launch.')
        op['weight_recipe'] = recipe.get('recipe', {})
    if active:
        lines.append('The managed copy will be verified and repaired if necessary.')
    op['review'] = '\n'.join(lines)
    op['fingerprint'] = digest(op)
    return op


def install(operation):
    from . import packages

    key = operation['id']
    with store.locked() as data:
        recipe = catalog().get(key)
        require(recipe and plan(recipe, operation['reference'], operation['storage'], data=data) == operation,
                'The source, installation or disk changed. Review the download again.')
        current = operation['active']
        old = data['records'].get(current)
        valid = old and store.verify(current, old)
        if valid and old['recipe'] == recipe:
            return store.root(current, old)
        location = store.location(operation['storage'], operation['disk'])
        generation, files = store.stage(recipe, [], location=location)
        data['records'][generation] = dict(recipe=recipe, files=files, artifacts=[], **location)
        committing = False
        try:
            with packages._switch(data, {key: generation}, 'files'):
                if valid:
                    data['previous'][key] = {key: current}
                committing = True
                store.save(data)
        finally:
            if not committing:
                shutil.rmtree(store.root(generation, location))
        return store.root(generation, location)
