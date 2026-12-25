"""Registry v1. Reading and resolving the graph always stays offline."""

from urllib.parse import urlsplit
from pathlib import Path

import hashlib
import tomllib
import json
import stat
import os
import re

from . import ShooError, accelerators

ROOT = Path(__file__).resolve().parents[1] / 'registry'
LIMIT = 1 << 20
KINDS = ('models', 'engines', 'mcp')
ID = r'[a-z0-9][a-z0-9_-]{0,62}'
FILE = r'[A-Za-z0-9][A-Za-z0-9_.+-]{0,199}'
SHA256 = r'[0-9a-f]{64}'
WHISPER = 'whisper-local'
WHISPER_FILES = {'model.bin', 'config.json', 'tokenizer.json', 'vocabulary.txt'}
WHISPER_V3_FILES = {'model.bin', 'config.json', 'tokenizer.json', 'vocabulary.json', 'preprocessor_config.json'}
LOCAL = {WHISPER: dict(id=WHISPER, kind='local', adapter='Whisper', version='local',
                       requirements=dict(device='cpu_or_cuda', adapter=WHISPER))}
LOCAL.update(accelerators.LOCAL)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def require(value, message):
    if not value:
        raise ShooError(message)


def token(value, pattern=ID):
    require(isinstance(value, str) and re.fullmatch(pattern, value), f'Invalid field value {value!r}.')


def fields(data, required, optional=()):
    require(isinstance(data, dict), 'Expected a table.')
    missing = set(required) - data.keys()
    extra = data.keys() - set(required) - set(optional)
    require(not missing and not extra,
            f'Missing fields {sorted(missing)} · unknown fields {sorted(extra)}')


def records(items, key='id'):
    require(isinstance(items, list) and items, 'Expected a nonempty list.')
    names = set()
    for entry in items:
        require(isinstance(entry, dict), 'Expected an array of tables.')
        require(key in entry, f'Expected {key} in every entry.')
        value = entry[key]
        token(value, FILE if key == 'name' else ID)
        require(value not in names, f'Duplicate ID {value}.')
        names.add(value)
    return items


def source(url, recipe, name, *, release=None):
    """Only direct versioned issuer URLs. Redirects get their own check at fetch time."""
    parsed = urlsplit(url)
    require(parsed.scheme == 'https' and not parsed.query and not parsed.fragment
            and not any(c.isspace() for c in url), 'Use a direct HTTPS URL without query parameters.')
    if recipe['kind'] == 'models':
        prefix = f"/{recipe['identity']}/resolve/{recipe['revision']}/"
        parts = parsed.path.removeprefix(prefix).split('/')
        require(parsed.netloc == 'huggingface.co' and parsed.path.startswith(prefix)
                and parts[-1] == name and all(re.fullmatch(FILE, part) for part in parts),
                'Use a Hugging Face resolve URL with the exact revision and filename.')
    else:
        suffix = re.escape(f"/releases/download/{release or recipe['version']}/{name}")
        require(parsed.netloc == 'github.com' and re.fullmatch(f'/{FILE}/{FILE}' + suffix, parsed.path),
                'Use the upstream GitHub release URL with the exact version and filename.')


def _profiles(recipe, artifacts):
    for profile in records(recipe['profiles']) if 'profiles' in recipe else ():
        fields(profile, ['id', 'label', 'options', 'match', 'evidence'], ['artifact', 'engine', 'source'])
        require(profile['id'] not in ('default', 'best') and not re.fullmatch(r'ctx[0-9]+', profile['id']),
                'This profile name is reserved.')
        require(profile['evidence'] in ('verified', 'third_party', 'candidate'), 'Invalid profile evidence type.')
        if profile['evidence'] != 'candidate':
            url = urlsplit(profile.get('source', ''))
            require(url.scheme == 'https' and url.hostname and not url.username and not url.password,
                    'Provide an HTTPS link to the profile report.')
        fields(profile['match'], [], ['gpu', 'min_vram'])
        token(profile['match'].get('gpu', 'any'), r'[^\x00-\x1f]{1,120}')
        require(type(profile['match'].get('min_vram', 0)) is int and profile['match'].get('min_vram', 0) >= 0,
                'Invalid VRAM requirement in profile.')
        require(any(profile.get('artifact', item['id']) == item['id']
                    and ('engine' not in profile or profile['engine'] in item['engines']) for item in artifacts),
                'No build matches this profile.')
        token(profile['label'], r'[^\x00-\x1f]{1,120}')
        require(isinstance(profile['options'], dict) and profile['options']
                and all(type(value) in (str, int, float) for value in profile['options'].values()),
                'Invalid profile settings.')


def validate(recipe):
    common = ['schema', 'id', 'label', 'kind', 'version', 'fetch']
    kind = recipe['kind']
    require(type(recipe['schema']) is int and recipe['schema'] == 1 and kind in KINDS, 'Invalid schema version or package type.')
    token(recipe['id'])
    token(recipe['version'], FILE)
    require(recipe['id'] not in LOCAL, 'This ID is reserved for a local adapter.')
    token(recipe['label'], r'[^\x00-\x1f]{1,120}')
    files = set()
    if kind == 'models':
        fields(recipe, common + ['identity', 'revision', 'artifacts'], ['profiles', 'defaults'])
        token(recipe['identity'], f'{FILE}/{FILE}')
        token(recipe['revision'], r'[a-f0-9]{40}')
        artifacts = records(recipe['artifacts'])
        for artifact in artifacts:
            fields(artifact, ['id', 'files', 'quant', 'engines'], ['projector'])
            token(artifact['quant'], FILE)
            require(isinstance(artifact['files'], list) and artifact['files'], 'List the files that make up the artifact.')
            accelerator = accelerators.accepts(artifact)
            local = artifact['engines'] == {WHISPER: 'local'}
            if local:
                names = set(artifact['files'])
                require(len(artifacts) == 1 and 'projector' not in artifact and len(artifact['files']) == len(names)
                        and names in (WHISPER_FILES, WHISPER_V3_FILES),
                        'Local Whisper requires a complete CTranslate2 file set with a text or JSON vocabulary.')
            for name in artifact['files']:
                token(name, FILE)
                require(local or accelerator or name.endswith('.gguf'), 'This adapter requires GGUF files.')
                files.add(name)
            if 'projector' in artifact:
                require(artifact['projector'] in artifact['files'][1:], 'The projector is missing from the artifact.')
            require(isinstance(artifact['engines'], dict) and artifact['engines'], 'Specify at least one engine build.')
            for engine, version in artifact['engines'].items():
                token(engine)
                token(version, FILE)
                require(local or accelerator or engine not in LOCAL, 'Local Whisper accepts CTranslate2 data only.')
        _profiles(recipe, artifacts)
        defaults = recipe.get('defaults', {})
        fields(defaults, [], ['cpu', 'cuda'])
        for choice in defaults.values():
            fields(choice, [], ['artifact', 'engine', 'preset'])
            require(choice, 'Set at least one default.')
            for value in choice.values():
                token(value)
    else:
        from .dependencies import PYTHON

        fields(recipe, common + ['entry', 'adapter', 'requirements'], ['dependencies', 'args'] if kind == 'mcp'
               else ['dependencies'])
        if 'dependencies' in recipe:
            refs = recipe['dependencies']
            require(isinstance(refs, list) and len(refs) == 1 and isinstance(refs[0], str) and PYTHON.fullmatch(refs[0]),
                    'Specify one compatible Python provider.')
        allowed = ('stdio',) if kind == 'mcp' else ('llama.cpp', 'PrismML', 'Glimmer')
        require(recipe['adapter'] in allowed, 'No sandbox adapter available.')
        token(recipe['entry'], FILE)
        require(isinstance(recipe.get('args', []), list), 'Expected a list of arguments.')
        for arg in recipe.get('args', []):
            token(arg, r'[^\x00-\x1f]{1,256}')
        req = recipe['requirements']
        fields(req, ['arch', 'device'], ['min_cuda', 'min_cc', 'min_vram'])
        require(req['arch'] in ('x86_64', 'aarch64') and req['device'] in ('cpu', 'cuda'), 'Unsupported platform.')
        if kind == 'mcp':
            require(req['device'] == 'cpu', 'MCP packages must use the CPU.')
        for key in ('min_cuda', 'min_cc'):
            if key in req:
                token(req[key], r'[0-9]+\.[0-9]+')
        require(type(req.get('min_vram', 0)) is int and req.get('min_vram', 0) >= 0, 'Specify VRAM in MiB.')
    steps = records(recipe['fetch'], 'name')
    for item in steps:
        fields(item, ['name', 'url', 'sha256', 'size'], ['release'] if kind == 'engines' else [])
        if 'release' in item:
            token(item['release'], FILE)
        token(item['sha256'], SHA256)
        require(type(item['size']) is int and 0 < item['size'] <= 2**40, 'Invalid file size.')
        source(item['url'], recipe, item['name'], release=item.get('release'))
        if kind != 'models':
            require(item['name'].endswith('.tar.gz'), 'Engine and MCP packages require a tar.gz archive.')
    if kind == 'models':
        require(files == {step['name'] for step in steps}, 'Files in install.toml do not match the artifact list.')
    digest(recipe)  # Reject TOML dates, NaN and infinity.
    return recipe


class Recipes(dict):
    """Normal lookup returns the current recipe. Other engine builds stay addressable."""

    def __init__(self):
        super().__init__()
        self.versions = {}

    def add(self, recipe, *, current=True):
        name, version = recipe['id'], recipe['version']
        if name in self:
            require(self[name]['kind'] == recipe['kind'], f'Package type conflict for {name}.')
            if self[name]['version'] == version:
                require(digest(self[name]) == digest(recipe), f'Conflicting manifest for {name} {version}.')
        if not current:
            require(recipe['kind'] == 'engines', 'Only engines support alternate versions.')
        if recipe['kind'] == 'engines':
            old = self.versions.get((name, version))
            require(not old or digest(old) == digest(recipe), f'Conflicting build for {name} {version}.')
            self.versions[name, version] = recipe
        if current:
            self[name] = recipe


def build(recipes, key, version):
    dep = LOCAL.get(key) or getattr(recipes, 'versions', {}).get((key, version)) or recipes.get(key, {})
    require(dep.get('kind') in ('engines', 'local') and dep['version'] == version,
            f'Package requires missing build {key} {version}.')
    return dep


def check_graph(recipes):
    """Defaults must resolve to a declared artifact, device and compatible preset."""
    families(recipes)
    for name, recipe in recipes.items():
        combinations = []
        for artifact in recipe.get('artifacts', []):
            for key, version in artifact['engines'].items():
                dep = build(recipes, key, version)
                combinations.append((artifact['id'], key, dep['requirements']['device']))
        for device, choice in recipe.get('defaults', {}).items():
            preset = choice.get('preset', 'default')
            profile = next((p for p in recipe.get('profiles', []) if p['id'] == preset), {})
            require(profile or preset == 'default', f'{name} has no profile {preset}.')
            require(any(target in (device, 'cpu_or_cuda')
                        and all(item.get('artifact', aid) == aid and item.get('engine', key) == key
                                for item in (choice, profile))
                        for aid, key, target in combinations), f'Invalid default for {name} on {device}.')
    return recipes


def read_limited(path, limit=LIMIT):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_size <= limit, f'Invalid or oversized file {path.name}.')
        data = stream.read(limit + 1)
        require(len(data) <= limit, f'File too large: {path.name}.')
        return data


def families(recipes):
    """Named engine groups select from compatible, independently versioned builds."""
    require(not ROOT.is_symlink(), 'The bundled registry cannot be a symlink.')
    try:
        table = tomllib.loads(read_limited(ROOT / 'engines.toml').decode())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError) as exc:
        raise ShooError(f'Invalid engine family manifest · {exc}') from None
    used = set()
    variants = getattr(recipes, 'versions', {})
    for name, members in table.items():
        token(name)
        require(name not in recipes and name not in LOCAL, f'Conflicting engine family ID {name}.')
        require(isinstance(members, list) and members, f'Specify builds for engine family {name}.')
        adapters = set()
        for key in members:
            token(key)
            require(key not in used, f'Duplicate engine build {key}.')
            used.add(key)
            package = recipes.get(key, {})
            require(package.get('kind') == 'engines', f'Unknown engine build {key} in {name}.')
            adapters.add(package['adapter'])
        adapters.update(build['adapter'] for (key, _), build in variants.items() if key in members)
        require(len(adapters) == 1, f'All builds of {name} must use one adapter.')
    return table


def _libraries(recipe):
    """Expand local pinned archives once, keeping the resulting receipt self-contained."""
    dependencies = recipe.pop('dependencies')
    require(recipe['kind'] == 'engines' and isinstance(dependencies, list),
            'Only native engine packages may declare a list of library dependencies.')
    folder = ROOT / 'libraries'
    require(not ROOT.is_symlink() and not folder.is_symlink(), 'Library directories cannot be symlinks.')
    files, seen = [], set()
    size = 0
    for ref in dependencies:
        token(ref, rf'shoo/{ID}@{FILE}')
        name, version = ref.removeprefix('shoo/').split('@')
        require(name not in seen, f'Duplicate library dependency {name}.')
        seen.add(name)
        try:
            raw = read_limited(folder / f'{name}@{version}.toml')
        except OSError as exc:
            raise ShooError(f'Library {ref} unavailable · {exc.strerror}') from None
        size += len(raw)
        require(size <= LIMIT, 'Library metadata exceeds the size limit.')
        library = tomllib.loads(raw.decode())
        fields(library, ['fetch'])
        for step in records(library['fetch'], 'name'):
            require(step.pop('release', version) == version, f'Library release does not match {ref}.')
            if version != recipe['version']:
                step['release'] = version
            files.append(step)
    recipe['fetch'] = files + records(recipe['fetch'], 'name')


def parse(metadata, installer=None):
    try:
        recipe = tomllib.loads(metadata.decode())
        if installer is not None:
            script = tomllib.loads(installer.decode())
            fields(script, ['fetch'])
            require('fetch' not in recipe, 'Specify fetch either inline or in install.toml.')
            recipe.update(script)
        if 'dependencies' in recipe:
            from .dependencies import PYTHON
            deps = recipe['dependencies']
            require(isinstance(deps, list) and deps and all(isinstance(s, str) for s in deps), 'Invalid dependencies.')
            recipe['dependencies'] = [ref for ref in deps if not PYTHON.fullmatch(ref)]
            if recipe['dependencies']:
                _libraries(recipe)
            virtual = [ref for ref in deps if PYTHON.fullmatch(ref)]
            if virtual:
                recipe['dependencies'] = virtual
        return validate(recipe)
    except (TypeError, KeyError, ValueError, AttributeError, RecursionError) as exc:
        raise ShooError(f'Invalid package manifest · {exc}') from None


def read_recipe(path):
    installer = path.with_name('install.toml')
    require(path != installer and not installer.is_symlink(), 'Invalid installer file.')
    return parse(read_limited(path), read_limited(installer) if installer.exists() else None)


def bundled():
    require(not ROOT.is_symlink() and not (ROOT / 'libraries').is_symlink(), 'Invalid registry directory.')
    recipes = Recipes()
    for folder in sorted(ROOT.glob('*/*')):
        if not folder.is_dir():
            continue
        try:
            require(not folder.is_symlink() and not folder.parent.is_symlink(), 'Package directories cannot be symlinks.')
            recipe = read_recipe(folder / 'package.toml')
            name = recipe['id']
            require(name == folder.name and recipe['kind'] == folder.parent.name, 'Package ID or type does not match its directory.')
            require(name not in recipes, f'Duplicate package ID {name}.')
            recipes.add(recipe)
            versions = folder / 'versions'
            if versions.exists():
                require(versions.is_dir() and not versions.is_symlink(), 'Invalid versions folder.')
                for entry in sorted(versions.iterdir()):
                    require(entry.is_dir() and not entry.is_symlink(), 'Invalid engine version folder.')
                    other = read_recipe(entry / 'package.toml')
                    require(other['id'] == name and other['version'] == entry.name, 'Build path mismatch.')
                    recipes.add(other, current=False)
        except (ShooError, OSError) as exc:
            raise ShooError(f'{folder}: {exc}') from None
    families(recipes)
    return recipes


def load():
    from . import sources

    recipes = bundled()
    for item in sources.entries():
        recipes.add(item['recipe'], current=item['current'])
    return check_graph(recipes)
