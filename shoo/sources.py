"""Review and merge declarative metadata. Explicit GitHub requests only fetch metadata."""

from urllib.parse import quote
from pathlib import Path

import urllib.request
import http.client
import hashlib
import fcntl
import json
import stat
import time
import os
import re

from .registry import require, digest, token, FILE, LIMIT, ID
from . import ShooError, registry

MAX_CATALOG = 8 << 20
COMMIT = r'[a-f0-9]{40}'
REPOSITORY = r'[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}'
REMOTE_PATH = re.compile(rf'registry/(models|engines|mcp)/({ID})(?:/versions/({FILE}))?/(package|install)\.toml')


def directory():
    return Path(os.environ.get('XDG_DATA_HOME', Path.home() / '.local/share')) / 'shoo/registry-v1'


def entries():
    """Only read the saved snapshot. Never follow links back to a source."""
    root = directory()
    try:
        if not root.exists():
            return []
        info = root.lstat()
        require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077,
                f'Expected a private metadata directory owned by you at {root}.')
        index = root / 'catalog.json'
        if not index.exists() and not index.is_symlink():
            return []
        info = index.lstat()
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077,
                f'Expected a private metadata file owned by you at {index}.')
        data = json.loads(registry.read_limited(index, MAX_CATALOG))
        require(data['schema'] == 1 and isinstance(data['entries'], list), 'Unsupported catalog format.')
        for item in data['entries']:
            registry.validate(item['recipe'])
            require(type(item['current']) is bool and isinstance(item['source'], str), 'Invalid catalog record.')
        return data['entries']
    except (OSError, KeyError, TypeError, ValueError, RecursionError, AttributeError) as exc:
        raise ShooError(f'Could not read the local catalog · {exc}') from None


def _review(source, incoming, forget=''):
    """Build the exact future state without writing files or resolving any URLs."""
    from . import packages

    recipes = registry.bundled()
    previous = entries()
    base = digest([list(recipes.values()), list(recipes.versions.values()), previous])
    retained = {}
    owners = {}
    changes, conflicts, names = [], [], []
    for item in previous:
        recipe = item['recipe']
        key, version = recipe['id'], recipe['version']
        if key == forget:
            names.append(f'{key}@{version}')
            continue
        retained[key, version] = item
        recipes.add(recipe, current=item['current'])
        if item['current']:
            owners[key] = item['source']
    if forget:
        require(names, f'No imported metadata for {forget}.')
        changes.append(f'Forget metadata for {forget}. Keep installed files.')
    for item in incoming:
        recipe = registry.validate(item['recipe'])
        key, version = recipe['id'], recipe['version']
        ident = (key, version)
        names.append(f'{key}@{version}')
        current = recipes.get(key)
        existing = recipes.versions.get(ident)
        if current and current['version'] == version:
            existing = current
        require(not existing or digest(existing) == digest(recipe),
                f'{key}@{version} has different contents. Publish an updated package version.')
        if existing and (not item['current'] or existing == current):
            continue
        if current and item['current']:
            conflicts.append(f'{key}@{current["version"]} from {owners.get(key, "bundled registry")} '
                             f'would be replaced by {key}@{version}.')
            old = (key, current['version'])
            if old in retained:
                if current['kind'] == 'engines':
                    retained[old] = retained[old] | {'current': False}
                else:
                    del retained[old]
        recipes.add(recipe, current=item['current'])
        retained[ident] = dict(source=item.get('source', source), recipe=recipe, current=item['current'])
        action = 'Select' if item['current'] else 'Keep alongside current build'
        changes.append(f'{action} {key}@{version} · {recipe["label"]}')
    packages.validate_profiles(registry.check_graph(recipes))
    snapshot = dict(schema=1, entries=list(retained.values()))
    require(len(json.dumps(snapshot, ensure_ascii=False).encode()) <= MAX_CATALOG, 'Imported catalog is too large.')
    review = dict(source=source, packages=names, changes=changes, conflicts=conflicts, recipes=incoming, forget=forget)
    return review | dict(id=digest([base, review])), snapshot


def preview_local(path):
    path = Path(path).expanduser().absolute()
    if path.is_dir() and not path.is_symlink():
        path /= 'package.toml'
    require(path.suffix == '.toml' and not path.parent.is_symlink() and str(path).isprintable(),
            'Select a local package.toml in a regular directory.')
    try:
        recipe = registry.read_recipe(path)
    except OSError as exc:
        raise ShooError(f'Could not open the local manifest · {exc}') from None
    return _review(f'local {path}', [dict(recipe=recipe, current=True)])[0]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ShooError('GitHub registry redirects are disabled.')


def _get(url, limit, deadline, *, accept=None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    request = urllib.request.Request(url, headers={'User-Agent': 'Shoo-registry'})
    if accept:
        request.add_header('Accept', accept)
    data = bytearray()
    try:
        with opener.open(request, timeout=10) as response:
            require(response.status == 200, 'GitHub did not return a full response.')
            while True:
                require(time.monotonic() < deadline, 'GitHub metadata request timed out.')
                chunk = response.read1(min(limit + 1 - len(data), 65536))
                if not chunk:
                    break
                data.extend(chunk)
                require(len(data) <= limit, 'GitHub metadata exceeds the size limit.')
    except (OSError, http.client.HTTPException) as exc:
        raise ShooError(f'Could not read public GitHub metadata · {exc}') from None
    return bytes(data)


def _git_object(api, key, deadline, *, tree=False):
    path = f'{api}/{"trees" if tree else "commits"}/{key}'
    data = json.loads(_get(path + ('?recursive=1' if tree else ''), MAX_CATALOG if tree else LIMIT, deadline))
    require(data.get('url', path).lower() == path.lower(), 'GitHub returned a different repository or object.')
    if tree:
        require(data['sha'] == key and data['truncated'] is False, 'Incomplete or mismatched Git tree.')
    else:
        require(data['sha'] == key, 'GitHub returned a different commit.')
    return data


def _github(repo, commit, *, package=None, deadline=None):
    """Fetch only pinned TOML blobs. A package selector limits reads to one manifest."""
    if deadline is None:
        deadline = time.monotonic() + 90
    api = f'https://api.github.com/repos/{repo}/git'
    ref = _git_object(api, commit, deadline)
    tree = ref['tree']['sha']
    token(tree, COMMIT)
    listing = _git_object(api, tree, deadline, tree=True)
    groups = {}
    size = 0
    root = (None, None, None)
    for entry in listing['tree']:
        match = REMOTE_PATH.fullmatch(entry['path'])
        if match:
            kind, key, version, role = match.groups()
            if package is not None and version:
                continue
            require(kind == 'engines' or not version, 'Only engine builds allow version folders.')
        elif package is not None and entry['path'] in ('package.toml', 'install.toml'):
            kind, key, version = root
            role = entry['path'].split('.')[0]
        else:
            continue
        require(entry['type'] == 'blob' and entry['mode'] in ('100644', '100755'),
                'GitHub package manifests must be regular files.')
        token(entry['sha'], COMMIT)
        require(type(entry['size']) is int and 0 < entry['size'] <= LIMIT, 'Invalid manifest size.')
        size += entry['size']
        group = groups.setdefault((kind, key, version), {})
        require(role not in group and len(groups) <= 256 and size <= MAX_CATALOG,
                'Duplicate manifest or oversized GitHub catalog.')
        group[role] = entry
    require(groups, 'No package manifests at this commit.')
    if package is not None:
        choices = [ident for ident, files in groups.items() if 'package' in files
                   and (not package or ident[1] == package)]
        if 'package' in groups.get(root, {}) and (not package or not choices):
            choices = [root]
        require(choices, f'No package named {package} at this commit.' if package else 'Missing package.toml.')
        require(len(choices) == 1, 'Select one GitHub package by ID · ' +
                ', '.join(sorted(key for _, key, _ in choices if key)))
        groups = {choices[0]: groups[choices[0]]}
    result = []
    for (kind, key, version), group in groups.items():
        require('package' in group, f'Missing package.toml for {key or repo}.')
        require(not version or (kind, key, None) in groups, f'Missing primary engine manifest for {key}.')
        blobs = {}
        for role, entry in group.items():
            body = _get(f'https://raw.githubusercontent.com/{repo}/{commit}/{entry["path"]}', entry['size'], deadline)
            # Check the object ID from the pinned tree. The approval digest below uses SHA-256.
            git_blob = b'blob %d\0' % len(body) + body
            require(len(body) == entry['size'] and hashlib.sha1(git_blob, usedforsecurity=False).hexdigest() == entry['sha'],
                    'Manifest differs from the pinned Git object.')
            blobs[role] = body
        recipe = registry.parse(blobs['package'], blobs.get('install'))
        if key:
            require(recipe['kind'] == kind and recipe['id'] == key and (not version or recipe['version'] == version),
                    f'Manifest fields do not match the GitHub path for {key}.')
        require(not package or recipe['id'] == package, f'No package named {package} at this commit.')
        result.append(dict(recipe=recipe, current=not version))
    return result


def github_manifest(repo, revision='', *, package=''):
    """Resolve a public package reference without importing or installing anything."""
    require(isinstance(repo, str) and re.fullmatch(REPOSITORY, repo), 'Use a public GitHub owner/repository identifier.')
    require(isinstance(package, str) and (not package or re.fullmatch(ID, package)), 'Invalid package ID.')
    require(isinstance(revision, str) and (not revision or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.+-]{0,127}', revision)
            and '..' not in revision and not revision.endswith(('.', '.lock'))), 'Supply a GitHub tag or commit SHA.')
    deadline = time.monotonic() + 90
    try:
        commit = revision.lower()
        if not re.fullmatch(COMMIT, commit):
            # Use explicit tag references to avoid resolving a branch with the same name.
            ref = 'HEAD' if revision in ('', 'HEAD') else quote('tags/' + revision, safe='')
            raw = _get(f'https://api.github.com/repos/{repo}/commits/{ref}', 64, deadline,
                       accept='application/vnd.github.sha')
            commit = raw.decode('ascii').strip()
            require(re.fullmatch(COMMIT, commit), 'GitHub did not resolve the reference to a full commit SHA.')
        manifest, = _github(repo, commit, package=package, deadline=deadline)
        return manifest['recipe'], commit
    except (KeyError, TypeError, ValueError, RecursionError, AttributeError) as exc:
        raise ShooError(f'Invalid GitHub metadata · {exc}') from None


def preview_github(repo, commit):
    require(isinstance(repo, str) and re.fullmatch(REPOSITORY, repo), 'Use a public GitHub owner/repository identifier.')
    require(isinstance(commit, str) and re.fullmatch(COMMIT, commit), 'Supply the full 40-character commit SHA.')
    try:
        incoming = _github(repo, commit)
    except (KeyError, TypeError, ValueError, RecursionError, AttributeError) as exc:
        raise ShooError(f'Invalid GitHub metadata · {exc}') from None
    return _review(f'github {repo}@{commit}', incoming)[0]


def apply(plan, *, expected):
    """Approve a snapshot and its base. Never reopen paths supplied by an imported recipe."""
    from . import runtime

    require(expected and plan['id'] == expected, 'Review the registry plan before confirming its SHA-256.')
    root = directory()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        checked, snapshot = _review(plan['source'], plan['recipes'], plan['forget'])
        require(checked == plan, 'The catalog or plan changed. Review it again.')
        if plan['changes']:
            runtime.write_json(root / 'catalog.json', snapshot)
        return f'Registry changes applied · {len(plan["changes"])}'
    finally:
        os.close(fd)


def add_cli(commands):
    cli = commands.add_parser('registry', help='Import local packages or sync a pinned GitHub catalog')
    sub = cli.add_subparsers(dest='operation', required=True)
    sub.add_parser('list', help='List imported package manifests')
    for operation in ('import', 'sync', 'forget'):
        cmd = sub.add_parser(operation, help={'import': 'Review a local package.toml',
                                             'sync': 'Review public GitHub registry metadata',
                                             'forget': 'Forget imported metadata, keeping installed files'}[operation])
        if operation == 'sync':
            cmd.add_argument('repo', metavar='OWNER/REPO')
            cmd.add_argument('commit', metavar='COMMIT_SHA')
        elif operation == 'import':
            cmd.add_argument('path', metavar='PACKAGE_TOML')
        else:
            cmd.add_argument('name', metavar='ID')
        cmd.add_argument('--approve', metavar='SHA256', help='Apply the reviewed metadata changes')


def run_cli(args):
    if args.operation == 'list':
        for item in entries():
            recipe = item['recipe']
            print(f'{recipe["id"]}@{recipe["version"]}   {item["source"]}')
        return 0
    if args.operation == 'import':
        plan = preview_local(args.path)
    elif args.operation == 'sync':
        plan = preview_github(args.repo, args.commit)
    else:
        token(args.name, ID)
        plan = _review('forget', [], args.name)[0]
    if args.approve:
        print(apply(plan, expected=args.approve))
    else:
        print(json.dumps({key: value for key, value in plan.items() if key != 'recipes'}, indent=2, ensure_ascii=False))
    return 0
