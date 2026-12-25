"""Resolve a public Hub model to a pinned, data-only Shoo manifest on explicit request."""

from collections import Counter
from urllib.parse import quote

import urllib.request
import urllib.error
import http.client
import hashlib
import time
import json
import re

from .registry import require, digest, token, WHISPER_FILES, WHISPER, SHA256, FILE
from . import accelerators, ShooError, registry

HOST = 'https://huggingface.co'
COMMIT = r'[a-f0-9]{40}'
PART = r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}'
SPLIT = re.compile(r'(.+)-(\d{5})-of-(\d{5})$')
QUANT = re.compile(r'(?:^|[-._])((?:[ITM]?Q\d{1,2}|BF16|F(?:P)?(?:16|32))(?:_[A-Z0-9]+)*)$', re.I)
PROJECTOR = re.compile(r'(?:^|[-._])mmproj(?=[-._]|$)', re.I)


def package_id(repo):
    token(repo, f'{PART}/{PART}')
    require('..' not in repo and not any(p.endswith('.') for p in repo.split('/')), 'Invalid Hugging Face model ID.')
    label = re.sub('[^a-z0-9]+', '-', repo.lower())[:42].strip('-')
    return f'hf-{label}-{digest(repo)[:16]}'


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ShooError('Hugging Face metadata redirects are disabled.')


def _get(path, limit, deadline):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    request = urllib.request.Request(HOST + path, headers={'User-Agent': 'Shoo-registry'})
    data = bytearray()
    try:
        require(time.monotonic() < deadline, 'Hugging Face metadata request timed out.')
        with opener.open(request, timeout=10) as response:
            require(response.status == 200, 'Hugging Face did not return a full response.')
            while True:
                chunk = response.read1(min(limit + 1 - len(data), 65536))
                require(time.monotonic() < deadline, 'Hugging Face metadata request timed out.')
                if not chunk:
                    break
                data.extend(chunk)
                require(len(data) <= limit, 'Hugging Face metadata exceeds the size limit.')
    except urllib.error.HTTPError as error:
        with error:
            raise ShooError(f'Could not read public Hugging Face metadata · HTTP {error.code}') from None
    except (OSError, http.client.HTTPException) as exc:
        raise ShooError(f'Could not read public Hugging Face metadata · {exc}') from None
    return bytes(data)


def _fetch(repo, commit, file, deadline):
    path = file['rfilename']
    for part in path.split('/'):
        token(part, FILE)
    size = file['size']
    require(type(size) is int and 0 < size <= 2**40, f'Invalid file size for {path}.')
    if lfs := file.get('lfs'):
        reported = lfs.get('size', size)
        require(type(reported) is int and reported == size, f'Inconsistent file size for {path}.')
        sha = lfs.get('sha256')
        token(sha, SHA256)
    else:
        # Only small metadata from the fixed Whisper allowlist may be read during review.
        require(path in WHISPER_FILES - {'model.bin'} and size <= 4 * registry.LIMIT,
                f'Missing upstream SHA-256 for {path}. Supply a pinned package.toml.')
        token(file.get('blobId'), COMMIT)
        blob = _get(f'/{repo}/raw/{commit}/{path}', size, deadline)
        git_blob = b'blob %d\0' % len(blob) + blob
        require(len(blob) == size and hashlib.sha1(git_blob, usedforsecurity=False).hexdigest() == file['blobId'],
                f'Pinned metadata mismatch for {path}.')
        sha = hashlib.sha256(blob).hexdigest()
    return dict(name=path.split('/')[-1], size=size, sha256=sha, url=f'{HOST}/{repo}/resolve/{commit}/{path}')


def _gguf(steps, engines):
    if engines is None:
        recipes = registry.load()
        engines = {key: recipes[key]['version'] for key in ('llama-cpu', 'llama-cuda')
                   if key in recipes and recipes[key]['kind'] == 'engines' and recipes[key]['adapter'] == 'llama.cpp'}
    require(engines, 'Install a llama.cpp engine manifest before importing GGUF weights.')
    groups, projectors = {}, []
    for step in steps:
        name = step['name']
        folder = step['url'].rsplit('/', 1)[0]
        stem = name[:-5]
        if PROJECTOR.search(stem):
            require(not SPLIT.fullmatch(stem), 'Split projectors need an explicit package.toml.')
            projectors.append((folder, name))
        elif match := SPLIT.fullmatch(stem):
            prefix, index, count = match.groups()
            groups.setdefault((folder, prefix), []).append((int(index), int(count), name))
        else:
            require(not re.search(r'-\d+-of-\d+$', stem), f'Unsupported shard name {name}.')
            groups.setdefault((folder, stem), []).append((1, 1, name))
    require(groups, 'No model weights found alongside the GGUF projector.')
    variants = []
    for (folder, stem), parts in groups.items():
        parts.sort()
        require(all(index == i and count == len(parts) for i, (index, count, _) in enumerate(parts, 1)),
                f'Incomplete or ambiguous split GGUF weights for {stem}.')
        quant = QUANT.search(stem)
        variant = dict(id=quant[1].lower() if quant else 'gguf', quant=quant[1].upper() if quant else 'unknown',
                       files=[name for _, _, name in parts], engines=engines.copy())
        if projectors:
            local = [p for directory, p in projectors if folder == directory]
            choices = local or [p for _, p in projectors]
            exact = [p for p in choices if PROJECTOR.sub('', p[:-5]).strip('-._').lower() == stem.lower()]
            choices = exact or choices
            require(len(choices) == 1, f'Ambiguous vision projector for {stem}. Use an explicit package.toml.')
            variant['projector'] = choices[0]
            variant['files'].append(choices[0])
        variants.append(variant)
    return _unique_ids(variants)


def _unique_ids(variants):
    ids = Counter(v['id'] for v in variants)
    for variant in variants:
        if ids[variant['id']] > 1:
            variant['id'] += '-' + digest(variant['files'])[:12]
    return variants


def _packs(steps, adapter):
    """Each native pack is standalone. The runtime never consumes an adjacent model script."""
    versions = {adapter: accelerators.LOCAL[adapter]['version']}
    variants = []
    for step in steps:
        stem = step['name'].rsplit('.', 1)[0]
        require(not SPLIT.fullmatch(stem), 'Split accelerator packs need a separate adapter.')
        quant = re.search(r'(?:^|[-.])(INT4-Q4_K|NVFP4|MXFP8)$', stem, re.I) or QUANT.search(stem)
        name = quant[1].upper() if quant else 'unknown'
        variants.append(dict(id=name.lower() if quant else 'pack', quant=name,
                             files=[step['name']], engines=versions.copy()))
    return _unique_ids(variants)


def _resolve(repo, revision, engines):
    key = package_id(repo)
    require(isinstance(revision, str) and len(revision) <= 128 and '..' not in revision
            and (not revision or all(re.fullmatch(FILE, p) for p in revision.split('/'))),
            'Invalid Hugging Face revision.')
    suffix = '/revision/' + quote(revision, safe='') if revision else ''
    deadline = time.monotonic() + 40
    metadata = json.loads(_get(f'/api/models/{repo}{suffix}?blobs=true', 8 * registry.LIMIT, deadline))
    require(metadata.get('id', metadata.get('modelId')) == repo, 'Mismatched Hugging Face model ID.')
    require(not metadata.get('private') and not metadata.get('gated'), 'Only public, ungated repositories are supported.')
    commit = metadata['sha']
    token(commit, COMMIT)
    if re.fullmatch(COMMIT, revision.lower()):
        require(commit == revision.lower(), 'Hugging Face returned a different commit.')
    siblings = metadata['siblings']
    require(isinstance(siblings, list) and 0 < len(siblings) <= 8192, 'Invalid or oversized Hugging Face file list.')
    files = {f['rfilename']: f for f in siblings}
    require(len(files) == len(siblings), 'Duplicate Hugging Face file path.')
    paths = sorted(path for path in files if path.endswith('.gguf'))
    adapter = next(iter(engines.keys() & accelerators.LOCAL.keys()), '') if engines else ''
    if adapter:
        require(engines == {adapter: accelerators.LOCAL[adapter]['version']}, 'Unknown accelerator build.')
    if adapter == 'strata':
        paths = [p for p in paths if re.match(r'(?i)muse[-_]glimmer[-_.]', p.rsplit('/', 1)[-1])]
        require(paths, 'Strata needs a Muse Glimmer GGUF.')
    elif adapter == 'basalt' or not paths and any(p.endswith('.basalt') for p in files):
        adapter = 'basalt'
        paths = sorted(p for p in files if p.endswith('.basalt'))
        require(paths, 'Basalt needs a .basalt pack.')
    whisper = not paths and WHISPER_FILES <= files.keys() and metadata.get('pipeline_tag') == 'automatic-speech-recognition'
    if whisper:
        tags = metadata.get('tags', [])
        require(isinstance(tags, list) and (metadata.get('library_name') == 'ctranslate2' or 'ctranslate2' in tags)
                and ('whisper' in tags or 'whisper' in repo.lower()),
                'Cannot confirm Whisper CTranslate2 format. Use a package manifest.')
        require(files['model.bin'].get('lfs'), 'Missing upstream SHA-256 for model.bin.')
        paths = sorted(WHISPER_FILES)
    require(paths, 'No supported GGUF or Whisper CTranslate2 weights or Basalt packs found. No files have been installed.')
    require(len(paths) <= 1024 and all(len(p) <= 1024 for p in paths),
            'Too many model files or oversized paths. Use a smaller package manifest.')
    steps = [_fetch(repo, commit, files[path], deadline) for path in paths]
    require(len({step['name'] for step in steps}) == len(steps), 'Duplicate filenames in model subdirectories.')
    if adapter:
        variants = _packs(steps, adapter)
    elif whisper:
        variants = [dict(id='ct2', quant='unknown', files=paths, engines={WHISPER: 'local'})]
    else:
        variants = _gguf(steps, engines)
    version = commit + '-' + digest([steps, variants])[:16]
    return registry.validate(dict(schema=1, id=key, kind='models', version=version, label=repo.split('/')[1],
                                  identity=repo, revision=commit, artifacts=variants, fetch=steps))


def manifest(repo, revision='', *, engines=None):
    """Read metadata only. A successful import neither installs files nor approves code."""
    try:
        return _resolve(repo, revision, engines)
    except (KeyError, TypeError, ValueError, RecursionError, AttributeError) as exc:
        raise ShooError(f'Invalid Hugging Face metadata · {exc}') from None
