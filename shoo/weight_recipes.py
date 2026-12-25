"""Use pinned weights with an existing Shoo engine. File manifests cannot provide commands."""

from pathlib import Path

import json
import os

from .registry import require, fields, digest, token, FILE
from . import catalog

SECTIONS = {'PrismML': 'bonsai', 'Glimmer': 'glimmer', 'llama.cpp': 'llama', 'vLLM': 'hyperqwen', 'ImageGen': 'imagegen'}
NATIVE = {'PrismML', 'Glimmer', 'llama.cpp'}
REPLACED = {'gpt-oss-20b': ('ollama/gpt-oss:20b',),
            'gpt-oss-20b-uncensored': (catalog.GPT_OSS_UNCENSORED, catalog.GPT_OSS_HERETIC_ALIAS)}


def match(models, reference):
    """Keep earlier client names and exact public references usable after installation."""
    name, _, version = reference.partition('@')
    for model in models.values():
        info = model.settings.get('package', {})
        if not info.get('data_only') or version and info['version'] != version:
            continue
        aliases = REPLACED.get(model.id, ())
        if (name in aliases or 'ollama/' + name in aliases
                or name in ('shoo/' + info['id'], 'hf/' + info['identity'])):
            return model


def validate(spec, names):
    fields(spec, ['model', 'adapter', 'quant'])
    engine = spec['adapter']
    token(spec['model'], r'[a-z0-9][a-z0-9_.-]{0,62}(?:/[a-z0-9][a-z0-9_.-]{0,62})?')
    require(isinstance(engine, str) and engine in SECTIONS, 'Unsupported weight adapter.')
    require(isinstance(spec['quant'], list) and spec['quant'], 'Specify the weight format.')
    for part in spec['quant']:
        token(part, FILE)
    if engine in NATIVE:
        require(all('/' not in n and n.endswith('.gguf') for n in names), 'Expected only flat GGUF files.')
        main, drafts, projectors = _gguf(names)
        require(len(main) == 1 and len(projectors) <= 1 and len(drafts) == int(engine == 'Glimmer'),
                'Expected one GGUF model, at most one projector and a draft only for Glimmer.')
    elif engine == 'vLLM':
        require({'config.json', 'tokenizer.json', 'model.safetensors.index.json'} <= names.keys()
                and all('/' not in n and n.endswith(('.safetensors', '.json', '.jinja')) for n in names),
                'vLLM snapshots require indexed Safetensors and text metadata only.')
    else:
        require(spec['model'].startswith('image/') and ('model_index.json' in names or 'manifest.json' in names),
                'ImageGen requires an image preset and model metadata.')


def _gguf(names):
    drafts = [n for n in names if 'dflash' in n.lower()]
    projectors = [n for n in names if 'mmproj' in n.lower()]
    return [n for n in names if n not in drafts and n not in projectors], drafts, projectors


def build(recipe, directory, settings, *, preview=False):
    spec = recipe['recipe']
    engine, key = spec['adapter'], spec['model']
    files = {f['name']: f['sha256'] for f in recipe['fetch']}
    validate(spec, files)
    section = SECTIONS[engine]
    options = dict(settings.get(section, {}))
    if engine == 'vLLM' and not options.get('launcher'):
        from . import vllm_store
        if recipe['id'] in vllm_store.SUPPORTED:
            return vllm_store.model(recipe, directory, preview=preview)
    if engine == 'ImageGen' and not options.get('root'):
        from . import image_store
        root = image_store.current()
        require(preview or root, 'Install the ImageGen recipe to prepare its runtime.')
        options.update(managed_image=True, root=str(root or directory))
    require(options, f'Configure [{section}] to use these weights.')
    source, preset, tags = directory, {}, ('LLM',)
    if engine in NATIVE:
        main, _, projectors = _gguf(files)
        source = directory / main[0]
        options.pop('mmproj', None)
        if projectors:
            options['mmproj'] = str(directory / projectors[0])
            tags = ('LLM', 'Vision')
    elif engine == 'ImageGen':
        if options.get('managed_image'):
            from .image_worker import MODELS
            preset = MODELS[key.removeprefix('image/')]
        else:
            path = catalog.path(options['root']) / 'models.json'
            preset = json.loads(path.read_text())[key.removeprefix('image/')]
        require(preset['repo'] == recipe['repo'], 'The configured ImageGen preset uses another model.')
        tags = ('Image',)
    candidate = catalog.Model(key, recipe['label'], engine, source, options, tags, preset=preset, quant=tuple(spec['quant']))
    binary = candidate.binary
    require(binary.is_file() and os.access(binary, os.X_OK), f'Missing launcher for [{section}].')
    stamp = binary.stat()
    info = dict(id=recipe['id'], label=recipe['label'], version=recipe['version'], revision=recipe['version'],
                identity=recipe['repo'], files=list(files), digest=digest(files), data_only=True, snapshot=True,
                engine=section, engine_version='configured', artifact='snapshot', requirements={}, profiles=[],
                engine_digest=digest([engine, str(binary), stamp.st_size, stamp.st_mtime_ns, spec, preset]))
    if options.get('managed_image'):
        lock = Path(__file__).parents[1] / 'registry/runtimes/imagegen-cp314.toml'
        worker = Path(__file__).with_name('image_worker.py')
        info.update(engine_version='cp314', engine_digest=digest([lock.read_text(), worker.read_text(), spec, preset]))
    options['package'] = info
    return candidate


def check(model, recipe, directory):
    """Check receipt, runtime identity and the complete payload before passing paths to an adapter."""
    expected = build(recipe, directory, catalog.config())
    require(model == expected, 'The launch recipe changed. Refresh Dependencies.')
    files = set(model.settings['package']['files'])
    for path in directory.rglob('*'):
        require(not path.is_symlink(), 'Unexpected link in the managed weights.')
        if path.is_dir():
            continue
        name = path.relative_to(directory).as_posix()
        require(path.is_file() and name in files, 'Unexpected file in the managed weights.')
        files.remove(name)
    require(not files, 'Missing managed weights.')
    if model.engine == 'vLLM':
        require(catalog.has_weights(directory), 'The Safetensors index has missing or unsafe shards.')
        config = json.loads((directory / 'config.json').read_text())
        require(not config.get('auto_map'), 'Custom Python model classes cannot use this adapter.')
