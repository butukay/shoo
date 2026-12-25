from dataclasses import dataclass, field
from pathlib import Path

import tomllib
import shutil
import json
import os
import re

from . import ShooError

HOME = Path.home()
CONFIG = Path(os.environ.get('XDG_CONFIG_HOME', HOME / '.config')) / 'shoo' / 'config.toml'
DEFAULT = Path(__file__).resolve().parents[1] / 'config/desktop.toml'
GPT_OSS_UNCENSORED = 'ollama/gpt-oss-20b-heretic:latest'
GPT_OSS_HERETIC_ALIAS = 'ollama/p-e-w/gpt-oss-20b-heretic:latest'
MODEL_LABELS = {
    'bonsai-2.5-27b': 'Bonsai 2.5 27B',
    'muse-glimmer-1.5-30b': 'Muse Glimmer 1.5 30B',
    'hyperqwen': 'HyperQwen 3.8 27B',
    'hyperqwen-uncensored': 'HyperQwen 3.8 27B Uncensored',
    'hyperqwen-original': 'HyperQwen 3.8 27B Original',
    'ollama/gpt-oss:20b': 'GPT OSS 20B',
    GPT_OSS_UNCENSORED: 'GPT OSS 20B Uncensored',
    GPT_OSS_HERETIC_ALIAS: 'GPT OSS 20B Uncensored',
    'image/klein-4b': 'FLUX.2 Klein 4B',
    'image/krea-2-turbo': 'Krea 2 Turbo',
    'image/moss-orbitquant': 'MOSS Image SFT',
    'image/moss-bf16': 'MOSS Image SFT BF16',
    'whisper/large-v3': 'Whisper Large V3',
}


def path(value):
    return Path(value).expanduser().absolute()


def config():
    source = CONFIG if CONFIG.is_file() else DEFAULT
    with source.open('rb') as stream:
        settings = tomllib.load(stream)
    if not settings.get('whisper', {}).get('root'):
        root = Path(os.environ.get('XDG_DATA_HOME', HOME / '.local/share')) / 'shoo/runtimes/whisper'
        if (root / '.venv/bin/python').is_file():
            settings.setdefault('whisper', {})['root'] = str(root)
        else:
            from . import speech_store
            if root := speech_store.current():
                settings.setdefault('whisper', {})['root'] = str(root)
    return settings


@dataclass(frozen=True)
class Model:
    id: str
    label: str
    engine: str
    source: Path
    settings: dict = field(repr=False)
    tags: tuple[str, ...] = ()
    manifest: str = ''
    preset: dict = field(default_factory=dict, repr=False)
    quant: tuple[str, ...] = ()

    @property
    def weight_directory(self):
        return self.source.parent if self.source.suffix.lower() == '.gguf' else self.source

    @property
    def identity(self):
        package = self.settings.get('package')
        if package:
            return package['identity'], package['revision']
        return self.settings.get('origin_model', self.id), None

    @property
    def ollama_tag(self):
        return ollama_name(self.manifest.split('/', 1)[1])

    @property
    def binary(self):
        if self.engine == 'vLLM':
            return path(self.settings['launcher'])
        if self.engine == 'ImageGen':
            if self.settings.get('managed_image'):
                return Path('/usr/bin/python3')
            return path(self.settings['root']) / 'start.sh'
        if self.engine == 'Whisper':
            return path(self.settings['root']) / '.venv/bin/python'
        return path(self.settings['binary'])


def gguf(root):
    for file in sorted(root.rglob('*.gguf')):
        if ('antislop' not in str(file.relative_to(root)).lower() and file.is_file()
                and not re.search(r'mmproj|(?:^|[.-])dflash|-(?!00001)\d{5}-of-\d{5}', file.name, re.I)):
            yield file


def gguf_label(file):
    return re.sub(r'-00001-of-\d{5}$', '', file.stem)


def ollama_name(relative):
    registry, *parts, tag = relative.split('/')
    prefix = '' if registry in ('ollama.com', 'registry.ollama.ai') else registry + '/'
    if prefix == '' and parts[0] == 'library':
        parts = parts[1:]
    return prefix + '/'.join(parts) + ':' + tag


def ollama_quant(source, manifest):
    format_name = ''
    file_type = ''
    try:
        info = json.loads(manifest.read_text())
        format_name = info.get('format', '')
        digest = info.get('config', {}).get('digest', '')
        if re.fullmatch(r'sha256:[a-f0-9]{64}', digest):
            metadata = json.loads((source / 'blobs' / digest.replace(':', '-')).read_text())
            format_name = metadata.get('model_format') or format_name
            file_type = metadata.get('file_type', '')
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    return tuple(value.upper() for value in (format_name, file_type) if isinstance(value, str) and value)


def snapshot(cache, repo):
    directory = cache / ('models--' + repo.replace('/', '--'))
    try:
        revision = (directory / 'refs/main').read_text().strip()
    except OSError:
        revisions = sorted((directory / 'snapshots').glob('*'))
        return revisions[-1] if revisions else None
    if not re.fullmatch(r'[A-Za-z0-9_-]+', revision):
        return None
    return directory / 'snapshots' / revision


def has_weights(directory):
    index = directory / 'model.safetensors.index.json'
    if not index.is_file():
        return any(file.is_file() for file in directory.glob('*.safetensors'))
    try:
        shards = set(json.loads(index.read_text())['weight_map'].values())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    return bool(shards) and all(isinstance(shard, str) and Path(shard).name == shard
                                and shard.endswith('.safetensors') and (directory / shard).is_file() for shard in shards)


def discover(*, include_alternates=False):
    settings = config()
    models = {}
    if (opts := settings.get('bonsai')) and opts.get('root'):
        for model in gguf(path(opts['root'])):
            name = 'bonsai-2.5-27b' if 'Bonsai-2.5-27B-PTQ1_0-mtp' in model.name else gguf_label(model)
            quant = ('GGUF', 'PTQ1_0', 'MTP') if name == 'bonsai-2.5-27b' else ('GGUF',)
            models[name] = Model(name, MODEL_LABELS.get(name, name), 'PrismML', model, opts, ('LLM',), quant=quant)
    if (opts := settings.get('glimmer')) and opts.get('root'):
        for model in gguf(path(opts['root'])):
            name = ('muse-glimmer-1.5-30b'
                    if 'muse-glimmer-1.5-30b' in model.name.lower() else 'glimmer/' + gguf_label(model))
            quant = ('INT4', 'Q4_K', 'DFlash2') if name == 'muse-glimmer-1.5-30b' else ('GGUF',)
            models[name] = Model(name, MODEL_LABELS.get(name, gguf_label(model)), 'Glimmer', model, opts, ('LLM',),
                                 quant=quant)
    if (opts := settings.get('hyperqwen')) and opts.get('root'):
        weights_dirs = path(opts['root']).glob('*/config.json')
        for model in sorted(weights_dirs, key=lambda file: (not file.parent.name.endswith('-fast'), file)):
            weights = model.parent
            if not has_weights(weights):
                continue
            variant = weights.name.removeprefix('Qwen3.8-27B-').lower()
            known = {'w4a16-autoround-fast': 'hyperqwen',
                     'uncensored-w4a16-autoround': 'hyperqwen-uncensored',
                     'w4a16-autoround': 'hyperqwen-original'}
            name = known.get(variant, 'vllm/' + weights.name)
            tags = ('Uncensored',) if name == 'hyperqwen-uncensored' else ('LLM',)
            quant = ('W4A16', 'AutoRound') if 'w4a16-autoround' in variant else ()
            models[name] = Model(name, MODEL_LABELS.get(name, weights.name), 'vLLM', weights, opts, tags, quant=quant)
        if not include_alternates and 'hyperqwen' in models:
            models.pop('hyperqwen-original', None)
    if opts := settings.get('ollama'):
        for source in map(path, opts.get('roots', [])):
            for version in ('manifests-v2', 'manifests'):
                folder = source / version
                for item in sorted(folder.rglob('*')):
                    relative = item.relative_to(folder)
                    if len(relative.parts) < 4 or not item.is_file() or relative.name.startswith('.'):
                        continue
                    tag = ollama_name(relative.as_posix())
                    name = 'ollama/' + tag
                    if name in models:
                        continue
                    tags = ('Uncensored',) if name in {GPT_OSS_UNCENSORED, GPT_OSS_HERETIC_ALIAS} else ('LLM',)
                    models[name] = Model(name, MODEL_LABELS.get(name, tag), 'Ollama', source, opts, tags,
                                         item.relative_to(source).as_posix(), quant=ollama_quant(source, item))
        if not include_alternates and GPT_OSS_UNCENSORED in models:
            models.pop(GPT_OSS_HERETIC_ALIAS, None)
    if opts := settings.get('llama'):
        for folder in map(path, opts.get('roots', [])):
            for model in gguf(folder):
                name = 'gguf/' + model.relative_to(folder).with_suffix('').as_posix()
                models.setdefault(name, Model(name, gguf_label(model), 'llama.cpp', model, opts, ('LLM',),
                                              quant=('GGUF',)))
    if (opts := settings.get('imagegen')) and opts.get('cache'):
        presets = path(opts['root']) / 'models.json'
        if presets.is_file():
            for name, preset in json.loads(presets.read_text()).items():
                source = snapshot(path(opts['cache']), preset['repo'])
                if source and (source / preset.get('cache_index', 'model_index.json')).is_file():
                    key = 'image/' + name
                    method = preset.get('loader') or preset.get('quantization')
                    method_name = {'sdnq': 'SDNQ', 'orbitquant': 'OrbitQuant'}.get(method)
                    precision = re.search(r'w\d+a\d+|\d+bit', preset['repo'], re.I)
                    precision_name = precision[0].upper().replace('BIT', '-bit') if precision else ('BF16' if not method else None)
                    quant = tuple(filter(None, (method_name, precision_name)))
                    models[key] = Model(key, MODEL_LABELS.get(key, name), 'ImageGen', source, opts, ('Image',),
                                        preset=preset, quant=quant)
    if (opts := settings.get('whisper')) and opts.get('cache'):
        source = snapshot(path(opts['cache']), 'Systran/faster-whisper-large-v3')
        if source and (source / 'model.bin').is_file():
            key = 'whisper/large-v3'
            models[key] = Model(key, MODEL_LABELS[key], 'Whisper', source, opts, ('Speech',), quant=('FP16',))
    # Explicit local bindings only. A matching suffix cannot establish adapter compatibility.
    for name in settings.get('llama', {}).get('also', []):
        base = models.get(name)
        if not base:
            continue
        if base.engine not in {'Glimmer', 'PrismML'} or base.source.suffix.lower() != '.gguf':
            raise ShooError(f'llama.also · {name} does not refer to a local GGUF.')
        key = 'llama/' + name
        options = dict(settings['llama'], origin_model=name)
        models[key] = Model(key, base.label + ' · llama.cpp', 'llama.cpp', base.source,
                            options, base.tags, quant=base.quant)
    from . import weight_recipes, packages
    for name, model in packages.models().items():
        info = model.settings['package']
        if info.get('snapshot') or info['id'] == 'whisper-large-ct2':
            for old in weight_recipes.REPLACED.get(name, ()):
                models.pop(old, None)
            models[name] = model
        else:
            models.setdefault(name, model)
    return models


def ollama_store(model, target=None):
    relative = Path(model.manifest)
    manifest = model.source / relative
    try:
        content = json.loads(manifest.read_text())
        entries = [content['config'], *content['layers']]
        blobs = {entry['digest'].replace(':', '-') for entry in entries}
        if manifest.is_symlink():
            blobs.add(manifest.resolve().name)
        if not all(re.fullmatch(r'sha256-[a-f0-9]{64}', blob) for blob in blobs):
            raise ValueError('invalid digest')
        for blob in blobs:
            source = model.source / 'blobs' / blob
            if not source.is_file() or not os.access(source, os.R_OK):
                raise OSError(f'layer unavailable: {blob}')
        if target is None:
            return
        (target / 'blobs').mkdir(parents=True)
        for blob in blobs:
            (target / 'blobs' / blob).symlink_to(model.source / 'blobs' / blob)
        entry = target / relative
        entry.parent.mkdir(parents=True)
        if manifest.is_symlink():
            entry.symlink_to(os.path.relpath(target / 'blobs' / manifest.resolve().name, entry.parent))
        else:
            shutil.copyfile(manifest, entry)
        # Ollama also uses the legacy manifest for some registry tags and stores model metadata by digest.
        if relative.parts[0] == 'manifests-v2' and relative.parts[1] == 'ollama.com':
            legacy = Path('manifests', 'registry.ollama.ai', *relative.parts[2:])
            if (model.source / legacy).is_file():
                (target / legacy).parent.mkdir(parents=True)
                shutil.copyfile(model.source / legacy, target / legacy)
        metadata = target / 'metadata'
        for blob in blobs:
            filename = blob + '.json'
            source = model.source / 'metadata' / filename
            if source.is_file() and os.access(source, os.R_OK):
                metadata.mkdir(exist_ok=True)
                shutil.copyfile(source, metadata / filename)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ShooError(f'{model.label}: incomplete or unavailable Ollama store ({exc})') from None


def projector(model):
    if model.engine not in {'llama.cpp', 'PrismML', 'Glimmer'}:
        return None
    if specified := model.settings.get('mmproj'):
        candidate = path(specified)
        return candidate if candidate.is_file() or model.settings.get('package', {}).get('preview') else None
    if model.settings.get('package'):
        return None
    stem = model.source.stem.lower()
    matches = []
    for file in model.source.parent.glob('*.gguf'):
        name = file.stem.lower()
        if 'mmproj' not in name or not file.is_file():
            continue
        token = re.sub(r'^mmproj[-.]|[-.]mmproj.*$', '', name)
        if token and stem.startswith(token):
            matches.append(file)
    return matches[0] if len(matches) == 1 else None


def vision_weights(model):
    if model.engine == 'vLLM':
        try:
            return bool(json.loads((model.source / 'config.json').read_text()).get('vision_config'))
        except (OSError, ValueError, AttributeError):
            return False
    return bool(projector(model))


def capabilities(model, options=None):
    if model.engine == 'Whisper':
        return ['speech']
    if model.engine == 'ImageGen':
        return ['image']
    default = 'off' if model.engine == 'vLLM' and str(model.settings.get('env', {}).get('VISION')) != '1' else 'gpu'
    enabled = (options or {}).get('vision', default) != 'off'
    return ['chat', 'vision'] if enabled and vision_weights(model) else ['chat']
