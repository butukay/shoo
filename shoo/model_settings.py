from dataclasses import dataclass

import math

from . import accelerators, ShooError, catalog


@dataclass(frozen=True)
class Field:
    label: str
    default: int | float | str | None
    kind: type = int
    minimum: int | float = 0
    maximum: int | float | None = None
    choices: tuple[str, ...] = ()

    def parse(self, text):
        try:
            value = text if self.choices else self.kind(text.replace(',', '.'))
        except ValueError:
            raise ShooError(f'{self.label} · {self.hint}') from None
        self.validate(value)
        return value

    def validate(self, value):
        if self.choices:
            valid = value in self.choices
        else:
            valid = (type(value) is self.kind and (self.kind is int or math.isfinite(value))
                     and value >= self.minimum and (self.maximum is None or value <= self.maximum))
        if not valid:
            raise ShooError(f'{self.label} · {self.hint}')

    @property
    def hint(self):
        if self.choices:
            return ' / '.join(self.choices)
        if self.maximum is None:
            return f'Minimum {self.minimum:g}'
        return f'{self.minimum:g} to {self.maximum:g}'


def fields(model, device):
    if model.engine in accelerators.ADAPTERS:
        return accelerators.fields(model, device)
    settings = model.settings
    cpu = device is not None and device.uuid == 'cpu'
    if model.engine == 'Glimmer':
        default_ctx = int(settings.get('context', 524288))
        return {
            'context': Field('Context, tokens', default_ctx, minimum=4096, maximum=1048576),
            'kv_cache': Field('KV cache', 'q8_0', choices=('q8_0', 'f16', 'q4_0')),
            'spec_tree': Field('Draft tree', 'on', choices=('on', 'off')),
            **vision_field(model, 'cpu'),
            'temperature': Field('Temperature', 1.0, float),
            'top_p': Field('Top-p', 0.95, float, maximum=1),
            'top_k': Field('Top-k', 64),
            'reasoning_effort': Field('Reasoning effort', 'high', choices=('low', 'medium', 'high', 'xhigh')),
        }
    if model.engine in {'PrismML', 'llama.cpp'}:
        prism = model.engine == 'PrismML'
        if prism:
            context = None if device is None else (262144 if device.uuid == settings.get('long_gpu') else 49152)
        else:
            context = settings.get('context', 16384)
        options = {
            'context': Field('Context, tokens', context, minimum=0),
            'temperature': Field('Temperature', 1.0 if prism else 0.8, float),
            'top_p': Field('Top-p', 0.95, float, maximum=1),
            'top_k': Field('Top-k', 20 if prism else 40),
        }
        if cpu and catalog.projector(model):
            options['vision'] = Field('Vision projector', 'cpu', choices=('off', 'cpu'))
        elif not cpu:
            options.update(vision_field(model, 'gpu'))
        if model.engine == 'llama.cpp':
            options['parallel'] = Field('Parallel requests', 1, minimum=1)
            if not cpu:
                options['layers'] = Field('GPU layers (-1 auto)', -1, minimum=-1, maximum=999)
                options['kv_cache'] = Field('KV cache', 'f16', choices=('f16', 'q8_0', 'q4_0'))
        if model.id == 'bonsai-2.5-27b':
            options['reasoning_effort'] = Field('Reasoning effort', 'medium', choices=('low', 'medium', 'xhigh'))
        return options
    if model.engine == 'vLLM':
        large = device is not None and (device.total or 0) >= 22000
        env = settings.get('env', {})
        context = (128000 if large else 4096) if device is not None else None
        snapshot = settings.get('package', {}).get('id')
        if large and snapshot in ('qwen-original', 'qwen-uncensored'):
            context = 8192
        gpu_memory = (0.93 if large else 0.86) if device is not None else None
        return {
            'cpu_offload': Field('CPU offload, GiB', 0 if large else 8 if snapshot == 'qwen-original' else 5),
            **vision_field(model, 'cpu' if str(env.get('VISION')) == '1' else 'off'),
            'context': Field('Context, tokens', env.get('MAX_LEN', context), minimum=1),
            'gpu_memory': Field('VRAM fraction', env.get('GPU_UTIL', gpu_memory), float, 0.01, 1),
            'parallel': Field('Parallel requests', env.get('MAX_SEQS', 1), minimum=1),
        }
    if model.engine == 'Ollama':
        return {
            'context': Field('Context, tokens', settings.get('context', 32768), minimum=1),
            'kv_cache': Field('KV cache', 'q8_0', choices=('f16', 'q8_0', 'q4_0')),
            'parallel': Field('Parallel requests', 1, minimum=1),
        }
    if model.engine == 'ImageGen':
        preset = model.preset
        large = device is not None and (device.total or 0) >= 22000
        orbit = preset.get('loader') == 'orbitquant'
        default_offload = preset.get('offload') or ('model' if orbit or large else 'sequential')
        default_vram = (22.0 if large else 10.0) if device is not None else None
        return {
            'steps': Field('Steps', preset.get('steps'), minimum=1),
            'guidance': Field('Guidance', preset.get('guidance'), float),
            'offload': Field('CPU offload', default_offload,
                             choices=('none', 'model') if orbit else ('none', 'model', 'sequential')),
            'vram_gb': Field('VRAM budget, GiB', default_vram, float, minimum=1),
        }
    return {
        'beam_size': Field('Beam size', 1, minimum=1, maximum=10),
        'compute_type': Field('Compute type', 'int8' if cpu else 'float16',
                              choices=('int8', 'float32') if cpu else ('float16', 'int8_float16', 'float32')),
        'parallel': Field('Parallel requests', 1, minimum=1, maximum=32),
    }


def validate(schema, options):
    if not isinstance(options, dict):
        raise ShooError('Invalid model settings.')
    for key, value in options.items():
        if key not in schema:
            raise ShooError(f'Unknown model setting · {key}')
        schema[key].validate(value)


def vision_field(model, default):
    if model.settings.get('managed_vllm'):
        return {'vision': Field('Vision', 'off', choices=('off', 'gpu'))}
    if not catalog.vision_weights(model):
        return {}
    return {'vision': Field('Vision' if model.engine == 'vLLM' else 'Vision projector', default,
                            choices=('off', 'cpu', 'gpu'))}


def profiles(model, device):
    from . import bench

    result = [{'id': 'default', 'label': 'Default', 'options': {}}]
    schema = fields(model, device)
    if 'context' in schema:
        context = schema['context'].default
        if context:
            for size in (4096, 16384, 32768):
                if size != context:
                    result.append(dict(id=f'ctx{size}', label=f'Context {size:,}'.replace(',', ' '),
                                       options={'context': size}))
    if 'offload' in schema:
        for mode in schema['offload'].choices:
            result.append(dict(id=mode, label=f'Offload · {mode}', options={'offload': mode}))
    if 'compute_type' in schema:
        for kind in schema['compute_type'].choices:
            result.append(dict(id=kind, label=f'Precision · {kind}', options={'compute_type': kind}))
    for profile in model.settings.get('package', {}).get('profiles', []):
        match = profile.get('match', {})
        matches = (match.get('gpu', '').casefold() in device.name.casefold()
                   and (device.total or 0) >= match.get('min_vram', 0))
        result.append(dict(profile, recommended=matches and profile.get('evidence') == 'verified'))
    best = bench.best(model, device)
    if best is not None:
        result.insert(0, dict(id='best', label='Local benchmark', options=best, recommended=True))
    return result


def preset(model, device, name):
    for profile in profiles(model, device):
        if profile['id'] == name:
            validate(fields(model, device), profile['options'])
            return profile['options'].copy()
    raise ShooError(f'Profile {name} is unavailable for {model.id}.')


def check_device(model, device, values):
    if model.engine in accelerators.ADAPTERS:
        return accelerators.check_device(model, device)
    cpu = device.uuid == 'cpu'
    requirements = model.settings.get('package', {}).get('requirements', {}) | model.settings.get('requirements', {})
    target = requirements.get('device')
    if cpu and (model.engine not in {'llama.cpp', 'Whisper'} or target == 'cuda'):
        raise ShooError(f'{model.engine} · this build requires an NVIDIA GPU.')
    if not cpu and target == 'cpu':
        raise ShooError('CPU build. Select cpu or install a CUDA build.')
    if cpu:
        return
    if device.vendor != 'nvidia' or device.total is None:
        raise ShooError(f'{device.label} · CUDA is unavailable. Check the adapter and driver.')
    if model.settings.get('managed_vllm') or model.settings.get('managed_image'):
        requirements = requirements | {'min_cuda': '13.0'}
    if model.engine == 'ImageGen' and model.preset.get('loader') == 'orbitquant':
        requirements = requirements | {'min_cc': '8.0'}
    minimum = requirements.get('min_vram', 0)
    if model.engine == 'Glimmer' or model.id == 'hyperqwen-uncensored':
        minimum = max(22000, minimum)
    if device.total < minimum:
        raise ShooError(f'{model.label} · requires {minimum} MiB VRAM. This device has {device.total:g} MiB.')
    if model.engine == 'ImageGen' and values['vram_gb'] * 1024 >= device.total:
        raise ShooError(f'The ImageGen budget must be below {device.total / 1024:.2f} GiB.')
    for field, measured, label in [('min_cc', device.cc, 'CC'), ('min_cuda', device.cuda, 'CUDA')]:
        required = requirements.get(field)
        if not required:
            continue
        try:
            actual = tuple(map(int, measured.split('.')))
        except ValueError:
            raise ShooError(f'The driver did not report {label}. Required version: {required}.') from None
        if actual < tuple(map(int, str(required).split('.'))):
            raise ShooError(f'Requires {label} {required}. Current version: {measured}.')
