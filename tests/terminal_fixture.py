"""Offline screen fixture, also usable on the pre-change Shoo sources."""

from types import SimpleNamespace
from pathlib import Path

import time
import sys
import os

from shoo import catalog, gateway, runtime, tui, gpu


def audit(event, _):
    if event in ('subprocess.Popen', 'os.system', 'socket.connect', 'os.exec'):
        raise RuntimeError(f'No external operations in this fixture · {event}')


def trace(*words):
    if os.getenv('TRACE'):
        with Path(os.environ['TRACE']).open('a') as stream:
            print(*words, file=stream)


def start(model, device, **kwargs):
    trace('start', model.id, device.uuid, kwargs.get('replace'), kwargs.get('alongside'))
    if pair := kwargs.get('split'):
        trace('split', pair[0].uuid, pair[1])
    if kwargs.get('preset_name'):
        trace('recipe', kwargs['preset_name'], kwargs.get('options'))
    return {'state': 'active', 'instance': 'fixture', 'label': model.label}


def current(**kwargs):
    if os.getenv('SLOW'):
        time.sleep(4)
    return list(devices), '', records


sys.addaudithook(audit)
data = [
    ('muse-glimmer-1.5-30b', 'Muse Glimmer 1.5 30B', 'Glimmer', 'LLM', 'INT4 Q4_K DFlash2'),
    ('bonsai-2.5-27b', 'Bonsai 2.5 27B', 'PrismML', 'LLM', 'GGUF PTQ1_0 MTP'),
    ('hyperqwen', 'HyperQwen 3.8 27B', 'vLLM', 'LLM', 'W4A16 AutoRound'),
    ('hyperqwen-original', 'HyperQwen 3.8 27B Original', 'vLLM', 'LLM', 'BF16'),
    ('hyperqwen-uncensored', 'HyperQwen 3.8 27B Uncensored', 'vLLM', 'LLM', 'W4A16 AutoRound'),
    ('ollama/gpt-oss:20b', 'GPT OSS 20B', 'Ollama', 'LLM', 'MXFP4'),
    ('ollama/gpt-oss-20b-heretic:latest', 'GPT OSS 20B Uncensored', 'Ollama', 'LLM', 'MXFP4'),
    ('image/klein-4b', 'FLUX.2 Klein 4B', 'ImageGen', 'Image', 'SDNQ 4-bit'),
    ('image/krea-2-turbo', 'Krea 2 Turbo', 'ImageGen', 'Image', 'SDNQ 4-bit'),
    ('image/moss-orbitquant', 'MOSS Image SFT', 'ImageGen', 'Image', 'OrbitQuant W4A8'),
    ('image/moss-bf16', 'MOSS Image SFT BF16', 'ImageGen', 'Image', 'BF16'),
    ('whisper/large-v3', 'Whisper Large V3', 'Whisper', 'Speech', 'FP16'),
]
if os.getenv('LONG'):
    data[0] = ('длинный/' + '測試' * 48, '測試' * 48, 'llama.cpp', 'LLM', 'GGUF')
models = {key: catalog.Model(key, label, engine, Path('/fixture/model'), {}, (tag,), quant=tuple(quant.split()))
          for key, label, engine, tag, quant in data}
devices = [gpu.GPU(0, 'NVIDIA GeForce RTX 3090', 'fake-a', 17540, 24576, 123, 320, 100, 350, 330, 49),
           gpu.GPU(1, 'NVIDIA GeForce RTX 5080', 'fake-b', 4980, 16303, 58, 360, 100, 400, 360, 41)]
records = {}
for idx, row, port in [(0, data[1], 8086), (1, data[-1], 5012)]:
    records[devices[idx].uuid] = dict(label=row[1], model=row[0], state='active', ready=True, engine=row[2],
                                     endpoint=f'http://127.0.0.1:{port}/v1', unit=f'unit{idx}', instance=str(idx), gpu=devices[idx].uuid, port=port)
if os.getenv('SPLIT'):
    records = {}
    models = {'plain': catalog.Model('plain', 'Plain GGUF', 'llama.cpp', Path('/fixture/plain.gguf'),
                                     {'binary': '/fixture/llama-server'}, ('LLM',))}
if os.getenv('EMPTY'):
    models, devices, records = {}, [], {}
tui.current = current
tui.logs = lambda *a: 'Test ready\nLoaded 24 layers\nListening locally'
gateway.gateway_endpoint = lambda: 'http://127.0.0.1:8410/v1'
catalog.config = lambda: {}
catalog.discover = lambda **kwargs: models
runtime.model_options = lambda model, device: tui.selection.defaults(model, device) if 'package' in model.settings else {}
runtime.save_model_options = lambda *a, **kw: trace('saved', a[-1])
runtime.start = start
runtime.stop = lambda d, **kw: trace('stop', d.uuid)
runtime.limit = lambda d, v: trace('limit', v) or v
if hasattr(tui, 'resources'):
    from dataclasses import replace
    devices = [replace(d, utilization=37 if i == 0 else 8, cc='8.6' if i == 0 else '12.0', cuda='13.5', driver='620.85.02') for i, d in enumerate(devices)]
    stats = dict(ram=dict(available=38400, total=64000, swap_free=63000, swap_total=64000), cpu=17, load=2.1,
                 gpus=[dict(uuid=d.uuid, free=d.total - d.used, unattributed=200, processes=[
                     dict(pid=500 + d.index, name='engine', unit=f'unit{d.index}', kind='C', mib=d.used - 600),
                     dict(pid=919, name='display', unit=None, kind='G', mib=400)]) for d in devices])
    stats['processes'] = [dict(pid=500 + d.index, name='engine', unit=f'unit{d.index}',
                               pss=2300 if not d.index else 620, swap=0.0) for d in devices]
    if os.getenv('OFFLOAD'):
        row = data[2]
        records['fake-a'].update(model=row[0], label=row[1], engine=row[2], loaded=True,
                                 invocation='a' * 32, port=8000, endpoint='http://127.0.0.1:8000/v1')
        stats['processes'][0].update(pss=6200)
        runtime.command = lambda *a, **kw: SimpleNamespace(stdout='Total CPU offloaded parameters: 5.00')
    tui.bench.recover = lambda: []
    tui.resources.snapshot = lambda *a: stats
    tui.mcp.status_records = lambda: {'fixture': dict(name='fixture', transport='stdio', healthy=True,
                                                      endpoint='/mcp/fixture', state='active')}
    tui.bench.jobs = lambda: []
    tui.bench.best = lambda *a: None
    tui.bench.prepare = lambda s: dict(s, id='fixture', count=3, seconds=100, approvals=[])
    tui.bench.submit = lambda *a, **kw: trace('job') or 'demo'
    tui.library.installed = lambda m: True
    if hasattr(tui.library, 'local_packages'):
        tui.library.local_packages.inventory = lambda models: {}
    if os.getenv('UPSTREAM'):
        from shoo import local_packages, downloads

        specs = local_packages.definitions()
        upstream = downloads.links(specs)

        def bindings(models):
            rows = {}
            for name, spec in specs.items():
                key = spec['binding']
                if spec['kind'] == 'mcp' or spec['kind'] == 'models' and key not in models:
                    continue
                origin = upstream[name]
                version = origin['revision'] if key in ('vLLM', 'PrismML') or key.startswith('image/') else 'local'
                rows[name] = dict(id=name, kind=spec['kind'], binding=key, path=key, payload=[], label=key,
                                  reference='shoo/' + name, version=version, dependencies=[], used_by=[],
                                  error='', libraries={}, origin=origin)
                if key in ('ImageGen', 'Whisper'):
                    rows[name].update(library=origin['project'], library_version=origin['revision'], library_files=[key])
            return rows

        tui.library.local_packages.inventory = bindings
        tui.mcp.status_records = lambda: {
            'search': dict(name='search', recipe='service/search', transport='stdio', healthy=True,
                           endpoint='/mcp/search', state='active'),
            'indexer': dict(name='indexer', recipe='service/indexer', transport='process', healthy=True,
                            endpoint='', state='active')}
    tui.bench._stamp = lambda m: 'fixture'
    tui.packages.volumes = lambda: [dict(path=str(tui.packages.store.DATA), free=100 * 2**30),
                                    dict(path=str(Path.home()), free=500 * 2**30)]

    # All disk figures and changes shown in the fixture are synthetic.
    locations = {}
    if os.getenv('STORED'):
        locations = dict.fromkeys(('qwen-05b', 'llama-cpu', 'scratch-fs'), str(tui.packages.store.DATA))
    original_items = tui.packages.items
    installed_mib = {'qwen-05b': 384, 'llama-cpu': 122, 'scratch-fs': 9}
    weights_mib = dict(zip(models, [16831, 5520, 15980, 51302, 17721, 12900, 12788, 7132, 8720, 15180, 32256, 3060]))
    launchers = {'Glimmer': 49152, 'PrismML': 69500, 'vLLM': 12, 'Ollama': 375200, 'ImageGen': 8, 'Whisper': 14}

    def offers():
        # Keep the fixed synthetic catalog stable as new upstream packages are added.
        rows = [r for r in original_items() if r['id'] not in {'prismml', 'bonsai-27b'}
                and (r['kind'] != 'files' or os.getenv('UPSTREAM'))]
        for row in rows:
            if row['id'] in locations:
                row.update(installed=row['version'], installed_storage=locations[row['id']])
        return rows

    def disks(paths):
        if os.getenv('SLOW_DISK'):
            time.sleep(4)
        return [dict(path='/', total=500 << 30, used=155 << 30, free=345 << 30),
                dict(path='/mnt/ssd', total=2 << 40, used=1310 << 30, free=738 << 30)]

    def sizes(components):
        result = []
        for c in components:
            if c['local']:
                weights = c['kind'] == 'Weights'
                size = weights_mib[c['id']] << 20 if weights else launchers.get(c['id'], 1024) << 10
                result.append(dict(bytes=size, partial=not weights, path='/fixture/model', mount='/mnt/ssd' if weights else '/'))
            elif c['id'] in locations:
                where = locations[c['id']]
                result.append(dict(bytes=installed_mib[c['id']] << 20, partial=False, path=where,
                                   mount='/mnt/ssd' if where == str(Path.home()) else '/'))
            else:
                result.append(dict(bytes=None, path='', mount='', partial=False))
        return result

    def move(name, dest, *, expected):
        trace('move', name, expected)
        locations[name] = dest

    tui.storage.volumes = disks
    tui.storage.footprints = sizes
    tui.packages.items = offers
    tui.packages.move = move
    tui.packages.move_plan = lambda name, dest: dict(label=name, installed_storage=locations[name], storage=dest,
                                                      bytes=installed_mib[name] << 20, fingerprint='reviewed')

    def install(name, *args, **kw):
        trace('install', name)
        locations[name] = kw.get('storage') or str(tui.packages.store.DATA)
        installed_mib.setdefault(name, 100)
        if kw.get('artifact'):
            model = tui.packages.preview(name, artifact=kw['artifact'], engine=kw['engine'])
            model.settings['package'].pop('preview')
            models[model.id] = model
            trace('components', model.id, kw.get('storage'))

    tui.packages.install = install
    tui.packages.remove = lambda name: trace('remove', name)
    tui.packages.rollback = lambda name: trace('rollback', name)
    tui.mcp.restart = lambda name: trace('restart-tool', name)
    tui.mcp.start = lambda name: trace('tool', name)
    tui.mcp.stop = lambda name: trace('stop-tool', name)
    if os.getenv('EMPTY'):
        tui.packages.items = lambda: []
        tui.mcp.status_records = lambda: {}


# Keep catalog search and recipe planning real. Substitute only remote reads,
# installations and service launches. The audit hook forbids real side effects.
load_recipe = tui.recipes.load
plan_recipe = tui.recipes.plan


def load_source(name, *args, **kwargs):
    if name.startswith(('hf/', 'github/', 'https://')):
        trace('inspect', name)
        if os.getenv('SLOW_REF'):
            time.sleep(2)
        return dict(fixture=True, source=name, recipe=dict(name='Travel'))
    return load_recipe(name, *args, **kwargs)


def plan_source(entry, device, **kwargs):
    if not entry.get('fixture'):
        return plan_recipe(entry, device, **kwargs)
    lines = [entry['source'], 'Device   ' + device.label, 'Weights   Q4_K_M']
    if os.getenv('LONG_REF'):
        lines.extend('Fixture file ' + str(i) for i in range(24))
    lines.append('Save recipe   Travel')
    return dict(fingerprint='reviewed', reference=entry['source'], review='\n'.join(lines), id='qwen-05b',
                recipe='Travel', kind='models', device=device.uuid, start=kwargs['launch'], trust='fixture-code',
                sources=[dict(url='fixture.gguf', sha256='a' * 64)])


def apply_recipe(plan, expected, *, trust_code=''):
    if os.getenv('SLOW_DOWNLOAD'):
        progress = tui.transfers.meter('Downloading', 'fixture.gguf', 100 * 2**20)
        for _ in range(100):
            time.sleep(.04)
            progress(2**20)
    assert expected == plan['fingerprint']
    assert trust_code == plan.get('code_approval', '')
    trace('install-recipe', plan['id'], plan['device'], plan['start'])
    if plan['kind'] == 'mcp':
        name = plan['id']
        service = dict(name=name, transport='stdio', healthy=False, endpoint='/mcp/' + name, state='inactive')
        tui.mcp.status_records = lambda: {name: service}
        return dict(service=name, message='Installed · ' + name)
    return dict(saved=dict(name=plan['recipe'], device=plan['device']))


tui.recipes.load = load_source
tui.recipes.plan = plan_source
tui.recipes.execute = apply_recipe
tui.recipes.recipe_sources.refresh = lambda source, **kw: trace('refresh', source) or []
tui.resources.estimate = lambda model, device, options: dict(weights_mib=weights_mib.get(model.id))


def capture_layout(name):
    if not records:
        raise tui.ShooError('No running models to save.')
    return dict(name=name, revision='capture', models=[
        dict(label=r['label'], model=r['model'], device=r['gpu'], options={}) for r in records.values()])


def save_layout(snapshot, *, expected):
    trace('save-layout', snapshot['name'], expected['revision'] if expected else 'new')
    if expected:
        saved.remove(expected)
    saved.append(snapshot)


def remove_layout(name, *, expected):
    trace('remove-layout', name, expected['revision'])
    saved.remove(expected)


def plan_layout(name):
    row = next(item for item in saved if item['name'] == name)
    revision = 'other' if os.getenv('STALE_LAYOUT') else row['revision']
    actions = [dict(action='replace', device='GPU 0 · RTX 3090', label=row['models'][0]['label'],
                    previous='Bonsai 2.5 27B', unit='shoo-model-0-example.service', options=dict(context=8192)),
               dict(action='keep', device='GPU 1 · RTX 5080', label='Whisper Large V3', unit='unit1')]
    approvals = []
    if os.getenv('TRUST_LAYOUT'):
        approvals.append(dict(label=actions[0]['label'], device=actions[0]['device'], digest='ab' * 32))
    return dict(name=name, revision=revision, fingerprint='reviewed', actions=actions, approvals=approvals)


def apply_layout(name, *, expected, trust_codes):
    trace('apply-layout', name, expected, *trust_codes)
    return 'Preset applied'


saved = []
if os.getenv('LAYOUT') and records:
    studio = capture_layout('Studio')
    row = data[9] if os.getenv('TRUST_LAYOUT') else data[0]
    studio['models'][0].update(label=row[1], model=row[0], options=dict(context=8192))
    studio['revision'] = 'studio-1'
    saved.append(studio)
tui.layouts = SimpleNamespace(items=lambda: saved.copy(), capture=capture_layout, save=save_layout,
                              remove=remove_layout, plan=plan_layout, apply=apply_layout)

tui.run()
