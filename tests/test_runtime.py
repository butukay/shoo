from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest
import json
import os

from shoo import ShooError, model_settings, resources, isolation, runtime, catalog, image, power, gpu


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.a = gpu.GPU(0, 'GPU A', 'GPU-a', 5000, 24576, cc='8.6', cuda='12.8')
        self.b = gpu.GPU(1, 'GPU B', 'GPU-b', 1000, 16303, cc='12.0', cuda='13.0')
        self.binary = self.home / 'engine'
        self.binary.touch(mode=0o700)
        self.file = self.home / 'model.gguf'
        self.file.write_bytes(b'fake')
        self.first = catalog.Model('first', 'A', 'llama.cpp', self.file, {'binary': str(self.binary)})
        self.next = replace(self.first, id='next', label='B')
        self.models = {m.id: m for m in (self.first, self.next)}
        self.units = {}
        self.stops = []
        self.gateway = self.enterContext(patch('shoo.gateway.ensure'))
        self.enterContext(patch.object(runtime, 'STATE', self.home / 'state'))
        self.enterContext(patch.object(runtime, 'RUNTIME', self.home / 'run'))
        self.enterContext(patch.object(runtime, 'command', self.command))
        self.enterContext(patch.object(runtime, 'available', return_value=True))
        self.enterContext(patch.object(gpu, 'read', return_value=([self.a, self.b], '')))
        self.enterContext(patch.object(gpu, 'set_power', side_effect=AssertionError('no hardware changes')))
        self.enterContext(patch.object(catalog, 'discover', return_value=self.models))
        self.enterContext(patch.object(catalog, 'CONFIG', self.home / 'config.toml'))
        self.enterContext(patch.object(power.Driver, 'permitted', side_effect=AssertionError('no sudo')))
        self.enterContext(patch.object(runtime.transports, 'check_peer'))

    def command(self, args, **kwargs):
        if args[0] == 'systemd-run':
            unit = args[args.index('--unit') + 1]
            self.units[unit] = 'active'
            return
        self.assertEqual(args[0], 'systemctl')
        if args[2] == 'show':
            data = [f'Id={u}\nActiveState={self.units.get(u, "inactive")}\nMainPID=1\nControlGroup=/app/{u}'
                    for u in args[5:]]
            return SimpleNamespace(stdout='\n\n'.join(data))
        if args[2] == 'stop':
            self.stops.append(args[3])
            self.units[args[3]] = 'inactive'

    def test_device_isolation_idempotence_and_stale_replacement(self):
        a = runtime.start(self.first, self.a)
        b = runtime.start(self.first, self.b)
        self.assertEqual(a['instance'], runtime.start(self.first, self.a)['instance'])
        self.assertNotEqual(a['instance'], b['instance'])
        self.assertNotEqual(a['port'], b['port'])
        self.assertEqual(len(runtime.instances()), 2)
        with self.assertRaises(ShooError):
            runtime.start(self.next, self.a)
        c = runtime.start(self.next, self.a, replace=a['unit'])
        with self.assertRaises(ShooError):
            runtime.start(self.first, self.a, replace=a['unit'])
        with self.assertRaises(ShooError):
            runtime.stop(self.a, expected=a['unit'])
        self.assertEqual(self.stops, [a['unit']])
        self.assertEqual(runtime.status_records()['GPU-a']['unit'], c['unit'])
        self.assertEqual(runtime.status_records()['GPU-b']['unit'], b['unit'])

    def test_gateway_failure_preserves_occupant_and_skips_benchmarks(self):
        runtime.start(self.first, self.b, owner='job')
        self.gateway.assert_not_called()
        old = runtime.start(self.first, self.a)
        self.gateway.side_effect = ShooError('Port conflict')
        with self.assertRaisesRegex(ShooError, 'conflict'):
            runtime.start(self.next, self.a, replace=old['unit'])
        self.assertFalse(self.stops)
        self.assertEqual(runtime.status_records()[self.a.uuid]['unit'], old['unit'])

    def test_two_models_on_one_gpu_need_explicit_placement_and_stop(self):
        first = runtime.start(self.first, self.a)
        with self.assertRaisesRegex(ShooError, 'alongside'):
            runtime.start(self.next, self.a)
        second = runtime.start(self.next, self.a, alongside=True)
        self.assertNotEqual(first['port'], second['port'])
        self.assertEqual(len(runtime.status_records()), 2)
        self.assertEqual(runtime.wait(second, 1)['unit'], second['unit'])
        self.assertEqual(runtime.start(self.next, self.a)['unit'], second['unit'])
        with self.assertRaisesRegex(ShooError, 'instance'):
            runtime.stop(self.a)
        with self.assertRaises(ShooError):
            runtime.start(self.first, self.a, alongside=True, owner='job')
        self.assertFalse(self.stops)
        runtime.stop(self.a, expected=first['unit'])
        self.assertEqual(runtime.status_records()[self.a.uuid]['unit'], second['unit'])
        self.assertEqual(runtime.read_json(runtime.RUNTIME / 'GPU-a.json', {})['unit'], second['unit'])
        with self.assertRaises(ShooError):
            runtime.stop(self.a, expected=first['unit'])
        self.assertEqual(self.stops, [first['unit']])
        runtime.stop(self.a, expected=second['unit'])
        self.assertEqual(runtime.instances(), [])

    def test_shared_budget_is_checked_against_free_memory(self):
        runtime.start(self.first, self.a)
        model = replace(self.next, engine='vLLM', settings={'launcher': str(self.binary)})
        self.models[model.id] = model
        with self.assertRaisesRegex(ShooError, 'free'):
            runtime.start(model, self.a, alongside=True, options={'gpu_memory': .95})
        self.assertEqual(len(runtime.instances()), 1)
        self.assertFalse(self.stops)

    def test_host_accounting_and_device_ownership(self):
        record = dict(unit='fixture.service', gpu=self.a.uuid, state='active', label='A')
        item = dict(unit=record['unit'], pid=12, mib=3000, pss=150)
        other = dict(unit=None, pid=13, mib=1900, pss=70)
        stats = dict(gpus=[dict(uuid=self.a.uuid, processes=[item, other], unattributed=100)],
                     processes=[item, item, other], ram=dict(available=1900, total=8000))
        host, card = resources.allocations([self.a, gpu.cpu()], [record], stats)
        self.assertEqual((card['managed'], card['other'], card['free']), (3000, 2000, 19576))
        self.assertEqual((host['managed'], host['other'], host['free']), (0, 6100, 1900))
        self.assertEqual(host['assignments'], [])
        self.assertEqual(host['processes'][0]['pss'], 150)
        self.assertEqual(card['assignments'][0]['record'], record)
        cpu_model = dict(record, gpu='cpu', unit='cpu.service', label='CPU model')
        cpu_task = dict(unit='cpu.service', pid=14, pss=200)
        stats['processes'].extend([cpu_task, cpu_task])
        host, card = resources.allocations([self.a, gpu.cpu()], [record, cpu_model], stats)
        self.assertEqual([a['record'] for a in host['assignments']], [cpu_model])
        self.assertEqual([a['record'] for a in card['assignments']], [record])
        self.assertEqual((host['managed'], host['other'], host['free']), (200, 5900, 1900))

    def test_racing_confirmations(self):
        a = runtime.start(self.first, self.a)

        def launch(i):
            try:
                return runtime.start(self.next, self.a, options={'parallel': i}, replace=a['unit'])
            except ShooError:
                return None

        with ThreadPoolExecutor(2) as pool:
            result = list(pool.map(launch, (1, 2)))
        self.assertEqual(len([v for v in result if v]), 1)
        self.assertEqual(self.stops, [a['unit']])

    def test_foreign_port_or_invalid_options_do_not_displace(self):
        a = runtime.start(self.first, self.a)
        with patch.object(runtime.transports, 'check_peer', side_effect=ShooError('foreign')):
            with self.assertRaisesRegex(ShooError, 'foreign'):
                runtime.start(self.next, self.a, replace=a['unit'])
        with self.assertRaises(ShooError):
            runtime.start(self.next, self.a, options={'context': -1}, replace=a['unit'])
        with patch.object(runtime, 'available', return_value=False):
            with self.assertRaisesRegex(ShooError, 'port|Port'):
                runtime.start(self.next, self.b)
        self.assertFalse(self.stops)

    def test_worker_owner(self):
        a = runtime.start(self.first, self.a, owner='job')
        self.assertFalse((runtime.RUNTIME / 'GPU-a.json').exists())
        with self.assertRaises(ShooError):
            runtime.stop(self.a, expected=a['unit'])
        with self.assertRaises(ShooError):
            runtime.start(self.first, self.a, owner='other')
        runtime.stop(self.a, expected=a['unit'], owner='job')
        self.assertEqual(runtime.instances(), [])

    def test_legacy_record_and_settings(self):
        unit = 'shoo-model-1-123456abcdef.service'
        self.units[unit] = 'active'
        (self.home / 'model-mmproj.gguf').touch()
        runtime.write_json(runtime.RUNTIME / 'GPU-a.json', dict(model='first', label='A', engine='llama.cpp',
                                                                unit=unit, gpu='GPU-a', port=8090))
        self.assertEqual(runtime.instances()[0]['capabilities'], ['chat', 'vision'])
        file = self.home / 'model-settings.json'
        runtime.write_json(file, {'first': {'context': 123}})
        runtime.save_model_options(self.first, self.a, {'context': 321})
        self.assertEqual(runtime.model_options(self.first, self.b), {'context': 123})
        self.assertEqual(runtime.model_options(self.first, self.a), {'context': 321})
        with self.assertRaisesRegex(ShooError, 'changed'):
            runtime.save_model_options(self.first, self.a, {'context': 200}, expected={})
        self.assertEqual(json.loads(file.read_text())['first']['context'], 123)

    def test_llama_cpu_gpu_and_vision(self):
        (self.home / 'model-mmproj-Q8.gguf').touch()
        cpu, env, *_ = runtime.launch_plan(self.first, gpu.cpu(), 9000)
        self.assertEqual(cpu[cpu.index('--n-gpu-layers') + 1], '0')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '')
        self.assertIn('--mmproj', cpu)
        self.assertIn('--no-mmproj-offload', cpu)
        options = dict(vision='cpu', layers=7, kv_cache='q8_0', parallel=2)
        args, env, *_ = runtime.launch_plan(self.first, self.a, 9081, options)
        self.assertIn('--no-mmproj-offload', args)
        self.assertEqual(args[args.index('--cache-type-k') + 1], 'q8_0')
        self.assertEqual(args[args.index('--n-gpu-layers') + 1], '7')
        self.assertEqual(args[args.index('--parallel') + 1], '2')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], self.a.uuid)
        self.assertNotIn('--mmproj', runtime.launch_plan(self.first, self.a, 9081, {'vision': 'off'})[0])

    def test_hardware_restrictions_and_hyperqwen_launcher(self):
        with self.assertRaisesRegex(ShooError, '22000'):
            runtime.launch_plan(replace(self.first, engine='Glimmer'), self.b, 8088)
        with self.assertRaisesRegex(ShooError, 'CUDA'):
            runtime.launch_plan(self.first, replace(self.a, vendor='amd'), 8088)
        settings = {'launcher': str(self.binary)}
        (self.home / 'config.json').write_text('{"vision_config":{"type":"test"}}')
        model = replace(self.first, engine='vLLM', source=self.home, settings=settings)
        _, env, *_ = runtime.launch_plan(model, self.b, 8001, {'vision': 'cpu'})
        self.assertEqual(env['EXTRA_ARGS'], '--cpu-offload-gb 5 --enforce-eager')
        self.assertEqual((env['VISION'], env['VISION_OFFLOAD'], env['PORT'], env['HOST']), ('1', '1', '8001', '127.0.0.1'))
        self.assertEqual(runtime.launch_plan(model, self.a, 8000)[1]['EXTRA_ARGS'], '')
        for flag in ('--host=0.0.0.0', '--trust_remote_code', '--port 123'):
            settings['env'] = dict(EXTRA_ARGS=flag)
            with self.assertRaises(ShooError):
                runtime.launch_plan(model, self.b, 8001)
        for key in ('min_cc', 'min_cuda'):
            with self.assertRaises(ShooError):
                model_settings.check_device(replace(self.first, settings={'requirements': {key: '99.0'}}), self.a, {})

    def test_whisper_cpu(self):
        root = self.home
        for path in ('.venv/bin/python', '.venv/lib/python3.14/site-packages/faster_whisper/__init__.py'):
            (root / path).parent.mkdir(parents=True)
            (root / path).touch(mode=0o700)
        model = replace(self.first, engine='Whisper', settings=dict(root=str(root)), source=root)
        with patch.object(gpu, 'minor', return_value=1), patch.object(Path, 'is_char_device', return_value=True):
            with patch.object(Path, 'is_file', return_value=True):
                cuda = runtime.launch_plan(model, self.a, 5012)[0]
        for state in ('/sys/module/nvidia/initstate', '/sys/module/nvidia_uvm/initstate'):
            self.assertEqual(cuda[cuda.index(state) - 1], '--ro-bind')
        self.assertNotIn('/sys', cuda)
        self.assertEqual(cuda[cuda.index('WHISPER_DEVICE') + 1], 'cuda')
        args = runtime.launch_plan(model, gpu.cpu(), 5112)[0]
        self.assertEqual(args[args.index('WHISPER_DEVICE') + 1], 'cpu')
        self.assertEqual(args[args.index('WHISPER_COMPUTE_TYPE') + 1], 'int8')
        self.assertNotIn('--dev-bind', args)
        self.assertNotIn('/sys/module/nvidia/initstate', args)

    def test_image_trust_and_constraints(self):
        source = self.home / 'snapshots' / ('a' * 40)
        source.mkdir(parents=True)
        (self.home / 'start.sh').touch(mode=0o700)
        (self.home / '.venv/bin').mkdir(parents=True)
        (self.home / '.venv/bin/python').touch()
        model = replace(self.first, engine='ImageGen', source=source,
                        preset=dict(repo='user/fixture', loader='orbitquant'),
                        settings=dict(root=str(self.home), key_file='/private/master.key', cache=str(self.home)))
        self.models[model.id] = model
        with self.assertRaises(ShooError):
            runtime.launch_plan(model, self.b, 5006, {'offload': 'sequential'})
        with self.assertRaisesRegex(ShooError, 'below'):
            runtime.launch_plan(model, self.b, 5006, {'vram_gb': 16.0})
        code = source / 'moss_orbitquant.py'
        code.write_text('raise RuntimeError("never execute")')
        fingerprint = isolation.fingerprint(model, self.a)
        self.assertNotEqual(fingerprint, isolation.fingerprint(model, self.b))
        code.write_text('raise RuntimeError("changed")')
        with self.assertRaisesRegex(ShooError, 'trust-code'):
            runtime.start(model, self.a, trust_code=fingerprint)
        with patch.dict(os.environ, {'SECRET': 'not-inside'}), patch.object(isolation.registry_sandbox, 'wrap',
                side_effect=lambda a, e, c, **kw: (a, e, c)) as wrap:
            _, env, _, key, _ = runtime.launch_plan(model, self.a, 5006)
            self.assertNotIn('SECRET', env)
            self.assertNotEqual(key, '/private/master.key')
            self.assertEqual(env['IMAGEGEN_REVISION'], source.name)
            self.assertNotIn('/private/master.key', str(wrap.call_args))
            self.assertTrue(wrap.call_args.kwargs['checks'])
        with patch.object(isolation.registry_sandbox, 'probe', side_effect=ShooError('no isolation')):
            with self.assertRaisesRegex(ShooError, 'no isolation'):
                runtime.start(model, self.a, trust_code=isolation.fingerprint(model, self.a))
        self.assertFalse(self.units)

    def test_empty_health_and_lazy_weights(self):
        r = dict(ready=True, engine='vLLM', port=8800, cgroup='/app/test')
        with patch.object(runtime, 'request', return_value=b''):
            runtime.probe(r)
        self.assertTrue(r['ready'])
        r.update(engine='ImageGen', model='first')
        with patch.object(runtime, 'request', return_value=b'{"loaded":false,"busy":true}'):
            runtime.probe(r)
        self.assertEqual((r['ready'], r['loaded'], r['busy']), (True, False, True))

    def test_image_selection_keeps_jobs_private(self):
        a = dict(engine='ImageGen', instance='a', state='active')
        b = a | dict(instance='b')
        with self.assertRaisesRegex(ShooError, 'instance'):
            image.active_service({'GPU-a': a, 'GPU-b': b})
        self.assertEqual(image.active_service({'GPU-a': a, 'GPU-b': b}, instance='b'), b)
        self.assertEqual(image.active_service({'GPU-a': a, 'GPU-b': b | dict(owner='job')}), a)

    def test_session_does_not_override_recovered_power(self):
        runtime.write_json(runtime.STATE / 'power.json', {'GPU-a': 220, 'GPU-b': 215})
        runtime.write_json(runtime.STATE / 'temporary-power/GPU-a.json', {})
        runtime.write_json(runtime.STATE / 'temporary-power/GPU-b.intervention', {})
        with patch('shoo.bench.recover', return_value=[]), patch('shoo.mcp.start_all'), patch.object(
                catalog, 'config', return_value={}):
            runtime.session_init()
        gpu.set_power.assert_not_called()

    def test_nvml_accounting(self):
        task = self.home / '12'
        task.mkdir()
        (task / 'comm').write_text('runner')
        (task / 'cgroup').write_text('0::/app/test.service/child')
        (task / 'smaps_rollup').write_text('Pss: 4096 kB\nSwapPss: 1024 kB\nRss: 12000 kB')
        proc = '<process_info><pid>12</pid><type>{}</type><used_memory>2500 MiB</used_memory></process_info>'
        xml = '<nvidia_smi_log><gpu><uuid>GPU-a</uuid><processes>' + proc.format('G') + proc.format('C')
        xml += '</processes></gpu></nvidia_smi_log>'
        with patch.object(resources, 'PROC', self.home), patch.object(resources.subprocess, 'run',
                return_value=SimpleNamespace(stdout=xml)):
            result = resources.snapshot([self.a], [dict(instance='one', unit='test.service')])
        card = result['gpus'][0]
        self.assertEqual(card['unattributed'], 2500)
        self.assertEqual(len(card['processes']), 1)
        info = card['processes'][0]
        self.assertEqual((info['kind'], info['instance'], info['pss'], info['swap']), ('C+G', 'one', 4, 1))


class CatalogTests(unittest.TestCase):
    def test_explicit_second_adapter(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / 'dummy.gguf').write_bytes(b'fake')
        config = dict(bonsai={'root': str(root), 'binary': '/fixture/prism'},
                      llama={'roots': [], 'binary': '/fixture/llama', 'also': ['dummy']})
        with patch.object(catalog, 'config', return_value=config), patch('shoo.packages.models', return_value={}):
            models = catalog.discover()
        self.assertEqual(models['dummy'].identity, models['llama/dummy'].identity)
        self.assertEqual(models['dummy'].source, models['llama/dummy'].source)
        self.assertNotEqual(models['dummy'].binary, models['llama/dummy'].binary)
