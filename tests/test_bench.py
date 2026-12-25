from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import patch
from pathlib import Path

import subprocess
import threading
import tempfile
import platform
import hashlib
import unittest
import socket
import time
import json
import sys

from shoo import ShooError, bench_load, runtime, catalog, power, bench, gpu


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        data = self.rfile.read(int(self.headers['Content-Length']))
        self.server.requests.append((self.path, data))
        self.send_response(200)
        self.end_headers()
        if 'audio' in self.path:
            self.wfile.write(b'{"text":"a black car"}')
            return
        if self.server.delay:
            time.sleep(self.server.delay)
            return
        self.wfile.write(b': hi\n\ndata: {"choices":[{"delta":{"content":"4"}}]}\n\n')
        self.wfile.write(b'data: {"choices":[{"delta":{"content":"2"}}],'
                         b'"usage":{"prompt_tokens":12,"completion_tokens":2}}\n\n')
        if self.server.complete:
            self.wfile.write(b'data: [DONE]\n\n')


class BenchTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(runtime, 'STATE', self.home / 'state'))
        self.enterContext(patch.object(runtime, 'RUNTIME', self.home / 'run'))
        self.enterContext(patch.object(catalog, 'CONFIG', self.home / 'config.toml'))
        self.enterContext(patch.object(gpu, 'set_power', side_effect=AssertionError('real driver')))
        self.enterContext(patch.object(gpu, 'read', side_effect=AssertionError('real driver')))
        self.enterContext(patch.object(runtime, 'command', side_effect=AssertionError('real service')))
        self.enterContext(patch.object(power.Driver, 'permitted', side_effect=AssertionError('no sudo')))
        self.model = catalog.Model('fixture', 'fixture', 'llama.cpp', self.home / 'toy.gguf',
                                   dict(port=free_port() - 100, binary=sys.executable), quant=('Q4',))
        self.model.source.write_bytes(b'local sample')
        self.enterContext(patch.object(catalog, 'discover', return_value={self.model.id: self.model}))
        self.records = {}
        self.starts, self.stops = [], []
        self.enterContext(patch.object(runtime, 'status_records', return_value=self.records))
        self.enterContext(patch.object(runtime, 'start', side_effect=self.start))
        self.enterContext(patch.object(runtime, 'stop', side_effect=self.stop))
        self.spec = dict(gpu='cpu', cases=[dict(model='fixture')], repeats=2, warmup=0)

    def serve(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        server.complete, server.delay, server.requests = True, 0, []
        thread = threading.Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.01), daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.server = server
        return dict(kind='chat', port=server.server_port, alias='fake', timeout=4)

    def start(self, model, device, *, owner, options, trust_code):
        self.assertNotIn(device.uuid, self.records)
        self.starts.append(options)
        self.records[device.uuid] = dict(unit='fake.service', owner=owner, gpu=device.uuid, state='active',
                                         port=self.server.server_port, model=model.id)
        return self.records[device.uuid]

    def stop(self, device, *, expected, owner):
        record = self.records.pop(device.uuid)
        self.assertEqual((record['unit'], record['owner']), (expected, owner))
        self.stops.append(expected)

    def enqueue(self, plan, **kwargs):
        with patch.object(subprocess, 'Popen'):
            return bench.submit(plan, **kwargs)

    def test_preview_offline_and_grid(self):
        plan = bench.prepare(self.spec | dict(matrix={'context': [1024, 2048], 'parallel': [1, 2]},
                                               workloads=[{}, dict(prompt='test')], until='06:30', budget=3600))
        self.assertEqual((plan['count'], plan['seconds']), (16, 3600))
        self.assertEqual(self.starts, [])
        self.assertFalse(runtime.STATE.exists())
        self.assertEqual(len(list(bench._trials(plan))), 16)
        plan['repeats'] = 99
        with self.assertRaises(ShooError):
            bench.submit(plan)

    def test_package_cases_share_engine_and_freeze_selection(self):
        from shoo import registry_sandbox, packages, registry

        store = packages.store
        self.enterContext(patch.object(store, 'DATA', self.home / 'data'))
        self.enterContext(patch.object(registry_sandbox, 'probe'))
        self.enterContext(patch.object(runtime, 'instances', return_value=[]))
        self.enterContext(patch.object(runtime, 'available', return_value=True))
        self.enterContext(patch.object(catalog, 'discover', side_effect=lambda **_: packages.models()))
        staged = []

        def step(file):
            return dict(name=file, sha256=hashlib.sha256(file.encode()).hexdigest(), size=len(file))

        def stage(item, artifacts, check):
            check()
            staged.append(item['id'])
            generation = f'{len(staged):032x}'
            directory = store.root(generation)
            directory.mkdir()
            names = [a + '.gguf' for a in artifacts] or [item['entry']]
            for name in names:
                (directory / name).write_bytes(name.encode())
                (directory / name).chmod(0o500)
            return generation, {n: step(n)['sha256'] for n in names}

        engine = dict(id='engine', kind='engines', version='v1', adapter='llama.cpp', entry='fake-server',
                      requirements=dict(arch=platform.machine(), device='cpu'), fetch=[step('fake-server.tar.gz')])
        artifacts = [dict(id=k, quant=k, files=[k + '.gguf'], engines={'engine': 'v1'}) for k in ('q4', 'q8')]
        model = dict(id='tiny', kind='models', version='v1', label='Tiny', identity='fake/tiny', revision='a' * 40,
                     artifacts=artifacts, fetch=[step('q4.gguf'), step('q8.gguf')],
                     profiles=[dict(id='small', label='Small', options={'context': 4096}, match={}, evidence='candidate')],
                     defaults={'cpu': dict(artifact='q4', engine='engine', preset='small')})
        self.enterContext(patch.object(registry, 'load', return_value={'tiny': model, 'engine': engine}))
        self.enterContext(patch.object(store, 'stage', side_effect=stage))
        self.serve()
        spec = self.spec | dict(cases=[dict(model='tiny'), dict(model='tiny', artifact='q8'),
                                      dict(model='pkg/tiny/q4/engine')], repeats=1)
        plan = bench.prepare(spec)
        variants = bench.prepare(self.spec | dict(cases=[dict(model='tiny'), dict(model='tiny', preset='small'),
                                                          dict(model='tiny', preset='default')]))
        self.assertEqual([case['options'] for case in variants['cases']], [{'context': 4096}, {}])
        self.assertEqual(len(variants['installs']), 1)
        self.assertEqual(staged, [])
        self.assertEqual([c['label'] for c in plan['cases']], ['Tiny', 'Tiny'])
        self.assertEqual([c['model'] for c in plan['cases']], ['pkg/tiny/q4/engine', 'pkg/tiny/q8/engine'])
        self.assertEqual([c['options'] for c in plan['cases']], [{'context': 4096}] * 2)
        self.assertEqual(plan['dependencies'], [dict(id='engine', version='v1', reused=False,
                                                     required_by=['tiny/q4', 'tiny/q8'])])
        self.assertEqual(plan['download_bytes'], sum(len(n) for n in ('q4.gguf', 'q8.gguf', 'fake-server.tar.gz')))
        self.assertEqual(plan['installs'][1]['download_bytes'], len('q8.gguf'))
        self.assertEqual(sum('Install and trust' in a for a in plan['approvals']), 1)
        with self.assertRaises(ShooError):
            bench.submit(plan)
        job = self.enqueue(plan, install_consent=plan['id'])
        with patch.object(bench.selection, 'resolve', side_effect=AssertionError('worker resolved a new target')):
            self.assertEqual(bench.worker(job), 0, bench.report(job))
        self.assertEqual(staged, ['engine', 'tiny', 'tiny'])
        self.assertEqual(len(self.starts), 2)
        self.assertEqual(len(bench.compare(job)['results']), 2)
        self.assertEqual(len({m.binary for m in packages.models().values()}), 1)
        model = next(iter(packages.models().values()))
        old = {key: value for key, value in model.settings['package'].items() if key not in ('defaults', 'label')}
        self.assertEqual(bench._stamp(model), bench._stamp(replace(model, settings=model.settings | {'package': old})))
        with patch.object(runtime, 'launch_plan'):
            installed = bench.prepare(spec)
        self.assertEqual((installed['download_bytes'], installed['installs']), (0, []))

    def test_secondary_instance_ownership_and_conflicts(self):
        self.records['cpu'] = dict(unit='old', gpu='cpu', model='old', state='failed', port=free_port())
        self.records['run-2'] = dict(unit='new', gpu='cpu', model='user', state='active', port=free_port())
        with self.assertRaises(bench.Conflict):
            bench._idle(gpu.cpu(), {'max_load': 20, 'max_temp': 82}, False)
        self.records['run-2']['owner'] = 'job'
        self.assertEqual(bench._own(self.records['run-2'], 'job')['unit'], 'new')
        self.records['cpu']['state'] = 'active'
        with self.assertRaises(bench.Conflict):
            bench._own(self.records['run-2'], 'job')
        with patch.object(runtime, 'stop') as stop:
            bench._cleanup(gpu.cpu(), 'job')
            stop.assert_called_once_with(gpu.cpu(), expected='new', owner='job')

    def test_short_name_does_not_override_legacy_model(self):
        from shoo import selection

        with patch.object(selection, 'resolve', side_effect=AssertionError('legacy selection')):
            plan = bench.prepare(self.spec)
            self.assertEqual(plan['cases'][0]['model'], self.model.id)
            with self.assertRaises(ShooError):
                bench.prepare(self.spec | dict(cases=[dict(model=self.model.id, artifact='q4')]))

    def test_preflight_invalid(self):
        for spec in (dict(repeats=True), dict(watts=[200]), dict(timeout=-4), dict(until='25:00'),
                     dict(cases=[]), dict(matrix={'layers': [1]}), dict(workloads=[{'seed': -1}])):
            with self.subTest(spec=spec), self.assertRaises(ShooError):
                bench.prepare(self.spec | spec)

    def test_batches_real_loopback_and_truncated_stream(self):
        target = self.serve()
        data = bench_load.batch(target, bench_load.workload('chat', dict(concurrency=2)))
        self.assertEqual(data['units'], 4)
        self.assertTrue(data['passed'])
        self.assertIsNotNone(data['intertoken_s'])
        self.server.complete = False
        with self.assertRaisesRegex(ShooError, 'DONE'):
            bench_load.batch(target, bench_load.workload('chat', {}))

    def test_speech_multipart_and_metrics(self):
        target = self.serve() | dict(kind='speech')
        wav = self.home / 'sample.wav'
        wav.write_bytes(b'RIFF' + bytes(8))
        item = dict(audio=str(wav), reference='a red car', duration=2, max_wer=0.1, concurrency=1)
        with patch.object(bench_load, '_read', return_value=wav.read_bytes()):
            result = bench_load.batch(target, item)
        self.assertAlmostEqual(result['wer'], 1 / 3)
        self.assertGreater(result['cer'], 0)
        self.assertFalse(result['passed'])
        self.assertIn(b'name="file"', self.server.requests[0][1])
        self.assertEqual(bench_load._distance('café', 'café'), 0)
        self.assertEqual(bench_load._distance('kitten', 'sitting'), 3)

    def test_image_shape_seed_and_quality(self):
        item = bench_load.workload('image', dict(prompt='test', seed=5))

        def generate(**args):
            args['output'].write_bytes(b'local fixture')
            return dict(width=512, height=512, seed=5)

        with patch.object(bench_load.image, 'generate', side_effect=generate):
            measured = bench_load.picture(dict(timeout=10, record={}), item)
            self.assertIsNone(measured['passed'])
            with self.assertRaises(ShooError):
                bench_load.picture(dict(timeout=10, record={}), item | dict(seed=6))
            with patch.object(bench_load, '_pixels', side_effect=[b'abc', b'abd']), patch.object(bench_load, '_read'):
                result = bench_load.picture(dict(timeout=10, record={}), item | dict(reference='ref.png'))
                self.assertAlmostEqual(result['rgb_mae'], 1 / 765)
                self.assertTrue(result['passed'])

    def test_worker_end_to_end_and_stale(self):
        self.serve()
        job = self.enqueue(bench.prepare(self.spec | dict(warmup=1)))
        self.assertEqual(bench.worker(job), 0)
        self.assertEqual(bench.jobs()[0]['done'], 2)
        self.assertEqual(len(self.starts), len(self.stops))
        self.assertEqual(len(self.server.requests), 4)
        self.assertIn('Speed', bench.report(job))
        self.assertEqual(bench.save(job), 'fixture')
        self.assertEqual(bench.best(self.model, gpu.cpu()), {})
        exported = json.dumps(bench.preview(job))
        for forbidden in ('fixture', 'Reply', 'sha256', 'uuid', str(self.home)):
            self.assertNotIn(forbidden, exported)
        self.model.source.write_bytes(b'updated')
        self.assertIsNone(bench.best(self.model, gpu.cpu()))
        self.assertTrue(bench.compare(job)['stale'])

    def test_resume_after_exception_never_restarts_completed_cell(self):
        self.serve()
        job = self.enqueue(bench.prepare(self.spec))
        first = bench._trial

        def crash(plan, trial, *args):
            if trial['repeat'] == 1:
                raise RuntimeError('simulated worker crash')
            return first(plan, trial, *args)

        with patch.object(bench, '_trial', side_effect=crash):
            self.assertEqual(bench.worker(job), 1)
        self.assertEqual(bench.jobs()[0]['done'], 1)
        with patch.object(subprocess, 'Popen'):
            bench.resume(job)
        self.assertEqual(bench.worker(job), 0)
        self.assertEqual(len(self.starts), 2)
        self.assertEqual(len(self.stops), 2)
        self.assertEqual(bench.jobs()[0]['done'], 2)

    def test_foreign_instance_is_skipped(self):
        self.records['cpu'] = dict(model='working', port=free_port(), state='active', gpu='cpu', owner='other')
        plan = bench.prepare(self.spec)
        self.assertTrue(plan['conflicts'])
        job = self.enqueue(plan)
        self.assertEqual(bench.worker(job), 0)
        self.assertIn('skipped', bench.report(job))
        self.assertEqual(self.starts, [])
        self.assertEqual(self.stops, [])

    def test_timeout_and_cancel_stop_only_owned_service(self):
        self.serve()
        self.server.delay = 2
        job = self.enqueue(bench.prepare(self.spec | dict(repeats=1, timeout=1)))
        self.assertEqual(bench.worker(job), 0)
        self.assertIn('timeout', bench.report(job))
        job = self.enqueue(bench.prepare(self.spec))
        with ThreadPoolExecutor(max_workers=1) as pool:
            worker = pool.submit(bench.worker, job)
            for _ in range(100):
                if len(self.server.requests) >= 2:
                    break
                time.sleep(0.02)
            bench.cancel(job)
            self.assertEqual(worker.result(timeout=3), 0)
        self.assertEqual(bench.jobs()[0]['status'], 'cancelled')
        self.assertEqual(len(self.stops), 2)
        self.assertEqual(self.records, {})

    def test_grid_consent_and_no_permission_measure_only(self):
        self.serve()
        fake = gpu.GPU(0, 'test', 'GPU-12345678-aaaa-bbbb-cccc-123456789012', limit=230,
                       minimum=150, maximum=300, total=8000, utilization=0, temperature=45)
        with patch.object(bench, '_device', return_value=fake), patch.object(bench, '_background', return_value={}), \
                patch.object(power, 'Sensor') as sensor, patch.object(power.Driver, 'permitted', return_value=False):
            sensor.return_value.sample.side_effect = lambda: dict(energy_mj=100, draw=10, limit=230,
                                                                    time=time.monotonic(), temperature=40)
            plan = bench.prepare(self.spec | dict(gpu=fake.uuid, repeats=1, watts=[150, 200, 300]))
            self.assertEqual(plan['refine_watts'], [175, 250])
            with self.assertRaises(ShooError):
                bench.submit(plan, power_consent='wrong')
            job = self.enqueue(plan, power_consent=plan['id'])
            self.assertEqual(bench.worker(job), 0)
            self.assertTrue(bench.jobs()[0]['measure_only'])
            self.assertEqual(len(self.starts), 1)

    def test_stats_thresholds(self):
        self.assertNotIn('p50', bench._stats([1]))
        self.assertNotIn('p95', bench._stats(range(19)))
        self.assertEqual(bench._stats(range(1, 21))['p95'], 19)

    def test_worker_recovery_does_not_clean_live_job_or_another_owner(self):
        plan = bench.prepare(self.spec)
        job = self.enqueue(plan)
        self.assertEqual(bench.job_plan(job), plan)
        folder = bench._folder(job)
        status = bench._read(folder / 'status.json')
        power.durable(folder / 'status.json', status | dict(status='running'))
        self.records['cpu'] = dict(unit='fixture.service', owner='bench-' + job, state='active')
        with bench._exclusive(folder):
            self.assertEqual(bench.recover(), [])
        self.assertEqual(self.stops, [])
        self.records['cpu']['owner'] = 'another'
        self.assertEqual(bench.recover(), [])
        self.assertEqual(self.stops, [])
        self.records['cpu']['owner'] = 'bench-' + job
        self.assertEqual(bench.recover(), [])
        self.assertEqual(self.stops, ['fixture.service'])
        self.assertEqual(bench.jobs()[0]['status'], 'interrupted')

    def test_cancellation_inside_install_callback_and_plan_details(self):
        from shoo import packages
        fake = replace(self.model, settings=self.model.settings | {'package': {'revision': '42'}})
        offer = dict(trust='pin', version='1', packages=['fixture'], bytes=10, fingerprint='pin',
                     permissions='read only', code={'fake': '1'}, sources=[dict(sha256='id', size=10)])
        with patch.object(catalog, 'discover', return_value={}), patch.object(packages, 'plan', return_value=offer), \
                patch.object(packages, 'preview', return_value=fake):
            plan = bench.prepare(self.spec | dict(cases=[dict(model='pkg/a/b/c')]))
        self.assertEqual(plan['installs'][0]['revision'], '42')
        self.assertEqual(plan['download_bytes'], 10)
        with self.assertRaises(ShooError):
            bench.submit(plan)
        job = self.enqueue(plan, install_consent=plan['id'])

        def install(_, check, **kwargs):
            self.assertEqual(kwargs['expected'], 'pin')
            bench.cancel(job)
            check()
            self.fail('installer continued')

        with patch.object(packages, 'install', side_effect=install):
            self.assertEqual(bench.worker(job), 0)
        self.assertEqual(bench.jobs()[0]['status'], 'cancelled')
        self.assertEqual(self.starts, [])

    def test_power_profiles_and_restore_each_temporary_change(self):
        self.serve()
        fake = gpu.GPU(0, 'test', 'GPU-12345678-aaaa-bbbb-cccc-123456789012', limit=230,
                       minimum=150, maximum=300, total=8000, utilization=0, temperature=45)
        calls = []

        def write(device, watts):
            nonlocal fake
            self.assertEqual(device, fake)
            fake = replace(fake, limit=watts)
            calls.append(watts)

        def sample():
            return dict(energy_mj=100, draw=10, limit=fake.limit, temperature=40, vram=100,
                        time=time.monotonic(), ram=500)

        def fake_request(target, item, tick):
            tick()
            speed, joules = {150: (90, 50), 200: (96, 55), 250: (100, 75)}[fake.limit]
            return dict(throughput=speed, units=100, joules=joules, source='fake', passed=True)

        with patch.object(bench, '_device', side_effect=lambda _: fake), \
                patch.object(bench, '_background', return_value={}), patch.object(power, 'Sensor') as sensor, \
                patch.object(power.Driver, 'permitted', return_value=True), \
                patch.object(power.Driver, 'read', side_effect=lambda _: fake), \
                patch.object(power.Driver, 'write', side_effect=write), patch.object(bench, '_batch', side_effect=fake_request):
            sensor.return_value.sample.side_effect = sample
            plan = bench.prepare(self.spec | dict(gpu=fake.uuid, repeats=1, watts=[150, 250]))
            job = self.enqueue(plan, power_consent=plan['id'])
            self.assertEqual(bench.worker(job), 0)
            profiles = {r['watts']: r['profiles'] for r in bench.compare(job)['results']}
            self.assertEqual(profiles, {150: ['Efficiency'], 200: ['Balanced'], 250: ['Speed']})
            self.assertEqual(calls[1::2], [230] * 3)
            self.assertEqual(calls[-2], 200)
            bench.save(job, 2)
            result = bench.best_info(self.model, fake)
            self.assertEqual((result['watts'], result['peak_vram_mib'], result['peak_ram_mib']), (200, 100, 500))

    def test_report_no_token_count_or_power(self):
        self.serve()
        job = self.enqueue(bench.prepare(self.spec | dict(repeats=1)))
        with patch.object(bench, '_batch', return_value=dict(passed=True, source='unavailable',
                                                            throughput=None, units=None, joules=None)):
            self.assertEqual(bench.worker(job), 0)
        self.assertIn('Throughput unavailable', bench.report(job))
        with self.assertRaises(ShooError):
            bench.save(job)

    def test_compound_data_only_package_and_missing_dependency(self):
        from shoo import packages
        settings = {'root': str(self.home), 'package': {'data_only': True, 'files': ['model.bin', 'config.json']}}
        model = replace(self.model, source=self.home, engine='Whisper', settings=settings)
        self.assertEqual(list(bench._files(model)), [self.home / 'model.bin', self.home / 'config.json'])
        with patch.object(packages, 'plan', return_value={'dependency_error': 'No engine'}):
            with self.assertRaisesRegex(ShooError, 'No engine'):
                bench._missing('pkg/test/ct2/whisper-local')
