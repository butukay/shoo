"""One llama.cpp worker on two fake GPUs, with exclusive ownership of both."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path

import unittest
import json

from shoo import ShooError, registry_sandbox, packages, registry, runtime, power, split, gpu

if __package__:
    from . import test_packages, test_runtime
else:
    import test_packages
    import test_runtime


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.fake = test_runtime.RuntimeTests()
        self.addCleanup(self.fake.doCleanups)
        self.fake.setUp()
        self.a, self.b = self.fake.a, self.fake.b
        self.model = self.fake.first
        self.placement = self.b, 40
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No real launcher')))
        self.enterContext(patch.object(gpu, 'environment', return_value={'LLAMA_ARG_DEVICE': 'none'}))

    def test_one_worker_and_two_ordered_visible_gpus(self):
        with patch.object(runtime, 'command', wraps=self.fake.command) as launch:
            row = runtime.start(self.model, self.b, options={'layers': 32}, split=(self.a, 65))
        argv = launch.call_args.args[0]
        payload = argv[argv.index('_run') + 5:]
        self.assertEqual(len(payload), 4)
        self.assertEqual(row['split'], [self.a.uuid, 65])
        self.assertEqual(json.loads(payload[3]), row['split'])
        self.assertEqual(len(runtime.instances()), 1)
        records = runtime.status_records()
        for device in (self.a, self.b):
            live, = runtime.on_device(records, device, live=True)
            self.assertEqual(live['unit'], row['unit'])
            self.assertFalse(runtime.reusable(live, self.model, {'layers': 32}))
        with patch('subprocess.Popen') as popen, patch.object(runtime, 'notify'), patch.object(runtime, 'request'):
            child = popen.return_value
            child.poll.side_effect = [None, 0]
            child.wait.return_value = 0
            runtime.serve(row['model'], row['gpu'], row['port'], row['unit'], row['options'], split=(self.a, 65))
        args, env = popen.call_args.args[0], popen.call_args.kwargs['env']
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], f'{self.b.uuid},{self.a.uuid}')
        self.assertNotIn('LLAMA_ARG_DEVICE', env)
        for flag, value in [('--device', 'CUDA0,CUDA1'), ('--split-mode', 'layer'), ('--tensor-split', '35,65'),
                            ('--n-gpu-layers', '32'), ('--port', str(row['port']))]:
            self.assertEqual(args[args.index(flag) + 1], value)
        with self.assertRaisesRegex(ShooError, 'primary'):
            runtime.stop(self.a, expected=row['unit'])
        self.assertFalse(self.fake.stops)
        runtime.stop(self.b, expected=row['unit'])
        self.assertEqual(self.fake.stops, [row['unit']])
        self.assertFalse(runtime.instances())

    def test_bad_targets_settings_and_incompatible_adapters(self):
        for pairing in [(gpu.cpu(), 10), (self.a, 10), (self.b, 0), (self.b, 100), (self.b, 40.1), (self.b, True),
                        (replace(self.b, vendor='amd'), 40), (replace(self.b, total=None), 40),
                        (replace(self.b, index=self.a.index), 10), ('bad', 40), (self.b, 33, 5), ()]:
            with self.subTest(pairing=pairing), self.assertRaises(ShooError):
                runtime.launch_plan(self.model, self.a, 24500, split=pairing)
        for key in ('Whisper', 'vLLM', 'Glimmer', 'PrismML', 'Ollama', 'ImageGen'):
            with self.subTest(key=key), self.assertRaisesRegex(ShooError, 'llama.cpp'):
                split.check(replace(self.model, engine=key), self.a, self.placement, {}, {})
        for count in (0, 1):
            with self.subTest(count=count), self.assertRaisesRegex(ShooError, 'two GPU layers'):
                runtime.start(self.model, self.a, split=self.placement, options={'layers': count})
        for requirements in ({'device': 'cpu'}, {'min_vram': 18000}, {'min_cuda': '12.9'}, {'min_cc': '10.0'}):
            candidate = replace(self.model, settings=self.model.settings | {'requirements': requirements})
            with self.subTest(requirements=requirements), self.assertRaises(ShooError):
                split.check(candidate, self.a, self.placement, {}, {})
        self.assertFalse(runtime.instances())

    def test_split_cannot_replace_share_or_interrupt(self):
        for kwargs in ({'owner': 'job'}, {'replace': 'x'}, {'alongside': True}):
            with self.assertRaisesRegex(ShooError, 'splitting'):
                runtime.start(self.model, self.a, split=self.placement, options={}, **kwargs)
        row = runtime.start(self.model, self.a, split=self.placement, options={})
        for device in (self.a, self.b):
            for kwargs in ({}, {'owner': 'bench'}, {'replace': row['unit']}, {'alongside': True}):
                with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ShooError, 'split'):
                    runtime.start(self.model, device, options={}, **kwargs)
            with self.assertRaisesRegex(ShooError, 'split'):
                runtime.preview_port(self.model, device, runtime.status_records())
        self.assertFalse(self.fake.stops)
        self.assertEqual(len(runtime.instances()), 1)

    def test_unknown_busy_and_benchmark_conflicts_are_checked_on_both_cards(self):
        for device in (self.a, self.b):
            row = runtime.start(self.model, device, options={}, owner='bench-test')
            self.assertNotIn('split', row)
            for state in ('active', 'activating', 'deactivating', 'unknown'):
                self.fake.units[row['unit']] = state
                with self.subTest(state=state), self.assertRaisesRegex(ShooError, 'busy'):
                    runtime.start(self.model, self.a, split=self.placement, options={})
            self.fake.units[row['unit']] = 'active'
            runtime.stop(device, expected=row['unit'], owner='bench-test')
        self.assertEqual(len(self.fake.stops), 2)

    def test_opposite_requests_serialize_exclusively(self):
        def start(pair):
            primary, secondary = pair
            try:
                return runtime.start(self.model, primary, split=(secondary, 50), options={})
            except ShooError as exc:
                self.assertRegex(str(exc), 'busy|device in use')
                return None

        with ThreadPoolExecutor(2) as pool:
            result = list(pool.map(start, [(self.a, self.b), (self.b, self.a)]))
        self.assertEqual(sum(bool(row) for row in result), 1)
        self.assertEqual(len(runtime.instances()), 1)
        self.assertFalse(self.fake.stops)

    def test_secondary_is_rechecked_under_lock_and_in_worker(self):
        split.check(self.model, self.a, self.placement, {}, {})
        with patch.object(gpu, 'read', return_value=([self.a], '')):
            with self.assertRaisesRegex(ShooError, 'GPU-b'):
                runtime.start(self.model, self.a, split=self.placement, options={})
            with self.assertRaisesRegex(ShooError, 'GPU-b'):
                runtime.serve(self.model.id, self.a.uuid, 24500, 'mock', split=self.placement)
        with patch.object(power, 'guard', wraps=power.guard) as guard:
            with patch.object(gpu, 'read', return_value=([self.b, replace(self.a, vendor='amd')], '')):
                with self.assertRaisesRegex(ShooError, 'NVIDIA'):
                    runtime.start(self.model, self.b, split=(self.a, 25), options={})
            self.assertEqual([call.args[0] for call in guard.call_args_list], [self.a.uuid, self.b.uuid])
        self.assertFalse(self.fake.units)

    def test_single_gpu_payload_and_flags_are_unchanged(self):
        with patch.object(runtime, 'command', wraps=self.fake.command) as launch:
            row = runtime.start(self.model, self.a, options={})
        argv = launch.call_args.args[0]
        self.assertEqual(len(argv[argv.index('_run') + 5:]), 3)
        self.assertNotIn('split', row)
        args, env, *_ = runtime.launch_plan(self.model, self.a, row['port'])
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], self.a.uuid)
        self.assertNotIn('--tensor-split', args)
        self.assertNotIn('--device', args)
        self.assertNotIn('--split-mode', args)

    def test_managed_split_is_limited_to_the_two_requested_cards(self):
        fixture = test_packages.PackageTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        manifest = registry.ROOT / 'engines/engine/package.toml'
        manifest.write_text(manifest.read_text().replace('device="cpu"', 'device="cuda", min_cuda="12.8"'))
        fixture.install()
        model, = packages.models().values()
        first = replace(self.b, uuid='GPU-aabbccdd-1111-2222-3333-444455556666')
        second = replace(self.a, uuid='GPU-ddccbbaa-1111-2222-3333-444455556666')
        self.enterContext(patch.object(registry_sandbox, '_base', side_effect=lambda: ['fixture-sandbox']))
        self.enterContext(patch.object(gpu, 'minor', side_effect=lambda card: card.index + 10))
        self.enterContext(patch.object(Path, 'is_char_device', return_value=True))
        args, *_ = runtime.launch_plan(model, first, 24500, split=(second, 35))
        variables = json.loads(args[args.index('verify') + 2])
        self.assertEqual(variables['CUDA_VISIBLE_DEVICES'], f'{first.uuid},{second.uuid}')
        self.assertEqual(args[args.index('--tensor-split') + 1], '65,35')
        nodes = [args[i + 1] for i, token in enumerate(args) if token == '--dev-bind']
        self.assertEqual(nodes, ['/dev/nvidia11', '/dev/nvidia10', '/dev/nvidiactl', '/dev/nvidia-uvm'])
        self.assertEqual(fixture.requests.count('build.tar.gz'), 1)
