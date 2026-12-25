"""One engine on several cards. No real device, launcher, systemd unit or upstream artifact."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path

import unittest
import json

from shoo import ShooError, registry_sandbox, registry_store, packages, registry, runtime, catalog, gpu

if __package__:
    from . import test_packages, test_runtime
else:
    import test_packages
    import test_runtime


class EngineSharingTests(unittest.TestCase):
    def setUp(self):
        self.fake = test_runtime.RuntimeTests()
        self.addCleanup(self.fake.doCleanups)
        self.fake.setUp()
        self.a, self.b = self.fake.a, self.fake.b
        self.host = {'VLLM_PORT': '21000', 'VLLM_HOST_IP': '192.0.2.1', 'CUDA_VISIBLE_DEVICES': 'all'}
        self.enterContext(patch.object(gpu, 'environment', return_value=self.host))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No real launcher')))
        settings = {'launcher': str(self.fake.binary), 'port': 21000,
                    'env': {'VLLM_OFFLOAD_KEEP_SHM': '0', 'TRITON_CACHE_DIR': str(self.fake.home / 'custom')}}
        self.model = catalog.Model('example', 'Example', 'vLLM', self.fake.home, settings)
        self.fake.models[self.model.id] = self.model

    def worker(self, row):
        with patch('subprocess.Popen') as popen, patch.object(runtime, 'notify'), patch.object(runtime, 'request') as request:
            child = popen.return_value
            child.poll.side_effect = [None, 0]
            child.wait.return_value = 0
            status = runtime.serve(row['model'], row['gpu'], row['port'], row['unit'], row['options'],
                                   package=row['package'])
            self.assertEqual(status, 0)
            self.assertEqual(request.call_args.args[0], row['port'])
            return popen.call_args.args[0], popen.call_args.kwargs['env']

    def test_concurrent_instances_share_weights_and_launcher_only(self):
        with ThreadPoolExecutor(2) as pool:
            left, right = pool.map(lambda card: runtime.start(self.model, card, options={}), (self.a, self.b))
        for field in ('instance', 'unit', 'gpu', 'endpoint'):
            self.assertNotEqual(left[field], right[field])
        self.assertEqual({left['port'], right['port']}, {21000, 21001})
        args_a, env_a = self.worker(left)
        args_b, env_b = self.worker(right)
        self.assertEqual(args_a, args_b)
        self.assertEqual(env_a['MODEL'], env_b['MODEL'])
        self.assertEqual(env_a['HF_HOME'], env_b['HF_HOME'])
        self.assertEqual(env_a['EXTRA_ARGS'], '')
        self.assertIn('--cpu-offload-gb 5', env_b['EXTRA_ARGS'])
        for env, row in ((env_a, left), (env_b, right)):
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'], row['gpu'])
            self.assertEqual(env['PORT'], str(row['port']))
            self.assertEqual(env['HOST'], '127.0.0.1')
            self.assertEqual(env['VLLM_HOST_IP'], '127.0.0.1')
            self.assertNotIn('VLLM_PORT', env)
            self.assertEqual(env['VLLM_OFFLOAD_KEEP_SHM'], '1')
            for key in ('TRITON_CACHE_DIR', 'FLASHINFER_WORKSPACE_BASE', 'VLLM_CACHE_ROOT', 'TORCHINDUCTOR_CACHE_DIR'):
                self.assertEqual(Path(env[key]).name, row['gpu'])
            self.assertEqual(Path(env['TRITON_CACHE_DIR']).parent, self.fake.home / 'custom')
        changed = runtime.launch_plan(self.model, replace(self.a, index=3), left['port'])[1]
        self.assertEqual(changed['TRITON_CACHE_DIR'], env_a['TRITON_CACHE_DIR'])
        self.assertEqual(self.host['CUDA_VISIBLE_DEVICES'], 'all')
        self.assertFalse((self.fake.home / 'custom').exists())
        with self.assertRaises(ShooError):
            runtime.stop(self.b, expected=left['unit'])
        runtime.stop(self.a, expected=left['unit'])
        self.assertEqual(runtime.start(self.model, self.b, options={})['unit'], right['unit'])
        self.assertEqual(runtime.preview_port(self.model, self.b, runtime.status_records()), right['port'])
        self.assertEqual(self.fake.stops, [left['unit']])

    def test_preview_skips_occupied_fallback_and_replacement_checks_ownership(self):
        first = runtime.start(self.model, self.a, options={})
        runtime.available.side_effect = lambda port: port != 21001
        port = runtime.preview_port(self.model, self.b, runtime.status_records())
        self.assertEqual(port, 21002)
        second = runtime.start(self.model, self.b, options={}, expected_port=port)
        runtime.available.side_effect = lambda p: p != 21001 and (p != port or second['unit'] in self.fake.stops)
        records = runtime.status_records()
        self.assertEqual(runtime.preview_port(self.model, self.b, records, second['unit']), port)
        with self.assertRaisesRegex(ShooError, 'changed'):
            runtime.preview_port(self.model, self.b, records, first['unit'])
        with patch.object(runtime.transports, 'check_peer', side_effect=ShooError('foreign')):
            with self.assertRaisesRegex(ShooError, 'foreign'):
                runtime.start(self.model, self.b, options={}, replace=second['unit'])
        self.assertEqual(self.fake.stops, [])
        actual = runtime.start(self.model, self.b, options={}, replace=second['unit'], expected_port=port)
        self.assertEqual(actual['port'], port)
        self.assertEqual(self.fake.stops, [second['unit']])
        self.assertEqual(runtime.status_records()[self.a.uuid]['unit'], first['unit'])

    def test_managed_build_is_reused_and_only_selected_device_is_mounted(self):
        source = test_packages.PackageTests()
        self.addCleanup(source.doCleanups)
        source.setUp()
        manifest = registry.ROOT / 'engines/engine/package.toml'
        manifest.write_text(manifest.read_text().replace('device="cpu"', 'device="cuda", min_cuda="12.8"'))
        source.clone_model('other')
        source.install('model')
        source.install('other')
        self.assertEqual(source.requests.count('build.tar.gz'), 1)
        self.assertEqual(len(registry_store.read()['builds']['engine']), 1)
        self.fake.models.update(packages.models())
        models = [self.fake.models[f'pkg/{name}/small/engine'] for name in ('model', 'other')]
        self.assertEqual(models[0].binary, models[1].binary)
        self.enterContext(patch.object(registry_sandbox, '_base', side_effect=lambda: ['fixture-sandbox']))
        self.enterContext(patch.object(gpu, 'minor', side_effect=lambda card: card.index + 10))
        self.enterContext(patch.object(Path, 'is_char_device', return_value=True))
        left = runtime.start(models[0], self.a, options={})
        right = runtime.start(models[1], self.b, options={})
        for row, index in ((left, 10), (right, 11)):
            args, env = self.worker(row)
            self.assertNotIn('CUDA_VISIBLE_DEVICES', env)
            self.assertIn(str(models[0].binary), args)
            self.assertEqual(json.loads(args[args.index('verify') + 2])['CUDA_VISIBLE_DEVICES'], row['gpu'])
            nodes = [args[i + 1] for i, token in enumerate(args) if token == '--dev-bind']
            self.assertEqual(nodes, [f'/dev/nvidia{index}', '/dev/nvidiactl', '/dev/nvidia-uvm'])
        runtime.stop(self.a, expected=left['unit'])
        self.assertEqual(runtime.status_records()[self.b.uuid]['unit'], right['unit'])
        self.assertEqual(left['package']['engine_digest'], right['package']['engine_digest'])
        packages.verify('engine')
