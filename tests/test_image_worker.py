"""Image worker integration using local requests, generated snapshots and fake pipelines."""

from unittest.mock import MagicMock, patch
from threading import Thread
from pathlib import Path

import http.client
import subprocess
import tempfile
import unittest
import socket
import time
import json
import sys
import os

from shoo import ShooError, registry_sandbox, image_worker as worker, isolation, downloads, image, gpu

REVISION = 'f' * 40
PNG = b'\x89PNG\r\n\x1a\n' + b'X' * worker.CHUNK


def request(port, path, *, token='test', method='GET', body=None, headers=None):
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
    try:
        connection.request(method, path, body=body, headers={'Authorization': 'Bearer ' + token} | (headers or {}))
        with connection.getresponse() as response:
            return response.status, json.loads(response.read() or 'null')
    finally:
        connection.close()


class ImageWorkerTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def settings(self, name, offload='model'):
        preset = worker.MODELS[name]
        root = self.home / ('models--' + preset['repo'].replace('/', '--')) / 'snapshots' / REVISION
        root.mkdir(parents=True, exist_ok=True)
        (root / preset.get('cache_index', 'model_index.json')).write_text('{}')
        return dict(IMAGEGEN_MODEL=name, IMAGEGEN_REVISION=REVISION, IMAGEGEN_CACHE_DIR=str(self.home),
                    IMAGEGEN_GPU='0', IMAGEGEN_OFFLOAD=offload, IMAGEGEN_VRAM_GB='10')

    def test_four_installed_layouts_and_execution_arguments(self):
        sources = downloads.catalog()
        self.assertEqual(len(worker.MODELS), 4)
        for key in ('flux-klein-sdnq', 'krea-turbo-sdnq', 'moss-sft', 'moss-w4a8'):
            spec = sources[key]
            name = spec['recipe']['model'].removeprefix('image/')
            preset = worker.MODELS[name]
            self.assertEqual(preset['repo'], spec['repo'])
            env = self.settings(name) | dict(SHOO_IMAGE_APPROVED_REVISION=REVISION)
            torch, diffusers, custom = MagicMock(), MagicMock(), MagicMock()
            torch.cuda.device_count.return_value = 1
            torch.cuda.get_device_capability.return_value = (8, 6)
            torch.cuda.get_device_properties.return_value.total_memory = 20 * 2**30
            fake = dict(torch=torch, diffusers=diffusers, sdnq=MagicMock())
            with self.subTest(name=name), patch.dict(os.environ, env, clear=True), patch.dict(sys.modules, fake), \
                    patch.object(worker, '_module', return_value=custom) as imported:
                pipeline = worker.Pipeline()
                self.assertIsNone(pipeline.pipe)
                class Scheduler:
                    config = {}
                    from_config = staticmethod(lambda config: Scheduler())
                custom.MOSSImagePipeline.from_pretrained.return_value.scheduler = Scheduler()
                loaded = pipeline.load(torch)
                torch.cuda.set_per_process_memory_fraction.assert_called_once_with(.5, 0)
                if name == 'moss-orbitquant':
                    custom.load_pipeline.assert_called_once_with(str(pipeline.root), device='cuda', offload=True)
                    imported.assert_called_once_with(pipeline.root / 'moss_orbitquant.py')
                else:
                    cls = diffusers.DiffusionPipeline
                    if name == 'moss-bf16':
                        cls = custom.MOSSImagePipeline
                        imported.assert_called_once_with(pipeline.root / 'pipeline_moss_image.py')
                    else:
                        imported.assert_not_called()
                    params = cls.from_pretrained.call_args.kwargs
                    self.assertTrue(params['local_files_only'] and params['use_safetensors'])
                    self.assertEqual(params['trust_remote_code'], name == 'moss-bf16')
                    loaded.enable_model_cpu_offload.assert_called_once_with(gpu_id=0)
                pipeline.pipe = loaded
                im = loaded.return_value.images[0]
                im.size = (256, 512)
                im.save.side_effect = lambda file, format: file.write(PNG)
                self.assertEqual(pipeline.render('fixture', 256, 512, 7), PNG)
                torch.Generator.return_value.manual_seed.assert_called_once_with(7)
                args = loaded.call_args.kwargs
                self.assertEqual(args['guidance_scale'], preset['guidance'])
                self.assertEqual(args['num_inference_steps'], preset['steps'])
                if name.startswith('moss'):
                    self.assertEqual(args['uncond_skip_layers'], [22])

    def test_requires_pinned_approval_and_allowed_offload_before_import(self):
        for name in ('moss-bf16', 'moss-orbitquant'):
            env = self.settings(name)
            with patch.dict(os.environ, env, clear=True), self.assertRaisesRegex(ValueError, 'approval'):
                worker.Pipeline()
            env['SHOO_IMAGE_APPROVED_REVISION'] = 'a' * 40
            with patch.dict(os.environ, env, clear=True), self.assertRaisesRegex(ValueError, 'approval'):
                worker.Pipeline()
        env.update(SHOO_IMAGE_APPROVED_REVISION=REVISION, IMAGEGEN_OFFLOAD='sequential')
        with patch.dict(os.environ, env, clear=True), self.assertRaisesRegex(ValueError, 'offload'):
            worker.Pipeline()

    def start(self):
        pipeline = MagicMock()
        pipeline.name = 'klein-4b'
        pipeline.offload = 'model'
        pipeline.pipe = None
        self.server = self.enterContext(worker.Server(0, b'Bearer test', pipeline))
        self.port = self.server.server_port
        self.record = dict(endpoint=f'http://127.0.0.1:{self.port}/mcp', port=self.port)
        thread = Thread(target=self.server.serve_forever, args=(.03,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(self.server.shutdown)
        return pipeline

    def test_real_mcp_client_lazy_health_and_chunk_release(self):
        pipeline = self.start()

        def render(prompt, width, height, seed):
            status, health = request(self.port, '/health')
            self.assertEqual(status, 200)
            self.assertFalse(health['loaded'])
            self.assertTrue(health['busy'])
            pipeline.pipe = object()
            return PNG

        pipeline.render.side_effect = render
        info = image.rpc(self.record['endpoint'], 'test', 'initialize', {'protocolVersion': '2025-06-18'}, 1, 2)
        self.assertIn('resources', info['capabilities'])
        listing = image.rpc(self.record['endpoint'], 'test', 'tools/list', {}, 2, 2)
        self.assertEqual([tool['name'] for tool in listing['tools']], ['generate_image', 'release_media'])
        pipeline.render.assert_not_called()
        result = image.generate('sample', output=self.home, record=self.record, token='test', seed=7, timeout=3)
        self.assertEqual(Path(result['path']).read_bytes(), PNG)
        self.assertEqual(result['model'], pipeline.name)
        self.assertEqual(result['seed'], 7)
        self.assertFalse(self.server.images.media)
        health = request(self.port, '/health')[1]
        self.assertTrue(health['loaded'])
        self.assertFalse(health['busy'])

    def test_auth_validation_busy_and_safe_errors(self):
        pipeline = self.start()
        self.assertEqual(request(self.port, '/health', token='wrong')[0], 401)
        self.assertEqual(request(self.port, '/health', headers={'Origin': 'http://localhost'})[0], 401)
        self.assertEqual(request(self.port, '/health', headers={'Host': 'example.org'})[0], 401)
        self.assertEqual(request(self.port, '/mcp', method='POST', body=b'hi')[0], 415)
        named = self.server.images
        args = dict(prompt='fixture')
        for change in (dict(seed=True), dict(width=32), dict(height=1536), dict(prompt=' ')):
            self.assertTrue(named.call('generate_image', args | change, lambda: False)['isError'])
        with named.busy:
            self.assertTrue(named.call('generate_image', args, lambda: False)['isError'])
        pipeline.render.assert_not_called()
        pipeline.render.side_effect = RuntimeError('private prompt')
        failure = named.call('generate_image', args, lambda: False)
        self.assertTrue(failure['isError'])
        self.assertNotIn('private prompt', str(failure))
        pipeline.render.side_effect = None
        pipeline.render.return_value = PNG
        self.assertTrue(named.call('generate_image', args, lambda: True)['isError'])
        self.assertFalse(named.media)
        uri = named.call('generate_image', args, lambda: False)['structuredContent']['uri']
        with self.assertRaises(KeyError):
            named.read(uri + '/4')
        with patch.object(time, 'monotonic', return_value=time.monotonic() + 400):
            named.expire()
        with self.assertRaises(KeyError):
            named.read(uri + '/0')

    def test_sandbox_entrypoint_starts_without_importing_torch(self):
        try:
            registry_sandbox.probe()
        except ShooError as exc:
            self.skipTest(str(exc))
        env = self.settings('klein-4b')
        env.update(SHOO_IMAGE_KEY_FILE='/run/image.key', IMAGEGEN_CACHE_DIR='/weights')
        key = self.home / 'fixture.key'
        isolation.create_key(key)
        with socket.create_server(('127.0.0.1', 0)) as available:
            port = available.getsockname()[1]
        mounts = {Path(worker.__file__): '/image_worker.py', key: '/run/image.key'}
        for path in self.home.rglob('model_index.json'):
            mounts[path] = '/weights/' + str(path.relative_to(self.home))
        args = ['/usr/bin/python3', '-IB', '/image_worker.py', '--host', '127.0.0.1', '--port', str(port)]
        args, base, cwd = registry_sandbox.wrap(args, env, '/tmp', port=port, mounts=mounts, device=gpu.cpu(), timeout=3)
        with subprocess.Popen(args, cwd=cwd, env=base, stderr=subprocess.PIPE) as proc:
            try:
                for _ in range(40):
                    try:
                        status, data = request(port, '/health', token=key.read_text())
                        self.assertEqual(status, 200)
                        self.assertFalse(data['loaded'] or data['busy'])
                        break
                    except (OSError, http.client.HTTPException):
                        time.sleep(.04)
                else:
                    self.fail('Sandbox worker did not become ready.')
            finally:
                proc.terminate()
                proc.wait(timeout=5)
