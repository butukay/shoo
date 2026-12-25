"""Public wheel locks, inert generated packages and a temporary Python provider."""

from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest
import hashlib
import zipfile
import base64
import sys

from shoo import registry_sandbox, interpreters, image_store as image, registry_store as store, speech_store as wheels
from shoo import ShooError, registry, catalog, gpu

if __package__:
    from .test_interpreters import executable
    from .test_speech_store import wheel
else:
    from test_interpreters import executable
    from test_speech_store import wheel


class ImageStoreTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(store, 'DATA', self.home / 'data'))
        self.enterContext(patch.object(catalog, 'config', return_value={}))
        self.enterContext(patch.object(interpreters, 'ROOT', self.home / 'sysroot'))
        self.enterContext(patch.object(image.platform, 'libc_ver', return_value=('glibc', '2.30')))
        self.enterContext(patch.object(image.platform, 'machine', return_value='x86_64'))
        self.enterContext(patch.object(sys, 'executable', ''))
        self.enterContext(patch('urllib.request.build_opener', side_effect=AssertionError('No network')))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No external programs')))
        self.probe = self.enterContext(patch.object(registry_sandbox, 'probe'))
        self.python = executable(interpreters.ROOT / 'usr/bin/python3.14', version='3.14')
        (self.python.parents[1] / 'lib/python3.14').mkdir(parents=True)
        self.card = gpu.GPU(0, 'Fixture', 'GPU-test', cuda='13.0', cc='8.6', total=24576)
        self.model = dict(fingerprint='model', review='Image recipe', trust='', device=self.card.uuid, dependency_error='',
                          sources=[], bytes=0, dependencies=[], code={})

    def test_pinned_linux_cu130_wheels_are_offline_and_bounded(self):
        release = image._wheels()
        self.assertEqual(len(release), 65)
        self.assertEqual(len({r['sha256'] for r in release}), 65)
        self.assertEqual(sum(r['size'] for r in release), 3068857637)
        self.assertLess(max(r['size'] for r in release), 1 << 30)
        planned = image.extend(self.model, self.card)
        self.assertFalse(planned['dependency_error'])
        self.assertEqual(planned['code']['orbitquant'], '0.14.0')
        self.assertEqual(planned['code']['torch'], '2.14.1+cu130')
        self.assertTrue(all('mcp-' not in r['name'] for r in release))
        self.assertFalse(store.DATA.exists())
        self.probe.assert_not_called()
        raw = (registry.ROOT / 'runtimes/imagegen-cp314.toml').read_bytes()
        with patch.object(registry, 'read_limited', return_value=raw.replace(b'%2Bcu130', b'+cu130')):
            with self.assertRaisesRegex(ShooError, 'lock changed'):
                image._wheels()

    def fixtures(self, *, corrupt=False):
        modules = {name + '/__init__.py': b'raise AssertionError("Never import during setup")\n' for name in image.MODULES}
        modules.update({'torch/lib/libtorch.so': b'test', 'nvidia/cu13/lib/libcublas.so.13': b'cuda',
                        'sitecustomize.py': b'raise RuntimeError()', 'ignored.pth': b'import os'})
        entry, body = wheel('torch', modules, corrupt=corrupt)
        path = self.home / 'wheels'
        path.mkdir()
        (path / entry['name']).write_bytes(body)
        self.enterContext(patch.object(image, '_wheels', return_value=[entry]))
        original = store._download

        def download(step, check, directory):
            return original(step, check, directory, source=path)

        self.fetch = self.enterContext(patch.object(store, '_download', side_effect=download))

    def test_explicit_config_and_invalid_devices_never_download(self):
        self.fixtures()
        settings = {'root': str(self.home / 'external')}
        with patch.object(catalog, 'config', return_value={'imagegen': settings}):
            self.assertIs(image.extend(self.model, self.card), self.model)
            image.bind(settings, {}, {})
            image.prepare(self.model, '')
        for target in (gpu.cpu(), gpu.GPU(0, 'Old', 'GPU-old', cuda='12.8')):
            self.assertIn('CUDA 13', image.extend(self.model, target)['dependency_error'])
        self.fetch.assert_not_called()
        self.probe.assert_not_called()

    def test_consent_and_provider_change(self):
        self.fixtures()
        op = image.extend(self.model, self.card)
        for trust in ['', 'x']:
            with self.assertRaisesRegex(ShooError, 'approve'):
                image.prepare(op, trust)
        with self.assertRaisesRegex(ShooError, 'approve'):
            image.prepare(op | dict(device='GPU-wrong'), op['trust'])
        self.probe.assert_not_called()
        self.python.unlink()
        with self.assertRaisesRegex(ShooError, 'changed'):
            image.prepare(op, op['trust'])
        self.fetch.assert_not_called()

    def test_install_reuse_bind_and_reject_modified_file(self):
        self.fixtures()
        op = image.extend(self.model, self.card)
        image.prepare(op, op['trust'])
        self.assertEqual(self.fetch.call_count, 1)
        self.assertIs(image.extend(self.model, self.card), self.model)
        root = image.current()
        self.assertTrue(root)
        self.assertFalse((root / wheels.PACKAGES / 'ignored.pth').exists())
        self.assertFalse((root / wheels.PACKAGES / 'sitecustomize.py').exists())
        mounts, env = {}, {}
        image.bind({'root': str(root)}, mounts, env)
        self.assertEqual(mounts[root / '.venv'], '/venv')
        self.assertIn('/venv/lib/python3.14/site-packages/nvidia/cu13/lib', env['LD_LIBRARY_PATH'])
        self.assertIn('/venv/lib/python3.14/site-packages/torch/lib', env['LD_LIBRARY_PATH'])
        self.assertEqual(env['HF_HUB_OFFLINE'], '1')
        changed = root / wheels.PACKAGES / 'torch/lib/libtorch.so'
        changed.chmod(0o600)
        changed.write_bytes(b'changed')
        with self.assertRaisesRegex(ShooError, 'verification failed'):
            image.bind({'root': str(root)}, {}, {})
        self.assertTrue(image.extend(self.model, self.card)['trust'])

    def test_broken_record_does_not_publish(self):
        self.fixtures(corrupt=True)
        op = image.extend(self.model, self.card)
        with self.assertRaises(ShooError):
            image.prepare(op, op['trust'])
        self.assertIsNone(image.current())
        self.assertFalse(list((store.DATA / 'image').glob('*.json')))

    def test_all_locked_filenames_and_representative_cuda_paths(self):
        steps = []
        folder = self.home / 'wheel-fixtures'
        folder.mkdir()
        for pinned in image._wheels():
            path = folder / pinned['name']
            key, version, _ = path.name.split('-', 2)
            record = f'{key}-{version}.dist-info/RECORD'
            files = [f'{key}/__init__.py']
            if key == 'pillow':
                files.append('PIL/__init__.py')
            if key.startswith('nvidia_'):
                files.extend(['nvidia/cu13/__init__.py', f'nvidia/cu13/lib/lib{key}.so.13'])
            if key == 'torch':
                files.extend(['torch/lib/libtorch_cuda.so', 'torch/include/torch/csrc/api/include/torch/nn/modules/rnn.h'])
            data = b'fixture'
            checksum = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
            with zipfile.ZipFile(path, 'w') as archive:
                for filename in files:
                    archive.writestr(filename, data)
                lines = [f'{filename},sha256={checksum},{len(data)}' for filename in files]
                archive.writestr(record, '\n'.join([*lines, record + ',,', '']))
            steps.append(dict(pinned, url='https://example.invalid/' + path.name, size=path.stat().st_size,
                              sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        original = store._download
        with patch.object(image, '_wheels', return_value=steps), patch.object(
                store, '_download', side_effect=lambda *args: original(*args, source=folder)):
            op = image.extend(self.model, self.card)
            image.prepare(op, op['trust'])
            self.assertTrue(image.current())
            mounts, env = {}, {}
            image.bind({'managed_image': True}, mounts, env)
            self.assertIn('/venv', mounts.values())
            self.assertIn('nvidia/cu13/lib', env['LD_LIBRARY_PATH'])
