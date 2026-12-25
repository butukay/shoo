"""Install-layout checks with synthetic files and an isolated, GPU-free image service."""

from dataclasses import replace
from unittest.mock import patch
from pathlib import Path

import subprocess
import tempfile
import unittest
import socket
import json

from shoo import ShooError, registry_sandbox, isolation, downloads, catalog, gpu

PRESETS = {
    'flux-klein-sdnq': ('klein-4b', dict(quantization='sdnq')),
    'krea-turbo-sdnq': ('krea-2-turbo', dict(quantization='sdnq')),
    'moss-sft': ('moss-bf16', dict(custom_pipeline='pipeline_moss_image')),
    'moss-w4a8': ('moss-orbitquant', dict(loader='orbitquant', cache_index='manifest.json',
                                        extra_files=['manifest.json', 'moss_orbitquant.py', 'pipeline_moss_image.py',
                                                     'requirements.txt', 'SHA256SUMS'])),
}

FAKE = """
from pathlib import Path
import json, os

assert 'PRIVATE_DATA' not in os.environ
assert not any(Path('/dev').glob('nvidia*'))
assert not Path('.env').exists()
assert len(Path(os.environ['YUKI_API_KEY_FILE']).read_text()) == 64
assert os.environ['HF_HUB_OFFLINE'] == '1'
data = json.loads(Path('models.json').read_text())[os.environ['IMAGEGEN_MODEL']]
revision = os.environ['IMAGEGEN_REVISION']
assert revision == data['revision']
root = Path(os.environ['IMAGEGEN_CACHE_DIR']) / ('models--' + data['repo'].replace('/', '--'))
folder = root / 'snapshots' / revision
assert (folder / data.get('cache_index', 'model_index.json')).is_file()
assert set(data['files']) == {str(f.relative_to(folder)) for f in folder.rglob('*') if f.is_file()}
assert all((folder / f).read_text() == 'fixture' for f in data['files'])
try:
    (folder / 'tokenizer/tokenizer.json').write_text('modified')
except OSError:
    pass
else:
    raise AssertionError('The snapshot was writable.')
images = Path(os.environ['IMAGEGEN_OUTPUT_DIR'])
images.mkdir(mode=0o700)
(images / 'fixture.png').write_text('output')
print('verified', revision)
"""


class ManagedImageTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.plugin = self.home / 'plugins/imagegen-mcp'
        for part in ('imagegen_mcp', '.venv/bin', '../common'):
            (self.plugin / part).mkdir(parents=True)
        (self.plugin / '.venv/bin/python').symlink_to('/usr/bin/python3')
        (self.plugin / 'imagegen_mcp/__main__.py').write_text(FAKE)
        (self.plugin / '.env').touch()
        self.key = self.home / 'token'
        isolation.create_key(self.key)
        self.sources = downloads.catalog()
        self.device = gpu.cpu()

    def model(self, name):
        spec = self.sources[name]
        key, options = PRESETS[name]
        preset = dict(options, repo=spec['repo'])
        source = self.home / ('generation-' + key)
        package = dict(id=name, identity=preset['repo'], revision=spec['version'], data_only=True,
                       files=[step['name'] for step in spec['fetch']])
        for file in package['files']:
            location = source / file
            location.parent.mkdir(parents=True, exist_ok=True)
            location.write_text('fixture')
        (self.plugin / 'models.json').write_text(json.dumps({key: preset | package}))
        settings = dict(root=str(self.plugin), package=package)
        return catalog.Model('image/' + key, key, 'ImageGen', source, settings, preset=preset)

    def test_isolated_cache_for_all_four_profiles(self):
        try:
            registry_sandbox.probe()
        except ShooError as exc:
            self.skipTest(str(exc))
        for name in PRESETS:
            with self.subTest(name=name):
                model = self.model(name)
                self.assertTrue(isolation.required(model))
                digest = isolation.fingerprint(model, self.device)
                self.assertEqual(bool(digest), name.startswith('moss-'))
                with socket.create_server(('127.0.0.1', 0)) as available:
                    port = available.getsockname()[1]
                env = dict(IMAGEGEN_MODEL=model.label, PRIVATE_DATA='do not forward')
                args, env, cwd = isolation.image_plan(model, self.device, port, env, self.key, expected=digest)
                result = subprocess.run(args, cwd=cwd, env=env, capture_output=True, timeout=10, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('verified ' + model.settings['package']['revision'], result.stdout)
                self.assertFalse((self.home / 'images').exists())

    def test_missing_and_unapproved_files(self):
        model = self.model('moss-w4a8')
        package = model.settings['package']
        package['files'].remove('SHA256SUMS')
        with self.assertRaisesRegex(ShooError, 'manifest'):
            isolation.manifest(model, self.device)
        package['files'].append('SHA256SUMS')
        extra = model.source / 'other.py'
        extra.touch()
        with self.assertRaisesRegex(ShooError, 'Unexpected'):
            isolation.manifest(model, self.device)
        extra.unlink()
        required = model.source / 'vae/config.json'
        required.unlink()
        with self.assertRaisesRegex(ShooError, 'Missing'):
            isolation.manifest(model, self.device)
        required.symlink_to(self.key)
        with self.assertRaisesRegex(ShooError, 'symbolic'):
            isolation.manifest(model, self.device)

    def test_revision_and_pipeline_consent(self):
        model = self.model('moss-sft')
        model.settings['package']['digest'] = 'f' * 64
        digest = isolation.fingerprint(model, self.device)
        model.settings['package']['digest'] = 'e' * 64
        self.assertNotEqual(digest, isolation.fingerprint(model, self.device))
        model.settings['package']['digest'] = 'f' * 64
        with patch.object(registry_sandbox, 'wrap', side_effect=AssertionError):
            for expected in ('', 'invalid'):
                with self.assertRaisesRegex(ShooError, 'changed'):
                    isolation.image_plan(model, self.device, 1234, {}, self.key, expected=expected)
            (model.source / 'transformer/pipeline_moss_image.py').write_text('altered')
            with self.assertRaisesRegex(ShooError, 'changed'):
                isolation.image_plan(model, self.device, 1234, {}, self.key, expected=digest)
        mismatch = replace(model, preset=dict(model.preset, repo='other/repo'))
        with self.assertRaisesRegex(ShooError, 'repositories'):
            isolation.fingerprint(mismatch, self.device)
        model.settings['package']['revision'] = 'main'
        with self.assertRaisesRegex(ShooError, 'pinned'):
            isolation.fingerprint(model, self.device)
