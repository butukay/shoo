"""Portable Qwen tests. Only synthetic wheel archives are read."""

from unittest.mock import patch
from pathlib import Path

import tempfile
import hashlib
import tomllib
import shutil
import unittest
import sys
import os

from shoo import ShooError, interpreters, downloads, registry_sandbox, registry, gpu
from shoo import runtime, recipes, presets, catalog
from shoo import registry_store as store
from shoo import vllm_store as vllm

if __package__:
    from .test_interpreters import executable
    from .test_speech_store import wheel
else:
    from test_interpreters import executable
    from test_speech_store import wheel


class VllmTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, HOME=str(self.home), XDG_DATA_HOME=str(self.home)))
        self.enterContext(patch.object(store, 'DATA', self.home / 'store'))
        self.enterContext(patch.object(catalog, 'CONFIG', self.home / 'config.toml'))
        self.enterContext(patch.object(runtime, 'RUNTIME', self.home / 'runtime'))
        self.enterContext(patch.object(runtime, 'STATE', self.home / 'state'))
        self.enterContext(patch.object(interpreters, 'ROOT', self.home / 'system'))
        self.enterContext(patch.object(store, 'mounts', return_value={self.home: ('ext4', True)}))
        self.enterContext(patch.object(sys, 'executable', ''))
        self.enterContext(patch.object(vllm.platform, 'libc_ver', return_value=('glibc', '2.40')))
        self.enterContext(patch.object(vllm.platform, 'machine', return_value='x86_64'))
        self.enterContext(patch('urllib.request.build_opener', side_effect=AssertionError('No network')))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No execution')))
        self.probe = self.enterContext(patch.object(registry_sandbox, 'probe'))
        self.card = gpu.GPU(0, 'Fixture', 'GPU-test', 0, 24576, cuda='13.0', cc='8.6')
        self.operation = dict(device=self.card.uuid, fingerprint='model', review='Review', permissions='Weights only',
                              sources=[], bytes=0)
        self.env = dict(MAX_LEN='4096', MAX_SEQS='1', GPU_UTIL='0.85', VISION='0',
                        EXTRA_ARGS='--host 0.0.0.0 --trust-remote-code --cpu-offload-gb 5')
        self.recipe = downloads.catalog()['qwen-original']

    def fixture(self):
        self.python = executable(interpreters.ROOT / 'usr/bin/python3.12', version='3.12')
        (self.python.parents[1] / 'lib/python3.12').mkdir(parents=True)
        self.step, raw = wheel('vllm', {'vllm/entrypoints/cli/main.py': b'fixture=True\n'})
        (self.home / self.step['name']).write_bytes(raw)
        self.enterContext(patch.object(vllm, '_wheels', return_value=[self.step]))
        download = store._download

        def fetch(step, check, directory, source=None, *, nested=False):
            return download(step, check, directory, source=self.home, nested=nested)

        self.download = self.enterContext(patch.object(store, '_download', side_effect=fetch))

    def test_exact_metadata_and_stable_preview(self):
        op = vllm.extend(self.operation, self.card)
        self.assertIn('python3.12', op['code'])
        self.assertEqual(len(op['vllm']['wheels']), 199)
        self.assertEqual(sum(f['size'] for f in op['vllm']['wheels']), 3923908665)
        self.assertEqual(op['code']['vllm'], '0.31.0')
        self.assertEqual(op['code']['torch'], '2.13.0')
        for key in vllm.SUPPORTED:
            recipe = downloads.catalog()[key]
            model = vllm.model(recipe, self.home, preview=True)
            self.assertTrue(model.settings['managed_vllm'])
            self.assertEqual(model.id, recipe['recipe']['model'])
            with self.assertRaises(ShooError):
                vllm.model(recipe, self.home)
        pins = (registry.ROOT / 'runtimes/vllm-cp312.toml').read_bytes()
        for old, new in [(b'cp312-cp312', b'cp313-cp313'), (b'files.pythonhosted.org', b'localhost')]:
            with self.assertRaises(ShooError):
                vllm._parse(pins.replace(old, new))
        self.probe.assert_not_called()
        self.assertFalse(store.DATA.exists())

    def test_incompatible_hardware_and_changed_code_fail_before_fetch(self):
        self.fixture()
        for target in (gpu.cpu(), gpu.GPU(1, 'Old', 'GPU-test', cuda='12.9')):
            with self.assertRaises(ShooError):
                vllm.extend(self.operation, target)
        op = vllm.extend(self.operation, self.card)
        with self.assertRaises(ShooError):
            vllm.prepare(op, 'wrong')
        self.probe.assert_not_called()
        self.probe.side_effect = ShooError('no namespaces')
        with self.assertRaisesRegex(ShooError, 'namespaces'):
            vllm.prepare(op, op['trust'])
        self.probe.side_effect = None
        self.python.touch()
        with self.assertRaisesRegex(ShooError, 'plan changed'):
            vllm.prepare(op, op['trust'])
        self.download.assert_not_called()

    def test_one_environment_for_all_revisions_and_restricted_arguments(self):
        self.fixture()
        op = vllm.extend(self.operation, self.card)
        vllm.prepare(op, op['trust'])
        self.assertIs(vllm.extend(self.operation, self.card), self.operation)
        models = [vllm.model(downloads.catalog()[key], self.home) for key in vllm.SUPPORTED]
        self.assertEqual(len({m.binary for m in models}), 1)
        self.assertEqual(self.download.call_count, 1)
        model = models[0]
        variables, mounts = {}, {}
        args, cwd = vllm.bind(model, self.env, mounts, variables, 5027)
        self.assertEqual(cwd, '/tmp')
        self.assertIn('/venv', mounts.values())
        self.assertEqual(args[args.index('--host') + 1], '127.0.0.1')
        self.assertEqual(args[args.index('--port') + 1], '5027')
        self.assertEqual(args[args.index('--cpu-offload-gb') + 1], '5')
        self.assertIn('--language-model-only', args)
        self.assertNotIn('--trust-remote-code', args)
        self.assertEqual(variables['VLLM_NO_USAGE_STATS'], '1')
        self.assertEqual(variables['HF_HUB_OFFLINE'], '1')
        with self.assertRaises(ShooError):
            vllm._arguments(model, self.env | {'VISION_OFFLOAD': '1'}, 5027)
        payload = model.binary.parents[1] / vllm.SITE / 'vllm/entrypoints/cli/main.py'
        payload.chmod(0o600)
        payload.write_text('broken')
        with self.assertRaisesRegex(ShooError, 'verification failed'):
            vllm.bind(model, self.env, {}, {}, 5027)

    def test_from_recipe_to_the_private_launch_without_a_hyperqwen_checkout(self):
        self.fixture()
        folder = shutil.copytree(registry.ROOT, self.home / 'registry')
        self.enterContext(patch.object(registry, 'ROOT', folder))
        path = folder / 'downloads/qwen-original.toml'
        text = path.read_text()
        for step in tomllib.loads(text)['files']:
            data = b'{}'
            if step['name'] == 'model.safetensors.index.json':
                data = b'{"weight_map":{"a":"model-00001-of-00007.safetensors"}}'
            (self.home / step['name']).write_bytes(data)
            text = text.replace(f"size = {step['size']},", f'size = {len(data)},')
            text = text.replace(step['sha256'], hashlib.sha256(data).hexdigest())
        path.write_text(text)
        entry = recipes.load('hyperqwen-original')
        op = recipes.plan(entry, self.card, launch=False)
        self.assertIn('vllm', op)
        self.assertIn('CUDA 13', op['review'])
        with patch.object(gpu, 'read', return_value=([self.card], '')):
            recipes.execute(op, op['fingerprint'])
        row, = presets.items()
        model, card, options = presets.resolve(row, [self.card])
        with patch.object(registry_sandbox, '_base', return_value=['sandbox', '--size', '4096']), \
                patch.object(registry_sandbox, '_bind_gpus'):
            cmd = runtime.launch_plan(model, card, 55555, options)[0]
        self.assertIn('vllm.entrypoints.cli.main', cmd)
        self.assertIn('/venv/bin/python', cmd)
        self.assertIn('/weights/model.safetensors.index.json', cmd)
        self.assertNotIn('start_qwen.sh', str(cmd))
        self.assertFalse(any('trust-remote-code' in part for part in cmd))
