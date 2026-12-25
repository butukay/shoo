"""Only generated archives enter the test namespaces. No NVIDIA driver or model is used."""

from dataclasses import replace
from unittest.mock import patch
from pathlib import Path
from io import BytesIO

import subprocess
import tempfile
import unittest
import hashlib
import tarfile
import zipfile
import socket
import json
import os

from shoo import ShooError, model_settings, registry_sandbox, accelerators, packages, registry, runtime, refs, hub, gpu
from shoo import gateway, recipes
from shoo import registry_store as store


NVIDIA = gpu.GPU(1, 'Test', 'GPU-fixture', cc='12.0', total=16000, cuda='13.0', driver='590.1.0')
FAKE_SERVER = b"""
from pathlib import Path
import sys, os, json
def arg(key):
    return sys.argv[sys.argv.index(key) + 1]
assert os.environ['HOME'] == '/tmp'
assert 'SHOO_TEST_SECRET' not in os.environ
assert not Path('/dev/nvidia0').exists()
assert arg('--host') == '127.0.0.1'
assert arg('--port').isdigit()
if '--config' in sys.argv:
    data = json.loads(Path(arg('--config')).read_text())
    assert arg('--engine') == 'strata' and '--offline' in sys.argv
    assert Path(data['exe']).read_bytes() == b'fixture'
    assert data['model_name'].endswith('/strata')
    assert '--cpu-ffn' in data['args']
    sys.argv = data['args']
else:
    import demo_wheel
    assert demo_wheel.VALUE == 7
    assert arg('--alias').endswith('/basalt')
    assert Path(arg('--engine-bin')).read_bytes() == b'fixture'
assert Path(arg('--model')).read_bytes() == b'fixture'
assert arg('--max-context') == '4096'
assert arg('--kv') in ('auto', 'int8')
print('Synthetic adapter ready')
"""


def archive(files):
    stream = BytesIO()
    with tarfile.open(fileobj=stream, mode='w:gz') as out:
        for name, body in files.items():
            entry = tarfile.TarInfo(name)
            entry.mode = 0o755
            entry.size = len(body)
            out.addfile(entry, BytesIO(body))
    return stream.getvalue()


def fixtures(key):
    if key == 'strata':
        return {'strata-control-fake.tar.gz': archive({
            'control/python/bin/python3.12': b'#!/usr/bin/python3 -IS\nimport sys, os\nos.execv(sys.executable, sys.argv)\n',
            'control/serve/server.py': FAKE_SERVER}),
            'strata-glimmer-fake.tar.gz': archive({'component/strata-glimmer': b'fixture'})}
    data = BytesIO()
    with zipfile.ZipFile(data, mode='w') as stream:
        stream.writestr('demo_wheel.py', 'VALUE = 7')
    return {'basalt-fake.tar.gz': archive({'build/bin/basalt': b'fixture', 'build/serve/server.py': FAKE_SERVER}),
            'demo.whl': data.getvalue()}


class AcceleratorTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(store, 'DATA', self.home / 'storage'))
        self.enterContext(patch.object(accelerators, 'dependency_error', return_value=''))
        self.enterContext(patch.object(accelerators, '_abi', return_value='cp314'))
        self.enterContext(patch.object(accelerators, '_system_cublas', return_value=''))
        self.enterContext(patch('platform.machine', return_value='x86_64'))
        self.enterContext(patch.object(runtime, 'instances', return_value=[]))
        self.enterContext(patch.object(runtime, 'RUNTIME', self.home / 'runtime'))

    def test_titles_weights_and_reviewed_release(self):
        with patch('subprocess.Popen', side_effect=AssertionError), patch('urllib.request.build_opener', side_effect=AssertionError):
            for name, key, count in [('muse-strata', 'strata', 2), ('qwen4-basalt', 'basalt', 11)]:
                ref = 'shoo/' + key + '@' + accelerators.LOCAL[key]['version']
                info = refs.inspect('shoo/' + name, NVIDIA, engine=ref)
                operation = refs.plan(info)
                self.assertEqual(operation['code'], {key: accelerators.LOCAL[key]['version']})
                self.assertTrue(operation['trust'])
                self.assertEqual(len(operation['sources']), count + 1)
                self.assertTrue(all('cp313' not in row['name'] for row in operation['sources']))
                self.assertEqual(operation['assembly']['id'], key)
                self.assertTrue(all(row['size'] and len(row['sha256']) == 64 for row in operation['sources']))
        self.assertFalse(store.DATA.exists())

    def test_cpu_and_wrong_cuda_targets_blocked(self):
        old = replace(NVIDIA, cc='8.6')
        strat = packages.preview('muse-strata')
        basalt = packages.preview('qwen4-basalt')
        model_settings.check_device(strat, old, {})
        model_settings.check_device(basalt, NVIDIA, {})
        with self.assertRaisesRegex(ShooError, '12.0'):
            model_settings.check_device(basalt, old, {})
        for gpu_target in [gpu.cpu(), replace(NVIDIA, cc=''), replace(NVIDIA, cuda='12.8'),
                           replace(NVIDIA, driver='570.1'), replace(NVIDIA, vendor='intel')]:
            for candidate in (strat, basalt):
                with self.assertRaises(ShooError):
                    model_settings.check_device(candidate, gpu_target, {})
        with self.assertRaises(ShooError):
            model_settings.validate(model_settings.fields(strat, NVIDIA), {'layers': 7})

    def test_device_selection_and_public_aliases(self):
        ampere = replace(NVIDIA, index=0, uuid='GPU-big', cc='8.6', total=24576)
        with patch('shoo.selection.default_devices', return_value=[ampere, NVIDIA, gpu.cpu()]):
            for name, card in [('muse-strata', ampere), ('qwen4-basalt', NVIDIA)]:
                op = recipes.plan(recipes.load(name))
                self.assertEqual(op['device'], card.uuid)
                self.assertTrue(op['trust'])
                candidate = packages.preview(name)
                self.assertEqual(gateway._upstream_model_id(candidate, {}), candidate.id)
                for loaded in (False, True):
                    record = dict(engine=candidate.engine, ready=True, port=8000, cgroup='fixture')
                    with patch.object(runtime, 'request', return_value=json.dumps({'loaded': loaded}).encode()) as request:
                        runtime.probe(record)
                    self.assertEqual(request.call_args.args[1], '/health')
                    self.assertEqual(record['ready'], loaded)
                    self.assertEqual(record['loaded'], loaded)

    def test_explicit_hub_packs_are_pinned_without_model_code_or_downloads(self):
        def metadata(names):
            siblings = [dict(rfilename=name, size=93, lfs=dict(size=93, sha256='d' * 64)) for name in names]
            return json.dumps(dict(id='Owner/New', sha='a' * 40, siblings=siblings)).encode()

        with patch.object(hub, '_get') as lookup, patch.object(store, '_download', side_effect=AssertionError):
            lookup.return_value = metadata(['one-NVFP4.basalt', 'two-NVFP4.basalt', 'fp8-MXFP8.basalt', 'loader.py'])
            manifest = hub.manifest('Owner/New')
            self.assertEqual(len({v['id'] for v in manifest['artifacts']}), 3)
            self.assertEqual(len(manifest['fetch']), 3)
            self.assertTrue(all(v['engines'] == {'basalt': 'v0.11.0'} for v in manifest['artifacts']))
            self.assertEqual({v['quant'] for v in manifest['artifacts']}, {'NVFP4', 'MXFP8'})
            strata = {'strata': 'v0.2.42'}
            with self.assertRaises(ShooError):
                hub.manifest('Owner/New', engines=strata)
            lookup.return_value = metadata(['Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf', 'mmproj-F16.gguf',
                                            'dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf', 'modeling.py'])
            manifest = hub.manifest('Owner/New', engines=strata)
            self.assertEqual(manifest['artifacts'][0]['engines'], strata)
            self.assertEqual(manifest['artifacts'][0]['quant'], 'INT4-Q4_K')
            self.assertEqual(len(manifest['fetch']), 1)
            lookup.return_value = metadata(['Muse-Glimmer-00001-of-00002.gguf'])
            with self.assertRaises(ShooError):
                hub.manifest('Owner/New', engines=strata)
            self.assertEqual(lookup.call_count, 4)
            for file, engine in [('Qwen4-NVFP4.basalt', 'basalt'), ('Muse-Glimmer-Q4_K.gguf', 'strata')]:
                lookup.return_value = metadata([file, 'remote.py'])
                op = refs.plan(refs.inspect('hf/Owner/New', NVIDIA, engine='shoo/' + engine))
                self.assertEqual(op['engine'], engine)
                self.assertTrue(op['inferred'])
                self.assertEqual([x['name'] for x in op['sources'] if 'huggingface.co' in x['url']], [file])
        self.assertFalse(store.DATA.exists())

    def test_pins_file_format_and_runtime_cannot_be_substituted(self):
        recipe = registry.bundled()['muse-strata']
        for fields in [dict(files=['bad.gguf']), dict(engines={'basalt': 'v0.11.0'}),
                       dict(engines={'strata': 'latest'}), dict(projector='file.gguf')]:
            with self.assertRaises(ShooError):
                accelerators.accepts(recipe['artifacts'][0] | fields)
        with patch.object(registry, 'read_limited', return_value=b''):
            with self.assertRaisesRegex(ShooError, 'lock changed'):
                accelerators.plan('strata')
        with patch.object(accelerators, '_system_cublas', return_value='/usr/lib'):
            steps = accelerators.plan('basalt')['sources']
            self.assertFalse(any('nvidia_cublas' in step['name'] for step in steps))

    def test_unsafe_archive_and_manual_execution_refused(self):
        payload = self.home / 'bad.tar.gz'
        payload.write_bytes(archive({'../outside': b'bad'}))
        with self.assertRaises(ValueError):
            accelerators._unpack(payload, self.home / 'runtime')
        self.assertFalse((self.home / 'outside').exists())
        result = subprocess.run(['/usr/bin/python3', '-ISB', accelerators.__file__], capture_output=True, timeout=5)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b'Start this worker through Shoo', result.stderr)

    def test_sandbox_install_reuse_and_integrity(self):
        try:
            registry_sandbox.probe()
        except ShooError as exc:
            self.skipTest(str(exc))
        for name, key in [('muse-strata', 'strata'), ('qwen4-basalt', 'basalt')]:
            with self.subTest(key=key):
                self.exercise(name, key)

    def exercise(self, name, key):
        data = fixtures(key)
        recipe = registry.bundled()[name]
        rows = [dict(name=filename, sha256=hashlib.sha256(body).hexdigest(),
                     url='https://example.invalid/' + filename, size=len(body)) for filename, body in data.items()]
        data[recipe['fetch'][0]['name']] = b'fixture'
        recipe['fetch'][0].update(sha256=hashlib.sha256(b'fixture').hexdigest(), size=7)

        def download(step, check, directory, source=None):
            cache = directory / 'cache'
            cache.mkdir(exist_ok=True)
            out = cache / step['sha256']
            if not out.exists():
                out.write_bytes(data[step['name']])
                out.chmod(0o400)
            return out

        with patch.object(packages, '_recipes', return_value={name: recipe}), \
                patch.object(accelerators, '_sources', return_value=rows), \
                patch.object(store, '_download', side_effect=download) as fetch, \
                patch.object(registry_sandbox, '_bind_gpus'), patch.dict(os.environ, SHOO_TEST_SECRET='hidden'):
            op = packages.plan(name)
            with self.assertRaisesRegex(ShooError, 'Third-party code'):
                packages.install(name)
            fetch.assert_not_called()
            packages.install(name, op['trust'], expected=op['fingerprint'])
            self.assertEqual(fetch.call_count, len(data))
            after = packages.plan(name)
            self.assertTrue(after['assembly']['reused'])
            self.assertFalse(after['trust'])
            self.assertFalse(after['bytes'])
            model = next(m for m in packages.models().values() if m.settings['package']['id'] == name)
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                port = sock.getsockname()[1]
            args, env, cwd, token, _ = runtime.launch_plan(model, NVIDIA, port, {'context': 4096})
            self.assertIsNone(token)
            self.assertIn('--unshare-all', args)
            self.assertNotIn('--share-net', args)
            self.assertEqual(args[args.index('--size') + 1], str(accelerators.CAP))
            result = subprocess.run(args, cwd=cwd, env=env, capture_output=True, timeout=12)
            self.assertEqual(result.returncode, 0, result.stderr.decode()[-800:])
            self.assertIn(b'Synthetic adapter ready', result.stdout)
            blob = store.DATA / 'cache' / rows[0]['sha256']
            blob.chmod(0o600)
            blob.write_bytes(b'X' * rows[0]['size'])
            with self.assertRaisesRegex(ShooError, 'Corrupt'):
                runtime.launch_plan(model, NVIDIA, port)
