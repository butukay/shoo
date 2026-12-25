"""Registry tests use only a private store, loopback and generated fake artifacts."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from unittest.mock import patch
from pathlib import Path

import urllib.request
import subprocess
import threading
import tempfile
import argparse
import unittest
import hashlib
import tarfile
import socket
import shutil
import json
import time
import io
import os

from shoo import ShooError, catalog, gpu, mcp, packages, registry, registry_sandbox, registry_store, runtime


def archive(files, links=None):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode='w:gz') as tar:
        for name, body in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(body)
            tar.addfile(entry, io.BytesIO(body))
        for name, target in (links or {}).items():
            entry = tarfile.TarInfo(name)
            entry.type = tarfile.SYMTYPE
            entry.linkname = target
            tar.addfile(entry)
    return data.getvalue()


FAKE_ENGINE = b'''#!/usr/bin/python3 -IS
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import os, sys
assert os.getenv('SHOO_FAKE_SECRET') is None
assert os.getenv('CUDA_VISIBLE_DEVICES') is None
assert not Path('/dev/nvidia0').exists()
assert sys.argv[sys.argv.index('--n-gpu-layers') + 1] == '0'
assert Path(sys.argv[sys.argv.index('--model') + 1]).read_bytes() == b'fixture-1'
class Example(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'isolated')
    def log_message(self, *args): pass
HTTPServer(('127.0.0.1', int(sys.argv[sys.argv.index('--port') + 1])), Example).handle_request()
'''
FAKE_MCP = b'''#!/usr/bin/python3 -IS
import os, json
request = json.loads(input())
print(json.dumps({'id': request['id'], 'jsonrpc': '2.0', 'result': {'home': os.getcwd()}}))
'''


class RegistryTests(unittest.TestCase):
    def test_bundled_is_offline_and_versioned(self):
        with patch.object(urllib.request, 'build_opener', side_effect=AssertionError), \
                patch.object(subprocess, 'Popen', side_effect=AssertionError), \
                tempfile.TemporaryDirectory() as tmp, patch.object(registry_store, 'DATA', Path(tmp) / 'data'):
            catalog_rows = packages.items()
            self.assertTrue({'models', 'engines', 'mcp'} <= {row['kind'] for row in catalog_rows})
            info = packages.plan('qwen-05b', engine='llama-cuda', artifact='q8')
            self.assertEqual(len(info['sources']), 3)
            self.assertEqual(info['requirements']['device'], 'cuda')
            self.assertEqual(packages.preview('qwen-05b').quant[-1], 'Q4_K_M')
            vlm = packages.preview('smolvlm-500m')
            self.assertIn('vision', catalog.capabilities(vlm))
            self.assertNotIn('vision', catalog.capabilities(vlm, {'vision': 'off'}))
            self.assertEqual(len(vlm.settings['package']['files']), 2)
            speech = packages.plan('whisper-tiny')
            self.assertTrue(speech['data_only'])
            self.assertEqual(len(speech['sources']), 4)
            self.assertEqual(speech['engine'], 'whisper-local')
            self.assertEqual(speech['trust'], '')
            self.assertFalse(registry_store.DATA.exists())
            self.assertTrue(all('sha256' in step and 'shoo' not in step['url'] for step in info['sources']))

    def test_rejects_bad_recipes(self):
        for key, bad in [('url', 'file:///etc/passwd'), ('url', 'http://localhost/weights'),
                         ('name', '../escape'), ('sha256', 'none'), ('size', True), ('run', 'setup.sh')]:
            recipe = registry.load()['qwen-05b']
            recipe['fetch'][0][key] = bad
            with self.subTest(key=key), self.assertRaises(ShooError):
                registry.validate(recipe)
        recipe = registry.load()['qwen-05b']
        recipe['profiles'][0]['evidence'] = 'verified'
        with self.assertRaises(ShooError):
            registry.validate(recipe)

    def test_rejects_unsafe_redirects(self):
        for target in ['https://127.0.0.1/', 'https://hf.co.invalid/', 'http://hf.co/', 'https://user@hf.co/']:
            with self.subTest(url=target), self.assertRaises(ShooError):
                registry_store._Redirect().redirect_request(None, None, 302, '', {}, target)

    def test_declines_unavailable_sandbox(self):
        with patch.object(registry_sandbox, 'BWRAP', '/nonexistent/without-sandbox'), self.assertRaises(ShooError):
            registry_sandbox.wrap(['/app'], {}, '/', port=None, mounts={})


class PackageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        self.enterContext(patch.dict(os.environ, HOME=tmp.name, XDG_DATA_HOME=tmp.name,
                                     XDG_STATE_HOME=tmp.name, XDG_CONFIG_HOME=tmp.name, XDG_RUNTIME_DIR=tmp.name))
        self.enterContext(patch.object(registry_store, 'DATA', home / 'data'))
        self.enterContext(patch.object(runtime, 'RUNTIME', home / 'runtime'))
        self.enterContext(patch.object(registry, 'ROOT', home / 'registry'))
        self.enterContext(patch.object(catalog, 'config', return_value={}))
        self.enterContext(patch.object(registry_sandbox, 'probe'))
        self.enterContext(patch('shoo.packages.platform.machine', return_value='x86_64'))
        self.requests = []
        self.files = {}
        files, requests = self.files, self.requests

        class Upstream(BaseHTTPRequestHandler):
            def do_GET(self):
                name = self.path.rsplit('/', 1)[-1]
                requests.append(name)
                if name not in files:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Length', str(len(files[name])))
                self.end_headers()
                self.wfile.write(files[name])

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        thread = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        real_open = urllib.request.OpenerDirector.open

        def local_only(opener, request, *args, **kwargs):
            if isinstance(request, str):
                request = f'http://127.0.0.1:{server.server_port}/' + request.rsplit('/', 1)[-1]
            return real_open(opener, request, *args, **kwargs)

        self.enterContext(patch.object(urllib.request.OpenerDirector, 'open', local_only))
        self.fixture()

    def fixture(self, version='1', code=None):
        def recipe(kind, name, extra, downloads):
            folder = registry.ROOT / kind / name
            folder.mkdir(parents=True, exist_ok=True)
            base = f'schema=1\nid="{name}"\nlabel="Example"\nversion="{version}"\nkind="{kind}"\n'
            (folder / 'package.toml').write_text(base + extra)
            with (folder / 'install.toml').open('w') as script:
                for filename, body in downloads.items():
                    self.files[filename] = body
                    prefix = (f'https://huggingface.co/fixture/example/resolve/{revision}/' if kind == 'models' else
                              f'https://github.com/fixture/example/releases/download/{version}/')
                    script.write(f'[[fetch]]\nname="{filename}"\nurl="{prefix}{filename}"\n'
                                 f'size={len(body)}\nsha256="{hashlib.sha256(body).hexdigest()}"\n')
        revision = version * 40
        binary = code if code is not None else archive(
            {'bin/example': FAKE_ENGINE, 'bin/libfake.so.1': b'shared'}, {'bin/libfake.so': 'libfake.so.1'})
        spec = 'entry="example"\nrequirements={arch="x86_64", device="cpu"}\n'
        recipe('engines', 'engine', spec + 'adapter="llama.cpp"\n', {'build.tar.gz': binary})
        recipe('mcp', 'service', spec + 'adapter="stdio"\n', {'service.tar.gz': archive({'example': FAKE_MCP})})
        recipe('models', 'model', f'''identity="fixture/example"
revision="{revision}"
[[artifacts]]
id="small"
quant="Q4"
files=["a.gguf", "projection.gguf"]
projector="projection.gguf"
engines={{engine="{version}"}}
[[artifacts]]
id="large"
quant="Q8"
files=["b.gguf"]
engines={{engine="{version}"}}
''', {'a.gguf': f'fixture-{version}'.encode(), 'b.gguf': b'other', 'projection.gguf': b'vision'})

    def install(self, name='model', **kw):
        check = kw.pop('check', None)
        operation = packages.plan(name, **kw)
        return packages.install(name, operation['trust'], expected=operation['fingerprint'], check=check, **kw)

    def clone_model(self, name):
        source = registry.ROOT / 'models/model'
        folder = shutil.copytree(source, source.parent / name)
        path = folder / 'package.toml'
        path.write_text(path.read_text().replace('id="model"', f'id="{name}"'))

    def next_engine(self):
        folder = registry.ROOT / 'engines/engine'
        previous = folder / 'versions/1'
        previous.mkdir(parents=True)
        for name in ('package.toml', 'install.toml'):
            shutil.copyfile(folder / name, previous / name)
        self.fixture('2', code=archive({'bin/example': FAKE_ENGINE + b'# second version\n'}))

    def test_two_models_share_one_install_even_during_a_race(self):
        self.clone_model('other')
        operations = [packages.plan(key) for key in ('model', 'other')]
        for op in operations:
            self.assertEqual(op['dependencies'], [dict(id='engine', version='1', reused=False)])

        def install(op):
            return packages.install(op['id'], op['trust'], expected=op['fingerprint'])

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(install, operations))
        self.assertEqual(sum(op['dependencies'][0]['reused'] for op in results), 1)
        self.assertEqual(self.requests.count('build.tar.gz'), 1)
        data = registry_store.read()
        self.assertEqual(len([r for r in data['records'].values() if r['recipe']['kind'] == 'engines']), 1)
        left, right = packages.models().values()
        self.assertEqual(left.binary, right.binary)
        self.assertEqual(packages.plan('other')['trust'], '')
        self.assertEqual(packages.plan('other')['fingerprint'], operations[1]['fingerprint'])
        packages.remove('model')
        packages.verify('other')
        self.assertTrue(right.binary.exists())
        with self.assertRaises(ShooError):
            packages.remove('engine')
        self.assertTrue(right.binary.exists())

    def test_side_by_side_pins_survive_update_rollback_and_removal(self):
        self.clone_model('other')
        self.install()
        self.install('other')
        first = packages.models()['pkg/other/small/engine']
        self.next_engine()
        live = dict(package={'id': 'other', 'engine': 'engine', 'engine_version': '1'}, unit='fake', state='active')
        with patch.object(runtime, 'instances', return_value=[live]):
            self.install()
            second = packages.models()['pkg/model/small/engine']
            self.assertNotEqual(first.binary, second.binary)
            self.assertEqual(first, packages.models()['pkg/other/small/engine'])
            self.assertEqual(packages.plan('other')['dependencies'], [dict(id='engine', version='1', reused=True)])
            self.assertEqual(set(registry_store.read()['builds']['engine']), {'1', '2'})
            for model in (first, second):
                with patch.object(registry_sandbox, '_base', return_value=[]):
                    argv = runtime.launch_plan(model, gpu.cpu(), 50021)[0]
                self.assertIn(str(model.binary), argv)
            packages.rollback('model')
            self.assertEqual(packages.models()['pkg/model/small/engine'].binary, first.binary)
            packages.rollback('model')
            self.assertEqual(packages.models()['pkg/model/small/engine'].binary, second.binary)
            self.assertEqual(packages.models()['pkg/other/small/engine'], first)
            self.install('other')
            self.assertEqual(self.requests.count('build.tar.gz'), 2)
            packages.remove('model')
            packages.verify('other')
            self.assertTrue(first.binary.exists())
        self.clone_model('fresh')
        self.assertTrue(packages.plan('fresh')['dependencies'][0]['reused'])
        self.install('fresh')
        self.assertEqual(second.binary, packages.models()['pkg/fresh/small/engine'].binary)
        second.binary.chmod(0o600)
        second.binary.write_bytes(b'changed')
        with self.assertRaises(ShooError):
            packages.verify('fresh')
        packages.verify('other')
        self.assertFalse(packages.plan('other')['code'])

    def test_old_index_support_is_read_only_until_commit(self):
        self.install()
        data = registry_store.read()
        original = packages.models()
        del data['builds']
        registry_store.save(data)
        file = registry_store.DATA / 'index.json'
        before = file.read_bytes()
        self.assertTrue(packages.plan('model')['dependencies'][0]['reused'])
        self.assertEqual(packages.models(), original)
        self.assertEqual(before, file.read_bytes())
        self.clone_model('other')
        self.install('other')
        self.assertEqual(self.requests.count('build.tar.gz'), 1)
        self.assertEqual(json.loads(file.read_text())['builds']['engine']['1'], data['active']['engine'])

    def test_old_rollback_build_can_be_reused_without_extracting_again(self):
        self.install()
        first = next(iter(packages.models().values()))
        self.clone_model('other')
        self.next_engine()
        self.install()
        data = registry_store.read()
        del data['builds']
        registry_store.save(data)
        self.assertTrue(packages.plan('other')['dependencies'][0]['reused'])
        self.install('other')
        self.assertEqual(first.binary, packages.models()['pkg/other/small/engine'].binary)
        self.assertEqual(len([r for r in registry_store.read()['records'].values()
                              if r['recipe']['kind'] == 'engines']), 2)

    def test_a_pin_cannot_be_replaced_under_the_same_version(self):
        self.install()
        original = packages.models()
        self.fixture(code=archive({'example': b'different engine'}))
        with self.assertRaisesRegex(ShooError, 'different manifest'):
            packages.install('model')
        items = {item['id']: item for item in packages.items()}
        self.assertIn('different manifest', items['model']['dependency_error'])
        self.assertFalse(items['service']['dependency_error'])
        self.assertEqual(self.requests.count('build.tar.gz'), 1)
        self.assertEqual(original, packages.models())

    def test_installed_models_survive_missing_source_metadata(self):
        self.install()
        models = packages.models()
        shutil.rmtree(registry.ROOT / 'models/model')
        shutil.rmtree(registry.ROOT / 'engines/engine')
        self.assertEqual(models, packages.models())
        items = {item['id']: item for item in packages.items()}
        self.assertEqual(items['model']['installed'], '1')
        self.assertIn('Manifest unavailable', items['model']['dependency_error'])
        packages.verify('model')
        packages.remove('model')
        packages.remove('engine')
        self.assertFalse(packages.models())

    def test_direct_rollback_checks_target_even_when_newer_version_is_broken(self):
        self.install('engine')
        self.next_engine()
        self.install('engine')
        data = registry_store.read()
        binary = registry_store.root(data['builds']['engine']['2']) / 'example'
        binary.chmod(0o600)
        binary.write_bytes(b'changed')
        packages.rollback('engine')
        self.assertEqual(packages.plan('engine')['installed'], '1')
        with self.assertRaisesRegex(ShooError, 'verification failed'):
            packages.rollback('engine')
        self.assertEqual(packages.plan('engine')['installed'], '1')

    def test_cli_selects_build_and_honors_device(self):
        from shoo import selection

        folder = registry.ROOT / 'engines/engine'
        second = shutil.copytree(folder, folder.parent / 'gpu-engine')
        manifest = second / 'package.toml'
        manifest.write_text(manifest.read_text().replace('id="engine"', 'id="gpu-engine"')
                            .replace('device="cpu"', 'device="cuda", min_cuda="12.8"'))
        model = registry.ROOT / 'models/model/package.toml'
        model.write_text(model.read_text().replace('engine="1"', 'engine="1",gpu-engine="1"') +
                         '\n[defaults.cuda]\nartifact="large"\nengine="gpu-engine"\n')
        cli = argparse.ArgumentParser()
        packages.add_cli(cli.add_subparsers())

        def run(*args):
            output = io.StringIO()
            with redirect_stdout(output):
                packages.run_cli(cli.parse_args(['package', *args]))
            return output.getvalue()

        gpu_a = gpu.GPU(0, 'test', 'GPU-selected', total=8192, cuda='12.8')
        old = gpu.GPU(1, 'test', 'GPU-old', total=8192, cuda='11.4')
        with patch.object(gpu, 'read', return_value=([gpu_a, old], '')), \
                patch.object(selection, 'default_device', return_value=gpu_a):
            planned = json.loads(run('plan', 'model'))
            self.assertEqual((planned['device'], planned['engine'], planned['artifact']),
                             ('GPU-selected', 'gpu-engine', 'large'))
            self.assertEqual(json.loads(run('plan', 'model', '--device', '0')), planned)
            self.assertEqual(json.loads(run('plan', 'model', '--engine', 'engine'))['engine'], 'engine')
            self.assertEqual(json.loads(run('plan', 'model', '--device', 'cpu'))['engine'], 'engine')
            with self.assertRaises(ShooError):
                run('plan', 'model', '--device', '1')
            self.assertFalse(self.requests)
            run('install', 'model', '--device', 'GPU-selected', '--trust', planned['trust'])
            self.assertIn('pkg/model/large/gpu-engine', packages.models())
        with patch.object(selection, 'default_device', return_value=old):
            self.assertEqual(json.loads(run('plan', 'model'))['device'], 'cpu')

    def test_offline_preview_trust_and_invalidated_plan(self):
        first = packages.plan('model')
        self.assertEqual(first['code'], {'engine': '1'})
        self.assertEqual(packages.preview('model').id, 'pkg/model/small/engine')
        with self.assertRaises(ShooError):
            packages.install('model')
        self.fixture('2')
        with self.assertRaises(ShooError):
            packages.install('model', first['trust'])
        with self.assertRaises(ShooError):
            packages.install('model', packages.plan('model')['trust'], expected=first['fingerprint'])
        self.assertEqual(self.requests, [])
        self.assertEqual(packages.models(), {})

    def test_install_compose_cache_repair_and_safe_removal(self):
        self.install()
        model = catalog.discover()['pkg/model/small/engine']
        self.assertEqual(model.source.read_bytes(), b'fixture-1')
        self.assertEqual(catalog.projector(model).read_bytes(), b'vision')
        self.assertEqual((model.binary.parent / 'libfake.so').read_bytes(), b'shared')
        self.assertEqual(len(self.requests), 3)
        self.assertFalse(packages.plan('model')['trust'])
        self.install()
        self.assertEqual(len(self.requests), 3)
        model.binary.chmod(0o600)
        model.binary.write_bytes(b'changed')
        with self.assertRaises(ShooError):
            packages.verify('model')
        self.install()
        packages.verify('model')
        self.assertEqual(len(self.requests), 3)
        self.install(artifact='large')
        self.assertEqual(len(packages.models()), 2)
        self.assertEqual(len(self.requests), 4)
        with self.assertRaises(ShooError):
            packages.remove('engine')
        external = model.source.parent / 'external.txt'
        external.write_text('leave me alone')
        packages.remove('model')
        packages.remove('engine')
        self.assertEqual(external.read_text(), 'leave me alone')
        self.assertEqual(model.binary.read_bytes(), b'changed')
        self.assertFalse(packages.models())
        self.install()
        self.assertEqual(len(self.requests), 4)

    def test_atomic_failure_update_and_rollback(self):
        self.install()
        before = packages.models()
        self.fixture('2')
        self.files['a.gguf'] = b'wrong!!!!'
        with self.assertRaisesRegex(ShooError, 'SHA-256'):
            self.install()
        self.assertEqual(before, packages.models())
        self.fixture('2')
        self.install()
        self.assertEqual(packages.plan('model')['installed'], '2')
        self.assertEqual(next(iter(packages.models().values())).source.read_bytes(), b'fixture-2')
        packages.rollback('model')
        self.assertEqual(packages.models(), before)
        self.assertEqual(packages.plan('engine')['installed'], '1')
        packages.rollback('model')
        self.assertEqual(packages.plan('engine')['installed'], '2')

    def test_no_traversal_or_external_symlink(self):
        for bad in [archive({'../example': b'data'}), archive({}, {'example': '/etc/passwd'}),
                    archive({'example': b'x'}, {'libfoo.so': '../../escape'}), b'not tar']:
            with self.subTest(sample=bad[:8]), self.assertRaises(ShooError):
                self.fixture(code=bad)
                self.install()
            self.assertFalse(packages.models())

    def test_reject_foreign_store_and_weights_symlinks(self):
        registry_store.DATA.mkdir(mode=0o700)
        marker = registry_store.DATA / 'leave'
        marker.write_text('external')
        with self.assertRaises(ShooError):
            packages.install('model')
        self.assertEqual(marker.read_text(), 'external')
        marker.unlink()
        self.install()
        model = next(iter(packages.models().values()))
        model.source.unlink()
        model.source.symlink_to(model.binary)
        with self.assertRaises(ShooError):
            runtime.launch_plan(model, gpu.cpu(), 50000)
        with self.assertRaises(ShooError):
            packages.verify('model')

    def test_cancellation_keeps_previous_release(self):
        self.install()
        first = packages.models()
        self.fixture('2')
        self.requests.clear()

        def cancel():
            if 'a.gguf' in self.requests:
                raise ShooError('cancelled')
        with self.assertRaisesRegex(ShooError, 'cancelled'):
            self.install(check=cancel)
        self.assertEqual(packages.models(), first)
        self.assertEqual(len([p for p in registry_store.DATA.iterdir() if len(p.name) == 32]), 2)

    def test_mcp_busy_or_unavailable(self):
        self.install('service')
        unit = 'shoo-mcp-service.service'
        for info in [{}, {unit: {'ActiveState': 'active'}}]:
            with patch.object(mcp, '_unit_states', return_value=info), self.assertRaises(ShooError):
                packages.remove('service')
        with patch.object(registry_sandbox, 'BWRAP', '/nonexistent/without-sandbox'):
            service = packages.servers()['service']
            self.assertTrue(service.unavailable)
            self.assertEqual(service.command, ('/usr/bin/false',))
        with patch.object(mcp, '_unit_states', return_value={unit: {'ActiveState': 'inactive'}}):
            packages.remove('service')
        self.assertEqual(mcp.discover(), {})

    def test_active_model_cannot_be_replaced_or_removed(self):
        self.install()
        active = dict(package={'id': 'model', 'engine': 'engine'}, unit='fake', state='active')
        with patch.object(runtime, 'instances', return_value=[active]):
            with self.assertRaises(ShooError):
                packages.remove('model')
            self.fixture('2')
            with self.assertRaisesRegex(ShooError, 'Stop'):
                self.install()
        self.assertEqual(packages.plan('model')['installed'], '1')

    def test_invalid_profile_and_missing_pinned_engine(self):
        manifest = registry.ROOT / 'models/model/package.toml'
        original = manifest.read_text()
        manifest.write_text(original + '''
[[profiles]]
id="invalid"
label="invalid"
match={}
evidence="candidate"
options={launch_shell="danger"}
''')
        with self.assertRaisesRegex(ShooError, 'launch_shell'):
            packages.plan('model')
        manifest.write_text(original.replace('engine="1"', 'engine="2"'))
        with self.assertRaisesRegex(ShooError, 'missing build'):
            packages.plan('model')
        self.assertEqual(self.requests, [])

    def test_whisper_requires_local_adapter_and_installs_only_data(self):
        self.check_whisper_files(['model.bin', 'config.json', 'tokenizer.json', 'vocabulary.txt'])

    def test_whisper_turbo_mounts_the_json_vocabulary_and_preprocessor(self):
        self.check_whisper_files(['model.bin', 'config.json', 'tokenizer.json', 'vocabulary.json', 'preprocessor_config.json'])

    def check_whisper_files(self, files):
        folder = registry.ROOT / 'models/speech'
        folder.mkdir(parents=True)
        revision = '4' * 40
        metadata = f'''schema=1
kind="models"
id="speech"
label="Tiny example"
version="4"
identity="fixture/speech"
revision="{revision}"
[[artifacts]]
id="ct2"
quant="FP16"
files={json.dumps(files)}
engines={{whisper-local="local"}}
'''
        (folder / 'package.toml').write_text(metadata.replace('tokenizer.json', 'loader.py'))
        (folder / 'install.toml').write_text('fetch=[]')
        with self.assertRaisesRegex(ShooError, 'Local Whisper'):
            packages.plan('speech')
        (folder / 'package.toml').write_text(metadata)
        with (folder / 'install.toml').open('w') as script:
            for name in files:
                content = b'fixture-' + name.encode()
                self.files[name] = content
                script.write(f'[[fetch]]\nname="{name}"\nsize={len(content)}\n'
                             f'url="https://huggingface.co/fixture/speech/resolve/{revision}/{name}"\n'
                             f'sha256="{hashlib.sha256(content).hexdigest()}"\n')
        self.assertIn('[whisper]', packages.plan('speech')['dependency_error'])
        with self.assertRaisesRegex(ShooError, 'whisper'):
            self.install('speech')
        self.assertEqual(self.requests, [])
        root = registry.ROOT.parent / 'adapter'
        script = root / '.venv/lib/python3.14/site-packages/faster_whisper/__init__.py'
        script.parent.mkdir(parents=True)
        script.write_text('raise AssertionError()')
        python = root / '.venv/bin/python'
        python.parent.mkdir(parents=True)
        python.write_bytes(b'fake')
        python.chmod(0o700)
        cfg = dict(root=str(root))
        with patch.object(catalog, 'config', return_value={'whisper': cfg}), \
                patch.object(registry_sandbox, 'probe', side_effect=AssertionError):
            preview = packages.preview('speech')
            self.assertEqual(preview.settings['root'], cfg['root'])
            self.assertTrue(preview.settings['package']['data_only'])
            self.assertEqual(catalog.capabilities(preview), ['speech'])
            operation = self.install('speech')
            self.assertEqual(operation['packages'], ['speech'])
            self.assertEqual(operation['trust'], '')
            model = catalog.discover()['pkg/speech/ct2/whisper-local']
            self.assertTrue(model.source.is_dir())
            self.assertEqual(model.binary, python)
            self.assertCountEqual(files, self.requests)
            packages.check_data(model)
            with patch.object(gpu, 'environment', return_value={}):
                args, env, cwd, key_file, _ = runtime.launch_plan(model, gpu.cpu(), 50021, {'beam_size': 5})
                self.assertIn('--unshare-all', args)
                self.assertIn('/venv/bin/python', args)
                self.assertIn('/transcriber.py', args)
                self.assertIn('-IB', args)
                self.assertEqual(args[-4:], ['--host', '127.0.0.1', '--port', '50021'])
                self.assertTrue(key_file.endswith('/speech.key'))
                self.assertIn(key_file, args)
                self.assertEqual(args[args.index('WHISPER_MODEL') + 1], '/weights')
                for file in files:
                    self.assertIn(str(model.source / file), args)
                self.assertEqual(args[args.index('WHISPER_DEVICE') + 1], 'cpu')
                self.assertEqual(args[args.index('WHISPER_BEAM_SIZE') + 1], '5')
                self.assertEqual(args[args.index('WHISPER_COMPUTE_TYPE') + 1], 'int8')
                self.assertEqual(args[args.index('HF_HUB_OFFLINE') + 1], '1')
                self.assertNotIn('CUDA_VISIBLE_DEVICES', env)
                device = gpu.GPU(0, 'test', 'GPU-fake', total=1024)
                with patch.object(gpu, 'minor', return_value=7), patch.object(Path, 'is_char_device', return_value=True):
                    cuda = runtime.launch_plan(model, device, 50022)[0]
                self.assertEqual(cuda[cuda.index('WHISPER_DEVICE') + 1], 'cuda')
                self.assertEqual(cuda[cuda.index('CUDA_VISIBLE_DEVICES') + 1], device.uuid)
                self.assertIn('/dev/nvidia7', cuda)
            extra = model.source / 'foreign.py'
            extra.write_text('raise AssertionError()')
            with self.assertRaises(ShooError):
                runtime.launch_plan(model, gpu.cpu(), 50021)
            packages.remove('speech')
            self.assertTrue(extra.exists())
            self.assertTrue(python.exists())

    def test_racing_installs(self):
        token = packages.plan('model')['trust']
        failures = []

        def start():
            try:
                packages.install('model', token)
            except Exception as exc:
                failures.append(exc)
        threads = [threading.Thread(target=start) for _ in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertFalse(failures)
        self.assertEqual(len(self.requests), 3)
        packages.verify('model')

    def require_bwrap(self):
        if not shutil.which('bwrap') or os.getuid() == 0:
            self.skipTest('Requires unprivileged bubblewrap.')
        try:
            subprocess.run([*registry_sandbox._base(), '--', '/usr/bin/true'], check=True, timeout=5,
                           capture_output=True, env=registry_sandbox.SAFE, cwd='/')
        except (OSError, subprocess.SubprocessError):
            self.skipTest('User namespaces are unavailable in CI.')

    def test_cuda_plan_only_exposes_selected_minor(self):
        manifest = registry.ROOT / 'engines/engine/package.toml'
        manifest.write_text(manifest.read_text().replace('device="cpu"', 'device="cuda", min_cuda="12.8"'))
        self.install()
        model = next(iter(packages.models().values()))
        device = gpu.GPU(42, 'test', 'GPU-selected', total=8192, cuda='12.8', cc='8.6')
        with patch.object(registry_sandbox, '_base', return_value=['/usr/bin/bwrap']), \
                patch.object(gpu, 'minor', return_value=7654), patch.object(Path, 'is_char_device', return_value=True):
            args, env, _, _, _ = runtime.launch_plan(model, device, 50000, {'layers': 12})
        nodes = [args[i + 1] for i, token in enumerate(args) if token == '--dev-bind']
        self.assertEqual(nodes, ['/dev/nvidia7654', '/dev/nvidiactl', '/dev/nvidia-uvm'])
        self.assertEqual(args[args.index('--n-gpu-layers') + 1], '12')
        self.assertIn('GPU-selected', str(args))
        self.assertNotIn('CUDA_VISIBLE_DEVICES', env)
        with self.assertRaises(ShooError):
            runtime.launch_plan(model, gpu.cpu(), 50000)

    def test_namespace_denies_host_port_and_times_out(self):
        self.require_bwrap()
        with socket.create_server(('127.0.0.1', 0)) as host:
            port = host.getsockname()[1]
            code = ("import socket,time; s=socket.socket(); "
                    f"assert s.connect_ex(('127.0.0.1', {port})) != 0; print('isolated',flush=True); time.sleep(20)")
            cmd, env, cwd = registry_sandbox.wrap(['/usr/bin/python3', '-IS', '-c', code], {}, '/tmp',
                                                  port=None, mounts={}, timeout=1)
            proc = subprocess.run(cmd, env=env, cwd=cwd, timeout=5, capture_output=True)
            self.assertEqual(proc.stdout.strip(), b'isolated')
            self.assertEqual(proc.returncode, 124)

    def test_real_private_namespace_fake_model(self):
        self.require_bwrap()
        self.install()
        model = next(iter(catalog.discover().values()))
        with socket.create_server(('127.0.0.1', 0)) as available:
            port = available.getsockname()[1]
        with patch.dict(os.environ, SHOO_FAKE_SECRET='private'):
            args, env, cwd, _, _ = runtime.launch_plan(model, gpu.cpu(), port)
            self.assertEqual(args[args.index('--mmproj') + 1], '/weights/projection.gguf')
            self.assertIn('--no-mmproj-offload', args)
            self.assertNotIn('private', str(args) + str(env))
            process = subprocess.Popen(args, env=env, cwd=cwd)
        try:
            for _ in range(80):
                if process.poll() is not None:
                    self.fail(f'Server exited with code {process.returncode}')
                try:
                    result = runtime.request(port, '/health', timeout=1)
                    break
                except OSError:
                    time.sleep(.05)
            else:
                self.fail('Timed out')
            self.assertEqual(result, b'isolated')
            self.assertEqual(process.wait(timeout=4), 0)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    def test_real_private_namespace_fake_stdio_and_integrity(self):
        self.require_bwrap()
        self.install('service')
        service = mcp.discover()['service']
        self.assertFalse(service.autostart)
        self.assertEqual(service.transport, 'stdio')

        def invoke():
            return subprocess.run(service.command, env=service.env, cwd=service.cwd, input=b'{"id":1}\n',
                                  capture_output=True, timeout=6)
        answer = invoke()
        self.assertEqual(answer.returncode, 0, answer.stderr)
        self.assertEqual(json.loads(answer.stdout)['result']['home'], '/tmp')
        path = registry_store.root(registry_store.read()['active']['service']) / 'example'
        path.chmod(0o700)
        path.write_text('altered')
        rejected = invoke()
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn(b'File changed', rejected.stderr)
