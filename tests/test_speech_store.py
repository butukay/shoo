"""The wheel fixtures are generated locally. Only the sandbox smoke test runs their inert module."""

from unittest.mock import patch
from pathlib import Path

import subprocess
import tempfile
import unittest
import hashlib
import tomllib
import zipfile
import base64
import shutil
import stat
import sys
import io
import os

from shoo import registry_sandbox, dependencies, speech_store as speech, registry_store as store
from shoo import ShooError, interpreters, registry, catalog, presets, runtime, recipes, refs, gpu

if __package__:
    from .test_interpreters import executable
else:
    from test_interpreters import executable


def wheel(key, files, *, symlink=False, corrupt=False):
    data = io.BytesIO()
    name = f'{key}-1-py3-none-any.whl'
    record = key + '-1.dist-info/RECORD'
    rows = []
    with zipfile.ZipFile(data, 'w') as archive:
        for path, content in files.items():
            item = zipfile.ZipInfo(path)
            if symlink:
                item.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(item, content)
            value = hashlib.sha256(b'bad' if corrupt else content).digest()
            encoded = base64.urlsafe_b64encode(value).decode().rstrip('=')
            rows.append(f'{path},sha256={encoded},{len(content)}')
        archive.writestr(record, '\n'.join([*rows, record + ',,', '']))
    raw = data.getvalue()
    return dict(name=name, url='https://example.invalid/' + name,
                size=len(raw), sha256=hashlib.sha256(raw).hexdigest()), raw


class SpeechTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, HOME=str(self.home), XDG_DATA_HOME=str(self.home / 'data'),
                                     XDG_CONFIG_HOME=str(self.home / 'config'), XDG_RUNTIME_DIR=str(self.home / 'run')))
        self.enterContext(patch.object(store, 'DATA', self.home / 'store'))
        self.enterContext(patch.object(catalog, 'CONFIG', self.home / 'config.toml'))
        self.enterContext(patch('urllib.request.build_opener', side_effect=AssertionError('No network')))
        self.plan = dict(fingerprint='model', dependencies=[dict(id='whisper-local')], sources=[], bytes=0,
                         trust='', dependency_error='Set the runtime root in [whisper].')
        self.empty = {'faster_whisper/__init__.py': b'fixture = 41\n'}
        self.cpu, self.data = wheel('faster_whisper', self.empty)
        self.cuda, self.libs = wheel('cuda', {
            f'nvidia/{key}/lib/lib{key}.so.{ver}': b'fake' for key, ver in
            [('cublas', 12), ('cudnn', 9), ('cudart', 12), ('nvrtc', 12)]
        })

    def fixtures(self):
        self.enterContext(patch.object(speech, '_wheels', side_effect=lambda cuda: [self.cuda if cuda else self.cpu]))
        self.enterContext(patch.object(speech.platform, 'libc_ver', return_value=('glibc', '2.30')))
        self.enterContext(patch.object(speech.platform, 'machine', return_value='x86_64'))
        self.path = self.home / 'wheels'
        self.path.mkdir()
        (self.path / self.cpu['name']).write_bytes(self.data)
        (self.path / self.cuda['name']).write_bytes(self.libs)
        download = store._download

        def fetch(step, check, directory, source=None, *, nested=False):
            return download(step, check, directory, source=self.path, nested=nested)

        self.download = self.enterContext(patch.object(store, '_download', side_effect=fetch))

    def inert(self):
        self.fixtures()
        self.enterContext(patch.object(interpreters, 'ROOT', self.home / 'sysroot'))
        self.enterContext(patch.object(store, 'mounts', return_value={self.home: ('ext4', True)}))
        self.enterContext(patch.object(sys, 'executable', ''))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No execution')))
        self.probe = self.enterContext(patch.object(registry_sandbox, 'probe'))
        self.python = executable(interpreters.ROOT / 'usr/bin/python3.14', version='3.14')
        (self.python.parents[1] / 'lib/python3.14').mkdir(parents=True)

    def test_pins_match_lock_without_network_or_execution(self):
        with patch('subprocess.Popen', side_effect=AssertionError('No execution')):
            self.assertIsNone(speech.current())
            cpu, cuda = speech._wheels(False), speech._wheels(True)
        self.assertEqual(len(cpu), 23)
        self.assertEqual(len(cuda), 4)
        self.assertEqual(len({entry['sha256'] for entry in cpu + cuda}), len(cpu) + len(cuda))
        self.assertFalse(store.DATA.exists())
        original = registry.ROOT / 'runtimes'
        folder = self.home / 'runtimes'
        folder.mkdir()
        shutil.copyfile(original / 'whisper-cp314.lock', folder / 'whisper-cp314.lock')
        fixture = (original / 'whisper-cp314.toml').read_text()
        with patch.object(registry, 'ROOT', self.home):
            for old, new in [(cpu[0]['sha256'], 'a' * 64), ('files.pythonhosted.org', 'example.invalid'),
                             ('cp314-cp314', 'cp314-cp314t')]:
                (folder / 'whisper-cp314.toml').write_text(fixture.replace(old, new))
                with self.assertRaises(ShooError):
                    speech._wheels(False)

    def test_local_installation_stays_untouched(self):
        self.inert()
        cfg = {'root': str(self.home / 'personal')}
        with patch.object(catalog, 'config', return_value={'whisper': cfg}):
            self.assertIs(speech.extend(self.plan, 'GPU-fake'), self.plan)
            speech.prepare(self.plan, '')
            speech.bind(cfg, {}, {})
        self.assertFalse(store.DATA.exists())
        self.download.assert_not_called()
        self.probe.assert_not_called()

    def test_approval_is_specific_to_wheels_device_and_provider(self):
        self.inert()
        cpu, cuda = speech.extend(self.plan, gpu.cpu()), speech.extend(self.plan, 'GPU-x')
        self.assertEqual(cpu['bytes'], self.cpu['size'])
        self.assertEqual(cuda['bytes'], self.cpu['size'] + self.cuda['size'])
        self.assertNotEqual(cuda['trust'], speech.extend(self.plan, 'GPU-y')['trust'])
        older = gpu.GPU(0, 'Fixture', 'GPU-x', cuda='11.7')
        self.assertIn('CUDA 12', speech.extend(self.plan, older)['dependency_error'])
        self.assertEqual(cpu['dependency_error'], '')
        self.assertEqual(cpu['fingerprint'], registry.digest({k: v for k, v in cpu.items() if k != 'fingerprint'}))
        self.assertFalse(store.DATA.exists())
        self.probe.assert_not_called()
        for trust in ('', cuda['trust']):
            with self.assertRaisesRegex(ShooError, 'approve'):
                speech.prepare(cpu, trust)
        self.probe.side_effect = ShooError('no namespaces')
        with self.assertRaisesRegex(ShooError, 'no namespaces'):
            speech.prepare(cpu, cpu['trust'])
        self.assertFalse(store.DATA.exists())
        self.probe.side_effect = None
        self.python.unlink()
        with self.assertRaisesRegex(ShooError, 'changed'):
            speech.prepare(cpu, cpu['trust'])
        self.download.assert_not_called()
        fallback = speech.extend(self.plan)
        self.assertIn('python3.14', fallback['code'])
        self.assertIn('python-build-standalone', fallback['sources'][0]['url'])

    def test_install_then_add_gpu_without_copying_the_cpu_environment(self):
        self.inert()
        cpu = speech.extend(self.plan)
        with store.locked():
            speech.prepare(cpu, cpu['trust'], locked=True)
        root = speech.current()
        self.assertTrue(root)
        binary = root / '.venv/bin/python'
        original = binary.stat().st_ino
        self.assertEqual(binary.read_bytes(), self.python.read_bytes())
        self.assertEqual(self.download.call_count, 1)
        self.assertIs(speech.extend(self.plan), self.plan)
        cfg = {'root': str(root)}
        with self.assertRaisesRegex(ShooError, 'GPU'):
            speech.bind(cfg, {}, {'WHISPER_DEVICE': 'cuda'})
        cuda = speech.extend(self.plan, 'GPU-x')
        self.assertEqual(cuda['bytes'], self.cuda['size'])
        speech.prepare(cuda, cuda['trust'])
        self.assertEqual(binary.stat().st_ino, original)
        self.assertEqual(self.download.call_count, 2)
        shutil.rmtree(store.DATA / 'cache')
        for target in ('cuda', 'cpu'):
            mounts, env = {}, {'WHISPER_DEVICE': target}
            speech.bind(cfg, mounts, env)
            self.assertEqual('/cuda/cudnn' in mounts.values(), target == 'cuda')
            self.assertEqual('/cuda/cudnn' in env['LD_LIBRARY_PATH'], target == 'cuda')
        self.assertIs(speech.extend(self.plan, 'GPU-x'), self.plan)
        runtime = root / speech.PACKAGES / 'faster_whisper/__init__.py'
        runtime.chmod(0o600)
        runtime.write_text('broken')
        with self.assertRaisesRegex(ShooError, 'verification failed'):
            speech.bind(cfg, {}, {'WHISPER_DEVICE': 'cpu'})

    def test_repair_keeps_previous_generation_and_only_activates_complete_replacement(self):
        self.inert()
        op = speech.extend(self.plan)
        speech.prepare(op, op['trust'])
        root = speech.current()
        cfg = {'root': str(root)}
        blob = store.DATA / 'cache' / self.cpu['sha256']
        blob.chmod(0o600)
        blob.write_bytes(b'changed')
        with self.assertRaisesRegex(ShooError, 'checksum mismatch'):
            speech.bind(cfg, {}, {'WHISPER_DEVICE': 'cpu'})
        repair = speech.extend(self.plan)
        self.assertIn('speech', repair)
        (self.path / self.cpu['name']).write_bytes(b'corrupt')
        with self.assertRaisesRegex(ShooError, 'SHA-256'):
            speech.prepare(repair, repair['trust'])
        self.assertEqual(speech.current(), root)
        (self.path / self.cpu['name']).write_bytes(self.data)
        speech.prepare(repair, repair['trust'])
        self.assertNotEqual(speech.current(), root)
        self.assertTrue(root.exists())
        with self.assertRaisesRegex(ShooError, 'changed'):
            speech.bind(cfg, {}, {'WHISPER_DEVICE': 'cpu'})
        speech.bind({'root': str(speech.current())}, {}, {'WHISPER_DEVICE': 'cpu'})

    def test_unexpected_files_and_links_never_enter_a_launch(self):
        self.inert()
        op = speech.extend(self.plan)
        speech.prepare(op, op['trust'])
        root = speech.current()
        cfg = {'root': str(root)}
        extra = root / speech.PACKAGES / 'new.py'
        extra.write_text('fixture')
        with self.assertRaisesRegex(ShooError, 'verification failed'):
            speech.bind(cfg, {}, {'WHISPER_DEVICE': 'cpu'})
        extra.unlink()
        extra.symlink_to(self.home)
        with self.assertRaisesRegex(ShooError, 'Unexpected link'):
            speech.bind(cfg, {}, {'WHISPER_DEVICE': 'cpu'})

    def test_cancel_staged_generation_then_reuse_private_cache(self):
        self.inert()
        op = speech.extend(self.plan)

        def cancel():
            if any((store.DATA / 'speech').glob('*/.venv/bin/python')):
                raise ShooError('cancelled')

        with self.assertRaisesRegex(ShooError, 'cancelled'):
            speech.prepare(op, op['trust'], check=cancel)
        self.assertIsNone(speech.current())
        self.assertEqual(list((store.DATA / 'speech').iterdir()), [])
        (self.path / self.cpu['name']).unlink()
        speech.prepare(op, op['trust'])
        first = speech.current()
        self.cpu, self.data = wheel('faster_whisper', {'faster_whisper/__init__.py': b'fixture = 42\n'})
        (self.path / self.cpu['name']).write_bytes(self.data)
        plan = speech.extend(self.plan)
        self.assertNotEqual(plan['trust'], op['trust'])
        speech.prepare(plan, plan['trust'])
        self.assertNotEqual(first, speech.current())
        self.assertTrue((first / '.venv/bin/python').exists())

    def test_reject_invalid_payload_and_no_activation(self):
        self.inert()
        for key, opts in [('faster_whisper/__init__.py', {'symlink': True}),
                          ('faster_whisper/__init__.py', {'corrupt': True}), ('../outside', {}),
                          ('/absolute', {}), ('one//two', {}), ('one/../two', {})]:
            with self.subTest(key=key, opts=opts):
                self.cpu, data = wheel('faster_whisper', {key: b'inert'}, **opts)
                (self.path / self.cpu['name']).write_bytes(data)
                op = speech.extend(self.plan)
                with self.assertRaises(ShooError):
                    speech.prepare(op, op['trust'])
                self.assertIsNone(speech.current())
                self.assertFalse((self.home / 'outside').exists())
        self.cpu, data = wheel('faster_whisper', self.empty)
        (self.path / self.cpu['name']).write_bytes(data[:-1])
        op = speech.extend(self.plan)
        with self.assertRaisesRegex(ShooError, 'SHA-256'):
            speech.prepare(op, op['trust'])
        self.assertIsNone(speech.current())

    def test_clean_recipe_installs_generated_weights_and_dependencies_then_builds_a_launch(self):
        self.inert()
        self.enterContext(patch.object(runtime, 'RUNTIME', self.home / 'run'))
        self.enterContext(patch.object(runtime, 'STATE', self.home / 'state'))
        folder = shutil.copytree(registry.ROOT, self.home / 'registry')
        self.enterContext(patch.object(registry, 'ROOT', folder))
        script = folder / 'models/whisper-tiny/install.toml'
        with script.open('w') as stream:
            for name in sorted(registry.WHISPER_FILES):
                content = b'fixture-' + name.encode()
                (self.path / name).write_bytes(content)
                stream.write(f'[[fetch]]\nname="{name}"\n'
                             f'url="https://huggingface.co/Systran/faster-whisper-tiny/resolve/'
                             f'd90ca5fe260221311c53c58e660288d3deb8d356/{name}"\n'
                             f'sha256="{hashlib.sha256(content).hexdigest()}"\nsize={len(content)}\n')
        recipe = self.home / 'fixture.toml'
        recipe.write_text('name="Offline speech"\nweights="shoo/whisper-tiny"\n')
        op = refs.plan(refs.inspect(str(recipe), gpu.cpu()))
        self.assertEqual(len(op['sources']), 5)
        self.assertTrue(op['trust'])
        self.assertFalse(store.DATA.exists())
        with self.assertRaises(ShooError):
            refs.install(op, expected='stale')
        self.download.assert_not_called()
        refs.install(op, expected=op['fingerprint'])
        row, = presets.items()
        model, cpu, options = presets.resolve(row, [])
        self.assertEqual(model.engine, 'Whisper')
        self.assertEqual(model.settings['root'], str(speech.current()))
        with patch.object(registry_sandbox, '_base', return_value=['sandbox', '--size', '4096']):
            cmd = runtime.launch_plan(model, cpu, 55555, options)[0]
        self.assertIn('/venv/bin/python', cmd)
        self.assertIn('/transcriber.py', cmd)
        reuse = refs.plan(refs.inspect('shoo/whisper-tiny', gpu.cpu()))
        self.assertEqual((reuse['bytes'], reuse['trust']), (0, ''))

    def test_large_recipe_installs_the_worker_then_runs_only_through_the_runtime(self):
        self.inert()
        self.enterContext(patch.object(runtime, 'RUNTIME', self.home / 'run'))
        self.enterContext(patch.object(runtime, 'STATE', self.home / 'state'))
        folder = shutil.copytree(registry.ROOT, self.home / 'registry')
        self.enterContext(patch.object(registry, 'ROOT', folder))
        script = folder / 'downloads/whisper-large-ct2.toml'
        text = script.read_text()
        for step in tomllib.loads(text)['files']:
            data = step['name'].encode()
            (self.path / step['name']).write_bytes(data)
            text = text.replace(str(step['size']), str(len(data))).replace(step['sha256'], hashlib.sha256(data).hexdigest())
        script.write_text(text)
        recipe = self.home / 'large.toml'
        recipe.write_text('name="Local transcription"\nweights="shoo/whisper-large-ct2"\n')
        op = recipes.plan(recipes.load(str(recipe)), gpu.cpu())
        self.assertIn('speech', op)
        self.assertEqual(len(op['sources']), 6)
        self.assertFalse(store.DATA.exists())
        with patch.object(runtime, 'start', return_value={'fixture': True}) as start:
            with self.assertRaises(ShooError):
                recipes.execute(op, 'stale')
            start.assert_not_called()
            self.assertEqual(recipes.execute(op, op['fingerprint']), {'fixture': True})
            start.assert_called_once()
            model, target = start.call_args.args
            self.assertEqual((model.engine, model.id, target.uuid), ('Whisper', 'whisper/large-v3', 'cpu'))
            self.assertEqual(model.settings['root'], str(speech.current()))
        row, = presets.items()
        self.assertEqual(row['name'], 'Local transcription')
        card = gpu.GPU(0, 'Fixture', 'GPU-x', 0, 16384, cc='8.6', cuda='12.9')
        with patch.object(gpu, 'read', return_value=([card], '')), patch.object(runtime, 'start') as start:
            op = recipes.plan(recipes.load(str(recipe)), card)
            self.assertEqual(op['speech']['wheels'], [])
            self.assertEqual(op['speech']['libraries'], [self.cuda])
            recipes.execute(op, op['fingerprint'])
            self.assertEqual(start.call_args.args[1].uuid, card.uuid)
            self.assertEqual(presets.items(), [row])
            self.assertTrue(speech._ready([self.cuda]))

    def test_sandbox_import_from_generated_wheel(self):
        if not Path('/usr/bin/python3.14').is_file():
            self.skipTest('Needs system Python 3.14 for the venv smoke test.')
        self.fixtures()
        if dependencies.resolve('shoo/python3.14')['provider'] == 'shoo':
            self.skipTest('Needs local Python 3.14.')
        try:
            registry_sandbox.probe()
        except ShooError as exc:
            self.skipTest(str(exc))
        op = speech.extend(self.plan)
        speech.prepare(op, op['trust'])
        root = speech.current()
        env, mounts = {'WHISPER_DEVICE': 'cpu'}, {root / '.venv': '/venv'}
        speech.bind({'root': str(root)}, mounts, env)
        code = 'from faster_whisper import fixture\nimport sys\nprint(fixture, sys.prefix)'
        cmd, env, cwd = registry_sandbox.wrap(['/venv/bin/python', '-IB', '-c', code], env, '/tmp', port=None, mounts=mounts)
        result = subprocess.run(cmd, capture_output=True, timeout=10, cwd=cwd, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), b'41 /venv')
