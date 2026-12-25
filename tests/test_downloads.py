"""Public sources are discoverable on a blank machine and inert until approval."""

from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch
from io import StringIO, BytesIO
from pathlib import Path

import tempfile
import unittest
import hashlib
import tomllib
import json
import sys

from shoo import ShooError, local_packages, downloads, registry, packages, library, catalog, storage
from shoo import registry_store as store
from shoo import runtime, refs, tui, cli


class PublicSources(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(store, 'DATA', self.home / 'data'))
        self.enterContext(patch.object(catalog, 'CONFIG', self.home / 'config.toml'))
        self.enterContext(patch.object(catalog, 'config', return_value={}))
        self.enterContext(patch.object(runtime, 'RUNTIME', self.home / 'run'))
        self.enterContext(patch.object(runtime, 'STATE', self.home / 'state'))
        self.enterContext(patch.object(runtime, 'instances', return_value=[]))
        self.enterContext(patch.object(store, 'mounts', return_value={self.home: ('ext4', True)}))
        for target in ('socket.socket.connect', 'subprocess.Popen', 'os.system',
                       'shoo.runtime.start', 'shoo.gpu.read', 'urllib.request.build_opener'):
            self.enterContext(patch(target, side_effect=AssertionError(target)))

    def command(self, *args):
        with patch.object(sys, 'argv', ['shoo', *args]), patch.object(sys, 'stdin', StringIO()), \
                redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            self.assertEqual(cli.main(), 0, err.getvalue())
        return out.getvalue()

    def test_complete_upstream_map_and_legacy_external_bindings(self):
        specs = local_packages.definitions()
        links = json.loads(self.command('package', 'sources', '--json'))
        self.assertEqual(set(links), set(specs))
        self.assertEqual(links['hyperqwen-original']['variant'], 'Base')
        self.assertEqual(links['llama-linux']['reference'], 'shoo/llama-cuda@b11429')
        self.assertEqual(links['imagegen']['project'], 'diffusers')
        self.assertEqual(links['whisper']['project'], 'faster-whisper')
        self.assertEqual(links['glimmer']['variant'], 'Source')
        self.assertIn('huggingface.co/', self.command('package', 'sources', 'shoo/klein-4b'))
        self.assertIn('upstream links', self.command('package', 'validate'))
        self.assertEqual(downloads.catalog()['muse-gguf']['fetch'], specs['muse-glimmer-1-5-30b']['fetch'])
        self.assertFalse(store.DATA.exists())

    def test_offline_review_without_a_local_installation(self):
        shelf = library.read()
        self.assertEqual(shelf['error'], '')
        self.assertFalse(shelf['inventory'])
        self.assertIn('moss-sft', {r['id'] for r in library.search(shelf['installable'], 'OpenMOSS-Team')})
        for name in ('shoo/klein-4b', 'shoo/hyperqwen-original', 'shoo/gpt-oss-20b', 'shoo/glimmer',
                     'shoo/vllm@0.31.0', 'shoo/moss-orbitquant', 'shoo/gpt-oss-20b-uncensored'):
            op = json.loads(self.command('install', name, '--dry-run'))
            self.assertEqual(op['kind'], 'files')
            self.assertIn('Weights only' if op['adapter'] else 'Files only', op['review'])
            self.assertFalse(op['trust'])
            self.assertGreater(op['bytes'], 0)
            self.assertTrue(all('sha256' in s and s['url'].startswith('https://') for s in op['sources']))
        for ref in ('local/vllm', 'shoo/vllm@0.0.0', 'shoo/ozon-mcp'):
            with self.assertRaises(ShooError):
                refs.inspect(ref)
        recipe = downloads.catalog()['flux-klein-sdnq']
        plan = refs.plan(refs.inspect(f'hf/{recipe["repo"]}@{recipe["version"]}'))
        self.assertEqual(plan['id'], recipe['id'])
        self.assertEqual(json.loads(self.command('package', 'plan', 'shoo/flux-klein-sdnq'))['id'], recipe['id'])
        self.assertFalse(store.DATA.exists())

    def test_file_manifest_rejects_host_code_and_unpinned_sources(self):
        spec = tomllib.loads((registry.ROOT / 'downloads/vllm-wheel.toml').read_text())
        part = spec['files'][0]
        for data in (spec | dict(command=['false']), spec | dict(revision='latest'),
                     spec | dict(files=[part, part]), spec | dict(files=[part | dict(name='../bad')]),
                     spec | dict(files=[part | dict(url='https://files.pythonhosted.org.evil.invalid/file.whl')]),
                     spec | dict(files=[part | dict(size=True)]), spec | dict(repo='other'),
                     spec | dict(provider='hf', repo='user/name', revision='main')):
            with self.assertRaises(ShooError):
                downloads._parse('demo', data)

    def fixture(self, name='fixture'):
        self.name = name
        root = self.home / 'registry'
        (root / 'downloads').mkdir(parents=True)
        self.enterContext(patch.object(registry, 'ROOT', root))
        self.opener = self.enterContext(patch('urllib.request.build_opener')).return_value
        self.opener.open.side_effect = self.response
        self.folder = root / 'downloads' / (name + '.toml')
        self.write()

    def write(self, version='a', *, speech=False):
        if speech:
            self.bodies = {name: name.encode() for name in packages.LARGE_CT2}
            repo = 'Systran/faster-whisper-large-v3'
        else:
            self.bodies = {'loader.py': b'raise RuntimeError()', 'net/data.bin': version.encode()}
            repo = 'owner/test'
        with self.folder.open('w') as stream:
            stream.write(f'schema=1\ncomponent="models"\nlabel="Fixture"\nprovider="hf"\nrepo="{repo}"\n'
                         f'revision="{version * 40}"\nnote="Synthetic data"\n')
            for name, body in self.bodies.items():
                stream.write(f'[[files]]\nname="{name}"\nsize={len(body)}\nsha256="{hashlib.sha256(body).hexdigest()}"\n')

    def response(self, url, timeout):
        name = url.split('/resolve/')[1].split('/', 1)[1]
        stream = BytesIO(self.bodies[name])
        stream.status = 200
        return stream

    def install(self):
        plan = self.command('install', 'shoo/' + self.name, '--dry-run')
        result = self.command('install', 'shoo/' + self.name, '--confirm', json.loads(plan)['fingerprint'])
        self.assertIn('Files verified', result)
        return store.root(store.read()['active'][self.name])

    def test_installs_updates_moves_rolls_back_without_running_payloads(self):
        self.fixture()
        first = self.install()
        self.assertFalse((first / 'loader.py').stat().st_mode & 0o111)
        self.assertEqual(first, self.install())
        self.assertEqual(self.opener.open.call_count, 2)
        self.assertFalse(packages.models())
        self.assertFalse(packages.servers())
        entry, = library.read()['inventory']
        self.assertEqual(tui.package_rows([entry])[1][0][1], 'HuggingFace')
        self.assertIn(str(first), tui.entry_details(tui.PACKAGES, entry, None, {}))
        self.assertTrue(storage.footprints([entry])[0]['bytes'])
        self.write('b')
        second = self.install()
        self.assertTrue((first / 'loader.py').samefile(second / 'loader.py'))
        self.assertEqual(self.opener.open.call_count, 3)
        self.assertEqual((second / 'net/data.bin').read_bytes(), b'b')
        packages.rollback(self.name)
        self.assertEqual(store.read()['active'][self.name], first.name)
        target = self.home / 'volume'
        target.mkdir()
        op = packages.move_plan(self.name, str(target))
        packages.move(self.name, str(target), expected=op['fingerprint'])
        self.assertEqual(self.opener.open.call_count, 3)
        packages.rollback(self.name)
        packages.verify(self.name)
        active = packages._weights(store.read(), self.name)
        self.assertTrue(active.is_relative_to(target))
        self.assertEqual((active / 'net/data.bin').read_bytes(), b'b')
        packages.remove(self.name)
        self.assertFalse(active.exists())
        self.assertFalse(library.read()['inventory'])

    def test_stale_approval_corruption_and_retry(self):
        self.fixture()
        first = self.install()
        self.write('b')
        plan = refs.plan(refs.inspect('shoo/fixture'))
        self.write('c')
        with self.assertRaises(ShooError):
            refs.install(plan, expected=plan['fingerprint'])
        second = refs.plan(refs.inspect('shoo/fixture'))
        self.bodies['net/data.bin'] = b'd'
        with self.assertRaisesRegex(ShooError, 'SHA-256'):
            refs.install(second, expected=second['fingerprint'])
        self.assertEqual(packages._weights(store.read(), self.name), first)
        self.assertEqual((first / 'net/data.bin').read_bytes(), b'a')
        self.bodies['net/data.bin'] = b'c'
        refs.install(second, expected=second['fingerprint'])
        with self.assertRaises(ShooError):
            refs.install(second, expected=second['fingerprint'])

    def test_only_opaque_whisper_files_can_use_configured_transcriber(self):
        self.fixture('whisper-large-ct2')
        self.write(speech=True)
        folder = self.install()
        self.assertFalse(packages.models())
        root = self.home / 'fixture-speech'
        server = root / '.venv/lib/python3.14/site-packages/faster_whisper/__init__.py'
        server.parent.mkdir(parents=True)
        server.write_text('raise RuntimeError()')
        python = root / '.venv/bin/python'
        python.parent.mkdir(parents=True)
        python.touch(0o700)
        cfg = dict(root=str(root))
        with patch.object(catalog, 'config', return_value={'whisper': cfg}):
            model, = packages.models().values()
            self.assertEqual(model.engine, 'Whisper')
            self.assertEqual(model.source, folder)
            packages.check_data(model)
            row, = library.read()['inventory']
            self.assertEqual(row['variants'], [model])
            (folder / 'extra.py').touch()
            with self.assertRaises(ShooError):
                packages.check_data(model)
