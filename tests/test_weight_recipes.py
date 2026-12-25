"""Exercise managed model files with inert launchers and no network or device use."""

from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest
import hashlib
import json

from shoo import ShooError, model_settings, downloads, selection, packages, catalog, runtime, library
from shoo import registry_store as store
from shoo import gateway, bench, gpu, tui


class WeightRecipes(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(store, 'DATA', self.home / 'store'))
        self.enterContext(patch.object(catalog, 'CONFIG', self.home / 'config.toml'))
        self.enterContext(patch.object(runtime, 'STATE', self.home / 'state'))
        self.enterContext(patch.object(runtime, 'RUNTIME', self.home / 'run'))
        self.enterContext(patch.object(runtime, 'instances', return_value=[]))
        self.enterContext(patch.object(gpu, 'environment', return_value={'PRIVATE_TOKEN': 'not-for-engines'}))
        self.enterContext(patch.object(gpu, 'minor', side_effect=lambda d: d.index))
        self.enterContext(patch.object(Path, 'is_char_device', return_value=True))
        for name in ('socket.socket.connect', 'subprocess.Popen', 'urllib.request.build_opener', 'os.execvpe'):
            self.enterContext(patch(name, side_effect=AssertionError(name)))
        self.large = gpu.GPU(0, 'Primary', 'GPU-large', total=24576, cc='8.6', cuda='13.5')
        self.small = gpu.GPU(1, 'Second', 'GPU-small', total=16303, cc='12.0', cuda='13.5')
        self.binary = self.home / 'bin/server'
        self.binary.parent.mkdir()
        self.binary.touch(0o700)
        self.settings = {}
        self.enterContext(patch.object(catalog, 'config', return_value=self.settings))

    def install(self, name, files):
        manifest = downloads.catalog()[name]
        inputs = self.home / name
        inputs.mkdir()
        manifest['fetch'] = []
        for filename, content in files.items():
            (inputs / filename).write_bytes(content)
            manifest['fetch'].append(dict(name=filename, sha256=hashlib.sha256(content).hexdigest(),
                                          size=len(content), url='https://invalid.example'))
        with store.locked() as data:
            generation, hashes = store.stage(manifest, [], source=inputs)
            data['active'][name] = generation
            data['records'][generation] = dict(recipe=manifest, files=hashes, artifacts=[])
            store.save(data)
        return store.root(generation)

    def test_existing_stores_stay_put_and_old_clients_do_not_read_new_receipts(self):
        root = self.home / 'shoo'
        first, current = root / 'packages-v1', root / 'packages-v2'
        self.assertEqual(store._data_directory(root), current)
        first.mkdir(parents=True)
        (first / 'index.json').write_text('{}')
        self.assertEqual(store._data_directory(root), first)
        current.mkdir()
        self.assertEqual(store._data_directory(root), current)

    def test_native_gguf_and_public_aliases(self):
        self.settings['llama'] = dict(binary=str(self.binary))
        root = self.install('oss-20b-gguf', {'model.gguf': b'gguf'})
        model, = catalog.discover().values()
        self.assertEqual(model.id, 'gpt-oss-20b')
        for ref in ('oss-20b-gguf', 'shoo/oss-20b-gguf', 'ollama/gpt-oss:20b', 'gpt-oss:20b',
                    'hf/ggml-org/gpt-oss-20b-GGUF', 'gpt-oss-20b'):
            self.assertEqual(selection.resolve(ref, self.small, installed_only=True), model)
        self.assertEqual(list(bench._files(model)), [root / 'model.gguf'])
        self.assertTrue(library.installed(model))
        argv, env, *_ = runtime.launch_plan(model, self.small, 8080)
        self.assertEqual(argv[argv.index('--model') + 1], '/weights/model.gguf')
        self.assertIn('--unshare-all', argv)
        self.assertNotIn('not-for-engines', str(argv) + str(env))
        env = json.loads(argv[argv.index('verify') + 2])
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], self.small.uuid)
        record = dict(model=model.id, state='active', ready=True, port=8080, gpu=self.small.uuid)
        with patch.object(gateway, '_records', return_value=[record]):
            self.assertIsNone(gateway.resolve_target('gpt-oss:20b')[2])
        (root / 'addon.py').touch()
        with self.assertRaisesRegex(ShooError, 'Unexpected file'):
            runtime.launch_plan(model, self.small, 8080)

    def test_imported_weights_stay_in_place_until_existing_service_stops(self):
        self.settings['bonsai'] = dict(binary=str(self.binary))
        root = self.install('bonsai-gguf', {'model.gguf': b'gguf'})
        record = dict(model='bonsai-2.5-27b', state='active', unit='shoo-model-previous.service')
        with patch.object(runtime, 'instances', return_value=[record]), self.assertRaisesRegex(ShooError, 'Stop'):
            packages.remove('bonsai-gguf')
        self.assertTrue(root.exists())

    def test_glimmer_requires_both_projector_and_draft_in_its_launch_plan(self):
        self.settings['glimmer'] = dict(binary=str(self.binary), root=str(self.home / 'empty'))
        root = self.install('muse-gguf', {'a.gguf': b'gguf', 'dflash-a.gguf': b'draft', 'mmproj-a.gguf': b'vision'})
        model, = packages.models().values()
        self.assertEqual(catalog.projector(model), root / 'mmproj-a.gguf')
        argv = runtime.launch_plan(model, self.large, 8088)[0]
        self.assertEqual(argv[argv.index('--model-draft') + 1], '/weights/dflash-a.gguf')
        self.assertEqual(argv[argv.index('--mmproj') + 1], '/weights/mmproj-a.gguf')
        with self.assertRaisesRegex(ShooError, '22000'):
            runtime.launch_plan(model, self.small, 8088)

    def test_three_qwen_recipes_use_safetensors_without_external_code(self):
        self.settings['hyperqwen'] = dict(launcher=str(self.binary), root=str(self.home / 'empty'))
        files = {'config.json': b'{}', 'tokenizer.json': b'{}', 'model.safetensors': b'weights',
                 'model.safetensors.index.json': b'{"weight_map":{"a":"model.safetensors"}}'}
        for component in ('venv/bin/python', 'venv/bin/vllm', 'launcher_common.sh', 'resolve_config.sh',
                          'resolve_api_key.sh', 'single-user/select_model.sh', 'api_key.txt'):
            file = self.home / component
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
        for name in ('qwen-fast', 'qwen-original', 'qwen-uncensored'):
            root = self.install(name, files)
            model = selection.resolve(name, self.large, installed_only=True)
            argv = runtime.launch_plan(model, self.large, 8000)[0]
            self.assertNotIn(str(self.home / 'api_key.txt'), argv)
            self.assertNotIn(str(self.home), [argv[i+1] for i, v in enumerate(argv) if v == '--ro-bind'])
            self.assertIn('--unshare-all', argv)
            env = json.loads(argv[argv.index('verify') + 2])
            self.assertNotIn('PRIVATE_TOKEN', env)
            self.assertEqual(env['MODEL'], '/weights')
            self.assertIn('--load-format safetensors', env['EXTRA_ARGS'])
            self.assertNotIn('--trust-remote-code', env['EXTRA_ARGS'])
            self.assertEqual(env['MTP_DRAFT_VOCAB'], '0')
            if name != 'qwen-fast':
                self.assertEqual((env['PTH_FA'], env['SPEC'], env['MAX_LEN']), ('0', 'off', '8192'))
            if name == 'qwen-original':
                self.assertEqual(model_settings.fields(model, self.small)['cpu_offload'].default, 8)
            if name == 'qwen-uncensored':
                with self.assertRaisesRegex(ShooError, '22000'):
                    selection.check(model, self.small)

    def test_bad_shard_index_and_untrusted_launch_fields(self):
        self.settings['hyperqwen'] = dict(launcher=str(self.binary), root=str(self.home / 'empty'))
        self.install('qwen-original', {'config.json': b'{}', 'tokenizer.json': b'{}', 'file.safetensors': b'x',
                                      'model.safetensors.index.json': b'{"weight_map":{"a":"../file.safetensors"}}'})
        model, = packages.models().values()
        with self.assertRaisesRegex(ShooError, 'unsafe shards'):
            runtime.launch_plan(model, self.large, 8000)
        spec = dict(model='demo', adapter='llama.cpp', quant=['GGUF'])
        row = dict(schema=1, component='models', label='GGUF', provider='hf', repo='user/test',
                   revision='a' * 40, note='Test', files=[dict(name='a.gguf', size=3, sha256='c' * 64)])
        for bad in (dict(command=['true']), dict(adapter='python'), dict(model='../other'), dict(env={'A': 1})):
            with self.assertRaises(ShooError):
                downloads._parse('example', dict(row, recipe=spec | bad))
        self.assertTrue(all('mtp_draft_vocab_ids.pt' not in json.dumps(r) for r in downloads.catalog().values()
                            if r.get('recipe', {}).get('adapter') == 'vLLM'))

    def test_source_has_only_the_provider_and_details_retain_variants(self):
        link = downloads.origin(downloads.catalog()['qwen-original'])
        local = dict(origin=link | {'variant': 'Base'}, version='local', libraries={}, error='',
                     used_by=[], dependencies=[])
        item = dict(label='Example', kind='Weights', binding=local, package=None, id='example', local=True)
        self.assertEqual(tui.package_rows([item])[1][0][1], 'HuggingFace')
        self.assertIn('Base', tui.entry_details(tui.PACKAGES, item, None, {}))
