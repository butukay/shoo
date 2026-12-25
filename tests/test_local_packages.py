"""Existing applications can be bound to recipes without being installed again."""

from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest
import json
import sys
import io
import os

from shoo import ShooError, local_packages, registry_store, selection, packages, registry, presets, runtime
from shoo import library, catalog, refs, gpu, cli


class LocalPackageTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, HOME=str(self.home), XDG_DATA_HOME=str(self.home / 'share'),
                                     XDG_STATE_HOME=str(self.home / 'state'), XDG_CONFIG_HOME=str(self.home / 'config'),
                                     XDG_RUNTIME_DIR=str(self.home / 'run'), XDG_CACHE_HOME=str(self.home / 'cache')))
        self.enterContext(patch.object(catalog, 'CONFIG', self.home / 'config.toml'))
        self.enterContext(patch.object(runtime, 'STATE', self.home / 'state'))
        self.enterContext(patch.object(runtime, 'RUNTIME', self.home / 'run'))
        self.enterContext(patch.object(registry_store, 'DATA', self.home / 'store'))
        self.enterContext(patch.object(registry_store, 'mounts', return_value={self.home: ('ext4', True)}))
        for target in ('socket.socket.connect', 'urllib.request.build_opener', 'subprocess.Popen', 'os.system',
                       'shoo.packages.install', 'shoo.runtime.start'):
            self.enterContext(patch(target, side_effect=AssertionError(f'Unexpected operation · {target}')))
        self.cards = [gpu.GPU(0, 'Primary', 'GPU-first', total=24576, cuda='13.3', cc='8.6'),
                      gpu.GPU(1, 'Second', 'GPU-second', total=16000, cuda='13.3', cc='12.0')]
        self.enterContext(patch.object(gpu, 'read', return_value=(self.cards, '')))
        self.recipe = str(registry.ROOT / 'recipes/hyperqwen.toml')
        self.launcher = self.home / 'runtime/single-user/start_qwen.sh'
        self.launcher.parent.mkdir(parents=True)
        self.launcher.write_text('exit 67\n')
        self.launcher.chmod(0o700)
        site = self.home / 'runtime/venv/lib/python3.13/site-packages'
        self.dist = site / 'vllm-0.31.0.dist-info'
        self.dist.mkdir(parents=True)
        (site / 'torch-2.9.0.dist-info').mkdir()
        (site / 'vllm.py').write_text('raise RuntimeError("Never import the engine to discover it.")')
        self.fast = self.home / 'weights/Qwen3.8-27B-W4A16-AutoRound-fast'
        for root in (self.fast, self.fast.with_name(self.fast.name.removesuffix('-fast'))):
            root.mkdir(parents=True)
            index = {'weight_map': {'a': 'weights.safetensors'}}
            (root / 'model.safetensors.index.json').write_text(json.dumps(index))
            for name in ('config.json', 'tokenizer.json', 'mtp_draft_vocab_ids.pt', 'weights.safetensors'):
                (root / name).write_bytes(b'{}')
        python = self.home / 'tools/.venv/bin/python'
        python.parent.mkdir(parents=True)
        python.write_bytes(b'fixture')
        python.chmod(0o700)
        settings = ['[hyperqwen]', 'root="~/weights"', 'launcher="~/runtime/single-user/start_qwen.sh"']
        recipes = self.home / 'recipes'
        recipes.mkdir(mode=0o700)
        for name in ('gateway', 'sandbox'):
            module = self.home / 'tools' / name / name
            module.mkdir(parents=True)
            (module / '__main__.py').write_text('raise RuntimeError("No tool execution during discovery.")')
            (recipes / f'{name}.toml').write_text(
                f'kind="service"\ncwd="~/tools/{name}"\ntransport="stdio"\n'
                f'command=["~/tools/.venv/bin/python", "-m", "{name}"]\nenv={{ TEST="fixture-variable" }}\n')
        catalog.CONFIG.write_text('\n'.join(settings))

    def command(self, *args, fail=False):
        with patch.object(sys, 'argv', ['shoo', *args]), patch.object(sys, 'stdin', io.StringIO()), \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cli.main(), int(fail), err.getvalue())
        return err.getvalue() if fail else out.getvalue()

    def test_engine_version_and_reuse_are_offline_and_do_not_create_receipts(self):
        for reference in ('shoo/vllm@0.31.0', 'local/vllm'):
            plan = json.loads(self.command('install', reference, '--dry-run'))
            self.assertTrue(plan['local'])
            self.assertEqual((plan['bytes'], plan['sources'], plan['trust']), (0, [], ''))
            if plan['kind'] == 'engines':
                self.assertEqual(plan['version'], '0.31.0')
                self.assertEqual(plan['libraries']['torch'], '2.9.0')
            self.command('install', reference, '--confirm', plan['fingerprint'])
        self.assertIn('0.31.0', self.command('install', 'shoo/vllm@0.30.0', '--dry-run', fail=True))
        self.assertFalse(registry_store.DATA.exists())
        self.assertEqual(presets.items(), [])
        public = self.command('package', 'list', '--local', '--json')
        self.assertNotIn('fixture-variable', public)
        self.assertNotIn(str(self.home), public)
        rows = {r['reference']: r for r in json.loads(public)}
        self.assertCountEqual(rows['shoo/vllm']['used_by'], ['hyperqwen', 'hyperqwen-original'])
        self.command('package', 'verify', 'shoo/vllm@0.31.0')

    def test_components_share_one_build_and_one_mcp_environment(self):
        shelf = library.read()
        self.assertFalse(shelf['error'])
        rows = [c for c in shelf['components'] if c['local']]
        self.assertCountEqual([c['kind'] for c in rows], ['Weights', 'Weights', 'Engine'])
        self.assertTrue(all(c['package'] is None for c in rows))
        weights = [c for c in rows if c['kind'] == 'Weights']
        self.assertEqual({c['id'] for c in weights}, {'hyperqwen', 'hyperqwen-original'})
        self.assertTrue(all(c['binding']['dependencies'] == ['vllm'] for c in weights))
        for name in ('gateway', 'sandbox'):
            with self.assertRaises(ShooError):
                refs.inspect(f'shoo/{name}-mcp')
        self.assertEqual({row['name'] for row in json.loads(self.command('recipe', 'list', '--json'))},
                         {'service/gateway', 'service/sandbox'})
        self.assertTrue(all(row['kind'] != 'mcp' for row in json.loads(self.command('package', 'list', '--local', '--json'))))
        shared = self.home / 'tools/.venv'
        python = dict(path=str(shared / 'bin/python'), provider='local', id='python3.12', version='3.12', stamp='f' * 64)
        with patch('shoo.dependencies.in_environment', side_effect=lambda env: python if env == shared else None):
            runtimes = [r for r in local_packages.inventory().values() if r['kind'] == 'runtimes']
            self.assertEqual(len(runtimes), 1)
            self.assertEqual(runtimes[0]['used_by'], ['service/gateway', 'service/sandbox'])
        for device in self.cards:
            for c in weights:
                model, = library.choices(c, device)
                self.assertEqual(model.binary, self.launcher)
                self.assertEqual(selection.resolve('shoo/' + c['id'], device, engine='shoo/vllm@0.31.0'), model)

    def test_recipe_confirmation_shares_the_engine_without_owning_it(self):
        command = 'install', self.recipe, '--device', '1'
        plan = json.loads(self.command(*command, '--dry-run'))
        self.assertEqual(plan['device'], self.cards[1].uuid)
        self.assertEqual(plan['model'], 'hyperqwen')
        self.assertEqual(plan['dependencies'], [dict(id='vllm', version='0.31.0', reused=True)])
        self.assertEqual(plan['bytes'], 0)
        self.command(*command, '--confirm', 'bad', fail=True)
        self.assertFalse(presets.items())
        self.command(*command, '--confirm', plan['fingerprint'])
        row, = presets.items()
        self.assertEqual(row['name'], plan['recipe'])
        self.assertFalse(row['package'])
        for target in self.cards:
            model, device, _ = presets.resolve(row, self.cards, target=target.uuid)
            self.assertEqual((model.source, model.binary, device), (self.fast, self.launcher, target))
            self.assertIn(row['name'], [r['label'] for r in library.ready(library.read(), target)])
        self.assertFalse(registry_store.DATA.exists())
        self.command('recipe', 'remove', row['name'])
        self.assertFalse(presets.items())
        for key in ('shoo/vllm', 'shoo/hyperqwen', 'shoo/gateway-mcp'):
            with self.assertRaises(ShooError):
                packages.move_plan(key, str(self.home))
            with self.assertRaises(ShooError):
                packages.remove(key)
        self.assertEqual(registry_store.read()['active'], {})
        self.assertTrue(self.launcher.is_file())
        self.assertTrue((self.fast / 'weights.safetensors').is_file())
        self.assertTrue((self.home / 'tools/.venv/bin/python').is_file())

    def test_version_change_invalidates_engine_and_recipe_approvals(self):
        operation = refs.plan(refs.inspect(self.recipe, self.cards[0]))
        build = refs.plan(refs.inspect('shoo/vllm@0.31.0'))
        self.dist.rename(self.dist.with_name('vllm-0.32.0.dist-info'))
        for plan in (operation, build):
            with self.assertRaises(ShooError):
                refs.install(plan, expected=plan['fingerprint'])
        self.assertFalse(presets.items())
        self.assertFalse(registry_store.DATA.exists())
        self.assertEqual(refs.plan(refs.inspect('shoo/vllm'))['version'], '0.32.0')

    def test_weight_or_launcher_changes_require_fresh_review(self):
        for path in (self.fast / 'weights.safetensors', self.launcher, self.fast / 'tokenizer.json'):
            plan = refs.plan(refs.inspect(self.recipe, self.cards[0]))
            path.write_bytes(b'new contents')
            with self.subTest(path=path.name), self.assertRaises(ShooError):
                refs.install(plan, expected=plan['fingerprint'])
            self.assertFalse(presets.items())
        current = refs.plan(refs.inspect(self.recipe, self.cards[0]))
        refs.install(current, expected=current['fingerprint'])
        row, = presets.items()
        self.dist.rename(self.dist.with_name('vllm-0.32.0.dist-info'))
        with self.assertRaises(ShooError):
            presets.resolve(row, self.cards)

    def test_missing_required_sidecar_and_indexed_shard(self):
        plan = refs.plan(refs.inspect(self.recipe, self.cards[0]))
        token = self.fast / 'tokenizer.json'
        token.unlink()
        with self.assertRaises(ShooError):
            refs.install(plan, expected=plan['fingerprint'])
        shelf = library.read()
        row = next(component for component in shelf['components'] if component['id'] == 'hyperqwen')
        self.assertNotIn('hyperqwen', shelf['models'])
        with self.assertRaises(ShooError):
            library.choices(row, self.cards[0])
        self.assertFalse(presets.items())
        self.assertIn('tokenizer.json', local_packages.inventory()['hyperqwen']['error'])
        for ref in ('shoo/hyperqwen', self.recipe):
            with self.assertRaises(ShooError):
                refs.inspect(ref, self.cards[0])
        self.assertEqual(selection.resolve('local/hyperqwen-original', self.cards[0]).id, 'hyperqwen-original')
        token.write_text('{}')
        (self.fast / 'weights.safetensors').unlink()
        with self.assertRaises(ShooError):
            selection.resolve('shoo/hyperqwen', self.cards[0])
        self.assertFalse(registry_store.DATA.exists())

    def test_shard_index_cannot_reference_external_files(self):
        side = self.fast.parent / 'other.safetensors'
        side.touch()
        for name in ('../other.safetensors', str(side), 'config.json'):
            (self.fast / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'a': name}}))
            with self.subTest(name=name):
                self.assertFalse(catalog.has_weights(self.fast))
                with self.assertRaises(ShooError):
                    refs.inspect(self.recipe, self.cards[0])

    def test_rejects_mismatched_target_components_and_external_files(self):
        for options in (dict(quant='Q4'), dict(engine='shoo/ollama'), dict(artifact='remote'),
                        dict(engine='github/owner/code'), dict(storage=str(self.home))):
            with self.subTest(options=options), self.assertRaises(ShooError):
                refs.inspect('shoo/hyperqwen', self.cards[0], **options)
        with self.assertRaises(ShooError):
            refs.inspect(self.recipe, gpu.cpu())
        self.launcher.chmod(0o600)
        with self.assertRaises(ShooError):
            refs.inspect('shoo/vllm@0.31.0')
        self.assertFalse(registry_store.DATA.exists())

    def test_local_binding_manifest_cannot_inject_launchers_or_paths(self):
        root = self.home / 'registry/local'
        root.mkdir(parents=True)
        spec = 'schema=1\nid="demo"\nsource="local"\nkind="engines"\nbinding="vLLM"\n'
        path = root / 'demo.toml'
        with patch.object(registry, 'ROOT', root.parent):
            path.write_text(spec)
            self.assertEqual(local_packages.definitions()['demo']['binding'], 'vLLM')
            for invalid in [spec + 'path="/tmp/other"', spec + 'run="arbitrary"', spec.replace('vLLM', 'Custom'),
                            spec.replace('"demo"', '"other"'), spec.replace('source="local"', 'source="github"')]:
                path.write_text(invalid)
                with self.subTest(invalid=invalid), self.assertRaises(ShooError):
                    local_packages.definitions()
            path.write_text(spec)
            duplicate = root / 'duplicate.toml'
            duplicate.write_text(spec.replace('"demo"', '"duplicate"'))
            with self.assertRaises(ShooError):
                local_packages.definitions()
            duplicate.unlink()
            path.rename(self.home / 'foreign.toml')
            path.symlink_to(self.home / 'foreign.toml')
            with self.assertRaises(ShooError):
                local_packages.definitions()
