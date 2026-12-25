"""One reviewed transaction from a source reference to an installed build and recipe."""

from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest
import hashlib
import json
import sys
import io

from shoo import ShooError, registry_store, selection, packages, registry, presets, sources, runtime, catalog
from shoo import refs, cli, gpu, hub

if __package__:
    from . import test_packages
else:
    import test_packages


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(registry_store, 'DATA', self.home / 'data'))
        self.enterContext(patch.object(sources, 'directory', return_value=self.home / 'sources'))
        self.enterContext(patch.object(catalog, 'CONFIG', self.home / 'config.toml'))
        self.enterContext(patch('urllib.request.build_opener', side_effect=AssertionError('No network')))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No service calls')))
        self.card = gpu.GPU(1, 'Test', 'GPU-fast', total=16000, cuda='12.8', cc='8.6')

    def test_exact_native_family_and_real_recipe_preview(self):
        engine = 'shoo/llama-cpp@b13708'
        recipe = registry.ROOT / 'recipes/qwen-chat.toml'
        for card, build in [(gpu.cpu(), 'llama-cpu'), (self.card, 'llama-cuda')]:
            operation = refs.plan(refs.inspect(engine, card))
            self.assertEqual(operation['id'], build)
            self.assertEqual(operation['version'], 'b13708')
            self.assertEqual(operation['sources'], packages.plan(build)['sources'])
            self.assertEqual(operation['trust'], packages.plan(build)['trust'])
            preview = refs.plan(refs.inspect(str(recipe), card))
            self.assertEqual(preview['engine'], build)
            self.assertEqual(preview['model'], f'pkg/qwen-05b/q4/{build}')
            self.assertEqual(preview['recipe'], 'Qwen Chat')
            self.assertEqual(preview['settings'], {'context': 4096})
        self.assertEqual(list(self.home.iterdir()), [])

    def test_auto_device_checks_multiple_cards_and_cpu_without_overriding_explicit_choice(self):
        slow = replace(self.card, uuid='GPU-old', index=0, total=24000, cuda='11.2')
        with patch.object(gpu, 'read', return_value=([slow, self.card], '')):
            for name in ('shoo/llama-cpp', 'shoo/qwen-05b'):
                plan = refs.plan(refs.inspect(name))
                self.assertEqual(plan['device'], self.card.uuid)
            self.assertEqual(refs.plan(refs.inspect('shoo/llama-cpu'))['device'], 'cpu')
            self.assertEqual(refs.plan(refs.inspect('shoo/qwen-05b', engine='shoo/llama-cpu'))['device'], 'cpu')
            with self.assertRaisesRegex(ShooError, 'CUDA'):
                refs.plan(refs.inspect('shoo/qwen-05b', slow))
        with patch.object(gpu, 'read', return_value=([slow], '')):
            self.assertEqual(refs.plan(refs.inspect('shoo/llama-cpp'))['id'], 'llama-cpu')

    def test_prefixed_model_and_engine_can_be_resolved_without_network(self):
        for name in ('shoo/qwen-05b@2', 'hf/Qwen/Qwen2.5-0.5B-Instruct-GGUF', 'qwen-05b'):
            result = selection.resolve(name, self.card, engine='shoo/llama-cpp@b13708', models={})
            self.assertEqual(result.id, 'pkg/qwen-05b/q4/llama-cuda')
        for bad in ('shoo/qwen-05b@1', 'hf/team/unlisted', 'github/team/offline'):
            with self.assertRaises(ShooError):
                selection.resolve(bad, self.card, models={})
        with self.assertRaises(ShooError):
            selection.resolve('shoo/qwen-05b', self.card, engine='shoo/llama-cpp@wrong', models={})

    def test_unknown_versions_unsafe_refs_and_incompatible_targets(self):
        for text in ('http://bad.example/', 'shoo/../../x', 'hf/foo', 'foo@', 'shoo/package@@42',
                     'shoo/llama-cpp@does-not-exist', 'shoo/vllm@1.2.1', 'hf/user/name@../cfg',
                     'shoo/qwen-05b@1', 'github/user:secret@bad.repo/example', 'fake/name'):
            with self.subTest(text=text), self.assertRaises(ShooError):
                refs.inspect(text, gpu.cpu())
        with self.assertRaisesRegex(ShooError, 'CUDA'):
            refs.inspect('shoo/llama-cpp', replace(self.card, cuda='11.2'))
        with self.assertRaisesRegex(ShooError, 'No matching'):
            refs.inspect('shoo/qwen-05b', self.card, quant='q2')
        with self.assertRaisesRegex(ShooError, 'No package'):
            refs.inspect('qwen-05b', self.card, engine='shoo/llama-cpu@wrong')
        self.assertFalse(registry_store.DATA.exists())

    def test_recipe_settings_are_data_only(self):
        file = self.home / 'test.toml'
        for bad in ['run="arbitrary"', '[settings]\nunknown=2', '[settings]\ncontext=-5',
                    '[settings]\ncontext="bad"', 'engine="shoo/scratch-fs"', 'quant="Q9"']:
            file.write_text('name="Demo"\nweights="shoo/qwen-05b"\n' + bad)
            with self.subTest(bad=bad), self.assertRaises(ShooError):
                refs.plan(refs.inspect(str(file), gpu.cpu()))
        self.assertFalse(registry_store.DATA.exists())


class InstallTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_packages.PackageTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.home = registry.ROOT.parent
        self.enterContext(patch.object(catalog, 'CONFIG', self.home / 'config.toml'))
        self.enterContext(patch.object(runtime, 'STATE', self.home / 'state'))
        self.enterContext(patch.object(runtime, 'command', side_effect=AssertionError('No service calls')))
        self.enterContext(patch.object(gpu, 'environment', return_value={}))
        self.enterContext(patch.object(sources, 'directory', return_value=self.home / 'catalog'))
        self.get = self.enterContext(patch.object(hub, '_get', side_effect=AssertionError('Unexpected metadata')))
        self.github = self.enterContext(patch.object(sources, 'github_manifest', side_effect=AssertionError('Unexpected metadata')))
        self.repo = 'team/Model-GGUF'
        self.reference = 'hf/' + self.repo
        self.metadata()

    def metadata(self, revision='1'):
        files = []
        for n in ('small-Q4_K_M.gguf', 'large-Q8_0.gguf'):
            body = ('synthetic' + n + revision).encode()
            self.fixture.files[n] = body
            files.append(dict(rfilename='weights/' + n, size=len(body),
                              lfs=dict(size=len(body), sha256=hashlib.sha256(body).hexdigest())))
        self.get.side_effect = None
        self.get.return_value = json.dumps(dict(id=self.repo, sha=revision * 40, siblings=files)).encode()

    def command(self, *args, fail=False):
        with patch.object(sys, 'argv', ['shoo', *args]), patch.object(sys, 'stdin', io.StringIO()), \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cli.main(), int(fail), err.getvalue())
        return err.getvalue() if fail else out.getvalue()

    def test_older_engine_exact_version_can_coexist_without_running(self):
        first_archive = self.fixture.files['build.tar.gz']
        self.fixture.next_engine()
        for version in ('2', '1'):
            args = 'install', 'shoo/engine@' + version, '--device', 'cpu'
            plan = json.loads(self.command(*args, '--dry-run'))
            self.assertEqual(plan['version'], version)
            self.assertNotIn('commit', plan['code'])
            if version == '1':
                self.fixture.files['build.tar.gz'] = first_archive
            self.command(*args, '--confirm', plan['fingerprint'])
        index = registry_store.read()
        self.assertEqual(set(index['builds']['engine']), {'1', '2'})

    def test_only_unpinned_engines_can_use_older_compatible_version(self):
        self.fixture.next_engine()
        path = registry.ROOT / 'engines/engine/package.toml'
        path.write_text(path.read_text().replace('device="cpu"', 'device="cuda"'))
        self.assertEqual(refs.plan(refs.inspect('shoo/engine', gpu.cpu()))['version'], '1')
        with self.assertRaisesRegex(ShooError, 'GPU'):
            refs.inspect('shoo/engine@2', gpu.cpu())
        self.assertFalse(self.fixture.requests)

    def test_hf_recipe_real_install_reuses_engine_and_weight_cache(self):
        self.command('install', self.reference, '--device', 'cpu', '--dry-run', fail=True)
        args = 'install', self.reference, '--device', 'cpu', '--quant', 'q4_k_m'
        op = json.loads(self.command(*args))
        self.assertEqual(op['engine'], 'engine')
        self.assertEqual(op['commit'], '1' * 40)
        self.assertEqual(len(op['sources']), 2)
        self.assertFalse(self.fixture.requests)
        self.assertFalse(registry_store.DATA.exists())
        self.assertFalse(sources.entries())
        self.command(*args, '--confirm', 'bad', fail=True)
        self.assertFalse(self.fixture.requests)
        self.command(*args, '--confirm', op['fingerprint'])
        self.assertCountEqual(self.fixture.requests, ['small-Q4_K_M.gguf', 'build.tar.gz'])
        self.assertEqual(len(sources.entries()), 1)
        self.assertIn(op['model'], packages.models())
        packages.verify(op['id'])
        path = self.home / 'recipe.toml'
        path.write_text(f'name="Travel"\nweights="{self.reference}"\nengine="shoo/engine@1"\n'
                        'quant="Q4_K_M"\n[settings]\ncontext=8192')
        args = 'install', str(path), '--device', 'cpu'
        new = json.loads(self.command(*args, '--dry-run'))
        self.assertEqual(new['sources'], [])
        self.command(*args, '--confirm', new['fingerprint'])
        self.assertEqual(len(self.fixture.requests), 2)
        recipe, = presets.items()
        self.assertEqual(recipe['model'], op['model'])
        self.assertEqual(recipe['options']['context'], 8192)
        self.get.side_effect = AssertionError('Launch resolution must stay offline')
        actual = selection.resolve(self.reference, gpu.cpu(), engine='shoo/engine@1', installed_only=True)
        self.assertEqual(actual.id, recipe['model'])
        self.assertEqual(presets.resolve(recipe, [gpu.cpu()])[0].source.read_bytes(),
                         self.fixture.files['small-Q4_K_M.gguf'])

    def test_changed_metadata_and_tampered_plan_rejected_before_fetch(self):
        args = 'install', self.reference, '--device', 'cpu', '--artifact', 'q8_0'
        op = json.loads(self.command(*args, '--dry-run'))
        self.metadata('2')
        self.assertIn('changed', self.command(*args, '--confirm', op['fingerprint'], fail=True))
        self.assertFalse(sources.entries())
        self.assertFalse(self.fixture.requests)
        op = refs.plan(refs.inspect(self.reference, gpu.cpu(), artifact='q8_0'))
        op['_update']['recipes'][0]['recipe']['fetch'][0]['sha256'] = '0' * 64
        with self.assertRaisesRegex(ShooError, 'changed'):
            refs.install(op, expected=op['fingerprint'])
        self.assertFalse(sources.entries())
        self.assertFalse(self.fixture.requests)

    def test_github_engine_and_hub_model_in_one_approved_install(self):
        build = registry.load()['engine']
        build['id'] = 'new-llama'
        self.github.side_effect = None
        self.github.return_value = (build, 'c' * 40)
        plan = refs.plan(refs.inspect(self.reference, gpu.cpu(), quant='Q8_0', engine='github/team/launcher@v1'))
        self.assertFalse(sources.entries())
        self.assertEqual(plan['engine'], build['id'])
        self.assertIn('c' * 40, plan['review'])
        refs.install(plan, expected=plan['fingerprint'])
        self.assertEqual(len(sources.entries()), 2)
        self.assertTrue(registry.load()['new-llama'])
        self.assertIn(plan['model'], packages.models())
        first = refs.plan(refs.inspect(self.reference, gpu.cpu(), quant='Q8_0', engine='github/team/launcher@v1'))
        self.github.return_value = (build, 'a' * 40)
        moved = refs.plan(refs.inspect(self.reference, gpu.cpu(), quant='Q8_0', engine='github/team/launcher@v1'))
        self.assertIn('a' * 40, moved['review'])
        with self.assertRaisesRegex(ShooError, 'changed'):
            refs.install(moved, expected=first['fingerprint'])
        self.get.side_effect = self.github.side_effect = AssertionError('No network during launch')
        resolved = selection.resolve(self.reference, gpu.cpu(), installed_only=True)
        self.assertEqual(resolved.id, plan['model'])
        self.assertEqual(selection.resolve(self.reference, gpu.cpu(), engine='github/team/launcher@' + 'c' * 40,
                                           installed_only=True).id, plan['model'])

    def test_github_mcp_and_source_id_conflicts(self):
        tool = registry.load()['service']
        self.github.side_effect = None
        self.github.return_value = (tool | dict(label='other', version='2'), 'd' * 40)
        with self.assertRaisesRegex(ShooError, 'another source'):
            refs.inspect('github/team/other', gpu.cpu())
        self.github.return_value = (tool | dict(id='another-service'), 'd' * 40)
        action = refs.plan(refs.inspect('github/team/other', gpu.cpu()))
        self.assertEqual(action['kind'], 'mcp')
        refs.install(action, expected=action['fingerprint'])
        packages.verify('another-service')
