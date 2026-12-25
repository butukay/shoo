"""One reviewed interpreter can serve multiple packages without global installation."""

from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest
import sys
import os

from shoo import ShooError, registry_sandbox, registry_store, dependencies, interpreters, python_store
from shoo import packages, registry, runtime, catalog, refs, gpu

if __package__:
    from . import test_interpreters, test_python_store, test_packages
else:
    import test_interpreters, test_python_store, test_packages


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(registry_store, 'DATA', self.home / 'store'))
        self.enterContext(patch.object(interpreters, 'ROOT', self.home / 'root'))
        self.enterContext(patch.object(registry_store, 'mounts', return_value={self.home: ('ext4', True)}))
        self.enterContext(patch.object(sys, 'executable', ''))
        self.enterContext(patch.dict(os.environ, HOME=str(self.home), XDG_DATA_HOME=str(self.home / 'data')))
        self.enterContext(patch('urllib.request.build_opener', side_effect=AssertionError('No network')))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No commands')))
        self.enterContext(patch.object(dependencies.platform, 'machine', return_value='x86_64'))
        self.enterContext(patch.object(dependencies.platform, 'libc_ver', return_value=('glibc', '2.42')))

    def test_explicit_and_automatic_existing_provider_never_installs(self):
        binary = test_interpreters.executable(interpreters.ROOT / 'usr/bin/python3.12')
        owners = interpreters.ROOT / 'var/lib/dpkg/info/python3.12-minimal.list'
        owners.parent.mkdir(parents=True)
        owners.write_text('/usr/bin/python3.12\n')
        for provider in ('local', 'apt', 'shoo'):
            op = refs.plan(refs.inspect(provider + '/python3.12'))
            self.assertEqual((op['provider'], op['bytes'], op['trust']), ('apt', 0, ''))
            self.assertIn('Available', refs.install(op, expected=op['fingerprint']))
        for ref in ('dnf/python3.12', 'pacman/python3.12', 'local/python3.11', 'apt/bash', 'apt/python3.12;ls'):
            with self.assertRaises(ShooError):
                refs.inspect(ref) if 'python3.1' not in ref else refs.plan(refs.inspect(ref))
        binary.write_bytes(b'changed')
        with self.assertRaises(ShooError):
            refs.install(op, expected=op['fingerprint'])
        self.assertFalse(registry_store.DATA.exists())

    def test_custom_venv_is_reused_and_only_its_runtime_is_mounted(self):
        env = self.home / 'custom/venv'
        python = test_interpreters.executable(env / 'bin/python3.12')
        (env / 'lib/python3.12').mkdir(parents=True)
        (env / 'bin/python').symlink_to(python)
        cfg = {'hyperqwen': {'launcher': str(self.home / 'custom/service/start.sh')}}
        with patch.object(catalog, 'config', return_value=cfg):
            plan = dependencies.plan('shoo/python3.12')
            self.assertEqual((plan['provider'], plan['bytes']), ('local', 0))
            pinned = dependencies.prepare(plan['python'])
            receipt = dict(recipe=dict(dependencies=['shoo/python3.12']), python=pinned)
            mounts, variables = {}, {}
            dependencies.sandbox(receipt, mounts, variables)
            self.assertEqual(variables['PYTHON'], '/python/bin/python3.12')
            self.assertNotIn(env, mounts)
            self.assertIn(python, mounts)
            (env / 'lib/python3.12/site-packages').mkdir()
            with patch.object(registry_sandbox, '_base', return_value=['sandbox']):
                argv, _, _ = registry_sandbox.wrap(['/runtime/service'], variables, '/tmp', port=None, mounts=mounts)
                self.assertIn('/python/lib/python3.12/site-packages', argv)
            python.touch()
            python.write_bytes(b'changed')
            with self.assertRaises(ShooError):
                dependencies.sandbox(receipt, {}, {})

    def test_missing_python_needs_review_and_new_provider_invalidates_approval(self):
        for minor in (11, 12, 13, 14):
            op = refs.plan(refs.inspect('shoo/python3.' + str(minor)))
            self.assertEqual(op['provider'], 'shoo')
            self.assertTrue(op['bytes'] > 0 and op['trust'])
            self.assertIn('astral-sh/python-build-standalone', op['review'])
        test_interpreters.executable(interpreters.ROOT / 'usr/bin/python3.14', version='3.14')
        with self.assertRaisesRegex(ShooError, 'changed'):
            refs.install(op, expected=op['fingerprint'])
        self.assertFalse(registry_store.DATA.exists())


class RuntimeDependencyTests(unittest.TestCase):
    def setUp(self):
        self.lab = test_packages.PackageTests()
        self.addCleanup(self.lab.doCleanups)
        self.lab.setUp()
        self.enterContext(patch.object(interpreters, 'find', return_value=None))
        self.enterContext(patch.object(dependencies.platform, 'libc_ver', return_value=('glibc', '2.42')))
        self.enterContext(patch.object(registry_sandbox, '_base', return_value=['sandbox']))
        self.enterContext(patch.object(runtime, 'command', side_effect=AssertionError('No manager')))
        self.enterContext(patch.object(runtime, 'instances', return_value=[]))
        self.enterContext(patch.object(catalog, 'CONFIG', registry.ROOT.parent / 'config.toml'))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No execution')))
        self.blob = test_python_store.archive(('python/lib/stdlib.py', b'test data'))
        self.spec = test_python_store.spec(self.blob)
        step, = self.spec['fetch']
        self.archive = step['url'].rsplit('/', 1)[-1]
        self.lab.files[self.archive] = self.blob
        self.enterContext(patch.object(dependencies, 'standalone', return_value=self.spec))
        for filename in ('engines/engine', 'mcp/service'):
            path = registry.ROOT / filename / 'package.toml'
            path.write_text('dependencies=["shoo/python3.12"]\n' + path.read_text())

    def test_mcp_and_model_share_download_and_pin_runtime(self):
        first = refs.plan(refs.inspect('shoo/model', gpu.cpu(), artifact='small'))
        self.assertEqual(first['dependencies'][-1]['provider'], 'shoo')
        self.assertFalse(first['dependencies'][-1]['reused'])
        self.assertFalse(self.lab.requests)
        with self.assertRaises(ShooError):
            refs.install(first, expected='unreviewed')
        self.assertFalse(self.lab.requests)
        refs.install(first, expected=first['fingerprint'])
        packages.verify('model')
        path = python_store.path(self.spec)
        self.assertTrue(path.is_file())
        second = refs.plan(refs.inspect('shoo/service', gpu.cpu()))
        self.assertTrue(second['dependencies'][0]['reused'])
        self.assertEqual(len(second['sources']), 1)
        refs.install(second, expected=second['fingerprint'])
        self.assertEqual(self.lab.requests.count(self.archive), 1)
        argv = packages.servers()['service'].command
        self.assertIn(str(path.parents[1]), argv)
        self.assertIn('/python/bin/python3.12', ' '.join(argv))
        entry = registry_store.read()
        bindings = [r['python'] for r in entry['records'].values() if 'python' in r]
        self.assertEqual(len(bindings), 2)
        self.assertEqual(bindings[0], bindings[1])
        packages.remove('model')
        packages.remove('engine')
        packages.verify('service')
        path.chmod(0o700)
        path.write_bytes(b'changed')
        with self.assertRaises(ShooError):
            packages.verify('service')

    def test_explicit_system_dependency_never_falls_back_to_download(self):
        recipe = registry.ROOT / 'engines/engine/package.toml'
        recipe.write_text(recipe.read_text().replace('shoo/python', 'dnf/python'))
        with self.assertRaisesRegex(ShooError, 'dnf'):
            packages.plan('model')
        self.assertFalse(self.lab.requests)
