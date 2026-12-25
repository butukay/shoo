"""Engine aliases and pinned libraries use declarative local metadata only."""

from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest
import json

from shoo import ShooError, registry

if __package__:
    from .test_sources import engine, tool
else:
    from test_sources import engine, tool


def library(version='1'):
    return (b'[[fetch]]' + engine(version).split(b'[[fetch]]')[1]).replace(b'tool.tar.gz', b'lib.tar.gz')


def package(*refs):
    return f'dependencies={json.dumps(refs)}\n'.encode() + engine('1')


class EngineManifestTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No execution')))
        self.enterContext(patch('socket.socket.connect', side_effect=AssertionError('No network')))

    def use_fixture(self):
        root = self.home / 'registry'
        self.enterContext(patch.object(registry, 'ROOT', root))
        self.aliases = root / 'engines.toml'
        self.folder = root / 'libraries'
        self.folder.mkdir(parents=True)
        self.lib = self.folder / 'example@1.toml'
        self.lib.write_bytes(library())

    def test_bundled_cuda_receipt_remains_identical_to_v1(self):
        recipes = registry.bundled()
        self.assertEqual(registry.families(recipes)['llama-cpp'], ['llama-cuda', 'llama-cpu'])
        cuda = recipes['llama-cuda']
        self.assertEqual(registry.digest(cuda), '78dc6a70c7b96378a06f50319b86ccade48a2a07d8231d9677b5847acb7f3b9c')
        example = registry.ROOT.parent / 'docs/examples/llama-cuda.toml'
        self.assertEqual(registry.parse(example.read_bytes()), cuda)
        self.assertNotIn('dependencies', cuda)
        self.assertTrue(cuda['fetch'][0]['name'].startswith('cudart-'))
        self.assertEqual(len(cuda['fetch']), 2)
        self.assertFalse(any('release' in item for item in cuda['fetch']))

    def test_dependency_can_pin_another_release_and_survive_registry_removal(self):
        self.use_fixture()
        lib = self.folder / 'example@2.toml'
        lib.write_bytes(library('2'))
        body, fetch = package('shoo/example@2').split(b'[[fetch]]')
        recipe = registry.parse(body, b'[[fetch]]' + fetch)
        lib.unlink()
        self.assertEqual(registry.validate(recipe), recipe)
        first, second = recipe['fetch']
        self.assertEqual(first['release'], '2')
        self.assertTrue(first['url'].endswith('/2/lib.tar.gz'))
        self.assertNotIn('release', second)
        first['release'] = '3'
        with self.assertRaisesRegex(ShooError, 'exact version'):
            registry.validate(recipe)

    def test_library_pin_checks_release_url_and_rejects_code(self):
        self.use_fixture()
        for data in (library('2'), library() + b'release="2"\n', library() + b'run="sh"\n',
                     b'run="sh"\n' + library(), b'dependencies=["shoo/example@1"]\n' + library(),
                     library().replace(b'lib.tar.gz', b'tool.tar.gz')):
            self.lib.write_bytes(data)
            with self.subTest(data=data), self.assertRaises(ShooError):
                registry.parse(package('shoo/example@1'))
        self.lib.write_bytes(library())
        with self.assertRaisesRegex(ShooError, 'Duplicate'):
            registry.parse(package('shoo/example@1', 'shoo/example@1'))
        with self.assertRaises(ShooError):
            registry.parse(b'dependencies=["shoo/example@1"]\n' + tool())
        with self.assertRaises(ShooError):
            registry.parse(tool() + b'release="1"\n')

    def test_missing_libraries_unsafe_names_and_symlinks(self):
        self.use_fixture()
        with self.assertRaisesRegex(ShooError, 'unavailable'):
            registry.parse(package('shoo/missing@1'))
        with patch.object(registry, 'read_limited', side_effect=AssertionError('Unexpected lookup')):
            for ref in ('../escape', 'shoo/../example@1', 'shoo/example', 'shoo/example@../../missing',
                        'shoo/Example@1', 'github/user/pkg@v1', 'shoo/example@1@2', 'shoo/example@%2e'):
                with self.subTest(ref=ref), self.assertRaises(ShooError):
                    registry.parse(package(ref))
        file = self.lib.rename(self.home / 'lib.toml')
        self.lib.symlink_to(file)
        with self.assertRaises(ShooError):
            registry.parse(package('shoo/example@1'))
        self.lib.unlink()
        file.rename(self.lib)
        outside = self.folder.rename(self.home / 'outside')
        self.folder.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(ShooError):
            registry.parse(package('shoo/example@1'))

    def test_families_require_known_nonconflicting_engine_builds_and_one_adapter(self):
        self.use_fixture()
        recipes = registry.Recipes()
        recipes.add(registry.parse(engine('1')))
        recipes.add(registry.parse(tool()))
        self.assertEqual(registry.families(recipes), {})
        self.aliases.write_text('llama=["test-engine"]')
        self.assertEqual(registry.families(recipes), {'llama': ['test-engine']})
        for row in ('llama=[]', 'llama="test-engine"', 'test-engine=["test-engine"]',
                    'whisper-local=["test-engine"]', 'llama=["test-engine","test-engine"]',
                    'llama=["toy"]', 'llama=["absent"]', '"../bad"=["test-engine"]',
                    'llama=["test-engine"]\nsecond=["test-engine"]'):
            self.aliases.write_text(row)
            with self.subTest(row=row), self.assertRaises(ShooError):
                registry.families(recipes)
        self.aliases.write_text('llama=["test-engine"]')
        recipes.add(registry.parse(engine('2').replace(b'llama.cpp', b'Glimmer')), current=False)
        with self.assertRaisesRegex(ShooError, 'one adapter'):
            registry.check_graph(recipes)
        with self.assertRaisesRegex(ShooError, 'Unknown engine'):
            registry.bundled()
        target = self.aliases.rename(self.home / 'foreign.toml')
        self.aliases.symlink_to(target)
        with self.assertRaises(ShooError):
            registry.families(recipes)
