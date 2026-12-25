"""Registry metadata tests. All network responses are simulated in memory."""

from contextlib import redirect_stdout
from unittest.mock import patch
from pathlib import Path

import urllib.request
import subprocess
import tempfile
import argparse
import unittest
import hashlib
import json
import time
import io
import os

from shoo import ShooError, registry_store, packages, registry, sources

SHA = 'a' * 40
TREE = 'b' * 40


def tool(key='toy', version='1', label='Toy'):
    return f"""schema=1
kind="mcp"
id="{key}"
version="{version}"
label="{label}"
entry="tool"
adapter="stdio"
requirements={{arch="x86_64", device="cpu"}}
[[fetch]]
name="tool.tar.gz"
url="https://github.com/example/tool/releases/download/{version}/tool.tar.gz"
size=42
sha256="{'0'*64}"
""".encode()


def engine(version):
    return tool('test-engine', version).replace(b'kind="mcp"', b'kind="engines"').replace(b'stdio', b'llama.cpp')


def model(version='1'):
    return f"""schema=1
id="test-model"
kind="models"
identity="example/weights"
revision="{SHA}"
version="1"
label="Example model"
[defaults.cpu]
artifact="small"
engine="test-engine"
preset="short"
[[artifacts]]
id="small"
files=["a.gguf"]
engines={{test-engine="{version}"}}
quant="Q4"
[[profiles]]
id="short"
match={{}}
label="Short"
evidence="candidate"
options={{context=4096}}
[[fetch]]
name="a.gguf"
url="https://huggingface.co/example/weights/resolve/{SHA}/a.gguf"
size=42
sha256="{'0'*64}"
""".encode()


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, HOME=str(self.home), XDG_DATA_HOME=str(self.home / 'data')))
        self.enterContext(patch.object(registry, 'ROOT', self.home / 'registry'))
        self.enterContext(patch.object(registry_store, 'DATA', self.home / 'installations'))
        self.enterContext(patch.object(subprocess, 'Popen', side_effect=AssertionError('execution')))
        self.enterContext(patch.object(urllib.request.OpenerDirector, 'open', side_effect=AssertionError('network')))
        self.recipe = self.home / 'package.toml'

    def save(self, payload):
        self.recipe.write_bytes(payload)
        plan = sources.preview_local(self.recipe)
        sources.apply(plan, expected=plan['id'])
        return plan

    def test_import_inline_and_split_offline(self):
        self.save(engine('1'))
        metadata, script = model().split(b'[[fetch]]')
        self.recipe.write_bytes(metadata)
        (self.home / 'install.toml').write_bytes(b'[[fetch]]' + script)
        plan = sources.preview_local(self.home)
        self.assertNotIn('test-model', registry.load())
        sources.apply(plan, expected=plan['id'])
        self.recipe.unlink()
        (self.home / 'install.toml').unlink()
        self.assertEqual(packages.plan('test-model')['engine'], 'test-engine')
        self.assertEqual(packages.preview('test-model').settings['package']['defaults']['cpu']['preset'], 'short')
        self.assertFalse(registry_store.DATA.exists())
        self.assertEqual((sources.directory() / 'catalog.json').stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.save(tool())['packages'], ['toy@1'])
        self.assertEqual(packages.plan('toy')['kind'], 'mcp')
        self.assertEqual(self.save(tool())['changes'], [])

    def test_conflict_requires_review_and_versions_coexist(self):
        self.save(engine('1'))
        self.save(model('1'))
        replacement = self.save(engine('2'))
        self.assertIn('test-engine@1', replacement['conflicts'][0])
        rows = registry.load()
        self.assertEqual(rows['test-engine']['version'], '2')
        self.assertEqual(registry.build(rows, 'test-engine', '1')['version'], '1')
        self.assertEqual(packages.plan('test-model')['code'], {'test-engine': '1'})
        with self.assertRaisesRegex(ShooError, 'different contents'):
            self.save(engine('2').replace(b'Toy', b'Changed'))
        with self.assertRaisesRegex(ShooError, 'missing build'):
            sources._review('forget', [], 'test-engine')
        self.assertEqual(registry.load()['test-engine']['version'], '2')

    def test_stale_and_mutated_approvals(self):
        self.recipe.write_bytes(tool())
        old = sources.preview_local(self.recipe)
        with self.assertRaises(ShooError):
            sources.apply(old, expected='')
        self.assertFalse(sources.directory().exists())
        self.save(tool('other'))
        with self.assertRaisesRegex(ShooError, 'changed'):
            sources.apply(old, expected=old['id'])
        self.recipe.write_bytes(tool())
        plan = sources.preview_local(self.recipe)
        plan['recipes'][0]['recipe']['label'] = 'Unreviewed'
        with self.assertRaisesRegex(ShooError, 'changed'):
            sources.apply(plan, expected=plan['id'])
        self.assertEqual(list(registry.load()), ['other'])

    def test_unsafe_local_files_and_broken_defaults(self):
        self.recipe.symlink_to(self.home / 'foreign')
        self.recipe.resolve().write_bytes(tool())
        with self.assertRaises(ShooError):
            sources.preview_local(self.recipe)
        self.recipe.unlink()
        self.save(engine('1'))
        for data in (b'x' * (registry.LIMIT + 1), b'invalid', model('3'),
                     model().replace(b'cpu]', b'cuda]'), model().replace(b'preset="short"', b'preset="unknown"'),
                     model().replace(b'context=4096', b'unsupported=1'), tool() + b'run="script.py"\n'):
            with self.subTest(data=data[:30]), self.assertRaises(ShooError):
                self.save(data)
        self.recipe.write_bytes(tool())
        (self.home / 'install.toml').write_text('fetch=[]')
        with self.assertRaisesRegex(ShooError, 'either inline'):
            sources.preview_local(self.recipe)
        self.assertEqual(list(registry.load()), ['test-engine'])

    def test_bundled_versions(self):
        root = registry.ROOT / 'engines/test-engine'
        version = root / 'versions/1'
        version.mkdir(parents=True)
        (root / 'package.toml').write_bytes(engine('2'))
        (version / 'package.toml').write_bytes(engine('1'))
        self.save(model('1'))
        self.assertEqual(registry.load()['test-engine']['version'], '2')
        self.assertEqual(packages.preview('test-model').settings['package']['engine_version'], '1')
        (version / 'package.toml').write_bytes(engine('3'))
        with self.assertRaisesRegex(ShooError, 'path mismatch'):
            registry.load()

    def github(self):
        api = 'https://api.github.com/repos/example/recipes/git'
        raw = f'https://raw.githubusercontent.com/example/recipes/{SHA}'
        paths = {
            'registry/engines/test-engine/package.toml': engine('2'),
            'registry/engines/test-engine/versions/1/package.toml': engine('1'),
            'registry/models/test-model/package.toml': model().split(b'[[fetch]]')[0],
            'registry/models/test-model/install.toml': b'[[fetch]]' + model().split(b'[[fetch]]')[1],
            'registry/mcp/toy/package.toml': tool(),
        }
        def blob(path, data):
            oid = hashlib.sha1(b'blob %d\0' % len(data) + data, usedforsecurity=False).hexdigest()
            return dict(path=path, size=len(data), sha=oid, type='blob', mode='100644')

        self.listing = dict(sha=TREE, truncated=False, tree=[blob(k, v) for k, v in paths.items()])
        self.listing['tree'].extend([dict(path='registry/models/test-model/loader.py'), dict(path='models/a.gguf')])
        self.urls = {f'{raw}/{path}': data for path, data in paths.items()}
        self.calls = []

        def get(url, limit, deadline):
            self.calls.append(url)
            if url == f'{api}/commits/{SHA}':
                return json.dumps(dict(sha=SHA, tree={'sha': TREE}))
            if url == f'{api}/trees/{TREE}?recursive=1':
                return json.dumps(self.listing)
            return self.urls[url]

        self.enterContext(patch.object(sources, '_get', side_effect=get))

    def test_github_sync_fetches_only_metadata_once(self):
        self.github()
        plan = sources.preview_github('example/recipes', SHA)
        self.assertFalse(sources.directory().exists())
        self.assertEqual(len(plan['packages']), 4)
        sources.apply(plan, expected=plan['id'])
        self.assertIn('toy', registry.load())
        self.assertEqual(packages.preview('test-model').settings['package']['engine_version'], '1')
        self.assertEqual(len(self.calls), len(self.urls) + 2)
        self.assertFalse(registry_store.DATA.exists())

    def test_github_rejects_bad_inputs_or_partial_results(self):
        self.github()
        for repo, commit in [('example/recipes', 'main'), ('https://github.com/example/repo', SHA),
                             ('example/../x', SHA), ('example/recipes?token=unsafe', SHA)]:
            with self.assertRaises(ShooError):
                sources.preview_github(repo, commit)
        self.assertFalse(self.calls)
        self.listing.update(truncated=True)
        with self.assertRaisesRegex(ShooError, 'Incomplete'):
            sources.preview_github('example/recipes', SHA)
        self.listing.update(truncated=False)
        self.listing['tree'][0].update(mode='120000')
        with self.assertRaisesRegex(ShooError, 'regular files'):
            sources.preview_github('example/recipes', SHA)
        self.listing['tree'][0].update(mode='100644')
        self.urls[next(iter(self.urls))] = b'changed'
        with self.assertRaisesRegex(ShooError, 'Git object'):
            sources.preview_github('example/recipes', SHA)
        self.assertFalse(sources.directory().exists())

    def test_no_tokens_no_redirects_and_bounded_reads(self):
        def answer(data):
            stream = io.BytesIO(data)
            stream.status = 200
            return stream

        url = 'https://api.github.com/repos/example/recipes/git/commits/' + SHA
        deadline = time.monotonic() + 10
        with patch.dict(os.environ, GITHUB_TOKEN='secret', HTTPS_PROXY='https://invalid.local/'), \
                patch.object(urllib.request.OpenerDirector, 'open', return_value=answer(b'ok')) as request:
            self.assertEqual(sources._get(url, 2, deadline), b'ok')
            sent = request.call_args.args[0]
            self.assertEqual(sent.full_url, url)
            self.assertEqual(list(sent.headers.values()), ['Shoo-registry'])
            request.return_value = answer(b'oversized')
            with self.assertRaisesRegex(ShooError, 'size limit'):
                sources._get(url, 2, deadline)
            request.return_value = answer(b'expired')
            with self.assertRaisesRegex(ShooError, 'timed out'):
                sources._get(url, 10, time.monotonic() - 1)
        with self.assertRaisesRegex(ShooError, 'redirects'):
            sources._NoRedirect().redirect_request(None, None, 302, '', {}, url)

    def test_private_catalog_boundary(self):
        self.save(tool())
        index = sources.directory() / 'catalog.json'
        foreign = self.home / 'elsewhere.json'
        index.replace(foreign)
        index.symlink_to(foreign)
        with self.assertRaisesRegex(ShooError, 'private metadata'):
            self.save(tool('other'))
        self.assertNotIn('other', foreign.read_text())

    def test_cli_preview_apply_and_forget(self):
        def cli(*args):
            parser = argparse.ArgumentParser()
            sources.add_cli(parser.add_subparsers(dest='action'))
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(sources.run_cli(parser.parse_args(['registry', *args])), 0)
            return out.getvalue()

        self.recipe.write_bytes(tool())
        args = ('import', str(self.recipe))
        plan = json.loads(cli(*args))
        self.assertFalse(sources.directory().exists())
        cli(*args, '--approve', plan['id'])
        self.assertIn('toy@1', cli('list'))
        forget = json.loads(cli('forget', 'toy'))
        self.assertIn('toy', registry.load())
        cli('forget', 'toy', '--approve', forget['id'])
        self.assertEqual(registry.load(), {})
