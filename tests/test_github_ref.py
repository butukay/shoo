"""A single GitHub package is resolved from immutable, in-memory Git objects."""

from unittest.mock import patch
from pathlib import Path

import urllib.request
import subprocess
import tempfile
import unittest
import hashlib
import json
import io
import os

from shoo import ShooError, sources

if __package__:
    from .test_sources import engine, tool
else:
    from test_sources import engine, tool

REPO = 'Example/Tools'
SHA = 'a' * 40
TREE = 'b' * 40
API = 'https://api.github.com/repos/' + REPO
RAW = f'https://raw.githubusercontent.com/{REPO}/{SHA}'
COMMIT_URL = f'{API}/git/commits/{SHA}'
TREE_URL = f'{API}/git/trees/{TREE}'


class GitHubReferenceTests(unittest.TestCase):
    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, HOME=home, XDG_DATA_HOME=home, GITHUB_TOKEN='private'))
        self.enterContext(patch.object(subprocess, 'Popen', side_effect=AssertionError('No execution')))
        self.enterContext(patch.object(urllib.request.OpenerDirector, 'open', side_effect=self.open))
        self.assertFalse(sources.directory().exists())
        self.calls = []
        self.tree = dict(sha=TREE, url=TREE_URL, truncated=False, tree=[])
        self.commit = dict(sha=SHA, url=COMMIT_URL, tree=dict(sha=TREE))
        self.responses = {COMMIT_URL: self.commit, TREE_URL + '?recursive=1': self.tree}

    def open(self, request, timeout):
        self.assertGreater(timeout, 0)
        url = request.full_url
        self.calls.append(url)
        self.assertNotIn('private', str(request.headers))
        if url.startswith(API + '/commits/'):
            self.assertEqual(request.headers.get('Accept'), 'application/vnd.github.sha')
        self.assertIn(url, self.responses, f'Unexpected request to {url}')
        payload = self.responses[url]
        result = io.BytesIO(payload if isinstance(payload, bytes) else json.dumps(payload).encode())
        result.status = 200
        return result

    def add(self, path, body):
        oid = hashlib.sha1(b'blob %d\0' % len(body) + body, usedforsecurity=False).hexdigest()
        entry = dict(type='blob', mode='100644', path=path, sha=oid, size=len(body))
        self.tree['tree'].append(entry)
        self.responses[RAW + '/' + path] = body
        return entry

    def test_head_pins_root_and_fetches_only_toml(self):
        self.responses[API + '/commits/HEAD'] = (SHA + '\n').encode()
        self.add('package.toml', tool())
        self.add('registry/mcp/other/package.toml', tool('other'))
        self.add('install.sh', b'never read')
        self.add('model.gguf', b'never read')
        result, commit = sources.github_manifest(REPO)
        self.assertEqual((result['id'], commit), ('toy', SHA))
        self.assertEqual(self.calls, [API + '/commits/HEAD', COMMIT_URL, TREE_URL + '?recursive=1',
                                      RAW + '/package.toml'])
        self.assertFalse(sources.directory().exists())
        self.assertFalse(list(Path.home().iterdir()))

    def test_tag_and_split_package(self):
        self.responses[API + '/commits/tags%2Fv2.0%2Bcuda'] = SHA.encode()
        package, fetch = engine('2').split(b'[[fetch]]')
        self.add('package.toml', package)
        self.add('install.toml', b'[[fetch]]' + fetch)
        result, commit = sources.github_manifest(REPO, 'v2.0+cuda', package='test-engine')
        self.assertEqual((result['version'], commit), ('2', SHA))
        self.assertEqual(result['fetch'][0]['name'], 'tool.tar.gz')
        self.assertFalse(sources.directory().exists())

    def test_multiple_packages_require_unambiguous_selection(self):
        self.add('install.toml', b'unrelated')
        self.add('registry/engines/test-engine/package.toml', engine('2'))
        self.add('registry/engines/test-engine/versions/1/package.toml', engine('1'))
        result, _ = sources.github_manifest(REPO, SHA)
        self.assertEqual(result['version'], '2')
        self.add('registry/mcp/toy/package.toml', tool())
        self.calls.clear()
        with self.assertRaisesRegex(ShooError, 'test-engine, toy'):
            sources.github_manifest(REPO, SHA)
        self.assertEqual(len(self.calls), 2)
        with self.assertRaisesRegex(ShooError, 'No package named'):
            sources.github_manifest(REPO, SHA, package='unknown')
        result, commit = sources.github_manifest(REPO, SHA.upper(), package='toy')
        self.assertEqual((result['id'], commit), ('toy', SHA))
        self.assertEqual([url for url in self.calls if url.startswith(RAW)], [RAW + '/registry/mcp/toy/package.toml'])

    def test_rejects_bad_inputs_before_contact(self):
        for repo, tag, package in [(REPO, 'v1/../../main', ''), ('org/repo#ref', '', ''), (REPO, 'tag.lock', ''),
                                   (REPO, 'a?token=key', ''), (REPO, 'release%2Fv1', ''),
                                   ('../repo', '', ''), ('github.com/user/repo', SHA, ''),
                                   (REPO, 'v1', '../package'), (REPO, 'v1', None), (REPO, None, '')]:
            with self.subTest(repo=repo, tag=tag, package=package), self.assertRaises(ShooError):
                sources.github_manifest(repo, tag, package=package)
        self.assertFalse(self.calls)

    def test_rejects_commit_and_repository_changes(self):
        self.responses[API + '/commits/HEAD'] = b'abcdef'
        with self.assertRaisesRegex(ShooError, 'full commit SHA'):
            sources.github_manifest(REPO)
        for obj, change in [(self.commit, dict(url=COMMIT_URL.replace('Example', 'Other'))),
                            (self.tree, dict(url=TREE_URL.replace('Example', 'Other'))),
                            (self.tree, dict(truncated=True)), (self.commit, dict(sha=TREE))]:
            with self.subTest(change=change), patch.dict(obj, change), self.assertRaises(ShooError):
                sources.github_manifest(REPO, SHA)
        self.assertFalse(any(url.startswith(RAW) for url in self.calls))

    def test_rejects_untrusted_paths_links_and_blob_mismatches(self):
        self.add('../package.toml', tool())
        with self.assertRaisesRegex(ShooError, 'No package manifests'):
            sources.github_manifest(REPO, SHA)
        entry = self.add('package.toml', tool())
        for change in (dict(mode='120000'), dict(size=0), dict(size=sources.LIMIT + 1), dict(sha=TREE)):
            with self.subTest(change=change), patch.dict(entry, change), self.assertRaises(ShooError):
                sources.github_manifest(REPO, SHA)
        with self.assertRaisesRegex(ShooError, 'No package named'):
            sources.github_manifest(REPO, SHA, package='not-toy')
        self.assertFalse(sources.directory().exists())
