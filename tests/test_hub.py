"""Model metadata fixtures. No HTTP, package download or model process is allowed."""

from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest
import hashlib
import json
import io

from shoo import ShooError, registry_store, packages, registry, hub

REPO = 'Owner/Example-GGUF'
COMMIT = 'f' * 40
ENGINE = {'llama-cpu': 'b13708'}


def lfs(name):
    return dict(rfilename=name, size=9216, lfs=dict(sha256='a' * 64, size=9216))


def blob(name, body):
    oid = hashlib.sha1(b'blob %d\0' % len(body) + body, usedforsecurity=False).hexdigest()
    return dict(rfilename=name, size=len(body), blobId=oid)


def info(*files, **extras):
    return json.dumps(dict(id=REPO, sha=COMMIT, siblings=files) | extras).encode()


class HubTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(registry_store, 'DATA', self.home / 'packages'))
        self.enterContext(patch('shoo.sources.entries', return_value=[]))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No real commands')))
        self.enterContext(patch('socket.socket.connect', side_effect=AssertionError('Offline only')))
        self.enterContext(patch.object(registry_store, '_download', side_effect=AssertionError('No downloads')))
        self.get = hub._get
        self.fetch = self.enterContext(patch.object(hub, '_get'))

    def test_multi_quant_split_projector_and_default_builds(self):
        files = [lfs('Model-Q4_K_M-00002-of-00002.gguf'), lfs('Model-Q4_K_M-00001-of-00002.gguf'),
                 lfs('Model-Q8_0.gguf'), lfs('mmproj-F16.gguf'), dict(rfilename='modeling.py'),
                 dict(rfilename='config.json'), dict(rfilename='README.md')]
        self.fetch.return_value = info(*files)
        result = hub.manifest(REPO, 'feature/tag')
        self.assertEqual(self.fetch.call_args.args[0], '/api/models/Owner/Example-GGUF/revision/feature%2Ftag?blobs=true')
        self.assertEqual(self.fetch.call_count, 1)
        self.assertEqual(result['id'], hub.package_id(REPO))
        self.assertEqual(result['revision'], COMMIT)
        self.assertTrue(result['version'].startswith(COMMIT))
        self.assertEqual([a['id'] for a in result['artifacts']], ['q4_k_m', 'q8_0'])
        a, b = result['artifacts']
        self.assertEqual(a['files'], [files[i]['rfilename'] for i in (1, 0, 3)])
        self.assertEqual(b['projector'], 'mmproj-F16.gguf')
        self.assertEqual(set(a['engines']), {'llama-cpu', 'llama-cuda'})
        self.assertEqual(len(result['fetch']), 4)
        self.assertNotIn('profiles', result)
        for step in result['fetch']:
            self.assertEqual(step['url'], f'https://huggingface.co/{REPO}/resolve/{COMMIT}/{step["name"]}')
            self.assertEqual((step['size'], step['sha256']), (9216, 'a' * 64))
        recipes = registry.load()
        recipes.add(result)
        registry.check_graph(recipes)
        with patch.object(registry, 'load', return_value=recipes):
            plan = packages.plan(result['id'], artifact='q4_k_m', engine='llama-cpu')
        self.assertEqual([s['name'] for s in plan['sources'][-3:]], a['files'])
        self.assertFalse(registry_store.DATA.exists())
        self.fetch.return_value = info(*reversed(files))
        self.assertEqual(hub.manifest(REPO), result)
        self.assertNotEqual(hub.manifest(REPO, engines=ENGINE)['version'], result['version'])

    def test_explicit_revision_and_duplicate_quant_variants(self):
        self.fetch.return_value = info(lfs('First.Q4_K_M.gguf'), lfs('Second-Q4_K_M.gguf'))
        result = hub.manifest(REPO, COMMIT, engines=ENGINE)
        self.assertEqual(len({a['id'] for a in result['artifacts']}), 2)
        for variant in result['artifacts']:
            self.assertEqual(variant['quant'], 'Q4_K_M')
            self.assertEqual(variant['engines'], ENGINE)
        self.assertNotEqual(hub.package_id('Foo/Bar.Baz'), hub.package_id('Foo/Bar-Baz'))
        with self.assertRaisesRegex(ShooError, 'different commit'):
            hub.manifest(REPO, '0' * 40)

    def test_nested_shards_keep_their_full_upstream_path(self):
        paths = ['Q6_K/Model-Q6_K-00001-of-00002.gguf', 'Q6_K/Model-Q6_K-00002-of-00002.gguf']
        self.fetch.return_value = info(*map(lfs, paths))
        result = hub.manifest(REPO, engines=ENGINE)
        self.assertEqual(result['artifacts'][0]['files'], [p.split('/')[-1] for p in paths])
        self.assertEqual(result['fetch'][0]['url'], f'https://huggingface.co/{REPO}/resolve/{COMMIT}/{paths[0]}')

    def test_two_matching_vision_projectors_stay_with_their_own_models(self):
        names = ['Model.Q4_K_M.gguf', 'Model.Q8_0.gguf']
        self.fetch.return_value = info(*(lfs(name) for name in names + ['mmproj-' + name for name in names]))
        result = hub.manifest(REPO, engines=ENGINE)
        for variant in result['artifacts']:
            self.assertEqual(variant['projector'], 'mmproj-' + variant['files'][0])

    def test_revision_and_repository_validation_precedes_network(self):
        for repo, ref in [('https://other.invalid/example', ''), ('owner/repo?key', ''), ('owner/repo/x', ''),
                          ('../repo', ''), ('a/%2F', ''), ('owner/..', ''), (REPO, 'x?tag'), (REPO, 'x#y'),
                          (REPO, '../user'), (REPO, 'a//b'), (REPO, 'main%2Ferror'), (REPO, 'main\r\nX: bad')]:
            with self.subTest(repo=repo, ref=ref), self.assertRaises(ShooError):
                hub.manifest(repo, ref)
        self.fetch.assert_not_called()

    def test_untrusted_files_or_invalid_metadata_are_rejected(self):
        weight = lfs('safe.gguf')
        data = [info(weight, gated='auto'), info(weight, private=True), info(weight, id='other/repo'),
                info(weight, sha='short'), info(weight, weight), info(weight | dict(size=True)),
                info(weight | dict(lfs=None, blobId='1' * 40)), info(weight | dict(lfs={'sha256': 'x'})),
                info(weight | dict(size=1)), info(dict(rfilename='only.safetensors')), info(None),
                info(lfs('mmproj-F16.gguf')), info(lfs('A-00001-of-00002.gguf')), b'malformed',
                info(weight, lfs('mmproj-a.gguf'), lfs('mmproj-b.gguf')),
                info(lfs('a/file.gguf'), lfs('b/file.gguf')),
                info(lfs('a/file-00001-of-00002.gguf'), lfs('b/file-00002-of-00002.gguf')),
                *[info(lfs(name)) for name in ('../escape.gguf', '/a.gguf', 'f//a.gguf', 'a?b.gguf',
                                             'unsafe%2fother.gguf', 'url#fragment.gguf')]]
        for response in data:
            self.fetch.return_value = response
            before = self.fetch.call_count
            with self.subTest(response=response), self.assertRaises(ShooError):
                hub.manifest(REPO, engines=ENGINE)
            self.assertEqual(self.fetch.call_count, before + 1)

    def test_whisper_only_fetches_fixed_metadata_and_checks_object_id(self):
        weight = lfs('model.bin')
        parts = {'config.json': b'{}', 'tokenizer.json': b'{"a":1}', 'vocabulary.txt': b'a\nb\n'}
        metadata = info(weight, *(blob(k, v) for k, v in parts.items()), dict(rfilename='run.py'),
                        pipeline_tag='automatic-speech-recognition', library_name='ctranslate2', tags=['whisper'])
        self.fetch.side_effect = [metadata, *parts.values()]
        result = hub.manifest(REPO)
        self.assertEqual(result['artifacts'][0]['engines'], {registry.WHISPER: 'local'})
        self.assertEqual(set(result['artifacts'][0]['files']), registry.WHISPER_FILES)
        self.assertEqual([call.args[0] for call in self.fetch.call_args_list[1:]],
                         [f'/{REPO}/raw/{COMMIT}/{name}' for name in parts])
        self.assertEqual(result['fetch'][0]['sha256'], hashlib.sha256(b'{}').hexdigest())
        self.fetch.side_effect = [metadata, b'[]']
        with self.assertRaisesRegex(ShooError, 'mismatch'):
            hub.manifest(REPO)

    def test_metadata_transport_is_bounded_and_anonymous(self):
        with patch.object(hub.urllib.request, 'build_opener') as build:
            response = io.BytesIO(info(lfs('model.gguf')))
            response.status = 200
            build.return_value.open.return_value = response
            with patch.object(hub, '_get', self.get):
                hub.manifest(REPO, engines=ENGINE)
            request = build.return_value.open.call_args.args[0]
            self.assertEqual(request.full_url, f'https://huggingface.co/api/models/{REPO}?blobs=true')
            self.assertEqual(build.call_args.args[0].proxies, {})
            self.assertFalse(request.has_header('Authorization'))
            with self.assertRaises(ShooError):
                build.call_args.args[1].redirect_request('https://other.invalid')
            response = io.BytesIO(b'1234')
            response.status = 200
            build.return_value.open.return_value = response
            with self.assertRaisesRegex(ShooError, 'size limit'):
                self.get('/api/models/Owner/Example-GGUF', 3, float('inf'))
