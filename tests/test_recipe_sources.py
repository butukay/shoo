"""Public recipe metadata tests. All HTTPS responses are local byte fixtures."""

from unittest.mock import patch, MagicMock
from pathlib import Path
from io import BytesIO

import tempfile
import unittest
import hashlib
import tomllib
import socket
import json
import time
import ssl
import os

from shoo import ShooError, recipe_sources as sources

TEXT = b'name = "Example"\nweights = "shoo/qwen-05b"\n'
SHA = hashlib.sha256(TEXT).hexdigest()
COMMIT = 'f' * 40
PUBLIC = (socket.AF_INET, socket.SOCK_STREAM, 6, '', ('1.1.1.1', 443))
BASE = 'https://recipes.example.org/examples'
INDEX = BASE + '/recipes.toml'
FILE = BASE + '/chat.toml'
GIT = 'https://api.github.com/repos/example/chat/commits/'
RAW = f'https://raw.githubusercontent.com/example/chat/{COMMIT}'


def listing(path='chat.toml', sha=SHA, key='chat'):
    return f'schema=1\n[[recipes]]\nid="{key}"\npath="{path}"\nsha256="{sha}"\n'.encode()


class RecipeSourceTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, XDG_DATA_HOME=str(self.home), HOME=str(self.home),
                                     HTTPS_PROXY='https://' + 'private:secret@localhost', GITHUB_TOKEN='sensitive',
                                     SSLKEYLOGFILE=str(self.home / 'tls.log'), SSL_CERT_FILE=str(self.home / '.env')))
        self.addresses = self.enterContext(patch.object(socket, 'getaddrinfo', return_value=[PUBLIC]))
        self.sock = self.enterContext(patch.object(socket, 'socket'))
        self.tls = self.enterContext(patch.object(ssl.SSLContext, 'wrap_socket', autospec=True))
        self.wire = self.tls.return_value
        self.reply()

    def reply(self, body=TEXT, status=200, headers=None):
        headers = headers if headers is not None else f'Content-Length: {len(body)}'
        message = f'HTTP/1.1 {status} Status\r\n{headers}\r\n\r\n'.encode() + body
        self.wire.makefile.side_effect = lambda *a, **k: BytesIO(message)

    def test_https_pins_socket_keeps_sni_and_ignores_environment(self):
        self.assertEqual(sources.fetch(FILE, sha256=SHA), dict(source=FILE, sha256=SHA, data=TEXT))
        self.addresses.assert_called_once_with('recipes.example.org.', 443, type=socket.SOCK_STREAM)
        self.sock.return_value.connect.assert_called_once_with(PUBLIC[-1])
        self.assertEqual(self.tls.call_args.kwargs['server_hostname'], 'recipes.example.org')
        context = self.tls.call_args.args[0]
        self.assertTrue(context.check_hostname)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        request = self.wire.sendall.call_args.args[0]
        self.assertIn(b'GET /examples/chat.toml HTTP/1.1', request)
        self.assertIn(b'Host: recipes.example.org', request)
        for word in (b'sensitive', b'secret', b'Authorization:', b'Cookie:', b'Proxy-', b'Referer:'):
            self.assertNotIn(word, request)
        self.assertFalse(list(self.home.iterdir()))

    def test_no_direct_or_ambiguous_network_targets(self):
        for ref in ('http://a.example/one.toml', 'https://127.0.0.1/a.toml', 'https://[::1]/a.toml',
                    'https://[::1/a.toml', 'https://a.internal/a.toml', 'https://a.local/a.toml',
                    'https://a.example:8080/a.toml', 'https://a.example@evil.example/a.toml',
                    'https://a.example/../a.toml', 'https://a.example/a.toml?token=hidden',
                    'https://a.example/%2e%2e/a.toml', 'https://a.example/a.toml#private',
                    'https://a.example/a.toml\r\nCookie: abc', 'https://a.example/.env',
                    'github/owner/repo@../file.toml', 'github/name/private@bad.lock',
                    'github/owner/repo/../../file.toml', 'github/owner/repo/run.sh',
                    'https://github.com/owner/repo/issues/one.toml', None):
            with self.subTest(ref=ref), self.assertRaises(ShooError):
                sources.fetch(ref)
        for digest in (None, 'f' * 32, 'g' * 64, 'A' * 64):
            with self.subTest(digest=digest), self.assertRaises(ShooError):
                sources.fetch(FILE, sha256=digest)
        self.addresses.assert_not_called()

    def test_dns_blocks_mixed_private_and_special_addresses_before_connect(self):
        for address in ('0.0.0.0', '127.0.0.1', '192.168.3.8', '10.20.30.40', '172.16.0.1', '169.254.169.254',
                        '100.100.100.200', '239.0.0.1', '::1', 'fd00::1', 'fe80::1', '::ffff:7f00:1',
                        'ff02::1', '64:ff9b::7f00:1', '2002:7f00:1::1'):
            family = socket.AF_INET6 if ':' in address else socket.AF_INET
            self.addresses.return_value = [PUBLIC, (family, socket.SOCK_STREAM, 6, '', (address, 443))]
            with self.subTest(address=address), self.assertRaisesRegex(ShooError, 'non-public'):
                sources.fetch(FILE)
        self.sock.assert_not_called()

    def test_reject_redirect_truncation_compression_oversize_and_invalid_toml(self):
        for status, headers, body in [(302, 'Location: https://elsewhere.example/next.toml', b''),
                                      (206, None, TEXT), (200, 'Content-Length: 10000', TEXT),
                                      (200, 'Content-Length: 11\r\nContent-Length: 22', TEXT),
                                      (200, 'Content-Encoding: gzip', TEXT), (200, 'Content-Range: bytes 0-5/*', TEXT),
                                      (200, '', TEXT + b' ' * sources.MAX_FILE),
                                      (200, None, b'<html>'), (200, None, b'\xff'), (200, None, b'')]:
            self.reply(body, status, headers)
            self.addresses.reset_mock()
            with self.subTest(status=status, headers=headers), self.assertRaises(ShooError):
                sources.fetch(FILE)
            self.addresses.assert_called_once()
        with self.assertRaisesRegex(ShooError, 'timed out'):
            sources._get(FILE, 5, time.monotonic() - 1)
        self.reply()
        with self.assertRaisesRegex(ShooError, 'SHA-256 mismatch'):
            sources.fetch(FILE, sha256='0' * 64)

    def test_github_commit_default_blob_short_and_raw(self):
        for ref, revision, path in [('github/example/chat', 'HEAD', 'recipe.toml'),
                                    ('https://github.com/example/chat/', 'HEAD', 'recipe.toml'),
                                    ('https://github.com/example/chat.git', 'HEAD', 'recipe.toml'),
                                    ('github/example/chat@v1.0/models/chat.toml', 'v1.0', 'models/chat.toml'),
                                    ('https://github.com/example/chat/blob/main/p.toml', 'main', 'p.toml'),
                                    (f'github/example/chat@{COMMIT}', '', 'recipe.toml'),
                                    (f'{RAW}/q.toml', '', 'q.toml')]:
            calls = []

            def response(url, limit, deadline, accept=''):
                calls.append(url)
                if url.startswith(GIT):
                    self.assertEqual(accept, 'application/vnd.github.sha')
                    return COMMIT.encode()
                return TEXT

            with self.subTest(ref=ref), patch.object(sources, '_get', side_effect=response):
                item = sources.fetch(ref)
                self.assertEqual(item['source'], f'github/example/chat@{COMMIT}/{path}')
                self.assertEqual(calls, ([GIT + revision] if revision else []) + [RAW + '/' + path])
        with patch.object(sources, '_get', return_value=b'only-a-tag'), self.assertRaises(ShooError):
            sources.fetch('github/example/chat')
        self.assertFalse(list(self.home.iterdir()))

    def test_refresh_pins_entire_tree_then_reads_offline(self):
        files = {GIT + 'HEAD': COMMIT.encode(), RAW + '/recipes.toml': listing(), RAW + '/chat.toml': TEXT}
        with patch.object(sources, '_get', side_effect=lambda url, *args: files[url]) as http:
            check = MagicMock()
            rows = sources.refresh('github/example/chat', validate=check,
                                   sha256=hashlib.sha256(listing()).hexdigest())
            check.assert_called_once_with(TEXT)
            self.assertEqual([call.args[0] for call in http.call_args_list], list(files))
        self.assertEqual(rows, [dict(source=f'github/example/chat@{COMMIT}/chat.toml',
                                     id='chat', data=TEXT, sha256=SHA)])
        self.assertEqual(sources.cached(), rows)
        self.addresses.assert_not_called()
        path = sources._cache() / 'catalog.json'
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        saved = json.loads(path.read_bytes())
        saved['files']['chat'] += ' # changed'
        path.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ShooError, 'mismatch'):
            sources.cached()

    def test_bad_refresh_cannot_replace_previous_catalog(self):
        with patch.object(sources, '_get', side_effect=[listing(), TEXT]):
            previous = sources.refresh(INDEX)
        for bad in (listing('../a.toml'), listing('https://elsewhere.example/a.toml'),
                    listing('dir%2Fchat.toml'), listing(sha=''), listing(key='..'), listing().replace(b'id="chat"', b''),
                    listing() + listing().split(b'\n', 1)[1], b'schema = true'):
            with self.subTest(bad=bad), patch.object(sources, '_get', return_value=bad) as get:
                with self.assertRaises(ShooError):
                    sources.refresh(INDEX)
                get.assert_called_once()
        for responses in ([listing(), TEXT + b' '], [listing(), ShooError('offline')]):
            with patch.object(sources, '_get', side_effect=responses), self.assertRaises(ShooError):
                sources.refresh(INDEX)
        validator = MagicMock(side_effect=ShooError('illegal recipe'))
        with patch.object(sources, '_get', side_effect=[listing(), TEXT]), self.assertRaises(ShooError):
            sources.refresh(INDEX, validate=validator)
        self.assertEqual(previous, sources.cached())

    def test_intervening_writer_wins(self):
        def replace(data):
            with patch.object(sources, '_get', side_effect=[listing(key='other'), TEXT]):
                sources.refresh(INDEX)
        with patch.object(sources, '_get', side_effect=[listing(), TEXT]), self.assertRaisesRegex(ShooError, 'changed'):
            sources.refresh(INDEX, validate=replace)
        self.assertEqual(sources.cached()[0]['id'], 'other')

    def test_private_storage_and_symlinks(self):
        self.assertEqual(sources.cached(), [])
        root = sources._cache()
        root.mkdir(parents=True, mode=0o700)
        path = root / 'catalog.json'
        path.symlink_to(self.home / 'config.toml')
        with self.assertRaises(ShooError):
            sources.cached()
        with self.assertRaises(ShooError):
            sources.refresh(INDEX)
        path.unlink()
        root.chmod(0o755)
        with self.assertRaises(ShooError):
            sources.refresh(INDEX)
        self.addresses.assert_not_called()

    def test_index_only_enumerates_registry_recipes(self):
        self.assertFalse(sources.is_remote('recipe.toml'))
        root = self.home / 'registry/recipes'
        root.mkdir(parents=True)
        (self.home / 'config.toml').write_text('private = true')
        (root / 'example.toml').write_bytes(TEXT)
        self.assertEqual(tomllib.loads(sources.index(self.home)), {
            'schema': 1, 'recipes': [dict(id='example', path='registry/recipes/example.toml', sha256=SHA)]})
        (root / 'two.toml').symlink_to(self.home / 'config.toml')
        with self.assertRaises(ShooError):
            sources.index(self.home)
        self.addresses.assert_not_called()
