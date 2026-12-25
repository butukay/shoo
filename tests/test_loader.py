"""Fake image loader in a real user namespace with no GPU devices."""

from unittest.mock import patch
from pathlib import Path

import subprocess
import tempfile
import unittest
import socket
import time
import os

from shoo import ShooError, registry_sandbox, isolation, catalog, runtime, gpu

FAKE = """
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import runpy, os, sys
assert 'PRIVATE_DATA' not in os.environ
assert not any(Path('/dev').glob('nvidia*'))
assert not Path('/app/plugins/imagegen-mcp/.env').exists()
assert len(Path(os.environ['YUKI_API_KEY_FILE']).read_text()) == 64
path = next(Path('/weights').rglob('loader.py'))
assert runpy.run_path(str(path))['message'] == 'fixture'
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"loaded":false,"busy":false}')
port = int(sys.argv[sys.argv.index('--port') + 1])
with HTTPServer(('127.0.0.1', port), Handler) as server:
    server.timeout = 5
    server.handle_request()
"""


class ImageLoader(unittest.TestCase):
    def test_isolated_fake_loader(self):
        try:
            registry_sandbox.probe()
        except ShooError as exc:
            self.skipTest(str(exc))
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        plugin = base / 'plugins/imagegen-mcp'
        for name in ('imagegen_mcp', '.venv/bin', '../common'):
            (plugin / name).mkdir(parents=True)
        (plugin / 'models.json').write_text('{}')
        (plugin / '.venv/bin/python').symlink_to('/usr/bin/python3')
        (plugin / '.env').write_text('PRIVATE_DATA=private')
        (plugin / 'imagegen_mcp/__main__.py').write_text(FAKE)
        source = base / 'repo/snapshots' / ('a' * 40)
        blob = base / 'repo/blobs/code'
        blob.parent.mkdir(parents=True)
        blob.write_text('message="fixture"')
        source.mkdir(parents=True)
        (source / 'loader.py').symlink_to(blob)
        model = catalog.Model('image/test', 'fixture', 'ImageGen', source, {'root': str(plugin)},
                              preset={'custom_pipeline': 'loader', 'repo': 'dummy/model'})
        key = base / 'token'
        device = gpu.cpu()
        isolation.create_key(key)
        digest = isolation.fingerprint(model, device)
        with socket.create_server(('127.0.0.1', 0)) as available:
            port = available.getsockname()[1]
        with patch.dict(os.environ, {'PRIVATE_DATA': 'hidden'}):
            args, env, cwd = isolation.image_plan(model, device, port, {}, key, expected=digest)
        with subprocess.Popen(args, env=env, cwd=cwd, stderr=subprocess.PIPE) as proc:
            try:
                for _ in range(80):
                    try:
                        result = runtime.request(port, '/health', timeout=1)
                        self.assertIn(b'"loaded":false', result)
                        break
                    except OSError:
                        if proc.poll() is not None:
                            self.fail(proc.stderr.read().decode())
                        time.sleep(.05)
                else:
                    self.fail('fake loader did not start')
                self.assertEqual(proc.wait(timeout=3), 0, proc.stderr.read().decode())
            finally:
                if proc.poll() is None:
                    proc.kill()
        blob.write_text('message="changed"')
        with self.assertRaisesRegex(ShooError, 'changed'):
            isolation.image_plan(model, device, port, {}, key, expected=digest)
