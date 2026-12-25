"""Loopback integration tests. No units, GPU, networks or user files are needed."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from pathlib import Path

import urllib.error
import http.client
import threading
import tempfile
import unittest
import base64
import socket
import json
import os

from shoo import ShooError, bench_load, catalog, gateway, mcp, resources, runtime, transports

PNG = b'\x89PNG\r\n\x1a\nfixture'
URI = 'media://image/' + 'a' * 32
RPC = {'Accept': 'application/json, text/event-stream', 'Content-Type': 'application/json'}
TOKEN = 'gateway-token'
PLUGIN_TOKEN = 'plugin-token'


class Fixture(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def handle_fixture(self):
        body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        self.server.calls.append((self.command, self.path, self.headers, body))
        if self.server.redirect:
            self.send_response(307)
            self.send_header('Location', f'http://127.0.0.1:{self.server.server_port}/wrong')
            self.end_headers()
            return
        if self.server.block:
            self.server.waiting.set()
            if self.connection.recv(1) == b'':
                self.server.disconnected.set()
            return
        if self.path == '/rpc':
            if self.command == 'DELETE':
                self.send_response(204)
                return self.end_headers()
            if self.command == 'GET':
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                return self.wfile.write(b'id: 13\nevent: message\ndata: {"jsonrpc":"2.0","method":"notifications/test"}\n\n')
            request = json.loads(body)
            if 'id' not in request:
                self.send_response(202)
                return self.end_headers()
            data = {'jsonrpc': '2.0', 'id': request['id'], 'result': {'capabilities': {}}}
        elif self.path == '/mcp':
            request = json.loads(body)
            if request['method'] == 'resources/read':
                uri = request['params']['uri']
                offset = int(uri.split('/')[-1])
                chunk = b'' if self.server.corrupted else PNG[offset:offset+5]
                result = {'contents': [{'uri': uri, 'mimeType': 'image/png',
                                        'blob': base64.b64encode(chunk).decode()}]}
            elif request['params']['name'] == 'generate_image':
                result = {'structuredContent': {'uri': URI, 'size': len(PNG), 'chunk_size': 5,
                                                'mime_type': 'image/png', 'filename': 'sample.png', 'seed': 313}}
            else:
                result = {'structuredContent': {'released': True}}
            data = {'jsonrpc': '2.0', 'id': request['id'], 'result': result}
        elif self.path == '/v1/audio/transcriptions':
            data = {'text': 'Test'}
        elif self.path == '/health':
            data = {'status': 'ok', 'loaded': True, 'busy': False}
        elif json.loads(body).get('stream'):
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Set-Cookie', 'secret=private')
            self.end_headers()
            if self.server.vision:
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"42"}}],"usage":{"completion_tokens":1}}\n\n')
            else:
                self.wfile.write(b'data: {"text":"a"}\n\n')
            self.wfile.flush()
            self.server.resume.wait(timeout=2)
            self.wfile.write(b'data: [DONE]\n\n')
            return
        else:
            data = {'model': json.loads(body)['model'], 'choices': []}
        encoded = json.dumps(data).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Mcp-Session-Id', 'abc')
        self.send_header('Set-Cookie', 'secret=private')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Content-Length', str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    do_GET = do_POST = do_DELETE = handle_fixture


def run_server(test, server):
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True)
    thread.start()
    test.addCleanup(thread.join, 2)
    test.addCleanup(server.server_close)
    test.addCleanup(server.shutdown)
    return server


class GatewayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = self.home = Path(tmp.name)
        env = {name: str(home) for name in ('HOME', 'XDG_RUNTIME_DIR', 'XDG_CONFIG_HOME',
                                            'XDG_STATE_HOME', 'XDG_DATA_HOME', 'XDG_CACHE_HOME')}
        self.enterContext(patch.dict(os.environ, env))
        self.enterContext(patch.object(runtime, 'RUNTIME', home))
        self.enterContext(patch.object(gateway, '_cached_devices', return_value=[]))
        self.enterContext(patch.object(runtime, 'model_options', return_value={}))
        self.backend = run_server(self, ThreadingHTTPServer(('127.0.0.1', 0), Fixture))
        self.backend.vision = self.backend.redirect = self.backend.corrupted = self.backend.block = False
        self.backend.waiting = threading.Event()
        self.backend.disconnected = threading.Event()
        self.backend.resume = threading.Event()
        self.calls = self.backend.calls = []
        port = self.backend.server_port
        self.url = f'http://127.0.0.1:{port}'
        self.gateway = run_server(self, gateway.GatewayServer(('127.0.0.1', 0), gateway.GatewayHandler))
        self.token = home / 'key'
        self.plugin = home / 'plugin'
        for path, token in ((self.token, TOKEN), (self.plugin, PLUGIN_TOKEN)):
            path.write_text(token)
            path.chmod(0o600)
        self.cfg = {'gateway': {'port': self.gateway.server_port, 'key_file': str(self.token)}}
        self.enterContext(patch.object(catalog, 'config', return_value=self.cfg))
        self.models = {}
        self.records = []
        services = [('alpha', 'llama.cpp', ['chat']), ('img', 'ImageGen', ['image']),
                    ('ear', 'Whisper', ['speech']), ('eye', 'llama.cpp', ['chat', 'vision'])]
        for name, engine, caps in services:
            label = 'Alias ' + name
            self.models[name] = catalog.Model(name, label, engine, home / name, {'key_file': str(self.plugin)})
            self.records.append({'model': name, 'engine': engine, 'label': label, 'capabilities': caps,
                                 'instance': 'run-' + name, 'gpu': 'gpu-1', 'options': {}, 'port': port,
                                 'endpoint': self.url + '/mcp', 'state': 'active', 'ready': True, 'cgroup': '/fa.ke',
                                 'unit': 'shoo-' + name, 'pid': 30, 'secret': 'private'})
        self.enterContext(patch.object(catalog, 'discover', return_value=self.models))
        self.instances = self.enterContext(patch.object(runtime, 'instances', return_value=self.records))
        self.check_peer = self.enterContext(patch.object(transports, 'check_peer'))
        self.services = {'local': mcp.MCPServer('local', ('fake',), home, endpoint=self.url + '/rpc',
                                               key_file=self.plugin)}
        self.enterContext(patch.object(mcp, 'discover', return_value=self.services))
        self.running = self.enterContext(patch.object(mcp, 'running_group', return_value='/fixture'))

    def request(self, method, path, body=None, headers=None, *, auth=TOKEN, stream=False):
        conn = http.client.HTTPConnection('127.0.0.1', self.gateway.server_port, timeout=4)
        self.addCleanup(conn.close)
        headers = dict(headers or {})
        if auth:
            headers['Authorization'] = f'Bearer {auth}'
        if isinstance(body, dict):
            headers.setdefault('Content-Type', 'application/json')
            body = json.dumps(body).encode()
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        self.addCleanup(response.close)
        return response if stream else (response.status, response.headers, response.read())

    def package_variant(self, artifact, *, name='tiny', context=4096, vision=False, owner=None):
        key = f'pkg/{name}/{artifact}/fixture'
        settings = {'package': {'id': name, 'label': 'Tiny package', 'artifact': artifact}}
        model = self.models[key] = catalog.Model(key, f'Alias {name} {artifact}', 'llama.cpp',
                                                 self.home / key, settings)
        self.records.append(self.records[0] | dict(model=model.id, label=model.label, options={'context': context},
                                                    capabilities=['chat', 'vision'] if vision else ['chat'],
                                                    instance='run-' + artifact, owner=owner))
        return model

    def test_package_alias_and_concrete_ids(self):
        tiny = self.package_variant('q4', vision=True)
        large = self.package_variant('q8', context=8192)
        self.package_variant('private', context=16384, owner='bench-only')
        status, _, data = self.request('GET', '/v1/models')
        self.assertEqual(status, 200)
        items = {m['id']: m for m in json.loads(data)['data']}
        self.assertEqual(set(items) - {'alpha', 'ear', 'eye', 'img'}, {'tiny'})
        summary = items['tiny']
        self.assertEqual(summary['metadata']['display_name'], 'Tiny package')
        self.assertEqual(summary['metadata']['instance'], 'run-q8')
        self.assertEqual(summary['context_length'], 8192)
        self.assertIn('vision', summary['metadata']['capabilities'])
        self.assertIn(tiny.id, summary['metadata']['variants'])
        self.assertNotIn(b'run-private', data)
        self.assertEqual(self.request('GET', '/v1/models/tiny')[0], 200)
        detail = json.loads(self.request('GET', '/v1/models/' + tiny.id)[2])
        self.assertEqual(detail['id'], tiny.id)
        self.assertEqual(detail['metadata']['instance'], 'run-q4')
        route, payload = '/v1/chat/completions', {'model': 'tiny'}
        self.assertEqual(json.loads(self.request('POST', route, payload)[2])['model'], large.label)
        self.assertEqual(json.loads(self.request('POST', route, {'model': tiny.id})[2])['model'], tiny.label)
        for instance, status in (('run-q4', 200), ('run-private', 503), ('run-alpha', 503)):
            result = self.request('POST', route, payload, {'X-Shoo-Instance': instance})
            self.assertEqual(result[0], status)
            if status == 200:
                self.assertEqual(json.loads(result[2])['model'], tiny.label)
        image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,QQ=='}}
        payload['messages'] = [{'role': 'user', 'content': [image]}]
        self.assertEqual(json.loads(self.request('POST', route, payload)[2])['model'], tiny.label)
        self.assertEqual(self.request('POST', route, payload | {'model': large.id})[0], 400)

    def test_package_alias_keeps_local_ids_and_filters_jobs(self):
        shadow = self.package_variant('q4', name='alpha')
        self.package_variant('q8', owner='test-job')
        items = {m['id']: m for m in json.loads(self.request('GET', '/v1/models')[2])['data']}
        self.assertIn(shadow.id, items)
        self.assertEqual(items['alpha']['metadata']['display_name'], self.models['alpha'].label)
        self.assertFalse(items['tiny']['metadata']['running'])
        self.assertNotIn('instance', items['tiny']['metadata'])
        self.assertEqual(self.request('POST', '/completions', {'model': 'tiny'})[0], 503)
        self.assertEqual(self.calls, [])
        self.assertEqual(json.loads(self.request('POST', '/completions', {'model': 'alpha'})[2])['model'],
                         self.models['alpha'].label)
        self.assertEqual(json.loads(self.request('POST', '/completions', {'model': shadow.id})[2])['model'],
                         shadow.label)
        self.assertEqual(self.request('POST', '/completions', {'model': 'alpha'},
                                      {'X-Shoo-Instance': 'run-q4'})[0], 503)

    def test_auth_cors_and_host(self):
        self.assertEqual(self.request('GET', '/v1/models', auth=None)[0], 401)
        self.assertEqual(self.request('GET', '/health', auth='wrong')[0], 401)
        for headers in ({'Origin': 'https://example.com'}, {'Origin': 'null'}, {'Host': 'example.com'}):
            self.assertEqual(self.request('GET', '/health', headers=headers)[0], 403)
        local = 'http://localhost:5670'
        self.cfg['gateway']['allowed_origins'] = [local]
        status, headers, _ = self.request('OPTIONS', '/health', headers={'Origin': local}, auth=None)
        self.assertEqual(status, 204)
        self.assertEqual(headers['Access-Control-Allow-Origin'], local)
        self.assertIn('Mcp-Session-Id', headers['Access-Control-Allow-Headers'])
        self.assertEqual(self.request('POST', '/v1/start', {})[0], 404)
        self.assertEqual(self.request('POST', '/v1/chat/completions/../../start', {})[0], 404)
        self.assertEqual(self.calls, [])
        self.token.chmod(0o644)
        self.assertEqual(self.request('GET', '/health')[0], 502)
        with self.assertRaises(ShooError):
            gateway.serve(host='0.0.0.0')

    def test_legacy_config_and_mcp_key(self):
        self.cfg['gateway'].pop('key_file')
        gateway._provision_token()
        token = transports.read_key(gateway._mcp_key())
        gateway._provision_token()
        self.assertEqual(transports.read_key(gateway._mcp_key()), token)
        self.assertEqual(self.request('GET', '/models', auth=None)[0], 200)
        self.assertEqual(self.request('DELETE', '/mcp/local', auth=None)[0], 401)
        self.assertEqual(self.request('DELETE', '/mcp/local', auth=token)[0], 204)

    def test_lists_and_safe_details(self):
        self.records[1]['owner'] = 'private-benchmark'
        status, _, data = self.request('GET', '/v1/models?capability=chat')
        self.assertEqual(status, 200)
        self.assertEqual([x['id'] for x in json.loads(data)['data']], ['alpha', 'eye'])
        self.assertEqual(self.request('GET', '/models/eye')[0], 200)
        self.assertEqual(self.request('GET', '/models/no')[0], 404)
        data = self.request('GET', '/v1/instances')[2]
        self.assertNotIn(b'private', data)
        self.assertNotIn(b'run-img', data)
        self.instances.assert_called_with(health=True)
        self.assertNotIn(b'pid', data)
        self.assertNotIn(b'fa.ke', data)
        snap = dict(gpus=[{'used': 32, 'processes': ['private']}], ram={'total': 1}, cpu=3.0, errors=['private'])
        with patch.object(resources, 'snapshot', return_value=snap):
            data = self.request('GET', '/v1/resources')[2]
            self.assertNotIn(b'private', data)
            self.assertTrue(json.loads(data)['partial'])
        self.assertEqual(self.request('POST', '/v1/images/generations', {'model': 'img', 'prompt': 'test'})[0], 503)

    def test_runtime_health_uses_unit_and_avoids_redirects(self):
        record = self.records[1]
        runtime.probe(record)
        self.assertTrue(record['loaded'])
        self.assertFalse(record['busy'])
        self.check_peer.assert_called_once_with(record['port'], record['cgroup'])
        self.assertEqual(self.calls[0][2]['Authorization'], 'Bearer ' + PLUGIN_TOKEN)
        self.backend.redirect = True
        with self.assertRaises(urllib.error.HTTPError) as caught:
            runtime.request(record['port'], '/health', key_file=self.plugin, cgroup=record['cgroup'])
        caught.exception.close()
        self.assertEqual([call[1] for call in self.calls], ['/health', '/health'])
        with self.assertRaises(ShooError):
            runtime.request(record['port'], '/health', key_file=self.plugin)

    def test_bench_client_vision_request_via_gateway(self):
        source = self.home / 'fixture.png'
        source.write_bytes(PNG)
        load = bench_load.workload('chat', {'image': str(source), 'expected': '42'})
        self.backend.vision = True
        self.backend.resume.set()
        target = dict(port=self.gateway.server_port, alias='eye', record={'cgroup': '/gateway'},
                      timeout=5, key_file=str(self.token))
        self.assertTrue(bench_load.chat(target, load)['passed'])
        payload = json.loads(self.calls[0][-1])
        self.assertEqual(payload['model'], 'Alias eye')
        url = payload['messages'][0]['content'][1]['image_url']['url']
        self.assertEqual(base64.b64decode(url.split(',')[1]), PNG)
        self.assertNotIn('Authorization', self.calls[0][2])

    def test_sse_alias_and_no_credential_forwarding(self):
        response = self.request('POST', '/v1/chat/completions', {'model': 'alpha', 'stream': True},
                                {'Cookie': 'secret', 'X-Api-Key': 'secret'}, stream=True)
        self.assertEqual(response.status, 200)
        self.assertEqual(response.read1(1024), b'data: {"text":"a"}\n\n')
        self.assertFalse(self.backend.resume.is_set())
        self.backend.resume.set()
        self.assertEqual(response.read(), b'data: [DONE]\n\n')
        self.assertNotIn('Set-Cookie', response.headers)
        self.assertNotIn('Access-Control-Allow-Origin', response.headers)
        method, path, headers, body = self.calls.pop()
        self.assertEqual(path, '/v1/chat/completions')
        self.assertEqual(json.loads(body)['model'], 'Alias alpha')
        for key in ('Authorization', 'Cookie', 'X-Api-Key'):
            self.assertNotIn(key, headers)
        self.check_peer.assert_called_once_with(self.backend.server_port, '/fa.ke')

    def test_vision_auto_and_capability(self):
        image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,QQ=='}}
        payload = {'messages': [{'role': 'user', 'content': [image]}]}
        status, headers, data = self.request('POST', '/chat/completions', payload)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)['model'], 'Alias eye')
        self.assertEqual(self.request('POST', '/chat/completions', payload | {'model': 'alpha'})[0], 400)
        self.assertEqual(self.request('POST', '/completions', {})[0], 400)
        self.assertEqual(self.request('POST', '/completions', {}, {'X-Shoo-Instance': 'run-eye'})[0], 200)
        image['image_url']['url'] = 'https://example.com/picture.png'
        self.assertEqual(self.request('POST', '/chat/completions', payload)[0], 400)
        self.records[0]['state'] = 'activating'
        self.assertEqual(self.request('POST', '/completions', {'model': 'alpha'})[0], 503)
        self.assertEqual(self.request('POST', '/completions', {'model': 'img'})[0], 400)

    def test_transcription_is_binary_safe(self):
        body = (b'--bar\r\nContent-Disposition: form-data; name="model"\r\n\r\nwhisper-1\r\n'
                b'--bar\r\nContent-Disposition: form-data; name="file"; filename="demo.wav"\r\n'
                b'Content-Type: audio/wav\r\n\r\n\xff\x00\x90\r\n--bar--\r\n')
        status, _, data = self.request('POST', '/v1/audio/transcriptions', body,
                                       {'Content-Type': 'multipart/form-data; boundary=bar'})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)['text'], 'Test')
        method, path, headers, received = self.calls[0]
        self.assertEqual(received, body)
        self.assertEqual(headers.get('Authorization'), f'Bearer {PLUGIN_TOKEN}')
        self.assertEqual(self.request('POST', '/audio/transcriptions', [b'\x00', b'\x80'])[0], 200)
        self.assertEqual(self.calls[-1][-1], b'\x00\x80')

    def test_images_and_release_on_failure(self):
        body = {'model': 'img', 'prompt': 'demo', 'size': '512x512', 'seed': 313}
        status, _, data = self.request('POST', '/v1/images/generations', body)
        self.assertEqual(status, 200)
        result = json.loads(data)['data'][0]
        self.assertEqual(base64.b64decode(result['b64_json']), PNG)
        self.assertEqual(result['seed'], 313)
        self.assertEqual(json.loads(self.calls[-1][-1])['params']['name'], 'release_media')
        self.calls.clear()
        for extra in ({'references': ['/tmp/a']}, {'n': 2}, {'size': '20000x20'}, {'response_format': 'url'}):
            self.assertEqual(self.request('POST', '/images/generations', body | extra)[0], 400)
        self.assertEqual(self.calls, [])
        self.backend.corrupted = True
        status, _, data = self.request('POST', '/images/generations', body)
        self.assertEqual(status, 502)
        self.assertNotIn(PLUGIN_TOKEN.encode(), data)
        self.assertEqual(json.loads(self.calls[-1][-1])['params']['name'], 'release_media')

    def test_mcp_streamable_http(self):
        payload = {'jsonrpc': '2.0', 'method': 'initialize', 'id': 42}
        status, headers, data = self.request('POST', '/mcp/local', payload, RPC)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)['id'], 42)
        self.assertEqual(headers['Mcp-Session-Id'], 'abc')
        self.assertNotIn('Set-Cookie', headers)
        headers = RPC | {'Mcp-Session-Id': 'abc', 'Mcp-Protocol-Version': '2025-11-25'}
        note = {'jsonrpc': '2.0', 'method': 'notifications/initialized'}
        self.assertEqual(self.request('POST', '/mcp/local', note, headers)[0], 202)
        cancel = {'jsonrpc': '2.0', 'method': 'notifications/cancelled', 'params': {'requestId': 4}}
        self.assertEqual(self.request('POST', '/mcp/local', cancel, headers)[0], 202)
        status, _, data = self.request('GET', '/mcp/local', headers=headers | {'Last-Event-ID': '12'})
        self.assertEqual(status, 200)
        self.assertIn(b'id: 13', data)
        self.assertEqual(self.calls[-1][2]['Last-Event-ID'], '12')
        self.assertEqual(self.request('DELETE', '/mcp/local', headers=headers)[0], 204)
        for _, path, sent, _ in self.calls:
            self.assertEqual(path, '/rpc')
            self.assertEqual(sent.get('Authorization'), 'Bearer ' + PLUGIN_TOKEN)
        self.assertEqual(self.calls[-1][2]['Mcp-Session-Id'], 'abc')
        self.assertEqual(self.calls[-1][2]['Mcp-Protocol-Version'], '2025-11-25')
        self.assertEqual(self.request('POST', '/mcp/local', {}, RPC)[0], 400)
        self.assertEqual(self.request('POST', '/mcp/local', payload)[0], 406)
        self.assertEqual(self.request('GET', '/mcp/local/foo', headers=RPC)[0], 404)
        self.running.side_effect = ShooError('offline')
        self.assertEqual(self.request('POST', '/mcp/local', payload, RPC)[0], 503)

    def test_imagegen_direct_mcp_is_authenticated_separately(self):
        message = {'jsonrpc': '2.0', 'method': 'tools/call', 'id': 42,
                   'params': {'name': 'release_media', 'arguments': {'uri': URI}}}
        self.assertEqual(self.request('POST', '/mcp/imagegen', message, RPC, auth=None)[0], 401)
        self.assertEqual(self.request('POST', '/mcp/imagegen', message, RPC)[0], 200)
        self.assertEqual(self.calls[0][1], '/mcp')
        self.assertEqual(self.calls[0][2]['Authorization'], 'Bearer ' + PLUGIN_TOKEN)
        self.assertEqual(self.calls[0][3], json.dumps(message).encode())
        self.records[1]['owner'] = 'private'
        self.assertEqual(self.request('POST', '/mcp/imagegen', message, RPC)[0], 503)

    def test_errors_do_not_follow_redirect_or_ignore_wrong_group(self):
        self.backend.redirect = True
        self.assertEqual(self.request('POST', '/completions', {'model': 'alpha'})[0], 502)
        self.assertEqual(self.request('GET', '/mcp/local', headers=RPC)[0], 502)
        self.assertEqual(len(self.calls), 2)
        self.check_peer.side_effect = ShooError('wrong-unit')
        self.assertEqual(self.request('POST', '/audio/transcriptions', b'abc')[0], 502)
        self.assertEqual(len(self.calls), 2)

    def test_disconnect_interrupts_waiting_backend(self):
        self.backend.block = True
        body = b'{"model":"alpha"}'
        with socket.create_connection(self.gateway.server_address, timeout=2) as client:
            client.sendall((f'POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{self.gateway.server_port}\r\n'
                            f'Authorization: Bearer {TOKEN}\r\nContent-Length: {len(body)}\r\n\r\n').encode() + body)
            self.assertTrue(self.backend.waiting.wait(timeout=2))
        self.assertTrue(self.backend.disconnected.wait(timeout=2))

    def test_bad_framing_and_limits(self):
        self.assertEqual(self.request('POST', '/completions', b'', {'Content-Length': '-1'})[0], 400)
        self.assertEqual(self.request('POST', '/completions', b'', {'Content-Length': '999999999'})[0], 413)
        self.assertEqual(self.request('POST', '/completions', b'', {'Content-Length': '0',
                                                                     'Transfer-Encoding': 'chunked'})[0], 400)
        self.assertEqual(self.calls, [])
