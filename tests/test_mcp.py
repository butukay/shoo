"""Local stdio fixtures with a fake service manager and a private runtime directory."""

from types import SimpleNamespace
from unittest.mock import patch
from hashlib import sha256
from pathlib import Path

import http.client
import subprocess
import threading
import tempfile
import unittest
import socket
import time
import json
import sys
import os

from shoo import ShooError, catalog, gateway, mcp, packages, runtime, transports

SERVER = """
import sys, json, os

for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get('method')
    if 'id' not in msg or method == 'block':
        continue
    if method == 'initialize':
        body = {'protocolVersion': '2025-11-25', 'capabilities': {}}
    elif method == 'tools/list':
        print(json.dumps({'jsonrpc':'2.0', 'method':'notifications/tools/list_changed'}), flush=True)
        body = {'tools': [], 'env': os.environ.get('SHOO_FIXTURE'), 'leak': 'SHOO_FAKE_SECRET' in os.environ}
    else:
        body = {}
    print(json.dumps({'jsonrpc':'2.0', 'id': msg['id'], 'result':body}), flush=True)
"""
RPC = {'Accept': 'application/json, text/event-stream', 'Content-Type': 'application/json'}
INIT = {'jsonrpc': '2.0', 'method': 'initialize', 'params': {'protocolVersion': '2025-11-25'}, 'id': 42}


class MCPTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = self.home = Path(tmp.name)
        env = {name: str(home) for name in ('HOME', 'XDG_RUNTIME_DIR', 'XDG_CONFIG_HOME',
                                            'XDG_STATE_HOME', 'XDG_DATA_HOME', 'XDG_CACHE_HOME')}
        self.enterContext(patch.dict(os.environ, env | {'SHOO_FAKE_SECRET': 'private'}))
        self.enterContext(patch.object(runtime, 'RUNTIME', home))
        self.config = home / 'shoo/config.toml'
        self.config.parent.mkdir(mode=0o700)
        self.config.write_text('')
        self.enterContext(patch.object(catalog, 'CONFIG', self.config))
        self.managed = self.enterContext(patch.object(packages, 'servers', return_value={}))
        self.service = mcp.MCPServer('demo', (sys.executable, '-I', '-c', SERVER), home, transport='stdio',
                                     autostart=False)
        self.managed.return_value = {'demo': self.service}

    def run_server(self, server):
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .02}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def send(self, body=None, headers=None, method='POST', stream=False):
        conn = http.client.HTTPConnection('127.0.0.1', self.gateway.server_port, timeout=4)
        self.addCleanup(conn.close)
        headers = RPC | (headers or {}) | {'Authorization': 'Bearer ' + self.token}
        conn.request(method, '/mcp/demo', body=json.dumps(body).encode() if body else None, headers=headers)
        response = conn.getresponse()
        self.addCleanup(response.close)
        return response if stream else (response.status, response.headers, response.read())

    def start_fixture(self):
        self.enterContext(patch.object(mcp, 'running_group', return_value='/fixture'))
        self.bridge = self.run_server(transports.StdioServer(self.service.socket, self.service))
        self.gateway = self.run_server(gateway.GatewayServer(('127.0.0.1', 0), gateway.GatewayHandler))
        gateway._provision_token()
        self.token = transports.read_key(gateway._mcp_key())

    def test_stdio_lifecycle_via_gateway(self):
        self.start_fixture()
        self.assertTrue(mcp.check_health(self.service))
        self.assertFalse(self.bridge.sessions)
        status, response, data = self.send(INIT)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)['result']['protocolVersion'], '2025-11-25')
        headers = {'Mcp-Session-Id': response['Mcp-Session-Id'], 'Mcp-Protocol-Version': '2025-11-25'}
        note = {'jsonrpc': '2.0', 'method': 'notifications/initialized'}
        self.assertEqual(self.send(note)[0], 400)
        self.assertEqual(self.send(note, headers | {'Mcp-Protocol-Version': 'wrong'})[0], 400)
        self.assertEqual(self.send(note, headers)[0], 202)
        self.assertEqual(self.send(note, {'Mcp-Session-Id': 'missing'})[0], 404)
        status, _, data = self.send({'jsonrpc': '2.0', 'method': 'tools/list', 'id': 7}, headers)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data), {'jsonrpc': '2.0', 'id': 7, 'result': {'tools': [], 'env': None, 'leak': False}})
        stream = self.send(None, headers, 'GET', stream=True)
        self.assertEqual(stream.status, 200)
        self.assertIn(b'notifications/tools/list_changed', stream.read1(1024))
        stream.close()
        self.assertEqual(self.send(None, headers, 'DELETE')[0], 204)
        self.assertEqual(self.send(note, headers)[0], 404)
        self.assertFalse(self.bridge.sessions)

    def test_sessions_and_cancellation(self):
        self.start_fixture()
        first = self.send(INIT)[1]['Mcp-Session-Id']
        second = self.send(INIT)[1]['Mcp-Session-Id']
        self.assertNotEqual(first, second)
        request = {'jsonrpc': '2.0', 'method': 'block', 'id': 7}
        started = threading.Event()
        session = self.bridge.sessions[first]
        send = session.send

        def observe(message):
            send(message)
            started.set()

        session.send = observe
        headers = {'Mcp-Session-Id': first}
        result = []
        background = threading.Thread(target=lambda: result.append(self.send(request, headers)[0]), daemon=True)
        background.start()
        self.assertTrue(started.wait(timeout=2))
        self.assertEqual(self.send(request | {'method': 'ping'}, {'Mcp-Session-Id': second})[0], 200)
        self.assertEqual(self.send(request, headers)[0], 409)
        note = {'jsonrpc': '2.0', 'method': 'notifications/cancelled', 'params': {'requestId': 7}}
        self.assertEqual(self.send(note, headers)[0], 202)
        background.join(2)
        self.assertEqual(result, [503])
        self.assertEqual(self.send(None, headers, 'DELETE')[0], 204)
        self.assertIn(second, self.bridge.sessions)

    def test_no_external_endpoints(self):
        for url in ('https://127.0.0.1:8000/', 'http://example.org:9000/', 'http://127.0.0.1@evil:84',
                    'http://localhost:3000?token=q', 'http://0.0.0.0:9000', 'http://localhost:70000/',
                    'http://127.0.0.1:8000/ x', 'http://127.0.0.1:8000/path#abc'):
            with self.subTest(url=url), self.assertRaises(ShooError):
                transports.local_endpoint(url)
        self.assertEqual(transports.local_endpoint('http://localhost:1234/mcp'), (1234, '/mcp'))
        with self.assertRaises(ShooError):
            mcp.MCPServer('wrong', ('dummy', '--host', '0.0.0.0'), self.home)
        with self.assertRaises(ShooError):
            mcp.MCPServer('wrong', ('dummy',), self.home, env={'MCP_HOST': '0.0.0.0'})
        with self.assertRaises(ShooError):
            mcp.MCPServer('wrong', ('dummy',), self.home, transport='stdio', endpoint='http://127.0.0.1:3214/mcp')
        with self.assertRaises(ShooError):
            mcp.MCPServer('wrong', ('dummy',), self.home, endpoint='http://127.0.0.1:3214/mcp',
                          health='http://127.0.0.1:1234/health', key_file=self.home / 'token')

    def test_old_configuration_cannot_add_routes_or_shadow_managed_servers(self):
        registry = self.home / 'registry.json'
        registry.write_text(json.dumps({'servers': {'fixture': {'module': 'fake', 'port': 8888}}}))
        self.config.write_text(f'[mcp]\nregistries = ["{registry}"]\n[mcp.servers.demo]\n'
                               'command = ["fixture"]\nendpoint = "http://127.0.0.1:5555/mcp"\n')
        with patch.object(runtime, 'command') as run:
            discovered = mcp.discover()
            self.assertEqual(list(discovered), ['demo'])
            self.assertEqual(discovered['demo'].command, self.service.command)
            self.assertTrue(discovered['demo'].managed)
            self.assertEqual(discovered['demo'].transport, 'stdio')
            self.assertIsNone(discovered['demo'].port)
            registry.write_text('broken')
            self.assertEqual(discovered, mcp.discover())
            run.assert_not_called()

    def test_mcp_unit_does_not_eagerly_execute_package(self):
        with patch.object(runtime, 'command') as run, patch.object(mcp, '_unit_states', return_value={}), \
                patch.object(mcp, 'status_records', return_value={'demo': {}}):
            self.assertEqual(mcp.start_all(autostart_only=True), [])
            run.assert_not_called()
            mcp.start('demo', wait_seconds=0)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[-4:], [sys.executable, '-m', 'shoo.transports', 'demo'])
        self.assertNotIn(SERVER, cmd)
        self.assertIn(str(runtime.BIN.parents[1]), cmd)
        for setting in ('TasksMax=256', 'MemoryMax=25%', 'LimitCORE=0', 'NoNewPrivileges=yes'):
            self.assertIn('--property=' + setting, cmd)

    def test_cgroup_socket_matching(self):
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            listener.listen()
            port = listener.getsockname()[1]
            with self.assertRaises(ShooError):
                transports.check_peer(port, '/no-such-unit')
            cgroup = Path('/proc/self/cgroup').read_text().strip().removeprefix('0::')
            if cgroup != '/' and (Path('/sys/fs/cgroup') / cgroup.lstrip('/') / 'cgroup.procs').exists():
                transports.check_peer(port, cgroup)

    def test_gateway_cli_with_private_stdio_adapter(self):
        env = {name: str(self.home) for name in ('HOME', 'XDG_RUNTIME_DIR', 'XDG_CONFIG_HOME',
                                                 'XDG_STATE_HOME', 'XDG_DATA_HOME', 'XDG_CACHE_HOME', 'PATH')}
        env.update(LANG='C.UTF-8', PYTHONDONTWRITEBYTECODE='1', DBUS_SESSION_BUS_ADDRESS='unix:path=/nonexistent')
        recipe = self.config.parent / 'recipes/demo.toml'
        recipe.parent.mkdir(mode=0o700)
        script = self.home / 'fixture.py'
        script.write_text(SERVER)
        recipe.write_text('kind = "service"\ntransport = "stdio"\nautostart = false\n'
                          f'command = ["{sys.executable}", "-I", "{script}"]\n'
                          'env = { SHOO_FIXTURE = "fixture-only" }\n')
        recipe.chmod(0o600)
        systemctl = self.home / 'systemctl'
        systemctl.write_text(f'#!{sys.executable}\nimport sys\n'
                             'assert sys.argv[1:3] == ["--user", "show"]\n'
                             'assert sys.argv[-1] == "shoo-mcp-demo.service"\n'
                             'print("Id=shoo-mcp-demo.service\\nActiveState=active\\nControlGroup=/fake")\n')
        systemctl.chmod(0o700)

        def finish(proc):
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

        def run(*args):
            proc = subprocess.Popen([sys.executable, *args], env=env, stdin=subprocess.DEVNULL,
                                    cwd=runtime.BIN.parents[1])
            self.addCleanup(finish, proc)
            return proc

        bridge = run('-m', 'shoo.transports', 'demo', sha256(recipe.read_bytes()).hexdigest())
        for _ in range(150):
            if (self.home / 'shoo/mcp-demo.sock').is_socket():
                break
            self.assertIsNone(bridge.poll())
            time.sleep(.02)
        else:
            self.fail('Timed out waiting for the local socket')
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notify:
            env['NOTIFY_SOCKET'] = str(self.home / 'notify')
            notify.bind(env['NOTIFY_SOCKET'])
            notify.settimeout(4)
            run(str(runtime.BIN), 'gateway', '--port', '0')
            status = notify.recv(512).decode()
        endpoint = status.partition('STATUS=')[2]
        self.assertTrue(endpoint.startswith('http://127.0.0.1:'))
        self.gateway = SimpleNamespace(server_port=int(endpoint.split(':')[-1].split('/')[0]))
        self.token = transports.read_key(self.home / 'shoo/mcp.key')
        status, response, data = self.send(INIT)
        self.assertEqual(status, 200, data)
        self.assertEqual(json.loads(data)['id'], 42)
        headers = {'Mcp-Session-Id': response['Mcp-Session-Id'], 'Mcp-Protocol-Version': '2025-11-25'}
        self.assertEqual(self.send({'jsonrpc': '2.0', 'method': 'notifications/initialized'}, headers)[0], 202)
        status, _, data = self.send({'jsonrpc': '2.0', 'method': 'tools/list', 'id': 7}, headers)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)['result'], {'tools': [], 'env': 'fixture-only', 'leak': False})
        self.assertEqual(self.send(None, headers, 'DELETE')[0], 204)
