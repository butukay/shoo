"""Launch diagnostics with isolated storage and loopback fixtures."""

from http.server import BaseHTTPRequestHandler, HTTPServer
from contextlib import redirect_stdout
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path

import threading
import tempfile
import unittest
import json
import io

from shoo import registry_sandbox, registry_store, resources, ShooError, runtime, catalog, gateway, gpu, cli


class DoctorTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(registry_store, 'DATA', self.home / 'data'))
        self.enterContext(patch.object(resources, 'memory', return_value={'available': 8192}))
        self.enterContext(patch('shoo.doctor.platform.libc_ver', return_value=('glibc', '2.40')))
        self.enterContext(patch('shoo.doctor.platform.machine', return_value='x86_64'))
        self.enterContext(patch('shoo.doctor.platform.system', return_value='Linux'))
        self.enterContext(patch('shoo.doctor.shutil.which', return_value='/usr/bin/tool'))
        self.enterContext(patch('shoo.doctor.os.getuid', return_value=1001))
        self.enterContext(patch.object(registry_sandbox, 'BWRAP', '/usr/bin/true'))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No real commands')))
        self.services = self.enterContext(patch.object(runtime, 'command'))
        self.probe = self.enterContext(patch.object(registry_sandbox, 'probe'))
        self.nodes = self.enterContext(patch.object(registry_sandbox, '_bind_gpus'))
        self.cards = self.enterContext(patch.object(gpu, 'read', return_value=([], '')))
        self.config = {'gateway': {'port': 8410, 'autostart': True}}
        self.enterContext(patch.object(catalog, 'config', return_value=self.config))
        self.port = self.enterContext(patch.object(runtime, 'available', return_value=True))
        self.ours = self.enterContext(patch.object(gateway, '_ours', return_value=True))
        self.card = gpu.GPU(0, 'NVIDIA RTX 3090', 'GPU-private', total=24576, driver='620.85.02', cuda='13.5', cc='8.6')

    def command(self, *args, status=0):
        with patch('sys.argv', ['shoo', 'doctor', *args]), redirect_stdout(io.StringIO()) as stream:
            code = cli.main()
        text = stream.getvalue()
        self.assertEqual(code, status, text)
        self.assertNotIn(str(self.home), text)
        self.assertNotIn('private', text)
        if '--json' in args:
            obj = json.loads(text)
            self.assertEqual(obj['ok'], code == 0)
            self.assertTrue(obj['version'])
            return {row['name']: row for row in obj['checks']}
        return text

    def test_cpu_needs_no_gpu_and_writes_nothing(self):
        self.config['gateway']['autostart'] = False
        text = self.command('--device', 'cpu')
        self.assertIn('manual start', text)
        self.assertIn('8.0 GiB RAM available', text)
        self.cards.assert_not_called()
        self.probe.assert_called_once_with()
        self.assertEqual(self.services.call_args.args[0][:2], ['systemctl', '--user'])
        self.assertEqual(list(self.home.iterdir()), [])
        self.assertIn('CPU mode', self.command())

    def test_failures_have_safe_remedies(self):
        self.services.side_effect = ShooError('secret in /home/private')
        self.probe.side_effect = ShooError('private')
        self.config['gateway']['host'] = 'example.invalid'
        (self.home / 'data').write_text('private')
        rows = self.command('--json', status=1)
        self.port.assert_not_called()
        for name in ('Storage', 'Sandbox', 'systemd', 'Gateway'):
            self.assertEqual(rows[name]['status'], 'fail')
            self.assertTrue(rows[name]['hint'])

    def test_optional_gpu_and_explicit_selection(self):
        self.cards.return_value = [self.card], ''
        rows = self.command('--json', '--device', self.card.uuid)
        self.assertIn('CC 8.6', rows['GPU 0']['message'])
        self.assertIn('driver 620.85.02', rows['GPU 0']['message'])
        self.nodes.assert_called_once()
        self.assertIn('Requested device unavailable', self.command('--device', 'private', status=1))
        for card in (replace(self.card, vendor='intel'), replace(self.card, cuda='11.4'), replace(self.card, cc='')):
            with self.subTest(card=card):
                self.cards.return_value = [card], ''
                self.assertEqual(self.command('--json')['GPU 0']['status'], 'warn')
                self.assertIn('FAIL', self.command('--device', '0', status=1))
        self.cards.return_value = [self.card], ''
        self.nodes.side_effect = ShooError('private')
        self.assertIn('/dev/nvidia-uvm', self.command('--device', '0', status=1))

    def test_legacy_config_keeps_manual_start(self):
        del self.config['gateway']['autostart']
        self.assertIn('manual start', self.command())
        self.ours.assert_not_called()

    def test_gateway_health_auth_and_port_conflict(self):
        requests = []
        status = 200

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                requests.append((self.path, self.headers.get('Authorization')))
                self.send_response(status)
                if status == 401:
                    self.send_header('WWW-Authenticate', 'Bearer realm="shoo"')
                if status == 302:
                    self.send_header('Location', '/forbidden')
                self.end_headers()
                body = dict(status='ok', endpoint=f'http://127.0.0.1:{self.server.server_port}/v1', running=['private'])
                self.wfile.write(json.dumps(body).encode())

        server = self.enterContext(HTTPServer(('127.0.0.1', 0), Handler))
        worker = threading.Thread(target=server.serve_forever, args=(.03,), daemon=True)
        worker.start()
        self.addCleanup(worker.join, 2)
        self.addCleanup(server.shutdown)
        self.config['gateway'].update(port=server.server_port, key_file='/private')
        self.port.return_value = False
        self.ours.return_value = False
        self.assertIn('occupied', self.command(status=1))
        self.assertEqual(requests, [])
        self.ours.return_value = True
        self.assertIn('healthy', self.command())
        status = 401
        self.assertIn('requires a key', self.command())
        status = 302
        self.assertIn('occupied', self.command(status=1))
        self.config['gateway']['autostart'] = False
        self.assertEqual(self.command('--json')['Gateway']['status'], 'warn')
        self.assertEqual(requests, [('/health', None)] * 4)
