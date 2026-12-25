"""A detached CLI worker exercising the actual _run command and ownership protocol."""

from pathlib import Path

import subprocess
import tempfile
import unittest
import socket
import json
import time
import sys

BIN = Path(__file__).resolve().parents[1] / 'bin/shoo'
HEADER = '#!' + sys.executable + '\n'
MANAGER = r"""
from pathlib import Path
import json, os, sys, subprocess, time
args = sys.argv[1:]
home = Path.home()
if Path(sys.argv[0]).name == 'systemd-run':
    unit = args[args.index('--unit') + 1]
    command = args[args.index('_run') - 1:]
    assert command[2:4] == ['gguf/fixture', 'cpu']
    with (home / 'service.log').open('ab') as log:
        proc = subprocess.Popen(command, env=dict(os.environ, UNIT=unit), start_new_session=True,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    (home / unit).write_text(str(proc.pid))
elif args[1] == 'show':
    group = Path('/proc/self/cgroup').read_text().split('0::')[-1].strip()
    for unit in args[4:]:
        assert unit.startswith('shoo-model-cpu-')
        state = 'active' if (home / (unit + '.ready')).exists() else 'activating'
        print(f'Id={unit}\nActiveState={state}\nMainPID={(home / unit).read_text()}\nControlGroup={group}\n')
elif args[1] == 'stop':
    unit = args[-1]
    (home / (unit + '.stop')).touch()
    for _ in range(100):
        if (home / (unit + '.done')).is_file():
            break
        time.sleep(.02)
    else:
        sys.exit(2)
else:
    raise Exception(args)
"""

SERVER = r"""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys, json, os, time
args = sys.argv[1:]
def get(name):
    return args[args.index(name) + 1]
assert get('--host') == '127.0.0.1' and get('--n-gpu-layers') == '0'
assert Path(get('--model')).read_text() == 'fake'
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
base = Path.home() / os.environ['UNIT']
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        assert self.path == '/health'
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
        Path(str(base) + '.ready').touch()
    def do_POST(self):
        assert self.path == '/v1/chat/completions'
        payload = json.loads(self.rfile.read(int(self.headers['content-length'])))
        assert payload['model'] == get('--alias') and payload['stream']
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        self.wfile.write(b'data: {"choices":[{"delta":{"content":"42"}}],"usage":{"completion_tokens":1}}\n\ndata: [DONE]\n\n')
with HTTPServer(('127.0.0.1', int(get('--port'))), Handler) as server:
    server.timeout = .05
    until = time.monotonic() + 12
    while time.monotonic() < until and not Path(str(base) + '.stop').exists():
        server.handle_request()
Path(str(base) + '.done').touch()
"""


class CliWorker(unittest.TestCase):
    def test_detached_worker(self):
        if not Path('/proc/self/cgroup').read_text().startswith('0::/') or Path('/proc/self/cgroup').read_text().strip() == '0::/':
            self.skipTest('Needs cgroup v2 with a non-root session for the real socket ownership check')
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = dict(PATH=str(home), HOME=str(home), XDG_CONFIG_HOME=str(home / 'config'),
                   XDG_STATE_HOME=str(home / 'state'), XDG_RUNTIME_DIR=str(home / 'run'),
                   PYTHONDONTWRITEBYTECODE='1', LANG='C.UTF-8', DBUS_SESSION_BUS_ADDRESS='unix:path=/nonexistent')

        def cli(*args, data=None):
            result = subprocess.run([sys.executable, str(BIN), *args], env=env, input=data, capture_output=True,
                                    text=True, timeout=7)
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout.strip()

        for tool, code in [('systemctl', MANAGER), ('systemd-run', MANAGER), ('fixture', SERVER)]:
            (home / tool).write_text(HEADER + code)
            (home / tool).chmod(0o700)
        with socket.socket() as test:
            test.bind(('127.0.0.1', 0))
            base = test.getsockname()[1] - 100
        (home / 'fixture.gguf').write_text('fake')
        config = home / 'config/shoo/config.toml'
        config.parent.mkdir(parents=True)
        config.write_text(f'[llama]\nroots = ["{home}"]\nbinary = "{home}/fixture"\nport = {base}\n')
        spec = json.dumps(dict(gpu='cpu', cases=[dict(model='gguf/fixture')], repeats=2, timeout=6, warmup=0))
        job = cli('bench', 'run', '-', data=spec)
        self.assertRegex(job, r'^[a-f0-9]{16}$')
        folder = home / 'state/shoo/bench' / job
        for _ in range(150):
            status = json.loads((folder / 'status.json').read_text())
            if status['status'] not in ('running', 'queued'):
                break
            time.sleep(.1)
        report = cli('bench', 'report', job)
        logs = '\n'.join(file.read_text() for file in [folder / 'worker.log', *home.glob('service.log')])
        self.assertEqual(status['status'], 'complete', report + logs)
        self.assertIn('Speed', report, report + logs)
        self.assertEqual(len(list(home.glob('*.done'))), 2)
        self.assertEqual(cli('instances'), '[]')
        self.assertIn('gguf/fixture', cli('bench', 'save', job))
        self.assertIn('best', cli('presets', 'gguf/fixture', 'cpu'))
