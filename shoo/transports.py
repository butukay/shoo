"""Loopback HTTP and the per-user Streamable HTTP ↔ MCP stdio adapter."""

from socketserver import ThreadingUnixStreamServer
from http.server import BaseHTTPRequestHandler
from contextlib import contextmanager
from urllib.parse import urlsplit
from pathlib import Path

import http.client
import subprocess
import threading
import secrets
import socket
import signal
import select
import queue
import stat
import time
import json
import sys
import os
import re

from . import ShooError

MAX_RPC = 16 * 1024 * 1024
MCP_HEADERS = ('Mcp-Session-Id', 'Mcp-Protocol-Version', 'Last-Event-ID')
LOCAL_HOSTS = ('127.0.0.1', 'localhost')


def local_endpoint(url):
    """Return only the configured port and resource. Never resolve a supplied host."""
    try:
        parts = urlsplit(url)
        if (parts.scheme == 'http' and parts.hostname in LOCAL_HOSTS and parts.port
                and parts.username is None and not parts.fragment and not parts.query
                and re.fullmatch(r'http://(?:localhost|127\.0\.0\.1):\d+(/[\w./-]*)?', url, re.ASCII)):
            return parts.port, parts.path or '/'
    except ValueError:
        pass
    raise ShooError('Use a loopback HTTP URL with a port and no credentials or query string.')


def read_key(path):
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), encoding='utf-8-sig') as source:
            info = os.fstat(source.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or info.st_mode & 0o077 or info.st_size > 8192):
                raise ShooError('Store the key in a private file you own with mode 0600.')
            key = source.read(8193).strip()
    except (OSError, ValueError):
        raise ShooError('Could not read the key file.') from None
    if not re.fullmatch(r'[!-~]{1,8192}', key):
        raise ShooError('Invalid key format.')
    return key


def check_peer(port, cgroup):
    """Reject reused ports before sending credentials, including SO_REUSEPORT groups."""
    if not cgroup or cgroup == '/' or not cgroup.startswith('/') or '..' in Path(cgroup).parts:
        raise ShooError('Could not identify the server cgroup.')
    try:
        with Path('/proc/net/tcp').open() as table:
            listeners = {row[9] for row in map(str.split, table) if len(row) > 9
                         and row[1] == f'0100007F:{int(port):04X}' and row[3] == '0A'}
        if listeners:
            group = Path('/sys/fs/cgroup') / cgroup.lstrip('/')
            for task_file in (group / 'cgroup.procs', *group.glob('**/*/cgroup.procs')):
                for pid in task_file.read_text().split():
                    try:
                        for fd in Path('/proc', pid, 'fd').iterdir():
                            try:
                                target = os.readlink(fd)
                            except OSError:
                                continue
                            if target.startswith('socket:['):
                                listeners.discard(target[8:-1])
                                if not listeners:
                                    return
                    except OSError:
                        continue
    except OSError:
        pass
    raise ShooError(f'Could not verify that a Shoo service owns port {port}.')


class UnixConnection(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__('localhost', timeout=timeout)
        self.path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


@contextmanager
def connection(port, timeout, *, cgroup=None, unix=None, client=None):
    """Pin one local connection. A disconnected HTTP client must not hold an idle proxy thread."""
    conn = UnixConnection(unix, timeout) if unix else http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    done = threading.Event()
    try:
        conn.connect()
        if cgroup is not None:
            check_peer(port, cgroup)
        if client:
            # getresponse() detaches the socket on Connection: close. Keep a separate handle
            # to interrupt a blocked read, even when the backend has not sent any headers yet.
            upstream = conn.sock.dup()
            incoming = client.dup()

            def watch():
                with upstream, incoming:
                    poll = select.poll()
                    poll.register(incoming, select.POLLHUP | select.POLLERR | select.POLLRDHUP)
                    while not done.is_set():
                        if poll.poll(200) and not done.is_set():
                            try:
                                upstream.shutdown(socket.SHUT_RDWR)
                            except OSError:
                                pass
                            break

            threading.Thread(target=watch, daemon=True).start()
        yield conn
    finally:
        done.set()
        conn.close()


def valid_rpc(message):
    if not isinstance(message, dict) or message.get('jsonrpc') != '2.0':
        return False
    if 'id' in message and type(message['id']) not in {str, int}:
        return False
    if 'method' in message:
        return (isinstance(message['method'], str) and message['method'] and 'result' not in message
                and 'error' not in message and isinstance(message.get('params', {}), dict))
    return 'id' in message and (('result' in message) != ('error' in message))


def _service_env(service):
    allowed = ('HOME', 'USER', 'PATH', 'LANG', 'XDG_RUNTIME_DIR', 'XDG_DATA_HOME', 'XDG_CONFIG_HOME')
    if service.transport == 'http':
        # Personal browser services may open an interactive login window.
        allowed += ('DISPLAY', 'WAYLAND_DISPLAY', 'XAUTHORITY', 'XDG_CACHE_HOME', 'XDG_STATE_HOME')
    return {key: os.environ[key] for key in allowed if key in os.environ} | service.env


class StdioSession:
    """One subprocess per initialized session. IDs and event queues are never shared."""

    def __init__(self, service):
        self.id = secrets.token_urlsafe(32)
        self.version = None
        self.last = time.monotonic()
        self.pending = {}
        self.events = queue.Queue(64)
        self.lock = threading.Lock()
        self.send_lock = threading.Lock()
        self.closed = threading.Event()
        self.proc = subprocess.Popen(service.command, cwd=service.cwd, env=_service_env(service),
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        os.set_blocking(self.proc.stdin.fileno(), False)
        threading.Thread(target=self._receive, daemon=True).start()

    def _receive(self):
        try:
            with self.proc.stdout:
                while line := self.proc.stdout.readline(MAX_RPC + 1):
                    if len(line) > MAX_RPC:
                        break
                    message = json.loads(line.decode())
                    if not valid_rpc(message):
                        break
                    if 'method' in message:
                        self.events.put_nowait(message)
                    else:
                        with self.lock:
                            waiter = self.pending.pop(message['id'], None)
                            if waiter:
                                waiter.put_nowait(message)
        except (OSError, ValueError, RecursionError, queue.Full):
            pass
        finally:
            self.close()

    def close(self):
        with self.lock:
            if self.closed.is_set():
                return
            self.closed.set()
            for waiter in self.pending.values():
                waiter.put_nowait(None)
            self.pending.clear()
        if self.send_lock.acquire(blocking=False):
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            finally:
                self.send_lock.release()
        try:
            self.proc.wait(1)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(1)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        with self.send_lock:
            self.proc.stdin.close()

    def send(self, message):
        line = json.dumps(message, ensure_ascii=False).encode() + b'\n'
        deadline = time.monotonic() + 5
        with self.send_lock:
            view = memoryview(line)
            while view:
                if self.closed.is_set():
                    raise BrokenPipeError
                remain = deadline - time.monotonic()
                if remain <= 0 or not select.select([], [self.proc.stdin], [], remain)[1]:
                    # A partial line cannot be retried on this stream.
                    self.proc.terminate()
                    raise TimeoutError
                view = view[os.write(self.proc.stdin.fileno(), view):]

    def exchange(self, message, timeout=600):
        self.last = time.monotonic()
        if 'id' not in message or 'method' not in message:
            self.send(message)
            if message.get('method') == 'notifications/cancelled':
                key = message.get('params', {}).get('requestId')
                if type(key) in {str, int}:
                    with self.lock:
                        if waiter := self.pending.pop(key, None):
                            waiter.put_nowait(None)
            return 202, None
        key = message['id']
        with self.lock:
            if key in self.pending or len(self.pending) >= 64:
                return 409, None
            self.pending[key] = waiter = queue.Queue(1)
        try:
            self.send(message)
            response = waiter.get(timeout=timeout)
            return (200, response) if response else (503, None)
        except queue.Empty:
            if message['method'] != 'initialize':
                self.send({'jsonrpc': '2.0', 'method': 'notifications/cancelled', 'params': {'requestId': key}})
            return 504, None
        finally:
            with self.lock:
                if self.pending.get(key) is waiter:
                    del self.pending[key]


class StdioHandler(BaseHTTPRequestHandler):
    """Private Unix socket. The public gateway authenticates before reaching here."""

    def log_message(self, *args):
        pass

    def reply(self, status, message=None, session=None):
        data = json.dumps(message).encode() if message else b''
        self.send_response(status)
        if session:
            self.send_header('Mcp-Session-Id', session.id)
        if data:
            self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        if data:
            self.wfile.write(data)

    def session(self):
        sid = self.headers.get('Mcp-Session-Id')
        with self.server.lock:
            session = self.server.sessions.get(sid)
        if not session or session.closed.is_set():
            self.reply(404 if sid else 400)
        elif self.headers.get('Mcp-Protocol-Version', session.version) != session.version:
            self.reply(400)
        else:
            return session

    def do_GET(self):
        if self.path == '/health':
            return self.reply(200, {'status': 'ok'})
        if session := self.session():
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            try:
                while not session.closed.is_set():
                    session.last = time.monotonic()
                    try:
                        message = session.events.get(timeout=5)
                        self.wfile.write(b'event: message\ndata: ' + json.dumps(message).encode() + b'\n\n')
                    except queue.Empty:
                        self.wfile.write(b': keepalive\n\n')
            except OSError:
                pass

    def do_DELETE(self):
        if session := self.session():
            self.server.forget(session)
            self.reply(204)

    def do_POST(self):
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= MAX_RPC:
                return self.reply(413)
            message = json.loads(self.rfile.read(length).decode())
            if not valid_rpc(message):
                return self.reply(400)
        except (ValueError, RecursionError):
            return self.reply(400)
        init = message.get('method') == 'initialize'
        if init:
            if 'id' not in message or 'Mcp-Session-Id' in self.headers:
                return self.reply(400)
            with self.server.lock:
                if len(self.server.sessions) >= 8:
                    return self.reply(429)
                try:
                    session = StdioSession(self.server.service)
                except OSError:
                    return self.reply(503)
                self.server.sessions[session.id] = session
        else:
            session = self.session()
            if session is None:
                return
        try:
            status, response = session.exchange(message, timeout=30 if init else 600)
        except (OSError, ValueError):
            status, response = 502, None
        if init:
            if response and isinstance(response.get('result'), dict):
                session.version = response['result'].get('protocolVersion')
            if not session.version:
                self.server.forget(session)
                return self.reply(status, response)
        self.reply(status, response, session if init else None)


class StdioServer(ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, address, service):
        self.sessions = {}
        self.service = service
        self.lock = threading.Lock()
        super().__init__(str(address), StdioHandler)

    def forget(self, session):
        with self.lock:
            self.sessions.pop(session.id, None)
        session.close()

    def service_actions(self):
        with self.lock:
            sessions = list(self.sessions.values())
        for session in sessions:
            if session.closed.is_set() or time.monotonic() - session.last > 1800:
                self.forget(session)

    def server_close(self):
        super().server_close()
        for session in list(self.sessions.values()):
            self.forget(session)


def serve(name, revision=''):
    from . import mcp
    service = mcp.discover().get(name)
    if not service or service.recipe_revision != revision:
        raise ShooError('Service recipe changed. Review it before starting again.')
    if service.unavailable:
        raise ShooError(service.unavailable)
    if service.managed:
        from . import packages
        packages.verify(name)
    if service.transport == 'process':
        os.chdir(service.cwd)
        os.execvpe(service.command[0], service.command, _service_env(service))
    if service.transport == 'http':
        env = _service_env(service)
        env.setdefault('PYTHONUNBUFFERED', '1')
        if env.get('MCP_HOST', '127.0.0.1') not in LOCAL_HOSTS:
            raise ShooError('MCP_HOST must be a loopback address.')
        env['MCP_HOST'] = '127.0.0.1'
        os.chdir(service.cwd)
        os.execvpe(service.command[0], service.command, env)
    path = service.socket
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.umask(0o077)
    if path.is_socket():
        with socket.socket(socket.AF_UNIX) as probe:
            probe.settimeout(1)
            try:
                probe.connect(str(path))
            except ConnectionRefusedError:
                path.unlink()
            else:
                raise ShooError('The stdio socket is already in use.')
    with StdioServer(path, service) as server:
        signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
        try:
            server.serve_forever()
        finally:
            path.unlink(missing_ok=True)


if __name__ == '__main__':
    serve(*sys.argv[1:])
