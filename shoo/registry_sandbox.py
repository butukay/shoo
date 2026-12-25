"""Private network namespace. The sandbox only receives one end of a new Unix
socketpair per request. Never pass a host TCP socket into the sandbox.
"""

from pathlib import Path

import subprocess
import threading
import selectors
import hashlib
import socket
import json
import time
import sys
import os
import re

if __name__ != '__main__':
    from . import ShooError

BWRAP = '/usr/bin/bwrap'
PYTHON = '/usr/bin/python3'
SCRIPT = Path(__file__).resolve()
HOST = '127.0.0.1'
SAFE = {'PATH': '/usr/bin:/bin', 'HOME': '/tmp', 'LANG': 'C.UTF-8'}
LIMIT = 64


def _base():
    if os.getuid() == 0 or not os.access(BWRAP, os.X_OK):
        raise ShooError('Sandbox unavailable. Run bubblewrap as a non-root user.')
    command = [BWRAP, '--unshare-all', '--unshare-user', '--disable-userns',
               '--die-with-parent', '--new-session', '--cap-drop', 'ALL', '--clearenv',
               '--dev', '/dev', '--proc', '/proc', '--size', '536870912', '--tmpfs', '/tmp']
    for path in ('/usr/bin', '/usr/lib', '/usr/lib64', '/bin', '/lib', '/lib64', '/etc/ld.so.cache', '/sbin/ldconfig'):
        if Path(path).exists():
            command.extend(['--ro-bind', path, path])
    return command


def probe():
    """Only on explicit install/start. No package code is involved in this check."""
    try:
        subprocess.run([*_base(), '--', '/usr/bin/true'], check=True, timeout=5,
                       capture_output=True, env=SAFE, cwd='/')
    except (OSError, subprocess.SubprocessError) as exc:
        raise ShooError('Bubblewrap failed. Check user namespaces and support for --disable-userns.') from exc


def _bind_gpus(command, variables, device, extra_devices):
    """Only explicit device nodes and their UUIDs may enter the sandbox."""
    from . import gpu

    if not isinstance(extra_devices, (tuple, list)):
        raise ShooError('Specify an ordered list of additional GPUs.')
    if device is None or device == gpu.cpu():
        if extra_devices:
            raise ShooError('Additional GPUs require a primary NVIDIA GPU.')
        return
    cards = (device, *extra_devices)
    for card in cards:
        if not isinstance(card, gpu.GPU) or card.vendor != 'nvidia':
            raise ShooError('GPU isolation is available only for NVIDIA devices.')
        if (type(card.index) is not int or card.index < 0 or not isinstance(card.uuid, str)
                or not re.fullmatch(gpu.UUID if extra_devices else r'GPU-[a-zA-Z0-9-]+', card.uuid)):
            raise ShooError('Invalid NVIDIA device index or UUID.')
    if len({card.uuid for card in cards}) != len(cards) or len({card.index for card in cards}) != len(cards):
        raise ShooError('Each GPU must have a distinct UUID and index.')
    try:
        minors = [gpu.minor(card) for card in cards]
    except (OSError, KeyError, ValueError) as exc:
        raise ShooError(f'Cannot resolve NVIDIA device numbers · {exc}') from None
    if any(type(number) is not int or number < 0 for number in minors) or len(set(minors)) != len(cards):
        raise ShooError('Invalid or ambiguous NVIDIA device numbers.')
    nodes = [f'/dev/nvidia{number}' for number in minors]
    for name in (*nodes, '/dev/nvidiactl', '/dev/nvidia-uvm'):
        if not Path(name).is_char_device():
            raise ShooError(f'Cannot expose {name} to the sandbox.')
        command.extend(['--dev-bind', name, name])
    # CUDA probes module readiness even when the device nodes already exist.
    for info in ('/proc/driver/nvidia/version', '/sys/module/nvidia/initstate', '/sys/module/nvidia_uvm/initstate'):
        if Path(info).is_file():
            command.extend(['--ro-bind', info, info])
    # Toolkit installations outside /usr/lib are not visible through the system mounts.
    for directory in (Path('/opt/cuda/targets/x86_64-linux/lib'), Path('/usr/local/cuda/lib64')):
        if directory.is_dir():
            command.extend(['--ro-bind', str(directory), str(directory)])
            variables['LD_LIBRARY_PATH'] = ':'.join(filter(None, (variables.get('LD_LIBRARY_PATH'), str(directory))))
    variables.update(CUDA_VISIBLE_DEVICES=','.join(card.uuid for card in cards), CUDA_DEVICE_ORDER='PCI_BUS_ID')


def wrap(args, env, cwd, *, port, mounts, device=None, extra_devices=(), writable=(), timeout=86400, checks=None,
         temporary_bytes=536870912):
    """Build a command only. Paths and env must be selected by a Shoo adapter."""
    command = _base()
    if type(temporary_bytes) is not int or not 1 <= temporary_bytes <= 3 * 2**30:
        raise ShooError('Out of range sandbox temporary storage.')
    if temporary_bytes != 536870912:
        command[command.index('--size') + 1] = str(temporary_bytes)
    if not 1 <= timeout <= 86400:
        raise ShooError('Sandbox timeout must be between 1 and 86400 seconds.')
    variables = SAFE | env
    _bind_gpus(command, variables, device, extra_devices)
    for src, dst in mounts.items():
        command.extend(['--ro-bind', str(src), str(dst)])
        if re.fullmatch(r'/python/lib/python3\.1[1-4]', str(dst)):
            for name in ('site-packages', 'dist-packages'):
                location = Path(src) / name
                if location.is_symlink():
                    raise ShooError('Unsafe Python package directory.')
                if location.is_dir():
                    command.extend(['--size', '4096', '--tmpfs', f'{dst}/{name}'])
    for path in writable:
        command.extend(['--size', '536870912', '--tmpfs', str(path)])
    command.extend(['--chdir', str(cwd)])
    if checks:
        # Verify the read-only, already bound files, before loading code or libraries.
        args = [PYTHON, '-IS', '/bridge.py', 'verify', json.dumps(checks), json.dumps(variables), *args]
        variables = SAFE
    if checks or port is not None:
        command.extend(['--ro-bind', str(SCRIPT), '/bridge.py'])
    for key, value in variables.items():
        command.extend(['--setenv', key, str(value)])
    if port is None:
        return ['/usr/bin/timeout', '-k', '5', str(timeout), *command, '--', *args], SAFE.copy(), Path('/')
    if type(port) is not int or not 1 <= port <= 65535:
        raise ShooError('Invalid sandbox port.')
    command.extend(['--', PYTHON, '-IS', '/bridge.py', 'inside', str(port), *args])
    return [PYTHON, '-IS', str(SCRIPT), 'outside', str(port), str(timeout), *command], SAFE.copy(), Path('/')


def _relay(first, second, slots):
    """Full duplex, including half-close, SSE and idle cancellation."""
    try:
        with first, second, selectors.DefaultSelector() as selector:
            for src, dst in ((first, second), (second, first)):
                src.settimeout(120)
                selector.register(src, selectors.EVENT_READ, dst)
            while selector.get_map():
                events = selector.select(1800)
                if not events:
                    break
                for event, _ in events:
                    data = event.fileobj.recv(65536)
                    if data:
                        event.data.sendall(data)
                    else:
                        selector.unregister(event.fileobj)
                        event.data.shutdown(socket.SHUT_WR)
    except OSError:
        pass
    finally:
        slots.release()


def _connect(channel, port):
    # The engine only listens within its own namespace.
    message, fds, _, _ = socket.recv_fds(channel, 1, 1)
    if not message or not fds:
        raise EOFError
    stream = socket.socket(fileno=fds[0])
    try:
        return stream, socket.create_connection((HOST, port), timeout=5)
    except OSError:
        stream.close()
        raise


def _accept(channel, listener):
    client, _ = listener.accept()
    left, right = socket.socketpair()
    try:
        with right:
            socket.send_fds(channel, [b'+'], [right.fileno()])
        return client, left
    except OSError:
        client.close()
        left.close()
        raise


def _bridge(inside, port, argv):
    if inside:
        listener = None
        channel = socket.socket(fileno=0)
        stdin = subprocess.DEVNULL
        deadline = float('inf')
    else:
        deadline = time.monotonic() + int(argv.pop(0))
        listener = socket.create_server((HOST, port), backlog=LIMIT)
        listener.settimeout(.3)
        channel, stdin = socket.socketpair(type=socket.SOCK_SEQPACKET)
    channel.settimeout(.3)
    child = subprocess.Popen(argv, stdin=stdin)
    if not inside:
        stdin.close()
    slots = threading.BoundedSemaphore(LIMIT)
    try:
        while child.poll() is None and time.monotonic() < deadline:
            if not slots.acquire(timeout=.3):
                continue
            try:
                pair = _connect(channel, port) if inside else _accept(channel, listener)
            except (TimeoutError, ConnectionError):
                slots.release()
                continue
            except EOFError:
                break
            threading.Thread(target=_relay, args=(*pair, slots), daemon=True).start()
        return 124 if child.returncode is None else child.returncode
    finally:
        channel.close()
        if listener is not None:
            listener.close()
        if child.poll() is None:
            child.kill()
            child.wait()


if __name__ == '__main__':
    if sys.argv[1] == 'verify':
        for name, expected in json.loads(sys.argv[2]).items():
            with open(name, 'rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                    raise SystemExit(f'File changed at {name}. Verify the package.')
        os.execve(sys.argv[4], sys.argv[4:], json.loads(sys.argv[3]))
    raise SystemExit(_bridge(sys.argv[1] == 'inside', int(sys.argv[2]), sys.argv[3:]))
