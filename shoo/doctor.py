"""Read-only launch diagnostics. Never send a credential or run model code."""

import http.client
import platform
import shutil
import json
import sys
import os
import re

from . import registry_sandbox, registry_store, __version__, resources, registry, ShooError, gateway, runtime, refs, gpu


def add_cli(commands):
    cmd = commands.add_parser('doctor', help='Check local launch requirements without installing or starting anything')
    cmd.add_argument('--device', help='Check CPU only or require a specific GPU index or UUID')
    cmd.add_argument('--json', action='store_true', help='Print a machine-readable report')


def _check(name, status, message, hint=''):
    # Do not echo paths, UUIDs, configuration values, command output or raw exceptions.
    return dict(name=name, status=status, message=message, hint=hint)


def _host():
    version = '.'.join(map(str, sys.version_info[:3]))
    if sys.version_info >= (3, 11):
        yield _check('Python', 'ok', version)
    else:
        yield _check('Python', 'fail', version, 'Use Python 3.11 or newer.')
    if platform.system() == 'Linux' and platform.machine() == 'x86_64' and platform.libc_ver()[0] == 'glibc':
        yield _check('Platform', 'ok', 'Linux x86_64 · glibc')
    else:
        yield _check('Platform', 'fail', 'Unsupported host for bundled engines',
                     'Use a Linux x86_64 host with glibc for the bundled builds.')
    threads = os.cpu_count()
    try:
        available = resources.memory()['available']
    except (OSError, KeyError, ValueError):
        available = None
    if threads and available is not None:
        yield _check('CPU', 'ok', f'{threads} logical CPUs · {available / 1024:.1f} GiB RAM available')
    else:
        yield _check('CPU', 'warn', 'CPU or RAM details unavailable', 'Check access to /proc/meminfo.')


def _storage():
    try:
        directory = registry_store.DATA
        if directory.is_absolute():
            registry_store.read()
            while not directory.exists():
                directory = directory.parent
            if directory.is_dir() and os.access(directory, os.W_OK | os.X_OK):
                free = shutil.disk_usage(directory).free
                if free:
                    status = 'warn' if free < 2**30 else 'ok'
                    hint = 'Free space for downloads and the cache.' if status == 'warn' else ''
                    return _check('Storage', status, f'{free / 2**30:.1f} GiB free on the package disk', hint)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ShooError):
        pass
    return _check('Storage', 'fail', 'Package storage unavailable',
                  'Check free space, package index and owner-only permissions under $XDG_DATA_HOME/shoo.')


def _services():
    if not shutil.which('systemd-run') or not shutil.which('systemctl'):
        return _check('systemd', 'fail', 'Missing systemd tools', 'Install systemd with systemd-run and systemctl.')
    try:
        runtime.command(['systemctl', '--user', '--no-pager', 'show', '-p', 'Version', '--value'], timeout=3)
    except ShooError:
        return _check('systemd', 'fail', 'User manager unreachable',
                      'Use a systemd login session. Check systemctl --user status and XDG_RUNTIME_DIR.')
    return _check('systemd', 'ok', 'User manager reachable')


def _sandbox():
    if os.getuid() == 0:
        return _check('Sandbox', 'fail', 'Root session', 'Run Shoo as your normal user.')
    if not os.access(registry_sandbox.BWRAP, os.X_OK):
        return _check('Sandbox', 'fail', 'Missing bwrap', 'Install bubblewrap with --disable-userns support.')
    try:
        registry_sandbox.probe()
    except ShooError:
        return _check('Sandbox', 'fail', 'Bubblewrap probe failed',
                      'Check unprivileged user namespaces and bwrap --help for --disable-userns.')
    return _check('Sandbox', 'ok', 'Bubblewrap namespace probe passed')


def _gateway():
    try:
        host, port = gateway.gateway_address()
        auto = gateway.automatic()
        if host != '127.0.0.1' or type(auto) is not bool:
            raise ValueError
    except (OSError, ShooError, ValueError, TypeError, AttributeError):
        return _check('Gateway', 'fail', 'Invalid configuration',
                      'Check config.toml and [gateway]. Use 127.0.0.1 and a valid port.')
    address = f'{host}:{port}'
    try:
        if runtime.available(port):
            mode = 'on demand' if auto else 'manual start'
            return _check('Gateway', 'ok', f'{address} available · {mode}')
        if not gateway._ours(port):
            raise ShooError('Port unavailable.')
        # Direct HTTPConnection ignores proxy variables and never follows redirects.
        conn = http.client.HTTPConnection(host, port, timeout=1)
        try:
            conn.request('GET', '/health')
            with conn.getresponse() as response:
                if response.status == 401 and response.getheader('WWW-Authenticate') == 'Bearer realm="shoo"':
                    return _check('Gateway', 'ok', f'{address} responds · requires a key')
                if response.status == 200:
                    data = json.loads(response.read(65536))
                    if (isinstance(data, dict) and data.get('status') == 'ok'
                            and data.get('endpoint') == f'http://{address}/v1' and isinstance(data.get('running'), list)):
                        return _check('Gateway', 'ok', f'{address} healthy')
        finally:
            conn.close()
    except (OSError, ValueError, RecursionError, ShooError, http.client.HTTPException):
        pass
    return _check('Gateway', 'fail' if auto else 'warn', f'{address} occupied or unresponsive',
                  'Check the listener or choose another port under [gateway].')


def _devices(selector):
    try:
        cards, error = gpu.read()
    except (OSError, ValueError, ShooError):
        cards, error = [], True
    if selector is not None:
        try:
            cards = [gpu.choose(cards, selector)]
        except ShooError:
            yield _check('GPU', 'fail', 'Requested device unavailable', 'Check shoo status or select --device cpu.')
            return
    if not cards:
        if error and os.path.exists('/proc/driver/nvidia'):
            yield _check('GPU', 'warn', 'NVIDIA driver data unavailable', 'Check nvidia-smi and NVML.')
        else:
            yield _check('GPU', 'ok', 'No CUDA devices detected · CPU mode')
        return
    severity = 'fail' if selector is not None else 'warn'
    for card in cards:
        name = f'GPU {card.index}'
        if card.vendor != 'nvidia':
            yield _check(name, severity, 'Non-NVIDIA device · monitoring only', 'Use --device cpu for local inference.')
            continue
        versions = (card.cc, card.cuda, card.driver)
        if error or not card.total or not all(re.fullmatch(r'\d+(?:\.\d+)+', v or '') for v in versions):
            yield _check(name, severity, 'Incomplete NVIDIA driver data', 'Check nvidia-smi, NVML and driver access.')
            continue
        label = card.label + ' · ' if re.fullmatch(r'[A-Za-z0-9 .()+_-]{1,60}', card.label) else ''
        info = f'{label}{card.total / 1024:.1f} GiB · driver {card.driver} · CUDA {card.cuda} · CC {card.cc}'
        try:
            build = registry.read_recipe(registry.ROOT / 'engines/llama-cuda/package.toml')
            req = build['requirements']
        except (ShooError, OSError, KeyError):
            yield _check(name, severity, 'Cannot read the CUDA build', 'Run shoo package validate.')
            continue
        try:
            refs._check_build(build, card)
        except ShooError:
            required = [f"{label} {req[key]}+" for key, label in [('min_cuda', 'CUDA'), ('min_cc', 'CC')] if key in req]
            hint = 'Bundled llama.cpp needs ' + ' and '.join(required) + '.' if required else 'Check CUDA requirements.'
            yield _check(name, severity, info, hint)
            continue
        try:
            bindings = []
            registry_sandbox._bind_gpus(bindings, {}, card, ())
            for i, flag in enumerate(bindings):
                if flag == '--dev-bind' and not os.access(bindings[i + 1], os.R_OK | os.W_OK):
                    raise ShooError('Device access unavailable.')
        except (ShooError, OSError):
            yield _check(name, severity, info, 'Check NVIDIA device nodes, including /dev/nvidia-uvm.')
            continue
        yield _check(name, 'ok', info)


def diagnose(device=None):
    checks = [*_host(), _storage(), _services(), _sandbox(), _gateway()]
    if device != 'cpu':
        checks.extend(_devices(device))
    return dict(version=__version__, ok=not any(row['status'] == 'fail' for row in checks), checks=checks)


def run_cli(args):
    from .cli import output

    report = diagnose(args.device)
    if args.json:
        output(report)
    else:
        print(f"Shoo {report['version']} · local checks")
        for row in report['checks']:
            print(f"{row['status'].upper():<5} {row['name']:<9} {row['message']}")
            if row['hint']:
                print(' ' * 16 + row['hint'])
    return 0 if report['ok'] else 1
