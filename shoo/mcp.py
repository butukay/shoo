"""MCP and personal service recipes launched via transient systemd user units."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace, field
from pathlib import Path

import http.client
import socket
import time
import sys
import re

from . import ShooError, transports, services, runtime

NAME_RE = re.compile(r'^[a-z0-9][a-z0-9_-]*$')


@dataclass(frozen=True)
class MCPServer:
    name: str
    command: tuple[str, ...]
    cwd: Path
    endpoint: str = ''
    health: str = ''
    key_file: Path | None = None
    env: dict[str, str] = field(default_factory=dict)
    autostart: bool = False
    description: str = ''
    transport: str = 'http'
    unavailable: str = ''
    managed: bool = False
    recipe_revision: str = ''

    def __post_init__(self):
        if not NAME_RE.fullmatch(self.name) or not self.command:
            raise ShooError('Invalid MCP server name or command.')
        if self.transport == 'streamable-http':
            object.__setattr__(self, 'transport', 'http')
        if self.transport == 'process':
            if not self.recipe_revision or self.endpoint or self.health:
                raise ShooError('A process service runs without MCP URLs.')
        elif self.transport not in ('http', 'stdio'):
            raise ShooError(f'Unsupported MCP transport {self.transport}.')
        if self.transport == 'stdio' and (self.endpoint or self.health):
            raise ShooError(f'{self.name}: stdio does not accept a URL.')
        if self.transport == 'http':
            if self.env.get('MCP_HOST', '127.0.0.1') not in transports.LOCAL_HOSTS:
                raise ShooError(f'{self.name}: MCP_HOST must be a loopback address.')
            for i, arg in enumerate(self.command):
                if arg == '--host' or arg.startswith('--host='):
                    host = arg.partition('=')[2] or (self.command[i + 1:i + 2] or ('',))[0]
                    if host not in transports.LOCAL_HOSTS:
                        raise ShooError(f'{self.name}: --host must be a loopback address.')
        for url in (self.endpoint, self.health):
            if url:
                transports.local_endpoint(url)
        if self.endpoint and self.health and self.key_file:
            if transports.local_endpoint(self.health)[0] != self.port:
                raise ShooError('The health check and MCP endpoint must use the same port when sharing a key.')

    @property
    def socket(self):
        return runtime.RUNTIME / f'mcp-{self.name}.sock'

    @property
    def unit(self) -> str:
        if self.transport == 'process':
            return f'shoo-service-{self.name}.service'
        return f'shoo-mcp-{self.name}.service'

    @property
    def port(self) -> int | None:
        url = self.endpoint or self.health
        return transports.local_endpoint(url)[0] if url else None


def discover(*, errors=None) -> dict[str, MCPServer]:
    """Personal commands come from recipes. Installed tools keep their sandbox adapter."""
    from . import packages

    servers = {name: replace(service, managed=True) for name, service in packages.servers().items()}
    personal, issues = services.personal()
    for name, service in personal.items():
        if name in servers:
            issues[name] = f'Service {name} is already configured. Rename the personal recipe.'
        else:
            servers[name] = service
    if errors is not None:
        errors.update(issues)
    return servers


def _server(name, *, mcp_only=False):
    errors = {}
    server = discover(errors=errors).get(name)
    if not mcp_only and name in errors:
        raise ShooError(errors[name])
    if not server:
        raise ShooError(errors.get(name) or errors.get('') or f'MCP server {name} is not configured.')
    if mcp_only and server.transport == 'process':
        raise ShooError(f'Use shoo recipe for service/{name}.')
    return server


def mcp_names(*, autostart_only=False):
    return [name for name, srv in discover().items() if srv.transport != 'process'
            and (srv.autostart or not autostart_only)]


def _unit_states(units: list[str]) -> dict[str, dict[str, str]]:
    if not units:
        return {}
    result = runtime.command(
        ['systemctl', '--user', 'show', '-p', 'Id,ActiveState,SubState,Result,ControlGroup', *units],
        timeout=4,
        check=False,
    )
    states: dict[str, dict[str, str]] = {}
    for block in result.stdout.strip().split('\n\n'):
        values = dict(line.split('=', 1) for line in block.splitlines() if '=' in line)
        if 'Id' in values:
            states[values['Id']] = values
    return states


def running_group(server):
    if server.unavailable:
        raise ShooError(server.unavailable)
    info = _unit_states([server.unit]).get(server.unit, {})
    if info.get('ActiveState') != 'active' or not info.get('ControlGroup'):
        raise ShooError('The MCP service is not ready.')
    return info['ControlGroup']


def check_health(server: MCPServer, timeout: float = 1.5, info=None) -> bool:
    try:
        if server.transport == 'process':
            if info is None:
                info = _unit_states([server.unit]).get(server.unit, {})
            return info.get('ActiveState') == 'active'
        if server.transport == 'stdio':
            with transports.connection(None, timeout, unix=server.socket) as conn:
                conn.request('GET', '/health')
                with conn.getresponse() as response:
                    return response.status == 200
        if server.health:
            headers = {}
            group = None
            if server.key_file:
                group = (info or {}).get('ControlGroup') or running_group(server)
                headers['Authorization'] = 'Bearer ' + transports.read_key(server.key_file)
            port, path = transports.local_endpoint(server.health)
            with transports.connection(port, timeout, cgroup=group) as conn:
                conn.request('GET', path, headers=headers)
                with conn.getresponse() as response:
                    return 200 <= response.status < 300
        if server.port is not None:
            with socket.create_connection(('127.0.0.1', server.port), timeout=timeout):
                return True
    except (OSError, ValueError, http.client.HTTPException, ShooError):
        return False
    return False


def status_records(*, mcp_only=False) -> dict[str, dict]:
    errors = {}
    servers = discover(errors=errors)
    if mcp_only:
        servers = {name: srv for name, srv in servers.items() if srv.transport != 'process'}
    records = {}
    if not mcp_only:
        for name, error in errors.items():
            if name and name not in servers:
                records[name] = dict(name=name, kind='service', recipe=f'service/{name}', unit='', state='error',
                                     transport='unknown', healthy=False, autostart=False, endpoint='', health='',
                                     description=error, error=error)
    if not servers:
        return records
    units = _unit_states([srv.unit for srv in servers.values()])

    def status(srv):
        info = units.get(srv.unit, {})
        state = info.get('ActiveState', 'inactive')
        healthy = not srv.unavailable and check_health(srv, info=info)
        if srv.unavailable:
            state = 'error'
        if healthy and state not in runtime.ACTIVE:
            state = 'external'
        return {
            'name': srv.name,
            'kind': 'service',
            'recipe': f'service/{srv.name}',
            'unit': srv.unit,
            'state': state,
            'healthy': healthy,
            'transport': srv.transport,
            'autostart': srv.autostart,
            'endpoint': f'/mcp/{srv.name}' if srv.transport == 'stdio' else srv.endpoint,
            'health': srv.health,
            'description': srv.description,
            **({'error': srv.unavailable} if srv.unavailable else {}),
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        records.update((rec['name'], rec) for rec in pool.map(status, servers.values()))
    return records


@runtime.locked('mcp')
def start(name: str, *, wait_seconds: float = 8.0, mcp_only=False) -> dict:
    return _start(name, wait_seconds, mcp_only)


def _start(name, wait_seconds, mcp_only):
    srv = _server(name, mcp_only=mcp_only)
    if srv.unavailable:
        raise ShooError(srv.unavailable)
    if srv.managed:
        from . import gateway
        gateway.ensure(backend_port=srv.port)
    unit_state = _unit_states([srv.unit]).get(srv.unit, {}).get('ActiveState', 'inactive')
    if unit_state in runtime.ACTIVE:
        return status_records(mcp_only=mcp_only)[name]

    if srv.port is not None and not runtime.available(srv.port):
        if check_health(srv):
            return {
                'name': name,
                'unit': srv.unit,
                'state': 'external',
                'healthy': True,
                'autostart': srv.autostart,
                'endpoint': srv.endpoint,
                'health': srv.health,
                'description': srv.description,
            }
        raise ShooError(f'Another process is using port {srv.port} for MCP server {name}.')

    if unit_state == 'failed':
        runtime.command(['systemctl', '--user', 'reset-failed', srv.unit], check=False)

    # Resolve environment variables inside the unit. Do not copy secrets into argv.
    cwd = runtime.BIN.parents[1]
    command = [sys.executable, '-m', 'shoo.transports', name]
    if srv.recipe_revision:
        command.append(srv.recipe_revision)

    cmd = [
        'systemd-run', '--user', '--no-block', *runtime.unit_paths(),
        '--unit', srv.unit,
        '--description', f'Shoo service · {name}' if srv.recipe_revision else f'Shoo MCP · {srv.description or srv.name}',
        '--working-directory', str(cwd),
        '--property=Restart=no' if srv.recipe_revision and not srv.autostart else '--property=Restart=on-failure',
        '--property=RestartSec=5s',
        '--property=TimeoutStopSec=20s',
        '--property=KillMode=mixed',
        '--property=UMask=0077',
    ]
    if srv.managed:
        cmd.extend(['--property=TasksMax=256', '--property=MemoryMax=25%', '--property=LimitCORE=0',
                    '--property=NoNewPrivileges=yes'])
    elif srv.recipe_revision:
        cmd.extend(['--property=NoNewPrivileges=yes', '--property=LimitCORE=0'])
    cmd.extend(['--', *command])

    runtime.command(cmd, timeout=15)

    if wait_seconds > 0:
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if check_health(srv, timeout=1.0):
                break
            state = _unit_states([srv.unit]).get(srv.unit, {}).get('ActiveState', 'inactive')
            if state == 'failed':
                break
            time.sleep(0.3)

    return status_records(mcp_only=mcp_only)[name]


@runtime.locked('mcp')
def stop(name: str, *, mcp_only=False) -> None:
    _stop(name, mcp_only)


def _stop(name, mcp_only):
    srv = _server(name, mcp_only=mcp_only)
    runtime.command(['systemctl', '--user', 'stop', srv.unit], check=False)
    runtime.command(['systemctl', '--user', 'reset-failed', srv.unit], check=False)


@runtime.locked('mcp')
def restart(name: str, *, wait_seconds: float = 8.0, mcp_only=False) -> dict:
    _stop(name, mcp_only)
    return _start(name, wait_seconds, mcp_only)


def start_all(*, autostart_only: bool = False, wait_seconds: float = 8.0) -> list[dict]:
    results = []
    for name in mcp_names(autostart_only=autostart_only):
        try:
            results.append(start(name, wait_seconds=wait_seconds, mcp_only=True))
        except ShooError as exc:
            results.append({'name': name, 'state': 'error', 'healthy': False, 'error': str(exc), 'endpoint': ''})
    return results


def stop_all() -> None:
    for name in mcp_names():
        stop(name, mcp_only=True)


def logs(name: str, lines: int = 40, *, mcp_only=False) -> str:
    srv = _server(name, mcp_only=mcp_only)
    return runtime.command(
        ['journalctl', '--user', '-u', srv.unit, '-n', str(lines), '--no-pager', '-o', 'cat'],
        timeout=5,
        check=False,
    ).stdout
