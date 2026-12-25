"""Read personal service recipes. This loader has no package or import entry point."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import tomllib
import stat
import os
import re

from . import ShooError, transports, catalog

_FIELDS = {'kind', 'command', 'cwd', 'transport', 'endpoint', 'health', 'description', 'env', 'key_file', 'autostart'}
_LIMIT = 65536


@contextmanager
def _directory():
    # Pin each parent while opening the next component.
    directory = catalog.CONFIG.with_name('recipes')
    if not directory.is_absolute() or '..' in directory.parts:
        raise ShooError('Use an absolute XDG_CONFIG_HOME for service recipes.')
    flags = os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open('/', flags)
    try:
        try:
            for part in directory.parts[1:]:
                previous, fd = fd, os.open(part, flags, dir_fd=fd)
                os.close(previous)
        except FileNotFoundError:
            yield None
            return
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise ShooError('Use a recipes directory you own without group or public write access.')
        yield fd
    finally:
        os.close(fd)


def _read(fd, filename):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    source = os.open(filename, flags, dir_fd=fd)
    try:
        info = os.fstat(source)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_mode & 0o022 or info.st_nlink != 1):
            raise ShooError('Use a regular file you own without links or shared write access.')
        raw = os.read(source, _LIMIT + 1)
        if len(raw) > _LIMIT:
            raise ShooError('Service recipes are limited to 64 KiB.')
        if len(raw) != info.st_size:
            raise ShooError('The service recipe changed during reading.')
    finally:
        os.close(source)
    try:
        data = tomllib.loads(raw.decode())
    except (ValueError, RecursionError):
        raise ShooError('Invalid service TOML.') from None
    if data.get('kind') != 'service' or data.keys() - _FIELDS:
        raise ShooError('Expected kind = "service" and only supported service fields.')
    for field in data.keys() - {'command', 'env', 'autostart'}:
        if not isinstance(data[field], str) or not data[field].isprintable():
            raise ShooError(f'Use a single line of text for {field}.')
    return data, sha256(raw).hexdigest()


def _service(name, data, revision):
    from .mcp import MCPServer

    argv = data.get('command')
    if (not isinstance(argv, list) or not argv or len(argv) > 256
            or not all(isinstance(part, str) and part.isprintable() for part in argv)):
        raise ShooError('Use an argument array for command.')
    executable = argv[0]
    if (not executable.strip() or executable.startswith('-')
            or '/' not in executable and not re.fullmatch(r'[\w.+-]+', executable)):
        raise ShooError('Provide an executable as the first argument.')
    if Path(executable).name in {'sh', 'bash', 'dash', 'zsh', 'fish', 'sudo', 'pkexec', 'doas', 'su'}:
        raise ShooError('Run the program directly without a shell or privilege helper.')
    for i, arg in enumerate(argv):
        flag, sep, value = arg.partition('=')
        if flag in ('--host', '--bind', '--listen'):
            host = value if sep else (argv[i + 1:i + 2] or [''])[0]
            if host.split(':', 1)[0] not in transports.LOCAL_HOSTS:
                raise ShooError('Service listeners must use a loopback address.')
    cwd = data.get('cwd', '~')
    if not (cwd.startswith(('/', '~/')) or cwd == '~'):
        raise ShooError('Use an absolute directory or ~/ for cwd.')
    endpoint, health = data.get('endpoint', ''), data.get('health', '')
    transport = data.get('transport', 'http' if endpoint else 'process')
    if transport not in ('process', 'stdio', 'http', 'streamable-http'):
        raise ShooError('Choose process, stdio or http for transport.')
    if transport in ('http', 'streamable-http') and not endpoint:
        raise ShooError('An HTTP service needs a loopback MCP endpoint.')
    autostart = data.get('autostart', False)
    if type(autostart) is not bool or autostart and transport == 'process':
        raise ShooError('Only MCP recipes accept autostart = true.')
    key_file = None
    if 'key_file' in data:
        key = data['key_file']
        if transport not in ('http', 'streamable-http') or not key.startswith(('/', '~/')):
            raise ShooError('Use an absolute key_file path or ~/ for HTTP only.')
        key_file = Path(key).expanduser()
    env = data.get('env', {})
    if not isinstance(env, dict) or not all(
            re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key) and isinstance(value, str) and value.isprintable()
            for key, value in env.items()):
        raise ShooError('Use a table of named, single-line strings for env.')
    env = {key: str(Path(value).expanduser()) if value.startswith('~/') else value for key, value in env.items()}
    command = tuple(str(Path(arg).expanduser()) if arg.startswith('~/') else arg for arg in argv)
    return MCPServer(name, command, Path(cwd).expanduser(), endpoint=endpoint, health=health,
                     transport=transport, description=data.get('description', name), env=env,
                     key_file=key_file, autostart=autostart, recipe_revision=revision)


def personal():
    from .mcp import NAME_RE

    result, errors = {}, {}
    try:
        with _directory() as fd:
            if fd is None:
                return result, errors
            for filename in sorted(os.listdir(fd)):
                if not filename.endswith('.toml'):
                    continue
                name = filename[:-5]
                if not NAME_RE.fullmatch(name) or len(name) > 64 or name in ('all', 'imagegen'):
                    errors[''] = 'Use a valid, unreserved service recipe filename.'
                    continue
                try:
                    result[name] = _service(name, *_read(fd, filename))
                except ShooError as exc:
                    errors[name] = f'{filename} · {exc}'
                except OSError:
                    errors[name] = f'{filename} · Cannot safely open this service recipe.'
    except ShooError as exc:
        errors[''] = str(exc)
    except OSError:
        errors[''] = 'Cannot safely open the recipes directory. Check permissions and symbolic links.'
    return result, errors
