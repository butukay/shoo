"""Install a private release from a trusted checkout. Never manage user data or services."""

from contextlib import contextmanager
from pathlib import Path

import subprocess
import tempfile
import hashlib
import fcntl
import stat
import sys
import os
import re

from . import ShooError


LAUNCHER = Path('../lib/shoo/current/bin/shoo')
MODULES = """
__init__ accelerators bench bench_load catalog cli dependencies distribution doctor downloads gateway generate gpu hub
image image_store image_worker interpreters isolation layouts library local_packages mcp model_settings offload
packages power presets python_store recipe_info recipe_sources recipes refs registry registry_sandbox registry_store
resources runtime selection services sources speech_store split storage transcriber transfers transports tui
vllm_store weight_recipes
""".split()


def _files(source):
    yield from ('LICENSE', 'bin/shoo', 'config/desktop.toml', 'recipes.toml', 'registry/engines.toml', 'registry/origins.toml')
    for module in MODULES:
        yield f'shoo/{module}.py'
    for folder in ('accelerators', 'downloads', 'libraries', 'local', 'recipes', 'runtimes'):
        for path in (source / 'registry' / folder).glob('*.toml'):
            if not path.name.startswith('.'):
                yield str(path.relative_to(source))
    yield 'registry/runtimes/whisper-cp314.lock'
    for folder in ('models', 'engines', 'mcp'):
        for package in (source / 'registry' / folder).iterdir():
            if package.name.startswith('.') or not package.is_dir():
                continue
            for entry in (package, *package.glob('versions/*')):
                yield str(entry.relative_to(source) / 'package.toml')
                if (entry / 'install.toml').exists():
                    yield str(entry.relative_to(source) / 'install.toml')


def _stage(source, dest):
    python = sys.executable
    if not python.startswith('/') or any(c.isspace() for c in python) or len(os.fsencode(python)) > 240:
        raise ShooError('Choose a stable Python path without whitespace for the launcher.')
    for name in _files(source):
        path = source / name
        if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
            raise ShooError(f'Expected a regular release file at {path}.')
        data = path.read_bytes()
        if name == 'bin/shoo':
            data = f'#!{python} -IB\n'.encode() + data.partition(b'\n')[2]
        if name.endswith('.py') or name == 'bin/shoo':
            try:
                compile(data, name, 'exec')
            except SyntaxError as exc:
                raise ShooError(f'Invalid release file {name} · {exc}') from None
        target = dest / name
        target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        target.write_bytes(data)
        target.chmod(0o700 if name == 'bin/shoo' else 0o600)


def _validate(dest, scratch):
    # Exercise the new launcher with a clean home. Personal registry extensions
    # and user site packages must not be required for a working installation.
    env = dict(PATH='/usr/bin:/bin', HOME=str(scratch), LANG='C.UTF-8', XDG_RUNTIME_DIR=str(scratch),
               DBUS_SESSION_BUS_ADDRESS='unix:path=/nonexistent')
    for args in (['package', 'validate'], ['recipe', 'index']):
        try:
            proc = subprocess.run([dest / 'bin/shoo', *args], env=env, cwd=dest, capture_output=True, timeout=30)
        except subprocess.TimeoutExpired:
            raise ShooError('Release validation timed out.') from None
        if proc.returncode:
            raise ShooError('Release validation failed · ' + proc.stderr.decode(errors='replace').strip()[-500:])
    if proc.stdout != (dest / 'recipes.toml').read_bytes():
        raise ShooError('Release catalog does not match recipes.toml.')


def _fingerprint(folder):
    digest = hashlib.sha256()
    for path in sorted(folder.rglob('*')):
        name = path.relative_to(folder).as_posix()
        info = path.lstat()
        if info.st_uid != os.getuid() or not (stat.S_ISDIR(info.st_mode) or
                                             stat.S_ISREG(info.st_mode) and info.st_nlink == 1):
            raise ShooError(f'Unexpected file in installed release · {path}')
        # A detached worker started with python -m may create CPython caches.
        if name == 'shoo/__pycache__' and path.is_dir():
            continue
        if re.fullmatch(r'shoo/__pycache__/\w+\.cpython-\d+(\.opt-[12])?\.pyc', name) and path.is_file():
            if path.parent.with_name(path.name.partition('.')[0] + '.py').is_file():
                continue
        digest.update(os.fsencode(name) + b'\0' + str(info.st_mode).encode() + b'\0')
        if path.is_file():
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


@contextmanager
def _locked(*, create):
    local = Path.home().resolve() / '.local'
    for folder in (local, local / 'bin', local / 'lib'):
        if create:
            folder.mkdir(mode=0o700, exist_ok=True)
        if folder.is_symlink() or not folder.is_dir() or folder.stat().st_uid != os.getuid() or folder.stat().st_mode & 0o022:
            raise ShooError(f'Expected a user-owned directory without group or public write access · {folder}')
    fd = os.open(local / 'lib', os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        root, link = local / 'lib/shoo', local / 'bin/shoo'
        if not os.path.lexists(root) and not os.path.lexists(link) and create:
            yield root, link, None
            return
        if not link.is_symlink() or link.readlink() != LAUNCHER:
            raise ShooError(f'No managed Shoo launcher at {link}. Existing files were left alone.')
        if root.is_symlink() or not root.is_dir() or root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
            raise ShooError(f'Invalid private installation · {root}')
        current = root / 'current'
        if not current.is_symlink() or not re.fullmatch('[0-9a-f]{64}', str(current.readlink())) or not current.is_dir():
            raise ShooError(f'Invalid release link · {current}')
        for release in root.iterdir():
            if release == current:
                continue
            if (not re.fullmatch('[0-9a-f]{64}', release.name) or release.is_symlink() or not release.is_dir()
                    or release.name != _fingerprint(release)):
                raise ShooError(f'Unexpected files or local edits in {release}. Back them up and restore the original files.')
        yield root, link, current.readlink()
    finally:
        os.close(fd)


def install(source, *, update=False):
    """Stage and validate everything before changing the active release."""
    source = Path(source).expanduser().resolve(strict=True)
    with _locked(create=not update) as (root, link, old):
        with tempfile.TemporaryDirectory(prefix='.shoo-', dir=root.parent) as tmp:
            scratch = Path(tmp)
            release = scratch / 'release'
            release.mkdir(mode=0o700)
            _stage(source, release)
            _validate(release, scratch)
            key = Path(_fingerprint(release))
            if old == key:
                print(f'Shoo is already current · {link}')
                return
            (scratch / 'current').symlink_to(key)
            if old is None:
                staged = scratch / 'app'
                staged.mkdir(mode=0o700)
                release.rename(staged / key)
                (scratch / 'current').rename(staged / 'current')
                staged.rename(root)
                try:
                    link.symlink_to(LAUNCHER)
                except OSError:
                    root.rename(staged)
                    raise
            else:
                if not (root / key).exists():
                    release.rename(root / key)
                (scratch / 'current').replace(root / 'current')
    print(f'Shoo {"updated" if old else "installed"} · {link}')
    if str(link.parent) not in os.get_exec_path():
        print('Add ~/.local/bin to PATH or run ~/.local/bin/shoo directly.')


def uninstall():
    with _locked(create=False) as (root, link, _):
        with tempfile.TemporaryDirectory(prefix='.shoo-', dir=root.parent) as tmp:
            retired = Path(tmp) / 'app'
            root.rename(retired)
            try:
                link.unlink()
            except OSError:
                retired.rename(root)
                raise
    print('Shoo uninstalled. Your configuration, models and service settings are unchanged.')


def add_cli(commands):
    update = commands.add_parser('update', help='Update Shoo from a trusted, unpacked release')
    update.add_argument('source', metavar='DIRECTORY')
    remove = commands.add_parser('uninstall', help='Remove the managed Shoo application and keep user data')
    remove.add_argument('--yes', '-y', action='store_true', help='Skip confirmation')


def run_cli(args):
    if args.action == 'update':
        install(args.source, update=True)
    else:
        if not args.yes:
            if not sys.stdin.isatty():
                raise ShooError('Use shoo uninstall --yes to confirm removal of the application.')
            if input('Remove Shoo and keep your models and settings? [y/N] ').strip().lower() not in ('y', 'yes'):
                return 0
        uninstall()
    return 0
