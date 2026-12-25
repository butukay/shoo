"""Public recipe files and a single offline catalog. Only fetch and refresh access the network."""

from ipaddress import ip_address, ip_network
from urllib.parse import urlsplit
from pathlib import Path

import http.client
import threading
import hashlib
import tomllib
import socket
import fcntl
import json
import stat
import time
import ssl
import os
import re

from .registry import require, fields, read_limited, SHA256, FILE, ID
from .sources import REPOSITORY, COMMIT
from . import ShooError

MAX_FILE = 64 << 10
MAX_INDEX = 256 << 10
MAX_SNAPSHOT = 8 << 20
MAX_RECIPES = 256
LABEL = r'[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?'
HOST = rf'(?:{LABEL}\.)+[A-Za-z]{{2,63}}'
GITHUB = re.compile(rf'github/({REPOSITORY})(?:@({FILE}))?(?:/(.+))?')
NAT64 = ip_network('64:ff9b::/96')


def is_remote(reference):
    return isinstance(reference, str) and reference.startswith(('https://', 'github/'))


def _path(name):
    require(isinstance(name, str) and name.endswith('.toml') and len(name) <= 1024
            and all(re.fullmatch(FILE, p) and '..' not in p for p in name.split('/')),
            'Choose a relative TOML path without traversal or URL escapes.')
    return name


def _parse(reference, default='recipe.toml'):
    require(is_remote(reference) and reference.isascii() and len(reference) <= 1536
            and reference.isprintable() and not any(c in reference for c in ' ?#%\\'),
            'Use a public HTTPS recipe URL or github/OWNER/REPO@REF/path.toml.')
    if reference.startswith('https://'):
        try:
            url = urlsplit(reference)
        except ValueError:
            raise ShooError('Malformed recipe URL.') from None
        host = url.netloc.lower()
        require(len(host) <= 253 and re.fullmatch(HOST, host)
                and not host.endswith(('.local', '.localhost', '.lan', '.home.arpa', '.internal', '.onion')),
                'Use a public DNS name without credentials, IP literals or a port.')
        path = url.path.removeprefix('/')
        if host not in ('github.com', 'raw.githubusercontent.com'):
            return '', '', f'https://{host}/{_path(path)}'
        if host == 'github.com':
            match = re.fullmatch(rf'({REPOSITORY})(?:/blob/({FILE})/(.+))?/?', path)
        else:
            match = re.fullmatch(rf'({REPOSITORY})/(?:refs/(?:heads|tags)/)?({FILE})/(.+)', path)
    else:
        match = GITHUB.fullmatch(reference.removesuffix('/'))
    require(match, 'Expected a GitHub repository or a link to a TOML file.')
    repo, ref, path = match.groups()
    repo, ref = repo.removesuffix('.git'), ref or 'HEAD'
    require(re.fullmatch(REPOSITORY, repo) and '..' not in repo + ref and not repo.endswith('.') and not ref.endswith(('.', '.lock')),
            'Invalid GitHub repository or revision.')
    return repo, ref, _path(path or default)


def _public(addr):
    ip = ip_address(addr)
    return (ip.is_global and not ip.is_multicast and not ip.is_reserved
            and (ip.version == 4 or (not ip.ipv4_mapped and not ip.sixtofour and not ip.teredo
                                     and ip not in NAT64 and not ip.scope_id)))


class _PublicHTTPS(http.client.HTTPSConnection):
    """Use exactly the checked address for TCP and the original hostname for TLS."""

    def connect(self):
        records = socket.getaddrinfo(self.host + '.', 443, type=socket.SOCK_STREAM)
        require(records and all(family in (socket.AF_INET, socket.AF_INET6) and _public(addr[0])
                                for family, _, _, _, addr in records),
                'Recipe host resolves to a non-public address.')
        last = None
        for family, kind, proto, _, addr in records:
            remaining = self.deadline - time.monotonic()
            require(remaining > 0, 'Recipe source timed out.')
            sock = socket.socket(family, kind, proto)
            try:
                sock.settimeout(min(self.timeout, remaining))
                sock.connect(addr)
            except OSError as exc:
                sock.close()
                last = exc
                continue
            with sock:
                self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
            require(time.monotonic() < self.deadline, 'Recipe source timed out.')
            return
        raise last


def _request(url, limit, deadline, accept):
    parsed = urlsplit(url)
    # Ignore proxy, key log, custom CA and credential environment variables.
    trust = ssl.get_default_verify_paths()
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    cafile = trust.openssl_cafile if trust.openssl_cafile and os.path.isfile(trust.openssl_cafile) else None
    context.load_verify_locations(cafile=cafile, capath=trust.openssl_capath)
    client = _PublicHTTPS(parsed.netloc, timeout=8, context=context)
    client.deadline = deadline
    try:
        client.request('GET', parsed.path, headers={'User-Agent': 'Shoo-recipes', 'Accept': accept})
        with client.getresponse() as response:
            require(response.status == 200, f'Recipe source returned HTTP {response.status}. Redirects are disabled.')
            length = response.getheader('Content-Length')
            transfer = response.getheader('Transfer-Encoding', '').lower()
            require(not response.getheader('Content-Range') and transfer in ('', 'chunked')
                    and response.getheader('Content-Encoding', 'identity').lower() == 'identity'
                    and (length is None or (not transfer and re.fullmatch(r'[0-9]{1,10}', length)
                                            and 0 < int(length) <= limit)), 'Invalid recipe response or size.')
            data = bytearray()
            while chunk := response.read1(min(65536, limit + 1 - len(data))):
                data.extend(chunk)
                require(len(data) <= limit and time.monotonic() < deadline, 'Recipe request too large or too slow.')
            require(data and (length is None or len(data) == int(length)), 'Incomplete recipe response.')
            return bytes(data)
    finally:
        client.close()


def _get(url, limit, deadline, accept='application/toml, text/plain, */*'):
    # DNS resolution and trickling HTTP headers lack a socket-level wall clock deadline.
    result = []
    end = min(deadline, time.monotonic() + 15)

    def download():
        try:
            result.append(_request(url, limit, end, accept))
        except ShooError as exc:
            result.append(exc)
        except (OSError, ValueError, http.client.HTTPException):
            result.append(ShooError('Unable to fetch public recipe metadata over HTTPS.'))

    require(time.monotonic() < end, 'Recipe source timed out.')
    thread = threading.Thread(target=download, daemon=True)
    thread.start()
    thread.join(max(0, end - time.monotonic()))
    require(result and time.monotonic() < end, 'Recipe source timed out.')
    if isinstance(result[0], ShooError):
        raise result[0]
    return result[0]


def _pinned(reference, default, deadline):
    repo, ref, path = _parse(reference, default)
    if not repo:
        return path
    if not re.fullmatch(COMMIT, ref.lower()):
        url = f'https://api.github.com/repos/{repo}/commits/{ref}'
        commit = _get(url, 64, deadline, 'application/vnd.github.sha').strip()
        require(re.fullmatch(COMMIT.encode(), commit), 'GitHub did not return a full commit SHA.')
        ref = commit.decode()
    return f'github/{repo}@{ref.lower()}/{path}'


def _hash(value):
    require(isinstance(value, str) and re.fullmatch(SHA256, value), 'Expected a lowercase SHA-256 digest.')


def _toml(data):
    try:
        return tomllib.loads(data.decode())
    except (ValueError, RecursionError, OverflowError):
        raise ShooError('Invalid UTF-8 recipe TOML.') from None


def _entry(source, data, expected, limit=MAX_FILE):
    require(0 < len(data) <= limit, 'Invalid recipe size.')
    checksum = hashlib.sha256(data).hexdigest()
    require(not expected or expected == checksum, 'Recipe SHA-256 mismatch.')
    require(_toml(data), 'Empty recipe TOML.')
    return dict(source=source, sha256=checksum, data=data)


def _fetch(source, expected, deadline, limit=MAX_FILE):
    repo, ref, path = _parse(source)
    if repo:
        require(re.fullmatch(COMMIT, ref), 'Unpinned GitHub recipe.')
        path = f'https://raw.githubusercontent.com/{repo}/{ref}/{path}'
    return _entry(source, _get(path, limit, deadline), expected, limit)


def fetch(reference, *, sha256=''):
    """Read a single remote TOML into memory. No cache writes and no nested downloads."""
    if sha256 != '':
        _hash(sha256)
    deadline = time.monotonic() + 30
    return _fetch(_pinned(reference, 'recipe.toml', deadline), sha256, deadline)


def _rows(data):
    body = _toml(data)
    fields(body, ['schema', 'recipes'])
    require(type(body['schema']) is int and body['schema'] == 1, 'Unknown recipe catalog schema.')
    rows = body['recipes']
    require(isinstance(rows, list) and 0 < len(rows) <= MAX_RECIPES, 'Expected 1–256 recipe entries.')
    paths, ids = set(), set()
    for item in rows:
        fields(item, ['id', 'path', 'sha256'])
        key, name = item['id'], _path(item['path'])
        _hash(item['sha256'])
        require(isinstance(key, str) and re.fullmatch(ID, key), 'Invalid recipe ID.')
        require(name not in paths and key not in ids, 'Duplicate recipe path or ID.')
        paths.add(name)
        ids.add(key)
    return rows


def index(folder):
    """Print a deterministic catalog of the public registry/recipes folder only."""
    base = Path(folder).absolute()
    root = base / 'registry/recipes'
    require(not (base / 'registry').is_symlink() and not root.is_symlink() and root.is_dir(),
            'Expected a regular registry/recipes directory.')
    lines = ['schema = 1']
    total = 0
    try:
        for path in sorted(root.glob('*.toml')):
            require(re.fullmatch(ID, path.stem), 'Recipe filenames must be lowercase registry IDs.')
            data = read_limited(path, MAX_FILE)
            total += len(data)
            require(total <= MAX_SNAPSHOT and _toml(data), 'Empty recipe or oversized catalog.')
            lines += ['', '[[recipes]]', f'id = "{path.stem}"', f'path = "registry/recipes/{path.name}"',
                      f'sha256 = "{hashlib.sha256(data).hexdigest()}"']
    except OSError:
        raise ShooError('Cannot read public recipe files. Symlinks are not supported.') from None
    content = '\n'.join(lines) + '\n'
    _rows(content.encode())
    return content


def _cache():
    return Path(os.environ.get('XDG_DATA_HOME', Path.home() / '.local/share')) / 'shoo/recipe-catalog-v1'


def _read(root):
    path = root / 'catalog.json'
    if not os.path.lexists(root):
        return b''
    info = root.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077,
            'Expected a private recipe catalog directory.')
    if not os.path.lexists(path):
        return b''
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077,
            'Expected a private recipe catalog file.')
    return read_limited(path, MAX_SNAPSHOT)


def cached():
    """Recheck the index, relative paths and every checksum entirely offline."""
    try:
        raw = _read(_cache())
        if not raw:
            return []
        saved = json.loads(raw)
        fields(saved, ['source', 'sha256', 'data', 'files'])
        source = saved['source']
        repo, ref, _ = _parse(source)
        require(not repo or re.fullmatch(COMMIT, ref), 'Unpinned GitHub catalog.')
        _hash(saved['sha256'])
        body = _entry(source, saved['data'].encode(), saved['sha256'], MAX_INDEX)
        rows = _rows(body['data'])
        files = saved['files']
        require(isinstance(files, dict) and files.keys() == {r['id'] for r in rows}, 'Invalid recipe snapshot.')
        base = source.rsplit('/', 1)[0]
        return [dict(id=r['id'], **_entry(f'{base}/{r["path"]}', files[r['id']].encode(), r['sha256'])) for r in rows]
    except (OSError, TypeError, KeyError, ValueError, RecursionError, AttributeError):
        raise ShooError('Unable to read the local recipe catalog. Refresh it from a trusted source.') from None


def refresh(reference, *, sha256='', validate=None):
    """Fetch one index and its relative files. Commit a complete snapshot or leave the old one intact."""
    from .power import durable

    if sha256 != '':
        _hash(sha256)
    root = _cache()
    try:
        previous = _read(root)
        deadline = time.monotonic() + 90
        source = _pinned(reference, 'recipes.toml', deadline)
        catalog = _fetch(source, sha256, deadline, MAX_INDEX)
        base = source.rsplit('/', 1)[0]
        entries = []
        size = 0
        for row in _rows(catalog['data']):
            item = _fetch(f'{base}/{row["path"]}', row['sha256'], deadline)
            size += len(item['data'])
            require(size <= MAX_SNAPSHOT, 'Recipe catalog is too large.')
            if validate:
                validate(item['data'])
            entries.append(dict(id=row['id'], **item))
        snapshot = catalog | dict(data=catalog['data'].decode(), files={e['id']: e['data'].decode() for e in entries})
        require(len(json.dumps(snapshot, ensure_ascii=False).encode()) <= MAX_SNAPSHOT, 'Recipe catalog is too large.')
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            require(_read(root) == previous, 'The recipe catalog changed during refresh. Try again.')
            durable(root / 'catalog.json', snapshot)
        finally:
            os.close(fd)
        return entries
    except OSError:
        raise ShooError('Unable to update the local recipe catalog.') from None
