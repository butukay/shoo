"""Audit an export or the Git index. Report paths and rules, never matched secrets."""

from pathlib import Path, PurePosixPath

import subprocess
import argparse
import sys
import os
import re

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {
    '': {'.gitignore', 'LICENSE', 'README.md', 'CONTRIBUTING.md', 'CHANGELOG.md', 'SECURITY.md',
         'recipes.toml', 'install.py'},
    'bin': {'shoo'},
    'config': {'desktop.toml'},
    'contrib': {'configure-waybar', 'shoo-power', 'shoo-session.service', 'shoo-gateway.service',
                'shoo.desktop', 'waybar.css', 'waybar.json'},
}
TYPES = {'.github': {'.yml', '.yaml', '.md'}, 'shoo': {'.py'}, 'tests': {'.py'}, 'scripts': {'.py'},
         'registry': {'.toml', '.lock'}, 'docs': {'.md', '.toml', '.json', '.gif', '.png'}}
RULES = {
    'private key': rb'-----BEGIN (?:OPENSSH |RSA |EC |PGP |ENCRYPTED )?(?:PRIVATE|SECRET) KEY',
    'access token': rb'\b(?:gh[pousr]_[A-Za-z0-9]{32,}|github_pat_[a-z\d_]{40,}|hf_[a-z\d]{28,}|sk-[a-z\d_-]{30,}|AKIA[A-Z\d]{16})',
    'credential URL': rb'https?://[^/\s"<>]+:[^/\s"<>]+@',
    'personal home': rb'/(?:home|Users)/[A-Za-z0-9_-]+/',
    'literal credential': rb"""(?m)^\s*(?:password|api_key|access_token|private_key|client_secret)\s*[:=]\s*['"][^'"\r\n]{12,}['"]""",
}
LIMIT = 2 * 1024**2


def files(staged):
    if staged:
        entries = subprocess.check_output(['git', 'ls-files', '--stage', '-z'], cwd=ROOT)
        for record in entries.split(b'\0'):
            if record:
                meta, name = record.split(b'\t', 1)
                mode, oid, stage = meta.decode().split()
                yield name.decode(), mode in ('100644', '100755') and stage == '0', oid
    else:
        for path in ROOT.rglob('*'):
            if path.is_symlink() or path.is_file():
                yield path.relative_to(ROOT).as_posix(), not path.is_symlink(), None


def read(name, oid):
    if not oid:
        path = ROOT / name
        return path.read_bytes() if path.stat().st_size <= LIMIT else None
    if int(subprocess.check_output(['git', 'cat-file', '-s', oid], cwd=ROOT)) > LIMIT:
        return None
    return subprocess.check_output(['git', 'cat-file', 'blob', oid], cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--staged', action='store_true', help='Read the exact files in the index, including on CI')
    staged = parser.parse_args().staged
    errors, names, docs, pictures = [], set(), {}, set()
    for name, regular, oid in files(staged):
        path = PurePosixPath(name)
        top = path.parts[0] if len(path.parts) > 1 else ''
        names.add(name)
        allowed = name.removeprefix(top + '/') in ALLOWED.get(top, ()) or path.suffix in TYPES.get(top, ())
        if (not regular or not allowed or not re.fullmatch(r'[A-Za-z0-9./_+@-]+', name)
                or any(p.startswith('.') and p not in ('.github', '.gitignore') for p in path.parts)):
            errors.append(f'{name!r} · unexpected path, link or nested repository')
            continue
        data = read(name, oid)
        if data is None:
            errors.append(f'{name} · file exceeds 2 MiB')
            continue
        if path.suffix in ('.png', '.gif'):
            expected = b'\x89PNG\r\n\x1a\n' if path.suffix == '.png' else b'GIF8'
            if not name.startswith('docs/screens/') or not data.startswith(expected):
                errors.append(f'{name} · unexpected media')
            pictures.add(name)
            continue
        if b'\0' in data:
            errors.append(f'{name} · unexpected binary')
        for rule, pattern in RULES.items():
            if re.search(pattern, data, re.I):
                errors.append(f'{name} · {rule}')
        if path.suffix == '.md':
            docs[name] = data.decode()
    for name in sorted(ALLOWED[''] - names):
        errors.append(f'{name} · missing release file')
    for name, body in docs.items():
        for link in re.findall(r'\]\(([^)]+)\)', body):
            if link.startswith(('https://', 'http://', '#')):
                continue
            key = os.path.normpath(Path(name).parent / link.split('#')[0])
            if key not in names and not any(p.startswith(key + '/') for p in names):
                errors.append(f'{name} · missing local link {key!r}')
            pictures.discard(key)
    errors.extend(f'{name} · unreferenced media' for name in sorted(pictures))
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        return 1
    print(f'Checked {len(names)} files for unexpected paths, large files, likely secrets and broken local links.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
