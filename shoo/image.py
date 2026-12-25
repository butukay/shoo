from pathlib import Path

import http.client
import tempfile
import base64
import math
import time
import json
import os
import re

from . import ShooError, transports, catalog, runtime

DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024
DEFAULT_SEED = -1
DEFAULT_TIMEOUT = 600.0
MAX_PIXELS = 1024 * 1024
MAX_BYTES = 50 * 1024 * 1024
MAX_CHUNK = 1024 * 1024


def active_service(records=None, *, instance=None):
    records = runtime.status_records() if records is None else records
    activating = None
    ready = []
    for record in records.values():
        if record.get('owner') or record.get('engine') != 'ImageGen':
            continue
        if instance and record.get('instance') != instance:
            continue
        if record.get('state') == 'active':
            ready.append(record)
        if record.get('state') == 'activating':
            activating = record
    if len(ready) == 1:
        return ready[0]
    if ready:
        raise ShooError('Several ImageGen instances are running. Select --instance ID from shoo instances.')
    if instance and activating is None:
        raise ShooError('No matching ImageGen instance.')
    if activating is not None:
        raise ShooError(f'{activating["label"]} is starting. Check readiness with shoo status.')
    raise ShooError('No ImageGen model is running. Start one with shoo start <model> <gpu> --wait.')


def api_key(record=None):
    if record:
        model = catalog.discover(include_alternates=True).get(record.get('model'))
        if model is None or not (path := runtime.key_file(model, record)):
            raise ShooError('Missing key for the running ImageGen instance.')
        return transports.read_key(path)
    settings = catalog.config().get('imagegen') or {}
    if not settings.get('key_file'):
        raise ShooError('Set imagegen.key_file in the Shoo configuration.')
    return transports.read_key(catalog.path(settings['key_file']))


def validate(prompt, width, height, seed, timeout):
    prompt = prompt.strip()
    if not prompt or len(prompt) > 16000:
        raise ShooError('Enter a prompt of 1 to 16,000 characters.')
    for label, value in (('Width', width), ('Height', height)):
        if type(value) is not int or not 256 <= value <= 1536 or value % 16:
            raise ShooError(f'{label} must be a multiple of 16 between 256 and 1536.')
    if width * height > MAX_PIXELS:
        raise ShooError('The image may contain up to 1,048,576 pixels.')
    if type(seed) is not int or not -1 <= seed < 2**63:
        raise ShooError('Use -1 for a random seed or an integer from 0 to 2^63-1.')
    if not math.isfinite(timeout) or timeout <= 0:
        raise ShooError('Timeout must be a positive number.')
    return prompt


def rpc(endpoint, token, method, params, request_id, timeout, *, cgroup=None, client=None):
    # ImageGen uses stateless HTTP with JSON responses. Never follow a redirect with a plugin token.
    port, path = transports.local_endpoint(endpoint)
    if path != '/mcp':
        raise ShooError('Invalid ImageGen endpoint.')
    headers = {'Authorization': f'Bearer {token}', 'Content-Type': 'application/json',
               'Accept': 'application/json, text/event-stream'}
    body = json.dumps({'jsonrpc': '2.0', 'id': request_id, 'method': method, 'params': params}).encode()
    try:
        with transports.connection(port, timeout, cgroup=cgroup, client=client) as conn:
            conn.request('POST', path, body=body, headers=headers)
            with conn.getresponse() as response:
                if response.status != 200:
                    raise ShooError(f'ImageGen returned HTTP {response.status}.')
                raw = response.read(transports.MAX_RPC + 1)
        if len(raw) > transports.MAX_RPC:
            raise ShooError('ImageGen response exceeds the size limit.')
        payload = json.loads(raw)
    except (http.client.HTTPException, OSError, ValueError, RecursionError):
        raise ShooError('Could not read the ImageGen response.') from None
    if not transports.valid_rpc(payload) or payload.get('id') != request_id:
        raise ShooError('Invalid MCP response from ImageGen.')
    if 'error' in payload:
        raise ShooError('ImageGen RPC failed.')
    if not isinstance(payload.get('result'), dict):
        raise ShooError('ImageGen returned an empty result.')
    return payload['result']


def extract_tool_result(result, tool_name):
    if result.get('isError'):
        parts = [item.get('text', '') for item in result.get('content', []) if isinstance(item, dict) and item.get('text')]
        message = ' '.join(parts).strip() or f'Tool {tool_name} failed.'
        prefix = f'Error executing tool {tool_name}: '
        if message.startswith(prefix):
            message = message[len(prefix):]
        raise ShooError(f'ImageGen: {message}')
    structured = result.get('structuredContent')
    if isinstance(structured, dict):
        return structured
    for item in result.get('content', []):
        if isinstance(item, dict) and item.get('type') == 'text' and isinstance(item.get('text'), str):
            try:
                parsed = json.loads(item['text'])
            except ValueError:
                continue
            if isinstance(parsed, dict):
                return parsed
    raise ShooError(f'ImageGen returned no metadata for {tool_name}.')


def target_path(output, filename):
    if not isinstance(filename, str) or not re.fullmatch(r'[\w .()-]{1,200}', filename) or filename in {'.', '..'}:
        raise ShooError('ImageGen returned an invalid filename.')
    if output is None:
        return Path.cwd() / filename
    raw = str(output)
    path = Path(raw).expanduser()
    if raw.endswith(os.sep) or (os.altsep and raw.endswith(os.altsep)) or path.is_dir():
        return path / filename
    return path


def download_image(endpoint, token, metadata, destination, timeout, *, overwrite=True, **transport):
    uri = metadata.get('uri')
    size = metadata.get('size')
    chunk_size = metadata.get('chunk_size')
    mime_type = metadata.get('mime_type')
    if not isinstance(uri, str) or not re.fullmatch(r'media://image/[a-f0-9]{32}', uri):
        raise ShooError('ImageGen returned an invalid resource URI.')
    if type(size) is not int or not 0 < size <= MAX_BYTES:
        raise ShooError('Invalid image size from ImageGen.')
    if type(chunk_size) is not int or not 0 < chunk_size <= MAX_CHUNK:
        raise ShooError('Invalid chunk size from ImageGen.')
    if size > 4096 * chunk_size:
        raise ShooError('ImageGen returned too many chunks.')
    if mime_type != 'image/png':
        raise ShooError(f'Unsupported image format {mime_type}.')

    deadline = time.monotonic() + timeout
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.shoo-image-', suffix='.tmp', delete=False) as handle:
            tmp_path = Path(handle.name)
            request_id = 2
            for offset in range(0, size, chunk_size):
                chunk_uri = f'{uri}/{offset}'
                seconds = deadline - time.monotonic()
                if seconds <= 0:
                    raise ShooError('Image download timed out.')
                result = rpc(endpoint, token, 'resources/read', {'uri': chunk_uri}, request_id,
                             min(seconds, 60.0), **transport)
                request_id += 1
                contents = result.get('contents')
                if not isinstance(contents, list) or len(contents) != 1 or not isinstance(contents[0], dict):
                    raise ShooError('Invalid resource chunk from ImageGen.')
                entry = contents[0]
                blob = entry.get('blob')
                if entry.get('uri') != chunk_uri or entry.get('mimeType') != mime_type or not isinstance(blob, str):
                    raise ShooError('ImageGen returned an unexpected resource.')
                try:
                    chunk = base64.b64decode(blob, validate=True)
                except ValueError:
                    raise ShooError('Corrupt image data from ImageGen.') from None
                if len(chunk) != min(chunk_size, size - offset):
                    raise ShooError('Incomplete image chunk from ImageGen.')
                handle.write(chunk)
        if overwrite:
            os.replace(tmp_path, destination)
            tmp_path = None
        else:
            # Atomically publish without replacing a path created during inference.
            os.link(tmp_path, destination)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def release(endpoint, token, uri, *, cgroup=None):
    try:
        rpc(endpoint, token, 'tools/call', {'name': 'release_media', 'arguments': {'uri': uri}}, 999, 15.0, cgroup=cgroup)
    except ShooError:
        pass


def generate(prompt, *, output=None, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT,
             seed=DEFAULT_SEED, timeout=DEFAULT_TIMEOUT, record=None, token=None, client=None, overwrite=True):
    prompt = validate(prompt, width, height, seed, timeout)
    record = active_service() if record is None else record
    cgroup = record.get('cgroup')
    if not cgroup and token is None:
        raise ShooError('Could not verify the ImageGen port owner.')
    token = api_key(record) if token is None else token
    endpoint = record['endpoint']
    if 'port' in record and transports.local_endpoint(endpoint)[0] != record['port']:
        raise ShooError('The ImageGen port does not match the instance.')

    deadline = time.monotonic() + timeout
    result = rpc(
        endpoint,
        token,
        'tools/call',
        {
            'name': 'generate_image',
            'arguments': {'prompt': prompt, 'width': width, 'height': height, 'seed': seed},
        },
        1,
        timeout,
        cgroup=cgroup, client=client,
    )
    metadata = extract_tool_result(result, 'generate_image')
    uri = metadata.get('uri')
    try:
        destination = target_path(output, metadata.get('filename'))
        download_image(endpoint, token, metadata, destination, deadline - time.monotonic(),
                       overwrite=overwrite, cgroup=cgroup, client=client)
    finally:
        if isinstance(uri, str) and re.fullmatch(r'media://image/[a-f0-9]{32}', uri):
            release(endpoint, token, uri, cgroup=cgroup)

    saved = destination.resolve()
    return {
        'path': str(saved),
        'width': metadata.get('width', width),
        'height': metadata.get('height', height),
        'seed': metadata.get('seed', seed),
        'size': metadata.get('size'),
        'model': metadata.get('model'),
        'label': record.get('label', ''),
    }
