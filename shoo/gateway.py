"""One loopback HTTP listener. Inference and MCP keep their native wire protocols."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit
from email.parser import BytesParser
from email import policy
from pathlib import Path

import http.client
import threading
import tempfile
import secrets
import signal
import base64
import time
import json
import hmac
import os
import re

from . import ShooError, model_settings, transports, resources, runtime, catalog, image, gpu, mcp

DEFAULT_HOST = '127.0.0.1'
DEFAULT_PORT = 8410
MAX_OUTPUT_TOKENS = {'PrismML': 16384, 'Glimmer': 32768, 'vLLM': 32768, 'Ollama': 32768, 'llama.cpp': 16384}
MAX_BODY = 64 * 1024 * 1024
ALLOWED_HEADERS = ('Authorization', 'Content-Type', 'Accept', 'X-Shoo-Instance', *transports.MCP_HEADERS)
ROUTES = {'/chat/completions': 'chat', '/completions': 'chat',
          '/images/generations': 'image', '/audio/transcriptions': 'speech'}
PROXY_TIMEOUT = 600

_lock = threading.Lock()
_devices_cache = None
_upstream_id_cache = {}


def gateway_address():
    settings = catalog.config().get('gateway', {})
    host = str(settings.get('host', DEFAULT_HOST))
    port = int(settings.get('port', DEFAULT_PORT))
    if host not in transports.LOCAL_HOSTS or not 1 <= port <= 65535:
        raise ShooError('Use 127.0.0.1 and a valid port for the gateway.')
    return DEFAULT_HOST, port


def gateway_endpoint():
    host, port = gateway_address()
    return f'http://{host}:{port}/v1'


def automatic():
    # Earlier user configs keep manual startup until they explicitly opt in.
    return catalog.config().get('gateway', {}).get('autostart') is True


def _marker(port):
    return runtime.RUNTIME / f'gateway-{port}.json'


def _ours(port):
    """Check kernel ownership without sending a probe or credentials to a foreign listener."""
    try:
        record = runtime.read_json(_marker(port), {})
        if record:
            pid, inode = int(record['pid']), str(int(record['socket']))
            task = Path('/proc', str(pid))
            if task.stat().st_uid == os.getuid() and os.readlink(task / 'fd' / str(int(record['fd']))) == f'socket:[{inode}]':
                with Path('/proc/net/tcp').open() as table:
                    owners = {r[9] for r in map(str.split, table) if len(r) > 9
                              and r[1] == f'0100007F:{port:04X}' and r[3] == '0A'}
                if owners == {inode}:
                    return True
    except (OSError, KeyError, TypeError, ValueError):
        pass
    # A user unit from an older checkout has no socket marker.
    unit = runtime.command(['systemctl', '--user', 'show', '-p', 'ControlGroup', '--value',
                            'shoo-gateway.service'], timeout=4, check=False)
    try:
        transports.check_peer(port, unit.stdout.strip())
    except ShooError:
        return False
    return True


def ensure(*, backend_port=None):
    """Start a transient API on explicit launch, retaining an existing Shoo listener."""
    if not automatic():
        return
    host, port = gateway_address()
    if port == backend_port:
        raise ShooError('The API and backend need separate ports. Change [gateway].port.')
    with runtime.locked('gateway-start'):
        if not runtime.available(port):
            if _ours(port):
                return
            raise ShooError(f'Another listener owns {host}:{port}. Change [gateway].port or disable autostart.')
        unit = f'shoo-api-{port}.service'
        runtime.command(['systemd-run', '--user', '--collect', '--unit', unit, '--service-type=notify',
                         '--property=TimeoutStartSec=10', '--property=NoNewPrivileges=yes',
                         '--property=UMask=0077', *runtime.unit_paths(), '--', str(runtime.BIN), 'gateway',
                         '--host', host, '--port', str(port)], timeout=15)
        if not _ours(port):
            raise ShooError(f'The local API did not start. Check journalctl --user -u {unit}.')


def _cached_devices():
    global _devices_cache
    with _lock:
        if _devices_cache is not None:
            return _devices_cache
    devices, _ = gpu.read()
    if devices:
        with _lock:
            _devices_cache = devices
    return devices


def _canonical_id(model_id):
    if model_id == catalog.GPT_OSS_HERETIC_ALIAS:
        return catalog.GPT_OSS_UNCENSORED
    return model_id


def _context_length(model, device, options):
    schema = model_settings.fields(model, device)
    field = schema.get('context')
    value = options.get('context') if isinstance(options, dict) and 'context' in options else (field.default if field else None)
    if isinstance(value, int) and value > 0:
        return value
    return {'PrismML': 49152, 'Glimmer': 524288, 'vLLM': 128000, 'Ollama': 32768, 'llama.cpp': 16384}.get(model.engine, 32768)


def _reference_device(model, devices, active_record):
    by_uuid = {device.uuid: device for device in devices}
    if (active_record and active_record.get('gpu') == 'cpu' or not active_record and
            model.settings.get('package', {}).get('requirements', {}).get('device') == 'cpu'):
        return gpu.cpu()
    if active_record and active_record.get('gpu') in by_uuid:
        return by_uuid[active_record['gpu']]
    primary = model.settings.get('primary_gpu')
    if primary and primary in by_uuid:
        return by_uuid[primary]
    long_gpu = model.settings.get('long_gpu')
    if long_gpu and long_gpu in by_uuid:
        return by_uuid[long_gpu]
    return devices[0] if devices else None


def _records(*, health=False):
    # A benchmark reservation is not a public inference endpoint.
    return [record for record in runtime.instances(health=health) if not record.get('owner')]


def _ready(record):
    return record.get('state') == 'active' and record.get('ready') is not False


def _package_aliases(models):
    # Existing IDs, human-readable local aliases and protocol selectors keep priority.
    reserved = {'auto', 'default', 'whisper-1', *models}
    for model in models.values():
        if not model.settings.get('package'):
            reserved.add(model.label)
            if model.engine == 'Ollama':
                reserved.add(model.ollama_tag)
    aliases = {}
    for model in models.values():
        name = model.settings.get('package', {}).get('id')
        if name and name not in reserved:
            aliases.setdefault(name, []).append(model)
    return aliases


def _pick_best_record(candidates, models, devices):
    active = [item for item in candidates if _ready(item)]
    pool = active or candidates
    if len(pool) == 1:
        return pool[0]

    def context(rec):
        model = models.get(rec['model']) or models[_canonical_id(rec['model'])]
        return _context_length(model, _reference_device(model, devices, rec), rec.get('options') or {})

    return max(pool, key=context)


def _upstream_model_id(model, record):
    if model.engine == 'Ollama':
        return model.ollama_tag
    if model.engine in {'PrismML', 'Glimmer'}:
        return model.id
    if model.engine == 'llama.cpp':
        return model.label
    if model.engine == 'vLLM':
        cache_key = (record.get('unit'), record.get('port'))
        with _lock:
            cached = _upstream_id_cache.get(cache_key)
        if cached:
            return cached
        try:
            payload = json.loads(runtime.request(record['port'], '/v1/models', timeout=2, cgroup=record.get('cgroup')))
            data = payload.get('data') or []
            if data and isinstance(data[0], dict) and data[0].get('id'):
                served = str(data[0]['id'])
                with _lock:
                    _upstream_id_cache[cache_key] = served
                return served
        except (ShooError, OSError, ValueError, TypeError, AttributeError, http.client.HTTPException):
            pass
        # The legacy HyperQwen shell launcher explicitly sets this served-model-name.
        return 'qwen3.8-27b' if model.id.startswith('hyperqwen') else model.id
    return model.id


def _record_caps(record, models):
    model = models.get(_canonical_id(record['model']))
    return (record.get('capabilities') or catalog.capabilities(model, record.get('options'))) if model else []


def build_model_list(capability=None, *, concrete=False):
    records = _records()
    devices = _cached_devices()
    models = catalog.discover()
    if any(r['model'] == 'hyperqwen-original' for r in records) and 'hyperqwen-original' not in models:
        original = catalog.discover(include_alternates=True).get('hyperqwen-original')
        if original:
            models = models | {'hyperqwen-original': original}
    aliases = {} if concrete else _package_aliases(models)
    groups = {}
    for model in models.values():
        name = model.settings.get('package', {}).get('id')
        groups.setdefault(name if name in aliases else model.id, []).append(model)
    items = []
    now = int(time.time())
    for name, variants in groups.items():
        by_id = {_canonical_id(m.id): m for m in variants}
        candidates = [rec for rec in records if _canonical_id(rec['model']) in by_id
                      and rec['state'] in {'active', 'activating'}]
        if candidates:
            matching = [rec for rec in candidates if not capability or capability in _record_caps(rec, by_id)]
            if not matching:
                continue
            active = _pick_best_record(matching, models, devices)
            model = by_id[_canonical_id(active['model'])]
            device = _reference_device(model, devices, active)
            options = active.get('options') or {}
            caps = list(dict.fromkeys(cap for rec in candidates if _ready(rec) == _ready(active)
                                      for cap in _record_caps(rec, by_id)))
        else:
            active = None
            model = variants[0]
            device = _reference_device(model, devices, None)
            options = runtime.model_options(model, device)
            caps = catalog.capabilities(model, options)
            for other in variants[1:]:
                more = catalog.capabilities(other, runtime.model_options(other, device))
                caps.extend(cap for cap in more if cap not in caps)
        is_running = bool(active and _ready(active))
        if capability and capability not in caps:
            continue
        metadata = {'display_name': model.label, 'engine': model.engine, 'capabilities': caps,
                    'running': is_running, 'state': active['state'] if active else 'stopped'}
        if name in aliases:
            metadata.update(display_name=model.settings['package'].get('label', name),
                            variants=[variant.id for variant in variants])
        if active:
            if active.get('split'):
                metadata['split'] = active['split']
            metadata.update(gpu=active.get('gpu'), backend_port=active.get('port'),
                            instance=active.get('instance'), loaded=active.get('loaded'), busy=active.get('busy'))
        entry = {'id': name, 'object': 'model', 'created': now, 'owned_by': 'shoo',
                 'input_modalities': ['audio'] if 'speech' in caps else ['text'],
                 'output_modalities': ['image'] if 'image' in caps else ['text'], 'metadata': metadata}
        if 'chat' in caps:
            context = _context_length(model, device, options)
            entry.update(context_length=context, max_completion_tokens=min(MAX_OUTPUT_TOKENS.get(model.engine, 16384), context))
        if 'vision' in caps:
            entry['input_modalities'].append('image')
        if model.id == 'bonsai-2.5-27b':
            entry['reasoning'] = True
            entry['supported_reasoning_levels'] = ['low', 'medium', 'xhigh']
            entry['default_reasoning_level'] = 'medium'
        elif model.id == 'muse-glimmer-1.5-30b':
            entry['reasoning'] = True
            entry['supported_reasoning_levels'] = ['low', 'medium', 'high', 'xhigh']
            entry['default_reasoning_level'] = options.get('reasoning_effort', 'high')
        elif model.engine in {'vLLM', 'Ollama'}:
            entry['reasoning'] = True
        items.append(entry)
    return items


def resolve_target(requested_model, capability='chat', instance=None):
    from . import weight_recipes

    if requested_model is not None and not isinstance(requested_model, str):
        return None, None, (400, 'invalid_model', 'Expected a model id.')
    models = catalog.discover(include_alternates=True)
    records = [rec for rec in _records() if rec['state'] in ('active', 'activating')
               and (not instance or rec.get('instance') == instance)]

    def supports(record):
        model = models.get(record['model'])
        return model and capability in (record.get('capabilities') or catalog.capabilities(model, record.get('options')))

    automatic = (not requested_model or requested_model in ('auto', 'default')
                 or capability == 'speech' and requested_model == 'whisper-1')
    if not automatic:
        target = (models.get(requested_model) or models.get(_canonical_id(requested_model))
                  or weight_recipes.match(models, requested_model))
        targets = [target] if target else _package_aliases(models).get(requested_model)
        if not targets:
            targets = [item for item in models.values() if item.label == requested_model
                       or (item.engine == 'Ollama' and item.ollama_tag == requested_model)]
            if len(targets) > 1:
                return None, None, (400, 'ambiguous_model', 'Specify a unique model id.')
        if not targets and capability in ('chat', 'vision'):
            matches = [models[r['model']] for r in records if supports(r) and _ready(r)
                       and _upstream_model_id(models[r['model']], r) == requested_model]
            targets = matches if len(matches) == 1 else []
        if not targets:
            return None, None, (404, 'model_not_found', 'Model not found in Shoo.')
        selected = {_canonical_id(item.id) for item in targets}
        records = [rec for rec in records if _canonical_id(rec['model']) in selected]
        if (records and not any(map(supports, records))) or (
                not records and not any(capability in catalog.capabilities(item, runtime.model_options(item))
                                        for item in targets)):
            return None, None, (400, 'unsupported_capability', f'The selected model does not support {capability}.')
    candidates = [rec for rec in records if supports(rec)]
    ready = [rec for rec in candidates if _ready(rec)]
    if not ready:
        if candidates:
            return None, None, (503, 'model_loading', 'Model is still starting.')
        return None, None, (503, 'model_not_running', f'No matching {capability} instance is running.')
    if len(ready) > 1 and (automatic or capability in ('image', 'speech')):
        return None, None, (400, 'ambiguous_model', 'Specify a unique model or X-Shoo-Instance.')
    record = (ready[0] if len(ready) == 1
              else _pick_best_record(ready, models, _cached_devices()))
    return models[record['model']], record, None


def _select(data, fields):
    return {key: data.get(key) for key in fields}


def _resources():
    data = resources.snapshot()
    cards = []
    for card in data.get('gpus', []):
        fields = ('index', 'name', 'uuid', 'vendor', 'total', 'used', 'free', 'unattributed',
                  'utilization', 'temperature', 'limit', 'draw')
        cards.append(_select(card, fields) | {'partial': bool(card.get('errors'))})
    return {'gpus': cards, 'cpu': data.get('cpu'), 'partial': bool(data.get('errors')),
            'ram': _select(data.get('ram', {}), ('available', 'total', 'swap_free', 'swap_total'))}


def _speech_model(body, content_type):
    if content_type.lower().startswith('multipart/form-data'):
        envelope = b'Content-Type: ' + content_type.encode('ascii') + b'\r\n\r\n'
        request = BytesParser(policy=policy.default).parsebytes(envelope + body)
        if not request.is_multipart() or request.defects:
            raise ValueError
        fields = [part for part in request.iter_parts()
                  if part.get_param('name', header='Content-Disposition') == 'model']
        if len(fields) > 1:
            raise ValueError
        if fields:
            return fields[0].get_payload(decode=True).decode('utf-8')
    return None


def _chat_mode(payload):
    vision = False
    for message in payload.get('messages', []):
        if not isinstance(message, dict):
            raise ValueError
        parts = message.get('content')
        if not isinstance(parts, list):
            continue
        for part in parts:
            if not isinstance(part, dict):
                raise ValueError
            if part.get('type') in ('text', 'refusal'):
                continue
            url = part.get('image_url', {})
            if part.get('type') != 'image_url' or not isinstance(url, dict):
                raise ValueError
            value = url.get('url', '')
            if not isinstance(value, str) or not re.match(r'data:image/(?:jpeg|png|webp|gif);base64,', value):
                raise ValueError
            base64.b64decode(value.partition(',')[2], validate=True)
            vision = True
    return 'vision' if vision else 'chat'


def _mcp_key():
    return runtime.RUNTIME / 'mcp.key'


def _provision_token():
    path = _mcp_key()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        transports.read_key(path)
    else:
        with os.fdopen(fd, 'w') as stream:
            stream.write(secrets.token_urlsafe(36) + '\n')


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    timeout = 30

    def log_message(self, *args):
        pass

    def _begin(self, status, content_type=None, length=None):
        self.sent = True
        self.send_response(status)
        self.send_header('Connection', 'close')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Cache-Control', 'no-store')
        if status == 401:
            self.send_header('WWW-Authenticate', 'Bearer realm="shoo"')
        if self.origin:
            self.send_header('Access-Control-Allow-Origin', self.origin)
            self.send_header('Vary', 'Origin')
            self.send_header('Access-Control-Expose-Headers', 'Mcp-Session-Id, Mcp-Protocol-Version')
            if self.command == 'OPTIONS':
                self.send_header('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS')
                self.send_header('Access-Control-Allow-Headers', ', '.join(ALLOWED_HEADERS))
        if content_type:
            self.send_header('Content-Type', content_type)
        if length is not None:
            self.send_header('Content-Length', str(length))

    def _json(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        self._begin(status, 'application/json; charset=utf-8', len(data))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status, code, message):
        if self.sent:
            return
        if self.is_mcp:
            self._json(status, {'jsonrpc': '2.0', 'error': {'message': message,
                                                            'code': -32600 if status == 400 else -32000}})
        else:
            self._json(status, {'error': {'message': message, 'type': 'server_error' if status >= 500
                                         else 'invalid_request_error', 'code': code}})

    def _read_body(self, limit):
        def read(size):
            if size > limit:
                raise OverflowError
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError
            return data

        encoding = self.headers.get('Transfer-Encoding', '').lower()
        if encoding:
            if 'Content-Length' in self.headers or encoding != 'chunked':
                raise ValueError
            result = bytearray()
            while True:
                line = self.rfile.readline(128)
                if not line.endswith(b'\r\n') or not re.fullmatch(rb'[A-Fa-f0-9]+', line[:-2].split(b';')[0]):
                    raise ValueError
                size = int(line[:-2].split(b';')[0], 16)
                if len(result) + size > limit:
                    raise OverflowError
                result.extend(read(size))
                if read(2) != b'\r\n':
                    raise ValueError
                if size == 0:
                    return bytes(result)
        length = self.headers.get('Content-Length', '0')
        if not re.fullmatch('[0-9]{1,20}', length):
            raise ValueError
        return read(int(length))

    def _dispatch(self):
        target = urlsplit(self.path)
        path = target.path.rstrip('/')
        self.is_mcp = path.startswith('/mcp/')
        if target.scheme or target.netloc or target.fragment:
            return self._error(400, 'invalid_request', 'Use a local origin-form request.')
        for name in (*ALLOWED_HEADERS, 'Host', 'Origin', 'Content-Length', 'Transfer-Encoding'):
            values = self.headers.get_all(name, [])
            if len(values) > 1 or any(re.search(r'[\x00-\x1f\x7f]', value) for value in values):
                return self._error(400, 'invalid_header', 'Malformed or repeated HTTP header.')
        port = self.server.server_port
        hosts = {f'{host}:{port}' for host in transports.LOCAL_HOSTS}
        if port == 80:
            hosts.update(transports.LOCAL_HOSTS)
        if self.headers.get('Host', '').lower() not in hosts:
            return self._error(403, 'invalid_host', 'Invalid local Host.')
        cfg = catalog.config().get('gateway', {})
        origin = self.headers.get('Origin')
        if origin is not None:
            allowed = {f'http://{host}' for host in hosts}
            for item in cfg.get('allowed_origins', []):
                if re.fullmatch(r'https?://(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?', item):
                    allowed.add(item)
            if origin not in allowed:
                return self._error(403, 'invalid_origin', 'Origin is not trusted.')
            self.origin = origin
        if self.command == 'OPTIONS':
            self._begin(204, length=0)
            return self.end_headers()
        key = cfg.get('key_file')
        if self.is_mcp:
            key = cfg.get('mcp_key_file') or key or _mcp_key()
        if key:
            token = transports.read_key(catalog.path(key))
            scheme, _, value = self.headers.get('Authorization', '').partition(' ')
            if scheme.lower() != 'bearer' or not hmac.compare_digest(token.encode(), value.encode()):
                return self._error(401, 'unauthorized', 'Bearer token required.')
        if self.is_mcp:
            return self._mcp(path[5:])
        path = path.removeprefix('/v1/') if path.startswith('/v1/') else path.lstrip('/')
        if self.command == 'GET':
            return self._get(path, parse_qs(target.query))
        if self.command != 'POST' or '/' + path not in ROUTES:
            return self._error(404, 'not_found', 'Unknown inference route.')
        self._post('/' + path)

    def _handle(self):
        self.sent = False
        self.origin = None
        self.is_mcp = False
        self.close_connection = True
        try:
            self._dispatch()
        except OverflowError:
            self._error(413, 'request_too_large', 'Request too large.')
        except (ValueError, RecursionError, TypeError):
            self._error(400, 'invalid_request', 'Malformed request.')
        except TimeoutError:
            self._error(504, 'timeout', 'Request timed out.')
        except (ShooError, KeyError, OSError, http.client.HTTPException):
            self._error(502, 'upstream_error', 'Local service unavailable or misconfigured.')

    do_DELETE = do_OPTIONS = do_GET = do_POST = _handle

    def _get(self, path, query):
        if path == 'health':
            running = [_select(rec, ('model', 'label', 'engine', 'gpu', 'port'))
                       for rec in _records() if _ready(rec)]
            return self._json(200, {'status': 'ok', 'endpoint': f'http://{DEFAULT_HOST}:{self.server.server_port}/v1',
                                    'running': running})
        if path == 'resources':
            return self._json(200, _resources())
        if path == 'instances':
            fields = ('instance', 'model', 'label', 'engine', 'gpu', 'capabilities', 'state', 'ready', 'busy', 'loaded')
            data = [_select(rec, (*fields, 'split') if rec.get('split') else fields) for rec in _records(health=True)]
            return self._json(200, {'object': 'list', 'data': data})
        if path == 'models':
            capability = query.get('capability', [None])[0]
            if capability not in (None, 'chat', 'image', 'vision', 'speech'):
                raise ValueError
            return self._json(200, {'object': 'list', 'data': build_model_list(capability)})
        if path.startswith('models/'):
            requested = unquote(path[len('models/'):])
            for item in build_model_list(concrete=requested.startswith('pkg/')):
                if _canonical_id(item['id']) == _canonical_id(requested):
                    return self._json(200, item)
            return self._error(404, 'model_not_found', 'Unknown model.')
        self._error(404, 'not_found', 'Unknown route.')

    def _post(self, path):
        kind = ROUTES[path]
        body = self._read_body(MAX_BODY)
        headers = {'Content-Type': 'application/json'}
        if kind == 'speech':
            headers['Content-Type'] = self.headers.get('Content-Type', 'application/octet-stream')
            requested = _speech_model(body, headers['Content-Type'])
        else:
            payload = json.loads(body.decode())
            if not isinstance(payload, dict):
                raise ValueError
            requested = payload.get('model')
            if kind == 'chat':
                kind = _chat_mode(payload)
        model, record, error = resolve_target(requested, kind, self.headers.get('X-Shoo-Instance'))
        if error:
            return self._error(*error)
        if not record.get('cgroup') or record['port'] == self.server.server_port:
            raise ShooError('Could not verify the local endpoint.')
        if kind == 'image':
            return self._image(payload, record)
        if kind == 'speech':
            key = runtime.key_file(model, record)
            if key:
                headers['Authorization'] = 'Bearer ' + transports.read_key(key)
        else:
            payload['model'] = _upstream_model_id(model, record)
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
            headers['Accept'] = 'text/event-stream' if payload.get('stream') else 'application/json'
        self._proxy(record['port'], '/v1' + path, headers, body, cgroup=record.get('cgroup'))

    def _image(self, payload, record):
        size = payload.get('size', '1024x1024')
        prompt = payload.get('prompt')
        if (not isinstance(prompt, str) or not isinstance(size, str) or not re.fullmatch(r'\d{3,4}x\d{3,4}', size)
                or payload.get('n', 1) != 1 or payload.get('response_format', 'b64_json') != 'b64_json'
                or payload.keys() - {'model', 'prompt', 'size', 'seed', 'n', 'response_format', 'user'}):
            return self._error(400, 'invalid_image_request', 'Use prompt, size (WxH), n=1, seed and b64_json.')
        width, height = map(int, size.split('x'))
        seed = payload.get('seed', -1)
        try:
            image.validate(prompt, width, height, seed, PROXY_TIMEOUT)
        except ShooError as exc:
            return self._error(400, 'invalid_image_request', str(exc))
        with tempfile.TemporaryDirectory(prefix='shoo-image-') as tmp:
            output = Path(tmp) / 'output.png'
            result = image.generate(prompt, output=output, width=width, height=height, seed=seed,
                                    record=record, client=self.connection, timeout=PROXY_TIMEOUT)
            data = base64.b64encode(output.read_bytes()).decode('ascii')
        self._json(200, {'created': int(time.time()), 'data': [{'b64_json': data, 'seed': result['seed']}]})

    def _mcp(self, name):
        if not mcp.NAME_RE.fullmatch(name):
            return self._error(404, 'not_found', 'Unknown MCP server.')
        service = mcp.discover().get(name)
        if (not service and name != 'imagegen') or (service and service.transport != 'stdio' and not service.endpoint):
            return self._error(404, 'not_found', 'Unknown MCP server.')
        headers = {key: self.headers[key] for key in ('Accept', *transports.MCP_HEADERS) if key in self.headers}
        accept = {part.split(';')[0].strip().lower() for part in headers.get('Accept', '').split(',')}
        body = None
        if self.command == 'POST':
            if not {'application/json', 'text/event-stream'} <= accept:
                return self._error(406, 'not_acceptable', 'Accept application/json and text/event-stream.')
            if self.headers.get_content_type() != 'application/json':
                return self._error(415, 'content_type', 'Expected application/json.')
            headers['Content-Type'] = 'application/json'
            body = self._read_body(transports.MAX_RPC)
            if not transports.valid_rpc(json.loads(body.decode())):
                return self._error(400, 'invalid_rpc', 'Expected one MCP JSON-RPC message.')
        elif self.command == 'GET' and 'text/event-stream' not in accept:
            return self._error(406, 'not_acceptable', 'Accept text/event-stream.')
        if service is None:
            model, record, error = resolve_target(None, 'image', self.headers.get('X-Shoo-Instance'))
            if error:
                return self._error(*error)
            group, port, endpoint = record.get('cgroup'), record['port'], '/mcp'
            key = runtime.key_file(model, record)
            if not key:
                raise ShooError('Missing ImageGen key.')
        else:
            try:
                group = mcp.running_group(service)
            except ShooError:
                return self._error(503, 'not_running', 'Start the MCP server in Shoo first.')
            if service.transport == 'stdio':
                return self._proxy(None, '/mcp', headers, body, unix=service.socket)
            port, endpoint = transports.local_endpoint(service.endpoint)
            key = service.key_file
        if port == self.server.server_port or not group:
            raise ShooError('Could not verify the local endpoint.')
        if key:
            headers['Authorization'] = 'Bearer ' + transports.read_key(key)
        self._proxy(port, endpoint, headers, body, cgroup=group)

    def _proxy(self, port, path, headers, body, **transport):
        headers['Connection'] = 'close'
        with transports.connection(port, PROXY_TIMEOUT, client=self.connection, **transport) as conn:
            conn.request(self.command, path, body=body, headers=headers)
            with conn.getresponse() as response:
                if 300 <= response.status < 400:
                    raise ShooError('The gateway does not follow redirects.')
                empty = response.status == 204 or self.is_mcp and response.status == 202
                content_type = response.headers.get_content_type()
                if not empty and content_type not in ('application/json', 'text/event-stream', 'text/plain',
                                                        'text/vtt', 'application/x-subrip', 'application/octet-stream'):
                    content_type = 'application/octet-stream'
                length = 0 if empty else response.length
                self._begin(response.status, None if empty else content_type, length)
                if self.is_mcp:
                    for key in ('Mcp-Session-Id', 'Mcp-Protocol-Version', 'Allow', 'Retry-After'):
                        value = response.getheader(key)
                        if value and re.fullmatch(r'[ -~]{1,4096}', value):
                            self.send_header(key, value)
                if length is None:
                    self.send_header('Transfer-Encoding', 'chunked')
                self.end_headers()
                if empty:
                    return
                while data := response.read1(65536):
                    self.wfile.write(data if length is not None else f'{len(data):x}\r\n'.encode() + data + b'\r\n')
                    self.wfile.flush()
                if length is None:
                    self.wfile.write(b'0\r\n\r\n')


class GatewayServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def server_bind(self):
        self.slots = threading.BoundedSemaphore(64)
        if self.server_address[0] != DEFAULT_HOST:
            raise ShooError('The gateway can only listen on 127.0.0.1.')
        super().server_bind()

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def handle_error(self, request, client_address):
        # Never log bearer tokens, prompts, MCP arguments or traceback locals.
        return


def serve(host=None, port=None):
    default_host, default_port = gateway_address()
    bind_host = default_host if host is None else host
    if bind_host not in transports.LOCAL_HOSTS:
        raise ShooError('The gateway can only listen on 127.0.0.1.')
    bind_host = DEFAULT_HOST
    bind_port = default_port if port is None else int(port)
    if not 0 <= bind_port <= 65535:
        raise ShooError('Invalid local port.')
    cfg = catalog.config().get('gateway', {})
    if not (cfg.get('key_file') or cfg.get('mcp_key_file')):
        _provision_token()
    try:
        server = GatewayServer((bind_host, bind_port), GatewayHandler)
    except OSError as exc:
        raise ShooError(f'Could not start the gateway on {bind_host}:{bind_port} ({exc})') from None

    def stop_handler(_signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)
    marker = _marker(server.server_port)
    try:
        fd = server.socket.fileno()
        runtime.write_json(marker, dict(pid=os.getpid(), socket=os.fstat(fd).st_ino, fd=fd))
        runtime.notify(f'READY=1\nSTATUS=http://{bind_host}:{server.server_port}/v1')
        server.serve_forever(poll_interval=0.25)
    finally:
        marker.unlink(missing_ok=True)
        server.server_close()
    return 0
