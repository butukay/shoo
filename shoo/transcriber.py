"""Loopback Whisper worker. Launch with the engine's Python interpreter."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from email.parser import BytesParser
from email import policy
from pathlib import Path
from io import BytesIO

import threading
import argparse
import secrets
import select
import socket
import stat
import json
import os
import re

MAX_BODY = 64 << 20
HOST = '127.0.0.1'
RATE = 16000


def _token(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('Use a private transcription key file.')
        key = stream.read(8193).removeprefix(b'\xef\xbb\xbf').strip()
        if info.st_size > 8192 or not re.fullmatch(rb'[!-~]+', key):
            raise ValueError('Invalid transcription key.')
        return b'Bearer ' + key


def load_model():
    folder = Path(os.environ['WHISPER_MODEL'])
    if not folder.is_absolute() or not all((folder / f).is_file() for f in ('model.bin', 'config.json', 'tokenizer.json')):
        raise ValueError('Expected an installed CTranslate2 model directory.')
    device = os.environ['WHISPER_DEVICE']
    compute = os.environ['WHISPER_COMPUTE_TYPE']
    supported = {'cpu': ('int8', 'float32'), 'cuda': ('float16', 'int8_float16', 'float32')}
    if compute not in supported.get(device, ()):
        raise ValueError('Unsupported Whisper device or precision.')
    workers = int(os.environ.get('WHISPER_CONCURRENCY', '1'))
    beam = int(os.environ.get('WHISPER_BEAM_SIZE', '1'))
    if not 1 <= workers <= 32 or not 1 <= beam <= 10:
        raise ValueError('Invalid Whisper concurrency or beam size.')
    os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TRANSFORMERS_OFFLINE='1')
    from faster_whisper import WhisperModel

    model = WhisperModel(str(folder), device=device, device_index=0, compute_type=compute,
                         num_workers=workers, local_files_only=True)
    return model, workers, beam


def _deny_external(*args):
    raise PermissionError('External media references are disabled.')


def _decode(data):
    # Use faster-whisper's decoder dependencies to cap the decoded audio as well as the upload.
    import numpy as np
    import av

    options = {'protocol_whitelist': 'none',
               'format_whitelist': 'wav,mp3,ogg,flac,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,aac,mpeg'}
    resampler = av.AudioResampler(format='s16', layout='mono', rate=RATE)
    samples = bytearray()
    with av.open(BytesIO(data), mode='r', container_options=options, io_open=_deny_external) as stream:
        if not stream.streams.audio:
            raise ValueError
        for frame in stream.decode(audio=0):
            frame.pts = None
            for mono in resampler.resample(frame):
                samples.extend(mono.to_ndarray().tobytes())
                if len(samples) > 3600 * RATE * 2:
                    raise OverflowError
        for mono in resampler.resample(None):
            samples.extend(mono.to_ndarray().tobytes())
    if len(samples) > 3600 * RATE * 2:
        raise OverflowError
    if not samples:
        raise ValueError
    return np.frombuffer(samples, dtype=np.int16).astype(np.float32) / 32768.0


def _parts(content_type, body):
    if not content_type.lower().startswith('multipart/form-data'):
        if content_type.partition(';')[0].lower() != 'application/octet-stream' and not content_type.lower().startswith('audio/'):
            raise ValueError
        return body, {}
    envelope = b'Content-Type: ' + content_type.encode('ascii') + b'\r\n\r\n'
    request = BytesParser(policy=policy.default).parsebytes(envelope + body)
    if not request.is_multipart() or request.defects or request.get_content_type() != 'multipart/form-data':
        raise ValueError
    fields = {}
    for part in request.iter_parts():
        name = part.get_param('name', header='Content-Disposition')
        if (part.is_multipart() or part.defects or part.get_content_disposition() != 'form-data'
                or not name or name in fields or len(fields) >= 16 or 'Content-Transfer-Encoding' in part):
            raise ValueError
        content = part.get_payload(decode=True)
        if name != 'file' and len(content) > 8192:
            raise ValueError
        fields[name] = content if name == 'file' else content.decode()
    if not fields.get('file'):
        raise ValueError
    return fields.pop('file'), fields


def _parameters(fields):
    language = fields.get('language')
    if language in ('', 'auto'):
        language = None
    if language and not re.fullmatch('[a-z]{2,3}', language):
        raise ValueError
    options = dict(language=language, initial_prompt=fields.get('prompt'))
    if 'temperature' in fields:
        value = float(fields['temperature'])
        if not 0 <= value <= 1:
            raise ValueError
        options['temperature'] = value
    fmt = fields.get('response_format', 'json')
    if fmt not in ('json', 'text', 'verbose_json') or fields.get('stream', 'false') not in ('false', '0'):
        raise ValueError
    return fmt, options


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _reply(self, status, result):
        plain = isinstance(result, str)
        data = (result if plain else json.dumps(result, ensure_ascii=False, allow_nan=False)).encode()
        self.send_response(status)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Type', 'text/plain; charset=utf-8' if plain else 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_error(self, code, message=None, explain=None):
        self._reply(code, {'error': {'message': self.responses.get(code, ('Request failed',))[0]}})

    def _allowed(self):
        for key in ('Host', 'Authorization', 'Content-Length', 'Content-Type'):
            if len(self.headers.get_all(key, [])) > 1:
                return False
        port = self.server.server_port
        if self.headers.get('Host') not in (f'{HOST}:{port}', f'localhost:{port}') or 'Origin' in self.headers:
            return False
        return secrets.compare_digest(self.headers.get('Authorization', '').encode('latin1'), self.server.bearer)

    def do_GET(self):
        if not self._allowed():
            return self.send_error(401)
        if self.path != '/health':
            return self.send_error(404)
        self._reply(200, dict(status='ok', loaded=True, busy=self.server.active > 0))

    def do_POST(self):
        if not self._allowed():
            return self.send_error(401)
        if self.path not in ('/transcribe', '/v1/audio/transcriptions'):
            return self.send_error(404)
        size = self.headers.get('Content-Length', '')
        if 'Transfer-Encoding' in self.headers or not re.fullmatch('[0-9]{1,12}', size) or not int(size):
            return self.send_error(400)
        if int(size) > MAX_BODY:
            return self.send_error(413)
        server = self.server
        with server.lock:
            busy = server.active >= server.workers
            if not busy:
                server.active += 1
        if busy:
            return self.send_error(429)
        try:
            self._transcribe(int(size))
        finally:
            with server.lock:
                server.active -= 1

    def _transcribe(self, size):
        try:
            payload = self.rfile.read(size)
            if len(payload) != size:
                raise ValueError
            audio, fields = _parts(self.headers.get('Content-Type', 'application/octet-stream'), payload)
            fmt, options = _parameters(fields)
            samples = _decode(audio)
        except OverflowError:
            return self.send_error(413)
        except (ValueError, EOFError, OSError, IndexError, RecursionError):
            return self.send_error(400)
        except Exception:
            return self.send_error(500)
        try:
            segments, info = self.server.model.transcribe(samples, beam_size=self.server.beam, **options)
            texts, rows = [], []
            for segment in segments:
                if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK):
                    return
                texts.append(segment.text)
                if fmt == 'verbose_json':
                    rows.append(dict(id=segment.id, start=segment.start, end=segment.end, text=segment.text))
            text = ''.join(texts).strip()
            result = {'text': text}
            if fmt == 'verbose_json':
                result.update(language=info.language, duration=info.duration, segments=rows)
        except Exception as exc:
            code = 'out of memory' if 'out of memory' in str(exc).lower() else 'transcription failed'
            return self._reply(500, {'error': {'message': code}})
        self._reply(200, text if fmt == 'text' else result)


class Server(ThreadingHTTPServer):
    def __init__(self, port, bearer, model, workers, beam):
        self.bearer, self.model = bearer, model
        self.workers, self.beam = workers, beam
        self.lock = threading.Lock()
        self.active = 0
        self.slots = threading.BoundedSemaphore(workers + 8)
        super().__init__((HOST, port), Handler)

    def process_request(self, request, client_address):
        request.settimeout(30)
        if not self.slots.acquire(blocking=False):
            return self.shutdown_request(request)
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
        # Tracebacks can include request or transcription data.
        pass


def main():
    parser = argparse.ArgumentParser(description='Shoo transcription service')
    parser.add_argument('--host', choices=[HOST], default=HOST)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('Invalid local port.')
    key = _token(os.environ['TRANSCRIBE_API_KEY_FILE'])
    with Server(args.port, key, *load_model()) as server:
        server.serve_forever()


if __name__ == '__main__':
    main()
