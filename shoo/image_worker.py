"""Shoo's isolated, single-model ImageGen worker. Pipeline imports are deferred until generation."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from io import BytesIO

import importlib.util
import threading
import argparse
import secrets
import base64
import socket
import select
import stat
import time
import math
import json
import sys
import os
import re

MODELS = {
    'klein-4b': dict(repo='Disty0/FLUX.2-klein-4B-SDNQ-4bit-dynamic', quantization='sdnq',
                     offload='model', steps=4, guidance=1.0),
    'krea-2-turbo': dict(repo='OzzyGT/Krea_2_Turbo_sdnq_dynamic_4bit', quantization='sdnq',
                         offload='model', steps=8, guidance=0.0),
    'moss-orbitquant': dict(repo='WaveCut/MOSS-Image-SFT-OrbitQuant-W4A8', loader='orbitquant',
                            cache_index='manifest.json', extra_files=['manifest.json', 'moss_orbitquant.py',
                            'pipeline_moss_image.py', 'requirements.txt', 'SHA256SUMS'], offload='model',
                            steps=50, guidance=3.0, vae_float32=True, parameters=dict(uncond_skip_layers=[22])),
    'moss-bf16': dict(repo='OpenMOSS-Team/MOSS-Image-SFT', custom_pipeline='pipeline_moss_image',
                      steps=50, guidance=3.0, vae_float32=True, parameters=dict(uncond_skip_layers=[22])),
}
HOST = '127.0.0.1'
CHUNK = 512 << 10
MAX_BYTES = 50 << 20
URI = r'media://image/[0-9a-f]{32}'
TOOLS = [
    dict(name='generate_image', description='Generate one PNG.', inputSchema=dict(
        type='object', required=['prompt'], additionalProperties=False,
        properties=dict(prompt=dict(type='string', minLength=1, maxLength=16000),
                        width=dict(type='integer', minimum=256, maximum=1536, multipleOf=16),
                        height=dict(type='integer', minimum=256, maximum=1536, multipleOf=16),
                        seed=dict(type='integer', minimum=-1, maximum=2**63 - 1)))),
    dict(name='release_media', description='Release a generated PNG.', inputSchema=dict(
        type='object', required=['uri'], additionalProperties=False, properties=dict(uri=dict(type='string')))),
]


def _token(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('Expected a private image worker key.')
        key = stream.read(8193).strip()
        if info.st_size > 8192 or not re.fullmatch(rb'[!-~]+', key):
            raise ValueError('Invalid image worker key.')
        return b'Bearer ' + key


def _module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


class Pipeline:
    def __init__(self):
        self.name = os.environ['IMAGEGEN_MODEL']
        self.preset = preset = MODELS[self.name]
        self.offload = os.environ.get('IMAGEGEN_OFFLOAD', preset.get('offload', 'model'))
        self.budget = float(os.environ['IMAGEGEN_VRAM_GB'])
        self.steps = int(os.environ.get('IMAGEGEN_STEPS', preset['steps']))
        self.guidance = float(os.environ.get('IMAGEGEN_GUIDANCE', preset['guidance']))
        revision = os.environ['IMAGEGEN_REVISION']
        if not re.fullmatch('[a-f0-9]{40}', revision) or os.environ.get('IMAGEGEN_GPU', '0') != '0':
            raise ValueError('Expected a pinned snapshot and one visible GPU.')
        if preset.get('loader') or preset.get('custom_pipeline'):
            if os.environ.get('SHOO_IMAGE_APPROVED_REVISION') != revision:
                raise ValueError('Model code needs approval for this revision.')
        if self.offload not in ('model', 'none', 'sequential') or (
                preset.get('loader') == 'orbitquant' and self.offload == 'sequential'):
            raise ValueError('Unsupported image offload mode.')
        if self.steps < 1 or not math.isfinite(self.guidance) or not math.isfinite(self.budget) or self.budget < 1:
            raise ValueError('Invalid image settings.')
        cache = Path(os.environ['IMAGEGEN_CACHE_DIR'])
        self.root = cache / ('models--' + preset['repo'].replace('/', '--')) / 'snapshots' / revision
        if not cache.is_absolute() or not (self.root / preset.get('cache_index', 'model_index.json')).is_file():
            raise ValueError('Missing local image snapshot.')
        self.pipe = None

    def load(self, torch):
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('Expected one CUDA device.')
        fraction = self.budget * 2**30 / torch.cuda.get_device_properties(0).total_memory
        if not 0 < fraction < 1:
            raise ValueError('Invalid CUDA allocator budget.')
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
        if self.preset.get('loader') == 'orbitquant':
            if torch.cuda.get_device_capability(0) < (8, 0):
                raise RuntimeError('OrbitQuant requires compute capability 8.0 or later.')
            loader = _module(self.root / 'moss_orbitquant.py')
            return loader.load_pipeline(str(self.root), device='cuda', offload=self.offload == 'model')
        if self.preset.get('quantization') == 'sdnq':
            import sdnq  # Registers quantization with both transformers and diffusers.
            from diffusers import DiffusionPipeline

            cls = DiffusionPipeline
            dtype = torch.bfloat16
        else:
            cls = _module(self.root / 'pipeline_moss_image.py').MOSSImagePipeline
            dtype = dict(default=torch.bfloat16, vae=torch.float32)
        # The approved MOSS snapshot also embeds the scheduler and transformer implementations.
        pipe = cls.from_pretrained(str(self.root), local_files_only=True, use_safetensors=True, torch_dtype=dtype,
                                   trust_remote_code=bool(self.preset.get('custom_pipeline')))
        if self.preset.get('custom_pipeline'):
            pipe.scheduler = type(pipe.scheduler).from_config(pipe.scheduler.config)
        if self.offload == 'model':
            pipe.enable_model_cpu_offload(gpu_id=0)
        elif self.offload == 'sequential':
            pipe.enable_sequential_cpu_offload(gpu_id=0)
        else:
            pipe.to('cuda:0')
        return pipe

    def render(self, prompt, width, height, seed):
        import torch

        if self.pipe is None:
            self.pipe = self.load(torch)
        generator = torch.Generator('cpu').manual_seed(seed)
        with torch.inference_mode():
            result = self.pipe(prompt, width=width, height=height, generator=generator, num_inference_steps=self.steps,
                               guidance_scale=self.guidance, **self.preset.get('parameters', {}))
        image = result.images[0]
        if image.size != (width, height):
            raise ValueError('Unexpected image dimensions.')
        output = BytesIO()
        image.save(output, format='PNG')
        return output.getvalue()


def _result(data):
    return dict(structuredContent=data, content=[dict(type='text', text=json.dumps(data))])


def _error(text):
    return dict(isError=True, content=[dict(type='text', text=text)])


class Images:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.busy = threading.Lock()
        self.lock = threading.Lock()
        self.media = {}

    def health(self):
        return dict(status='ok', model=self.pipeline.name, offload=self.pipeline.offload,
                    loaded=self.pipeline.pipe is not None, busy=self.busy.locked())

    def expire(self):
        now = time.monotonic()
        with self.lock:
            for uri, (expires, _) in list(self.media.items()):
                if expires <= now:
                    del self.media[uri]

    def read(self, uri):
        match = re.fullmatch(rf'({URI})/([0-9]{{1,8}})', uri) if isinstance(uri, str) else None
        if match:
            offset = int(match[2])
            with self.lock:
                _, data = self.media.get(match[1], (None, b''))
            if offset < len(data) and offset % CHUNK == 0:
                return dict(contents=[dict(uri=uri, mimeType='image/png',
                                           blob=base64.b64encode(data[offset:offset + CHUNK]).decode())])
        raise KeyError

    def call(self, name, args, cancelled):
        if name == 'release_media':
            uri = args.get('uri')
            if set(args) != {'uri'} or not isinstance(uri, str) or not re.fullmatch(URI, uri):
                raise ValueError
            with self.lock:
                return _result(dict(released=self.media.pop(uri, None) is not None))
        if name != 'generate_image' or args.keys() - {'prompt', 'width', 'height', 'seed'}:
            raise ValueError
        prompt, seed = args.get('prompt'), args.get('seed', -1)
        width, height = args.get('width', 1024), args.get('height', 1024)
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 16000:
            return _error('Invalid prompt.')
        if any(type(n) is not int or not 256 <= n <= 1536 or n % 16 for n in (width, height)) or width * height > 2**20:
            return _error('Invalid image dimensions.')
        if type(seed) is not int or not -1 <= seed < 2**63:
            return _error('Invalid seed.')
        if not self.busy.acquire(blocking=False):
            return _error('Image worker is busy.')
        try:
            if seed == -1:
                seed = secrets.randbits(63)
            data = self.pipeline.render(prompt.strip(), width, height, seed)
            if cancelled():
                return _error('Generation cancelled.')
            if len(data) > MAX_BYTES or not data.startswith(b'\x89PNG\r\n\x1a\n'):
                return _error('Invalid image output.')
            key = secrets.token_hex(16)
            uri = 'media://image/' + key
            with self.lock:
                if len(self.media) >= 8 or sum(len(body) for _, body in self.media.values()) + len(data) > MAX_BYTES:
                    return _error('Release previous images and retry.')
                self.media[uri] = (time.monotonic() + 300, data)
            return _result(dict(uri=uri, filename=key + '.png', size=len(data), chunk_size=CHUNK, mime_type='image/png',
                                width=width, height=height, seed=seed, model=self.pipeline.name))
        except Exception as exc:
            if 'out of memory' in str(exc).lower():
                return _error('CUDA out of memory.')
            return _error('Image generation failed.' if self.pipeline.pipe is not None else 'Image pipeline load failed.')
        finally:
            self.busy.release()

    def rpc(self, method, params, cancelled):
        if method == 'initialize':
            version = params.get('protocolVersion')
            if version not in ('2025-03-26', '2025-06-18', '2025-11-25'):
                version = '2025-11-25'
            return dict(protocolVersion=version, capabilities=dict(tools={}, resources={}),
                        serverInfo=dict(name='shoo-image', version='1'))
        if method == 'ping':
            return {}
        if method == 'tools/list':
            return dict(tools=TOOLS)
        if method == 'resources/list':
            return dict(resources=[])
        if method == 'resources/templates/list':
            return dict(resourceTemplates=[dict(name='PNG chunk', mimeType='image/png',
                                                uriTemplate='media://image/{id}/{offset}')])
        if method == 'resources/read':
            return self.read(params.get('uri'))
        if method == 'tools/call' and isinstance(params.get('arguments', {}), dict):
            return self.call(params.get('name'), params.get('arguments', {}), cancelled)
        raise NotImplementedError


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, value=None):
        data = json.dumps(value).encode() if value is not None else b''
        self.send_response(status)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        port = self.server.server_port
        return ('Origin' not in self.headers and 'Transfer-Encoding' not in self.headers
                and all(len(self.headers.get_all(k, [])) == 1 for k in ('Host', 'Authorization'))
                and self.headers['Host'] in (f'{HOST}:{port}', f'localhost:{port}')
                and secrets.compare_digest(self.headers['Authorization'].encode('latin1'), self.server.bearer))

    def cancelled(self):
        return bool(select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK))

    def do_GET(self):
        if not self.authorized():
            return self.reply(401)
        if self.path == '/health':
            return self.reply(200, self.server.images.health())
        self.reply(405 if self.path == '/mcp' else 404)

    def do_POST(self):
        if not self.authorized():
            return self.reply(401)
        if self.path != '/mcp':
            return self.reply(404)
        if len(self.headers.get_all('Content-Type', [])) != 1 or self.headers.get_content_type() != 'application/json':
            return self.reply(415)
        size = self.headers.get('Content-Length', '')
        if len(self.headers.get_all('Content-Length', [])) != 1 or not re.fullmatch('[0-9]{1,9}', size):
            return self.reply(400)
        if not 0 < int(size) <= 256 << 10:
            return self.reply(413)
        response = dict(jsonrpc='2.0', id=None)
        try:
            body = self.rfile.read(int(size))
            if len(body) != int(size):
                return self.reply(400)
            msg = json.loads(body)
            if (not isinstance(msg, dict) or msg.get('jsonrpc') != '2.0' or not isinstance(msg.get('method'), str)
                    or not isinstance(msg.get('params', {}), dict)):
                raise ValueError
            if 'id' not in msg and msg['method'].startswith('notifications/'):
                return self.reply(202)
            if type(msg.get('id')) not in (int, str):
                raise ValueError
            response['id'] = msg['id']
            response['result'] = self.server.images.rpc(msg['method'], msg.get('params', {}), self.cancelled)
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
            response['error'] = dict(code=-32700, message='Parse error')
        except NotImplementedError:
            response['error'] = dict(code=-32601, message='Method not found')
        except KeyError:
            response['error'] = dict(code=-32002, message='Unknown resource')
        except ValueError:
            response['error'] = dict(code=-32602, message='Invalid parameters')
        self.reply(200, response)


class Server(ThreadingHTTPServer):
    def __init__(self, port, bearer, pipeline):
        self.bearer = bearer
        self.images = Images(pipeline)
        self.slots = threading.BoundedSemaphore(12)
        super().__init__((HOST, port), Handler)

    def service_actions(self):
        self.images.expire()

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
        pass


def main():
    parser = argparse.ArgumentParser(description='Shoo image worker')
    parser.add_argument('--host', choices=[HOST], default=HOST)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not sys.flags.isolated or not Path('/bridge.py').is_file():
        parser.error('Launch through the Shoo sandbox on a loopback port.')
    os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TRANSFORMERS_OFFLINE='1',
                      HF_HOME='/tmp/hub', DO_NOT_TRACK='1', XDG_CACHE_HOME='/tmp/cache')
    key = _token(os.environ.get('SHOO_IMAGE_KEY_FILE') or os.environ['YUKI_API_KEY_FILE'])
    with Server(args.port, key, Pipeline()) as server:
        server.serve_forever()


if __name__ == '__main__':
    main()
