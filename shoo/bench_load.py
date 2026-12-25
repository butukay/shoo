"""One bounded batch on an already-owned loopback backend. No model or power control."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import statistics
import tempfile
import hashlib
import secrets
import struct
import base64
import zlib
import wave
import time
import json
import sys
import re

from . import ShooError, transports, catalog, image


def _positive(value, ceiling=1000000):
    return type(value) is int and 0 < value <= ceiling


def _file(path, limit):
    source = catalog.path(path)
    if not source.is_file() or source.stat().st_size > limit:
        raise ShooError(f'Invalid workload file · {source}')
    return source


def workload(kind, spec):
    if not isinstance(spec, dict):
        raise ShooError('Each workload must be a JSON object.')
    common = {'concurrency': 1}
    if kind == 'speech':
        common.update(audio='', reference='', max_wer=0.1)
    elif kind == 'image':
        common.update(prompt='A green teapot on a wooden table', seed=42, width=512, height=512,
                      reference='', max_mae=0.05)
    else:
        common.update(prompt='What is 19 + 23? Reply with only the number.', seed=42, max_tokens=128,
                      expected='' if 'prompt' in spec else '42', temperature=0.0, top_p=1.0, image='')
    unknown = spec.keys() - common.keys()
    if unknown:
        raise ShooError('Unknown workload fields · ' + ', '.join(sorted(unknown)))
    item = common | spec
    if not _positive(item['concurrency'], 32):
        raise ShooError('concurrency: 1–32.')
    if kind == 'speech':
        if not isinstance(item['reference'], str) or not item['reference'].strip() or not 0 <= item['max_wer'] <= 1:
            raise ShooError('Speech requires audio (WAV), reference text and max_wer between 0 and 1.')
        source = _file(item['audio'], 64 << 20)
        try:
            with wave.open(str(source), 'rb') as wav:
                if not wav.getnframes() or len(wav.readframes(wav.getnframes())) != (
                        wav.getnframes() * wav.getnchannels() * wav.getsampwidth()):
                    raise ShooError('Empty or truncated WAV file.')
                item['duration'] = wav.getnframes() / wav.getframerate()
        except (wave.Error, EOFError):
            raise ShooError('Expected a valid PCM WAV file.') from None
        item['audio'] = str(source)
        item['audio_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    else:
        if not isinstance(item['prompt'], str) or not item['prompt'].strip():
            raise ShooError('Enter a prompt.')
        if type(item['seed']) is not int or not 0 <= item['seed'] < 2**63:
            raise ShooError('Comparisons require a fixed seed.')
        if kind == 'image':
            image.validate(item['prompt'], item['width'], item['height'], item['seed'], 1)
            if not 0 <= item['max_mae'] <= 1:
                raise ShooError('max_mae: 0–1.')
            if item['reference']:
                ref = _file(item['reference'], image.MAX_BYTES)
                try:
                    _pixels(ref.read_bytes(), item['width'], item['height'])
                except (zlib.error, struct.error):
                    raise ShooError('Invalid reference PNG.') from None
                item['reference'] = str(ref)
                item['reference_sha256'] = hashlib.sha256(ref.read_bytes()).hexdigest()
        else:
            if (not _positive(item['max_tokens']) or not 0 <= item['temperature'] <= 2
                    or not 0 < item['top_p'] <= 1 or not isinstance(item['expected'], str)):
                raise ShooError('Check max_tokens, temperature, top_p and expected.')
            if item['image']:
                source = _file(item['image'], 10 << 20)
                raw = source.read_bytes()
                if not raw.startswith((b'\x89PNG\r\n\x1a\n', b'\xff\xd8\xff')):
                    raise ShooError('Expected a PNG or JPEG.')
                item['image'] = str(source)
                item['image_sha256'] = hashlib.sha256(raw).hexdigest()
    return item


def _read(item, name):
    data = _file(item[name], 64 << 20).read_bytes()
    if hashlib.sha256(data).hexdigest() != item[name + '_sha256']:
        raise ShooError('The workload file changed after approval.')
    return data


@contextmanager
def _post(target, path, body, content_type='application/json'):
    headers = {'Content-Type': content_type, 'Connection': 'close'}
    if target.get('key_file'):
        if not target.get('record', {}).get('cgroup'):
            raise ShooError('Could not verify the port owner.')
        token = transports.read_key(target['key_file'])
        headers['Authorization'] = 'Bearer ' + token
    with transports.connection(target['port'], target['timeout'],
                               cgroup=target.get('record', {}).get('cgroup')) as conn:
        conn.request('POST', path, body, headers)
        with conn.getresponse() as response:
            if response.status != 200:
                reason = response.read(4096).lower()
                oom = ' (OOM)' if b'out of memory' in reason or b'cuda oom' in reason else ''
                raise ShooError(f'HTTP {response.status}{oom}')
            yield response


def chat(target, item):
    prompt = item['prompt']
    if item['image']:
        raw = _read(item, 'image')
        mime = 'png' if raw.startswith(b'\x89PNG') else 'jpeg'
        url = f'data:image/{mime};base64,' + base64.b64encode(raw).decode()
        prompt = [{'type': 'text', 'text': prompt}, {'type': 'image_url', 'image_url': {'url': url}}]
    payload = {key: item[key] for key in ('seed', 'max_tokens', 'temperature', 'top_p')}
    payload.update(model=target['alias'], stream=True, stream_options={'include_usage': True},
                   messages=[{'role': 'user', 'content': prompt}])
    frames, text, usage, timings = [], [], {}, {}
    start = time.monotonic()
    with _post(target, '/v1/chat/completions', json.dumps(payload).encode()) as response:
        size = 0
        while line := response.readline(1 << 20):
            size += len(line)
            if len(line) >= 1 << 20 or size > 64 << 20:
                raise ShooError('SSE response too large.')
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                break
            frame = json.loads(data)
            if 'error' in frame:
                message = str(frame['error']).lower()
                raise ShooError('SSE: OOM' if 'out of memory' in message or 'cuda oom' in message
                                else 'SSE server error.')
            usage.update(frame.get('usage') or {})
            timings.update(frame.get('timings') or {})
            for choice in frame.get('choices', []):
                delta = choice.get('delta', {})
                if delta.get('content') or delta.get('reasoning_content') or delta.get('reasoning'):
                    frames.append(time.monotonic())
                    text.append(delta.get('content') or '')
        else:
            raise ShooError('SSE stream ended before [DONE].')
    elapsed = time.monotonic() - start
    answer = ''.join(text).strip()
    if not frames or not answer:
        raise ShooError('Empty LLM response.')
    ttft = frames[0] - start
    for name in ('predicted_per_second', 'prompt_per_second'):
        if type(timings.get(name)) not in (int, float) or not 0 < timings[name] < 1e12:
            timings.pop(name, None)
    generated, inputs = usage.get('completion_tokens'), usage.get('prompt_tokens')
    gaps = [b - a for a, b in zip(frames, frames[1:])]
    tokens = generated if _positive(generated) else None
    span = frames[-1] - frames[0]
    return {'latency_s': elapsed, 'ttft_s': ttft, 'delta_s': statistics.median(gaps) if gaps else None,
            'intertoken_s': statistics.median(gaps) if gaps and tokens == len(frames) else None,
            'prefill_tps': timings.get('prompt_per_second'),
            'prompt_over_ttft': inputs / ttft if ttft and _positive(inputs) else None,
            'decode_source': 'server' if timings.get('predicted_per_second') else 'usage over stream time',
            'decode_tps': timings.get('predicted_per_second') or (
                (tokens - 1) / span if tokens and tokens > 1 and span > 0 else None),
            'units': tokens, 'prompt_tokens': inputs, 'output_sha256': hashlib.sha256(answer.encode()).hexdigest(),
            'passed': answer == item['expected'].strip() if item['expected'] else None}


def _pixels(data, width, height):
    """Bounded decoder for comparing RGB(A) PNGs, not an image generator."""
    if not data.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ShooError('Expected a PNG file.')
    chunks = bytearray()
    position, channels = 8, 0
    while position + 12 <= len(data):
        size, tag = struct.unpack_from('>I4s', data, position)
        end = position + 8 + size
        if end + 4 > len(data) or zlib.crc32(data[position + 4:end]) != struct.unpack_from('>I', data, end)[0]:
            raise ShooError('PNG checksum mismatch.')
        body = data[position + 8:end]
        if tag == b'IHDR':
            w, h, depth, mode, compression, filtering, interlace = struct.unpack('>IIBBBBB', body)
            if (w, h) != (width, height) or (depth, mode) not in ((8, 2), (8, 6)) or any(
                    (compression, filtering, interlace)):
                raise ShooError('Expected a non-interlaced 8-bit RGB or RGBA PNG of the same size.')
            channels = 3 if mode == 2 else 4
        if tag == b'IDAT':
            chunks.extend(body)
        if tag == b'IEND':
            break
        position = end + 4
    else:
        raise ShooError('Missing PNG IEND chunk.')
    stride = width * channels
    limit = (stride + 1) * height
    stream = zlib.decompressobj()
    raw = stream.decompress(chunks, limit + 1)
    if not channels or len(raw) != limit or not stream.eof:
        raise ShooError('Incomplete PNG data.')
    previous = bytearray(stride)
    pixels = bytearray()
    for pos in range(0, limit, stride + 1):
        method = raw[pos]
        row = bytearray(raw[pos + 1:pos + 1 + stride])
        if method > 4:
            raise ShooError('Unknown PNG filter.')
        if method:
            for i, value in enumerate(row):
                left = row[i - channels] if i >= channels else 0
                above = previous[i]
                if method == 4:
                    corner = previous[i - channels] if i >= channels else 0
                    p = left + above - corner
                    a, b, c = abs(p - left), abs(p - above), abs(p - corner)
                    pred = left if a <= b and a <= c else above if b <= c else corner
                else:
                    pred = left if method == 1 else above if method == 2 else (left + above) // 2
                row[i] = (value + pred) & 255
        previous = row
        if channels == 4:
            row = row.copy()
            del row[3::4]
        pixels.extend(row)
    return pixels


def picture(target, item):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'result.png'
        args = {key: item[key] for key in ('prompt', 'width', 'height', 'seed')}
        start = time.monotonic()
        result = image.generate(**args, record=target['record'], output=path, timeout=target['timeout'])
        elapsed = time.monotonic() - start
        if any(result.get(key) != args[key] for key in ('width', 'height', 'seed')):
            raise ShooError('ImageGen returned a different size or seed.')
        raw = path.read_bytes()
    mae = None
    if item['reference']:
        expected = _pixels(_read(item, 'reference'), item['width'], item['height'])
        actual = _pixels(raw, item['width'], item['height'])
        mae = sum(abs(a - b) for a, b in zip(expected, actual)) / len(actual) / 255
    return {'units': 1, 'latency_s': elapsed, 'rgb_mae': mae, 'output_sha256': hashlib.sha256(raw).hexdigest(),
            'passed': mae <= item['max_mae'] if mae is not None else None}


def _distance(expected, actual):
    """Bit-parallel Levenshtein for Unicode code points or words."""
    if not expected:
        return len(actual)
    masks = {}
    for i, token in enumerate(expected):
        masks[token] = masks.get(token, 0) | (1 << i)
    length = len(expected)
    high = 1 << (length - 1)
    score, plus, minus = length, -1, 0
    for token in actual:
        match = masks.get(token, 0)
        x = match | minus
        d = (((match & plus) + plus) ^ plus) | match
        p, m = minus | ~(d | plus), plus & d
        score += bool(p & high) - bool(m & high)
        p = p << 1 | 1
        plus, minus = m << 1 | ~(x | p), p & x
    return score


def speech(target, item):
    content = _read(item, 'audio')
    boundary = secrets.token_hex(18)
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\nwhisper-1\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="sample.wav"\r\n'
            'Content-Type: audio/wav\r\n\r\n').encode() + content + f'\r\n--{boundary}--\r\n'.encode()
    start = time.monotonic()
    with _post(target, '/v1/audio/transcriptions', body, f'multipart/form-data; boundary={boundary}') as response:
        result = json.loads(response.read(2 << 20))
    elapsed = time.monotonic() - start
    reference, text = [re.sub(r'\s+', ' ', value.strip().casefold()) for value in (item['reference'], result['text'])]
    wer = _distance(reference.split(), text.split()) / len(reference.split())
    cer = _distance(reference, text) / len(reference)
    return {'units': item['duration'], 'latency_s': elapsed, 'rtf': elapsed / item['duration'],
            'wer': wer, 'cer': cer, 'passed': wer <= item['max_wer']}


def batch(target, item):
    fn = {'speech': speech, 'image': picture, 'chat': chat}[target['kind']]
    count = item['concurrency']
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=count) as pool:
        results = list(pool.map(lambda _: fn(target, item), range(count)))
    elapsed = time.monotonic() - started
    total = sum(r['units'] for r in results) if all(r.get('units') for r in results) else None
    passed = {r['passed'] for r in results}
    metrics = {key: statistics.median(r[key] for r in results) for key in results[0]
               if key not in ('units', 'passed') and all(type(r[key]) in (int, float) for r in results)}
    metrics.update(duration_s=elapsed, units=total, throughput=total / elapsed if total else None,
                   passed=None if None in passed else False not in passed, results=results)
    return metrics


if __name__ == '__main__':
    try:
        target, item = json.loads(sys.stdin.readline())
        print('ready', flush=True)
        if sys.stdin.readline().strip() == 'go':
            print(json.dumps(batch(target, item), allow_nan=False))
    except Exception as exc:
        # Keep payloads, key paths and response bodies out of the parent journal.
        print(json.dumps({'error': str(exc) if isinstance(exc, ShooError) else type(exc).__name__}))
