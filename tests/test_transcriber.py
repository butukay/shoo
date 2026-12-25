"""Loopback HTTP with inert audio, a fake recognizer and a private token."""

from contextlib import redirect_stderr
from unittest.mock import patch, Mock
from types import SimpleNamespace
from pathlib import Path
from io import StringIO

import http.client
import threading
import tempfile
import hashlib
import unittest
import json
import sys
import os

from shoo import transcriber as speech
from shoo import bench_load, transports

AUDIO = b'\x00\xff\x91\x00\r\n--not-the-boundary\x00'
TOKEN = b'Bearer temporary-test-token'
FORM = 'multipart/form-data; boundary="abc123"'


def multipart(**fields):
    body = bytearray()
    for name, value in fields.items():
        extra = '; filename="../../not-a-path.wav"' if name == 'file' else ''
        body.extend(f'--abc123\r\nContent-Disposition: form-data; name="{name}"{extra}\r\n\r\n'.encode())
        body.extend(value if isinstance(value, bytes) else value.encode())
        body.extend(b'\r\n')
    return bytes(body) + b'--abc123--\r\n'


class TranscriberTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No external commands')))
        self.enterContext(patch.dict(os.environ, {'HOME': str(self.home), 'WHISPER_MODEL': str(self.home),
                                                 'WHISPER_DEVICE': 'cpu', 'WHISPER_COMPUTE_TYPE': 'int8',
                                                 'WHISPER_BEAM_SIZE': '4', 'WHISPER_CONCURRENCY': '2'}))

    def test_requires_existing_model_and_supported_backend(self):
        factory = Mock()
        with patch.dict(sys.modules, faster_whisper=SimpleNamespace(WhisperModel=factory)):
            with self.assertRaises(ValueError):
                speech.load_model()
            for name in ('model.bin', 'config.json', 'tokenizer.json'):
                (self.home / name).touch()
            for variable, value in [('WHISPER_MODEL', 'owner/repo'), ('WHISPER_DEVICE', 'auto'),
                                    ('WHISPER_BEAM_SIZE', '0'), ('WHISPER_CONCURRENCY', '33'),
                                    ('WHISPER_COMPUTE_TYPE', 'float16')]:
                with patch.dict(os.environ, {variable: value}), self.assertRaises(ValueError):
                    speech.load_model()
            factory.assert_not_called()
            for device, precision in [('cpu', 'int8'), ('cuda', 'float16')]:
                with patch.dict(os.environ, WHISPER_DEVICE=device, WHISPER_COMPUTE_TYPE=precision):
                    self.assertEqual(speech.load_model(), (factory.return_value, 2, 4))
                    factory.assert_called_with(str(self.home), device=device, device_index=0, compute_type=precision,
                                               num_workers=2, local_files_only=True)
                    self.assertEqual(os.environ['HF_HUB_OFFLINE'], '1')

    def test_key_and_listener_guards(self):
        path = self.home / 'token'
        path.write_text('temporary-test-token\n')
        path.chmod(0o600)
        self.assertEqual(speech._token(path), TOKEN)
        path.chmod(0o644)
        with self.assertRaises(ValueError):
            speech._token(path)
        path.chmod(0o600)
        path.write_text('two words')
        with self.assertRaises(ValueError):
            speech._token(path)
        alias = self.home / 'alias'
        alias.symlink_to(path)
        with self.assertRaises(OSError):
            speech._token(alias)
        for args in (['--host', '0.0.0.0', '--port', '1'], ['--port', '65536']):
            with patch.object(sys, 'argv', ['fixture', *args]), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                speech.main()

    def start(self):
        self.model = Mock()
        self.model.transcribe.return_value = ([SimpleNamespace(id=1, start=0, end=2, text=' Привет! ')],
                                              SimpleNamespace(language='ru', duration=2))
        self.decode = self.enterContext(patch.object(speech, '_decode', side_effect=lambda content: content))
        server = self.enterContext(speech.Server(0, TOKEN, self.model, 1, 3))
        self.port = server.server_port
        self.assertEqual(server.server_address[0], '127.0.0.1')
        thread = threading.Thread(target=server.serve_forever, args=(.02,))
        thread.start()
        self.addCleanup(thread.join, 3)
        self.addCleanup(server.shutdown)

    def send(self, path='/v1/audio/transcriptions', body=AUDIO, content_type='audio/wav', **headers):
        values = {'Authorization': TOKEN, 'Content-Type': content_type, **headers}
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=3)
        try:
            conn.request('GET' if body is None else 'POST', path, body=body, headers=values)
            with conn.getresponse() as res:
                self.assertEqual(res.getheader('Cache-Control'), 'no-store')
                return res.status, res.read()
        finally:
            conn.close()

    def test_file_bytes_and_controls(self):
        self.start()
        status, response = self.send(body=multipart(model='whisper-1', file=AUDIO, language='ru', prompt='Test',
                                                   temperature='0.5', response_format='verbose_json'), content_type=FORM)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(response)['segments'][0]['end'], 2)
        self.model.transcribe.assert_called_once_with(AUDIO, beam_size=3, language='ru', initial_prompt='Test', temperature=.5)
        status, response = self.send('/transcribe', content_type='application/octet-stream')
        self.assertEqual((status, json.loads(response)), (200, {'text': 'Привет!'}))
        status, response = self.send(body=multipart(file=AUDIO, response_format='text'), content_type=FORM)
        self.assertEqual((status, response.decode()), (200, 'Привет!'))
        self.assertFalse(any(self.home.iterdir()))

    def test_unauthorized_requests_invalid_inputs_and_limits(self):
        self.start()
        for bad in ({'Authorization': ''}, {'Authorization': 'Bearer wrong'}, {'Host': 'example.invalid'},
                    {'Origin': 'http://example.invalid'}):
            self.assertEqual(self.send(**bad)[0], 401)
        self.assertEqual(self.send('/health', None, Authorization='')[0], 401)
        self.assertEqual(self.send('/unknown')[0], 404)
        self.assertEqual(self.send(content_type='application/json')[0], 400)
        self.assertEqual(self.send(**{'Transfer-Encoding': 'chunked'})[0], 400)
        self.assertEqual(self.send(**{'Content-Length': str(speech.MAX_BODY + 1)})[0], 413)
        self.assertEqual(self.send(body=b'')[0], 400)
        second = multipart(file=AUDIO)
        for body in (b'bad', multipart(model='whisper-1'), multipart(file=b''),
                     second.removesuffix(b'--abc123--\r\n') + second,
                     multipart(file=AUDIO, response_format='bad'), multipart(file=AUDIO, temperature='nan')):
            self.assertEqual(self.send(body=body, content_type=FORM)[0], 400)
        self.model.transcribe.assert_not_called()
        self.decode.assert_not_called()
        self.decode.side_effect = ValueError('bad input')
        self.assertEqual(self.send()[0], 400)
        self.decode.side_effect = OverflowError()
        self.assertEqual(self.send()[0], 413)

    def test_speech_benchmark_client_uses_same_transport(self):
        self.start()
        audio = self.home / 'fixture.wav'
        audio.write_bytes(AUDIO)
        key = self.home / 'key'
        key.write_bytes(TOKEN[7:])
        key.chmod(0o600)
        target = dict(port=self.port, timeout=3, record={'cgroup': '/fixture'}, key_file=key)
        item = dict(audio=str(audio), audio_sha256=hashlib.sha256(AUDIO).hexdigest(),
                    duration=2, reference='Привет!', max_wer=0.1)
        with patch.object(transports, 'check_peer') as peer:
            result = bench_load.speech(target, item)
        peer.assert_called_once_with(self.port, '/fixture')
        self.assertTrue(result['passed'])
        self.assertEqual(result['wer'], 0)
        self.decode.assert_called_once_with(AUDIO)

    def test_busy_status_and_recovery(self):
        self.start()
        gate, entered = threading.Event(), threading.Event()

        def run(*args, **kwargs):
            entered.set()
            gate.wait(3)
            raise RuntimeError('private request contents')

        self.model.transcribe.side_effect = run
        results = []
        client = threading.Thread(target=lambda: results.append(self.send()))
        client.start()
        try:
            self.assertTrue(entered.wait(2))
            self.assertEqual(json.loads(self.send('/health', None)[1]), {'status': 'ok', 'loaded': True, 'busy': True})
            self.assertEqual(self.send()[0], 429)
        finally:
            gate.set()
            client.join(3)
        self.assertEqual(results[0][0], 500)
        self.assertNotIn(b'private', results[0][1])
        self.assertFalse(json.loads(self.send('/health', None)[1])['busy'])
