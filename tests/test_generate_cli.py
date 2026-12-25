"""One-shot generation through the CLI against in-memory records and loopback fixtures."""

from contextlib import redirect_stdout, redirect_stderr, chdir
from unittest.mock import patch
from pathlib import Path

import unittest
import json
import sys
import io

from shoo import ShooError, cli

if __package__:
    from . import test_gateway
else:
    import test_gateway


class Backend(test_gateway.Fixture):
    def do_POST(self):
        if self.path != '/v1/chat/completions':
            return super().do_POST()
        body = self.rfile.read(int(self.headers['Content-Length']))
        self.server.calls.append((self.command, self.path, self.headers, body))
        stream = json.loads(body).get('stream')
        if self.server.failure == 'http':
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b'private backend diagnostic')
            return
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream' if stream else 'application/json')
        self.end_headers()
        if self.server.failure == 'broken':
            self.wfile.write(b'data: {broken}\n\n' if stream else b'{broken}')
        elif stream:
            for delta in ({'role': 'assistant', 'content': None}, {'reasoning_content': 'private'},
                          {'content': 'Bon'}, {'content': 'jour!'}):
                payload = json.dumps({'choices': [{'delta': delta}]})
                self.wfile.write(f'data: {payload}\n\n'.encode())
            self.wfile.write(b'data: [DONE]\n\n')
        else:
            message = {'role': 'assistant', 'content': 'Bonjour!', 'reasoning_content': 'private'}
            self.wfile.write(json.dumps({'choices': [{'message': message}]}).encode())


class GenerateTests(unittest.TestCase):
    def setUp(self):
        test_gateway.GatewayTest.setUp(self)
        self.enterContext(chdir(self.home))
        self.backend.RequestHandlerClass = Backend
        self.backend.failure = None
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No real services')))

    def command(self, *args, stdin='', fail=False):
        with patch.object(sys, 'argv', ['shoo', 'test', *args]), patch.object(sys, 'stdin', io.StringIO(stdin)), \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cli.main(), int(fail), err.getvalue())
        for secret in (test_gateway.TOKEN, test_gateway.PLUGIN_TOKEN, 'private'):
            self.assertNotIn(secret, out.getvalue() + err.getvalue())
        if fail:
            self.assertTrue(err.getvalue().strip())
        return err.getvalue() if fail else out.getvalue()

    def test_auto_and_explicit_chat_stream_only_the_answer(self):
        self.records[3]['owner'] = 'benchmark'
        self.assertEqual(self.command().strip(), 'Bonjour!')
        self.assertTrue(json.loads(self.calls[0][3])['messages'][0]['content'].strip())
        self.assertEqual(self.command('Say', 'hello').strip(), 'Bonjour!')
        self.records[3]['owner'] = None
        self.assertEqual(self.command('text', 'Say hello', '--model', 'alpha').strip(), 'Bonjour!')
        for _, path, headers, body in self.calls[1:]:
            self.assertEqual(path, '/v1/chat/completions')
            self.assertNotIn('Authorization', headers)
            request = json.loads(body)
            self.assertTrue(request['stream'])
            self.assertEqual(request['model'], 'Alias alpha')
            self.assertEqual(request['messages'], [{'role': 'user', 'content': 'Say hello'}])
        self.check_peer.assert_called_with(self.backend.server_port, '/fa.ke')

    def test_stdin_instance_and_json(self):
        result = self.command('-', '--instance', 'run-eye', '--json', stdin='Привет!\n')
        self.assertEqual(json.loads(result)['text'], 'Bonjour!')
        payload = json.loads(self.calls[0][3])
        self.assertEqual(payload['model'], 'Alias eye')
        self.assertEqual(payload['messages'][0]['content'].strip(), 'Привет!')

    def test_reject_ambiguous_mismatched_and_reserved_instances(self):
        self.command('Hello', fail=True)
        self.command('Hello', '--model', 'img', fail=True)
        self.command('image', 'Mountains', '--instance', 'run-ear', fail=True)
        self.records[0]['owner'] = self.records[1]['owner'] = 'benchmark'
        self.command('Hello', '--instance', 'run-alpha', fail=True)
        self.command('image', 'Mountains', '--model', 'img', fail=True)
        self.records[3].update(state='activating', ready=False)
        self.command('Hello', fail=True)
        self.assertEqual(self.calls, [])

    def test_no_prompt_sent_without_port_ownership(self):
        self.records[0]['cgroup'] = ''
        self.command('Hello', '--model', 'alpha', fail=True)
        self.check_peer.side_effect = ShooError('Endpoint changed.')
        self.command('Hello', '--model', 'eye', fail=True)
        self.command('image', 'Mountains', '-o', str(self.home / 'bad.png'), fail=True)
        self.assertEqual(self.calls, [])

    def test_bad_backend_responses_return_a_clean_error(self):
        for failure in ('http', 'broken'):
            self.backend.failure = failure
            for options in ((), ('--json',)):
                with self.subTest(failure=failure, options=options):
                    self.command('Hello', '--model', 'alpha', *options, fail=True)

    def test_image_writes_png_with_selected_parameters_and_releases_media(self):
        target = self.home / 'city.png'
        output = self.command('image', 'A city', '-W', '512', '-H', '512', '-s', '7', '-o', str(target), '--json')
        self.assertEqual(json.loads(output)['path'], str(target))
        self.assertEqual(target.read_bytes(), test_gateway.PNG)
        for _, path, headers, _ in self.calls:
            self.assertEqual(path, '/mcp')
            self.assertEqual(headers['Authorization'], 'Bearer ' + test_gateway.PLUGIN_TOKEN)
        params = json.loads(self.calls[0][3])['params']
        self.assertEqual(params['name'], 'generate_image')
        self.assertEqual(params['arguments'], dict(prompt='A city', width=512, height=512, seed=7))
        self.assertEqual(json.loads(self.calls[-1][3])['params']['name'], 'release_media')

    def test_image_flag_and_failed_download(self):
        target = self.home / 'lake.png'
        output = self.command('--image', 'A lake', '-o', str(target))
        self.assertIn(str(target), output)
        self.assertEqual(target.read_bytes(), test_gateway.PNG)
        self.backend.corrupted = True
        broken = self.home / 'broken.png'
        self.command('--image', 'A lake', '-o', str(broken), fail=True)
        self.assertFalse(broken.exists())
        self.assertEqual(json.loads(self.calls[-1][3])['params']['name'], 'release_media')

    def test_quick_image_chooses_a_new_name_and_preserves_existing_files(self):
        target = Path(self.command('image').strip())
        self.assertEqual(target.parent, self.home)
        self.assertEqual(target.suffix, '.png')
        self.assertEqual(target.read_bytes(), test_gateway.PNG)
        self.assertTrue(json.loads(self.calls[0][3])['params']['arguments']['prompt'])
        self.calls.clear()
        target.write_bytes(b'keep')
        self.command('image', '-o', str(target), 'Lake', fail=True)
        self.assertEqual(target.read_bytes(), b'keep')
        self.assertFalse(self.calls)
        other = self.home / 'sample.png'
        self.command('image', '-o', str(other), 'Lake')
        self.assertEqual(other.read_bytes(), test_gateway.PNG)
        self.assertEqual(json.loads(self.calls[0][3])['params']['arguments']['prompt'], 'Lake')

    def test_invalid_input_never_reaches_a_model(self):
        self.records[3]['owner'] = 'benchmark'
        for args in (('-',), ('   ',), ('text', '--max-tokens', '0'), ('--timeout', 'nan'),
                     ('image', '-W', '0'), ('image', '-n', '42'), ('text', '-o', 'file.png')):
            with self.subTest(args=args):
                self.command(*args, fail=True)
        self.assertFalse(self.calls)
