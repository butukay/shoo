"""Personal service recipes with a simulated user manager and no real services."""

from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest
import json
import sys
import io
import os

from shoo import ShooError, transports, packages, presets, gateway, catalog, runtime, cli, mcp

PROCESS = 'kind = "service"\ncommand = ["/opt/example", "--input", "two words", "$VAR"]\n'
STDIO = PROCESS + 'transport = "stdio"\n'
HTTP = PROCESS + 'transport = "http"\nendpoint = "http://127.0.0.1:9111/mcp"\n'


class ServiceRecipes(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = self.home / 'shoo/recipes'
        self.folder.mkdir(mode=0o700, parents=True)
        self.file = self.folder / 'demo.toml'
        self.config = self.folder.parent / 'config.toml'
        self.config.write_text('')
        self.enterContext(patch.dict(os.environ, {'HOME': str(self.home), 'TEST_PRIVATE': 'sensitive'}))
        self.enterContext(patch.object(catalog, 'CONFIG', self.config))
        self.enterContext(patch.object(runtime, 'RUNTIME', self.home / 'run'))
        self.managed = self.enterContext(patch.object(packages, 'servers', return_value={}))
        self.enterContext(patch('socket.socket.connect', side_effect=AssertionError('No network')))
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No child processes')))
        self.exec = self.enterContext(patch('os.execvpe', side_effect=SystemExit))
        self.run = self.enterContext(patch.object(runtime, 'command'))
        self.states = self.enterContext(patch.object(mcp, '_unit_states', return_value={}))

    def command(self, *args, fail=False):
        with patch.object(sys, 'argv', ['shoo', *args]), redirect_stdout(io.StringIO()) as out, \
                redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cli.main(), int(fail), err.getvalue())
        return err.getvalue() if fail else out.getvalue()

    def test_listing_reads_only_recipes_without_probes_or_credentials(self):
        first, second = self.folder / 'first.toml', self.folder / 'second.toml'
        first.write_text(STDIO.replace('two words', 'private-argument'))
        second.write_text(HTTP + 'env = { EXAMPLE = "private-variable" }\nkey_file = "~/private-key"\n')
        self.file.write_text(PROCESS)
        with patch.object(transports, 'read_key', side_effect=AssertionError('No key reads')):
            rows = json.loads(self.command('recipe', 'list', '--json'))
            preview = self.command('recipe', 'run', 'service/second', '--dry-run')
            listing = self.command('recipe', 'list')
        self.assertEqual([r['name'] for r in rows], ['service/demo', 'service/first', 'service/second'])
        self.assertEqual([r['transport'] for r in rows], ['process', 'stdio', 'http'])
        self.assertTrue(all(r['kind'] == 'service' for r in rows))
        self.assertNotIn('private-', str(rows) + preview + listing)
        self.assertIn('service/demo  process', listing)
        self.assertEqual(presets.items(), [])
        self.assertEqual(json.loads(self.command('preset', 'list', '--json')), [])
        self.assertEqual(set(self.folder.iterdir()), {self.file, first, second})
        self.states.assert_not_called()
        self.run.assert_not_called()

    def test_discarded_inputs_cannot_register_start_or_override_a_service(self):
        registry = self.home / 'obsolete.json'
        registry.write_text(json.dumps({'servers': {'json': {'module': 'unused', 'port': 9111}}}))
        self.config.write_text(f'[mcp]\nregistries = ["{registry}"]\n[mcp.servers.old]\n'
                               'command = ["/unused"]\ntransport = "stdio"\nautostart = true\n'
                               '[mcp.servers.demo]\ncommand = ["other"]\ntransport = "stdio"\n')
        self.file.write_text(PROCESS)
        self.assertEqual(list(mcp.discover()), ['demo'])
        self.assertEqual(mcp.discover()['demo'].command[0], '/opt/example')
        self.assertEqual(mcp.start_all(autostart_only=True), [])
        self.assertEqual(json.loads(self.command('mcp', 'status', '--json')), {})
        for name in ('old', 'json'):
            self.assertIn('not configured', self.command('recipe', 'start', 'service/' + name, fail=True))
            self.assertIn('not configured', self.command('mcp', 'start', name, fail=True))
        self.assertEqual(list(self.folder.iterdir()), [self.file])
        self.run.assert_not_called()
        self.exec.assert_not_called()

    def test_cli_delegates_to_mcp_and_never_uses_model_placement(self):
        with patch.object(mcp, 'start', return_value={'state': 'active'}) as start, \
                patch.object(mcp, 'stop') as stop:
            self.assertIn('active', self.command('recipe', 'start', 'service/demo'))
            self.assertIn('stopped', self.command('recipe', 'stop', 'service/demo'))
            for name in ('demo', 'service/', 'service/../other', 'service/demo/extra'):
                self.assertIn('service/NAME', self.command('recipe', 'start', name, fail=True))
            start.assert_called_once_with('demo')
            stop.assert_called_once_with('demo')

    def test_run_has_an_offline_preview_without_command_arguments(self):
        self.file.write_text(PROCESS)
        operation = 'recipe', 'run', 'service/demo'
        preview = json.loads(self.command(*operation, '--dry-run'))
        self.assertEqual(preview['transport'], 'process')
        self.assertEqual(preview['unit'], 'shoo-service-demo.service')
        self.assertNotIn('two words', str(preview))
        self.assertIn('Model launch', self.command(*operation, '--device', '0', fail=True))
        self.run.assert_not_called()
        self.states.assert_not_called()
        with patch.object(mcp, 'start', return_value={'state': 'active'}) as start:
            self.command(*operation)
            start.assert_called_once_with('demo')

    def test_unit_revision_and_process_without_api_or_secrets(self):
        self.file.write_text(PROCESS + 'cwd = "~/example"\ndescription = "Example"\n')
        server = mcp.discover()['demo']
        self.assertFalse(server.autostart)
        self.assertIsNone(server.key_file)
        self.assertEqual(mcp.start_all(autostart_only=True), [])
        self.run.assert_not_called()
        mcp.start('demo', wait_seconds=0)
        cmd = self.run.call_args.args[0]
        self.assertEqual(cmd[-3:], ['shoo.transports', 'demo', server.recipe_revision])
        self.assertNotIn('/opt/example', str(cmd))
        self.assertIn('--property=NoNewPrivileges=yes', cmd)
        self.states.return_value = {server.unit: {'ActiveState': 'active'}}
        status = mcp.status_records()['demo']
        self.assertTrue(status['healthy'])
        self.assertEqual(status['endpoint'], '')
        self.assertEqual(status['recipe'], 'service/demo')
        self.assertNotIn('/opt/example', str(status))
        self.assertNotIn('two words', str(status))
        handler = object.__new__(gateway.GatewayHandler)
        with patch.object(handler, '_error') as error:
            handler._mcp('demo')
            self.assertEqual(error.call_args.args[0], 404)
        with patch('os.chdir') as cwd, self.assertRaises(SystemExit):
            transports.serve('demo', server.recipe_revision)
        cwd.assert_called_once_with(self.home / 'example')
        exe, argv, env = self.exec.call_args.args
        self.assertEqual(exe, '/opt/example')
        self.assertEqual(argv, ('/opt/example', '--input', 'two words', '$VAR'))
        self.assertNotIn('TEST_PRIVATE', env)
        self.file.write_text(PROCESS.replace('/opt/example', '/changed'))
        for revision in (server.recipe_revision, ''):
            with self.assertRaisesRegex(ShooError, 'changed'):
                transports.serve('demo', revision)
        self.exec.assert_called_once()
        mcp.stop('demo')
        self.assertEqual(self.run.call_args_list[-2].args[0], ['systemctl', '--user', 'stop', server.unit])

    def test_http_and_stdio_stay_on_mcp_transports(self):
        self.file.write_text(PROCESS + 'transport = "streamable-http"\nendpoint = "http://localhost:9000/mcp"\n'
                            'health = "http://127.0.0.1:9000/health"\n')
        service = mcp.discover()['demo']
        self.assertEqual(service.port, 9000)
        self.assertEqual(service.transport, 'http')
        with patch('os.chdir'), self.assertRaises(SystemExit):
            transports.serve('demo', service.recipe_revision)
        env = self.exec.call_args.args[-1]
        self.assertNotIn('TEST_PRIVATE', env)
        self.assertEqual(env['MCP_HOST'], '127.0.0.1')
        self.file.write_text(PROCESS + 'transport = "stdio"\n')
        with patch.object(mcp, 'check_health', return_value=False):
            self.assertEqual(mcp.status_records()['demo']['endpoint'], '/mcp/demo')

    def test_explicit_mcp_autostart_environment_and_key_paths(self):
        self.file.write_text(HTTP + 'health = "http://127.0.0.1:9111/health"\nautostart = true\n'
                            'key_file = "~/fixture.key"\nenv = { EXAMPLE_KEY_FILE = "~/fixture.key", '
                            'EXAMPLE_ID = "fixture-value" }\n')
        (self.folder / 'opt-out.toml').write_text(STDIO)
        (self.folder / 'aux.toml').write_text(PROCESS)
        srv = mcp.discover()['demo']
        self.assertEqual(srv.key_file, self.home / 'fixture.key')
        self.assertTrue(srv.autostart)
        self.assertFalse(mcp.discover()['opt-out'].autostart)
        self.assertEqual(mcp.mcp_names(autostart_only=True), ['demo'])
        with patch.object(runtime, 'available', return_value=True), patch.object(mcp, 'check_health', return_value=False):
            mcp.start_all(autostart_only=True, wait_seconds=0)
        self.run.assert_called_once()
        command = self.run.call_args.args[0]
        self.assertEqual(command[-3:], ['shoo.transports', 'demo', srv.recipe_revision])
        self.assertIn('--property=Restart=on-failure', command)
        self.assertNotIn('fixture-value', str(command))
        self.assertNotIn('fixture.key', str(command))
        with patch('os.chdir'), self.assertRaises(SystemExit):
            transports.serve('demo', srv.recipe_revision)
        env = self.exec.call_args.args[-1]
        self.assertEqual(env['EXAMPLE_KEY_FILE'], str(srv.key_file))
        self.assertEqual(env['EXAMPLE_ID'], 'fixture-value')
        self.assertNotIn('TEST_PRIVATE', env)
        self.file.write_text(self.file.read_text().replace('fixture-value', 'changed'))
        with self.assertRaisesRegex(ShooError, 'changed'):
            transports.serve('demo', srv.recipe_revision)
        self.exec.assert_called_once()
        self.run.assert_called_once()

    def test_invalid_commands_urls_privileges_and_metadata(self):
        for value in ('kind = "model"\ncommand = ["tool"]', 'kind = "service"\ncommand = "echo bad"',
                      'kind = "service"\ncommand = ["sh", "-c", "example"]',
                      'kind = "service"\ncommand = ["tool", 1]',
                      'kind = "service"\ncommand = ["tool", "--host=0.0.0.0"]',
                      'kind = "service"\ncommand = ["tool", "--listen", "10.0.0.1"]',
                      'kind = "service"\ncommand = [""]', 'kind = "service"\ncommand = []',
                      PROCESS + 'autostart = true', HTTP + 'autostart = "true"',
                      HTTP + 'env = ["not a table"]', HTTP + 'env = { EXAMPLE = 1 }',
                      HTTP + 'env = { "BAD-NAME" = "value" }', HTTP + 'env = { "1FIRST" = "value" }',
                      HTTP + 'env = { MCP_HOST = "0.0.0.0" }', HTTP + 'key_file = "relative.key"',
                      HTTP + 'env_file = "/secret"', STDIO + 'key_file = "/secret"',
                      HTTP + 'key_file = "/secret"\nhealth = "http://127.0.0.1:9112/health"',
                      PROCESS + 'key_file = "/secret"', PROCESS + 'env_file = "/secret"',
                      PROCESS + 'cwd = "../other"', PROCESS + 'transport = "http"',
                      PROCESS + 'transport = "process"\nendpoint = "http://127.0.0.1:9000"',
                      PROCESS + 'transport = "stdio"\nhealth = "http://127.0.0.1:9000"',
                      PROCESS + 'endpoint = "http://127.0.0.1:9000?token=private"',
                      PROCESS + 'endpoint = "http://example.org:9000"', 'malformed = ', 'a' * 65537):
            with self.subTest(value=value[:80]), self.assertRaises(ShooError):
                self.file.write_text(value)
                mcp.start('demo', wait_seconds=0)
        self.run.assert_not_called()
        self.exec.assert_not_called()

    def test_permissions_links_and_name_collisions_fail_closed(self):
        self.file.write_text(PROCESS)
        with patch('os.getuid', return_value=os.getuid() + 1), self.assertRaises(ShooError):
            mcp.start("demo", wait_seconds=0)
        self.file.chmod(0o666)
        with self.assertRaises(ShooError):
            mcp.start("demo", wait_seconds=0)
        self.file.chmod(0o600)
        self.managed.return_value = {'demo': mcp.MCPServer('demo', ('other',), self.home)}
        with self.assertRaisesRegex(ShooError, 'already configured'):
            mcp.start("demo", wait_seconds=0)
        self.managed.return_value = {}
        outside = self.file.rename(self.home / 'recipe.toml')
        self.file.symlink_to(outside)
        with self.assertRaises(ShooError):
            mcp.start("demo", wait_seconds=0)
        self.file.unlink()
        self.folder.rename(self.home / 'other')
        self.folder.symlink_to(self.home / 'other')
        with self.assertRaises(ShooError):
            mcp.start("demo", wait_seconds=0)
        self.run.assert_not_called()
        self.exec.assert_not_called()

    def test_bad_recipe_is_isolated_from_valid_services_and_models(self):
        self.file.write_text('kind = "service"\ncommand = [')
        (self.folder / 'ok.toml').write_text(PROCESS)
        (self.folder / 'rpc.toml').write_text(STDIO)
        with patch.object(mcp, 'check_health', return_value=False):
            records = mcp.status_records()
            self.assertEqual(records['demo']['state'], 'error')
            self.assertIn('Invalid service TOML', records['demo']['error'])
            self.assertEqual(records['ok']['state'], 'inactive')
            self.assertEqual(records['rpc']['state'], 'inactive')
            self.assertEqual(list(mcp.status_records(mcp_only=True)), ['rpc'])
        self.assertEqual(mcp.mcp_names(), ['rpc'])
        self.assertEqual(set(mcp.discover()), {'ok', 'rpc'})
        self.assertEqual({row['name'] for row in json.loads(self.command('recipe', 'list', '--json'))},
                         {'service/ok', 'service/rpc'})
        self.run.assert_not_called()

    def test_mcp_cli_and_bulk_actions_do_not_control_process_recipes(self):
        self.file.write_text(PROCESS)
        self.assertEqual(self.command('mcp', 'status', '--json').strip(), '{}')
        for action in ('start', 'stop', 'restart'):
            self.command('mcp', action, 'all')
            self.assertIn('shoo recipe', self.command('mcp', action, 'demo', fail=True))
        # A service might have changed transport since the list was read.
        with patch.object(mcp, 'mcp_names', return_value=['demo']):
            self.assertEqual(mcp.start_all()[0]['state'], 'error')
            with self.assertRaisesRegex(ShooError, 'shoo recipe'):
                mcp.stop_all()
            self.assertIn('shoo recipe', self.command('mcp', 'restart', 'all', fail=True))
        self.run.assert_not_called()
        self.exec.assert_not_called()

    def test_conflict_keeps_managed_route_but_recipe_controls_fail(self):
        self.file.write_text(PROCESS)
        self.managed.return_value = {'demo': mcp.MCPServer('demo', ('/opt/managed',), self.home,
                                                           transport='stdio', autostart=False)}
        self.assertEqual(mcp.discover()['demo'].command, ('/opt/managed',))
        with patch.object(mcp, 'check_health', return_value=False):
            self.assertEqual(mcp.status_records()['demo']['endpoint'], '/mcp/demo')
        for action in ('start', 'stop'):
            self.assertIn('already configured', self.command('recipe', action, 'service/demo', fail=True))
        self.run.assert_not_called()
        self.command('mcp', 'stop', 'demo')
        self.assertEqual(self.run.call_args_list[-2].args[0], ['systemctl', '--user', 'stop', 'shoo-mcp-demo.service'])
        self.file.write_text('broken = ')
        self.assertEqual(mcp.discover()['demo'].command, ('/opt/managed',))
        self.assertIn('Invalid service TOML', self.command('recipe', 'start', 'service/demo', fail=True))

    def test_recipe_controls_cannot_start_a_bundled_example(self):
        self.config.unlink()
        template = self.home / 'template.toml'
        template.write_text('[mcp.servers.example]\ncommand = ["unused"]\ntransport = "stdio"\n')
        with patch.object(catalog, 'DEFAULT', template):
            self.assertEqual(mcp.discover(), {})
            self.assertEqual(json.loads(self.command('recipe', 'list', '--json')), [])
            for action in ('start', 'stop'):
                self.assertIn('not configured', self.command('recipe', action, 'service/example', fail=True))
            (self.folder / 'example.toml').write_text(PROCESS)
            self.assertEqual(mcp.discover()['example'].transport, 'process')
            self.assertEqual(mcp.discover()['example'].command[0], '/opt/example')
        self.run.assert_not_called()
