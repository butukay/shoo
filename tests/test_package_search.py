"""Drive the installed dependency list, its read-only search and management actions in a PTY."""

import unittest

if __package__:
    from . import test_terminal
else:
    import test_terminal


class PackageSearchTests(unittest.TestCase):
    terminal = test_terminal.TerminalTests.terminal

    def assert_no_installer(self, text):
        self.assertNotRegex(text.lower(), r'\b(?:install|add|update|import|download|build|create)\b')
        self.assertNotIn('review upstream', text.lower())

    def test_upstream_details_are_read_only(self):
        term = self.terminal(size=(108, 32), UPSTREAM='1')
        screen = term.send('3', .35)
        self.assertIn('Source', screen)
        self.assertIn('Runtimes & libraries', screen)
        self.assertEqual(screen.count('Dependencies'), 1)
        self.assertIn('HuggingFace', screen)
        self.assertIn('GitHub', screen)
        for label in ('HuggingFace base', 'HuggingFace prepared', 'HuggingFace weights', 'GitHub source', 'PyPI library'):
            self.assertNotIn(label, screen)
        self.assertNotIn('indexer', screen)
        self.assert_no_installer(screen.splitlines()[-1])
        details = term.send('\x1bOQ', .25)
        self.assertIn('https://huggingface.co/meta-models/', details)
        self.assertIn('shoo/muse-gguf@', details)
        self.assertIn('16.4 GiB', details)
        self.assert_no_installer(details.splitlines()[-1])
        self.assertEqual(details, term.send('u', .25))
        self.assertEqual(screen, term.send('\x1b', .25))
        search = term.send('sDisty0', .25)
        self.assertIn('FLUX.2', search)
        self.assert_no_installer(search.splitlines()[-1])
        details = term.send('\r', .25)
        self.assertIn('shoo/flux-klein-sdnq@', details)
        self.assertIn('SDNQ', details)
        self.assertEqual(details, term.send('u'))
        self.assertEqual(search, term.send('\x1b', .25))
        self.assertEqual(term.trace.read_text(), '')

    def test_command_service_has_no_mcp_route(self):
        term = self.terminal(size=(80, 24), UPSTREAM='1')
        screen = term.send('2f' + 'j' * 6 + '\r', .45)
        self.assertIn('indexer', screen)
        self.assertIn('process', screen)
        self.assertNotIn('ready', screen)
        details = term.send('i')
        self.assertIn('service/indexer', details)
        self.assertNotIn('/mcp/', details)
        term.send('\x1b')
        term.send('\r', .35)
        term.send('x', .35)
        self.assertEqual(term.trace.read_text().splitlines(), ['tool indexer', 'stop-tool indexer'])

    def test_inventory_and_local_search_omit_registry_only_rows(self):
        term = self.terminal(size=(120, 36), STORED='1')
        for keys in ('3', 's'):
            screen = term.send(keys, .3)
            for label in ('Qwen2.5', 'Muse Glimmer', 'llama.cpp · CPU', 'MCP Filesystem'):
                self.assertIn(label, screen)
            for label in ('Available', 'SmolVLM', 'Whisper Tiny', 'llama.cpp · CUDA', 'Install package'):
                self.assertNotIn(label, screen)
        self.assertIn('Search', screen)
        self.assertNotIn('SmolVLM 500M', term.send('smolvlm\r'))
        self.assertIn('Qwen2.5', term.send('\x15qwen-05b'))
        self.assertEqual(term.trace.read_text(), '')

    def test_install_shortcuts_are_absent_from_inventory_and_help(self):
        term = self.terminal(size=(120, 36), STORED='1')
        screen = term.send('3', .35)
        self.assertIn('M move', screen)
        self.assertIn('S search', screen)
        self.assert_no_installer(screen.splitlines()[-1])
        hints = term.send('?')
        self.assertIn('Dependencies', hints)
        self.assert_no_installer(hints)
        for label in ('filter', 'search', 'move', 'roll back', 'remove'):
            self.assertIn(label, hints.lower())
        term.send('\x1b')
        for key in ('a', 'u', '\x12'):
            with self.subTest(key=key):
                self.assertEqual(screen, term.send(key, .22))
        self.assertEqual(term.trace.read_text(), '')

    def test_enter_i_and_f2_only_inspect_weights(self):
        term = self.terminal(size=(108, 32), STORED='1')
        inventory = term.send('3', .35)
        self.assertRegex(inventory, r'▎ +Qwen2.5')
        for key in ('\r', 'i', '\x1bOQ'):
            with self.subTest(key=key):
                details = term.send(key, .2)
                self.assertIn('qwen-05b', details)
                self.assertIn('384 MiB', details)
                self.assertNotIn('Build recipe', details)
                self.assert_no_installer(details.splitlines()[-1])
                self.assertEqual(details, term.send('ay\x12u'))
                self.assertEqual(inventory, term.send('\x1b', .22))
        self.assertFalse((term.trace.parent / '.config/shoo/launch-presets.json').exists())
        self.assertEqual(term.trace.read_text(), '')

    def test_remote_reference_and_control_keys_never_invoke_the_installer(self):
        term = self.terminal(size=(45, 19))
        self.assert_no_installer(term.send('3', .3).splitlines()[-1])
        for reference in ('hf/Team/Qwen@v2', 'github/user/repo', 'shoo/llama-cuda', './recipe.toml'):
            with self.subTest(reference=reference):
                screen = term.send('s' + reference + '\x12\ry', .25)
                self.assertIn('No matching packages', screen)
                self.assertNotIn('Select weights', screen)
                self.assertNotIn('Review installation', screen)
                self.assertIn('Dependencies', term.send('\x1b'))
        self.assertEqual(term.trace.read_text(), '')

    def test_search_treats_shortcuts_as_text_and_restores_selection(self):
        term = self.terminal()
        self.assertRegex(term.send('3j', .3), r'▎ +Bonsai')
        for key in ('ы', 's'):
            self.assertIn('Search', term.send(key))
            screen = term.send('qisadm 1234 jk', .3)
            self.assertIn('qisadm 1234 jk', screen)
            self.assertNotIn('Bonsai', screen)
            self.assertNotIn('Qwen2.5', term.send('\x15qwen-05b', .25))
            self.assertIn('Glimmer', term.send('\x15Glimmer', .25))
            self.assertRegex(term.send('\x1b'), r'▎ +Bonsai')
        self.assertIn('Job ', term.send('s\t', .3))
        self.assertNotIn('Search', term.send('\x1b[Z', .3))
        self.assertEqual(term.trace.read_text(), '')

    def test_prefix_matches_and_filtered_selection(self):
        term = self.terminal(STORED='1')
        initial = term.send('3fjj\rj', .3)
        self.assertRegex(initial, r'▎ +Glimmer')
        screen = term.send('sllama')
        self.assertRegex(screen, r'▎ +llama.cpp · CPU')
        self.assertNotIn('llama.cpp · CUDA', screen)
        self.assertIn('llama-cpu', term.send('\r'))
        self.assertEqual(screen, term.send('\x1b'))
        self.assertEqual(initial, term.send('\x1b'))
        self.assertIn('No matching packages', term.send('sllama-cuda'))
        self.assertIn('No matching packages', term.send('\x15smolvlm'))
        self.assertEqual(initial, term.send('\x1b'))
        self.assertEqual(term.trace.read_text(), '')

    def test_f2_inspects_package_and_keeps_query(self):
        term = self.terminal()
        for keys in ('3j', 'sbonsai'):
            screen = term.send(keys, .3)
            self.assertRegex(screen, r'▎ +Bonsai')
            details = term.send('\x1bOQ')
            self.assertIn('bonsai-2.5-27b', details)
            self.assertNotIn('Install package', details)
            self.assertEqual(screen, term.send('\x1b'))
        self.assertEqual(term.trace.read_text(), '')

    def test_mcp_search_and_resize_stay_in_the_installed_inventory(self):
        term = self.terminal(size=(45, 19), STORED='1')
        self.assertNotIn('MCP Filesystem', term.send('3sscratch-fsx', .3))
        self.assertIn('MCP Filesystem', term.send('\x7f'))
        term.resize(44, 18)
        term.send('\ry')
        screen = term.resize(80, 24)
        self.assertIn('MCP Filesystem', screen)
        self.assertIn('Search', screen)
        details = term.send('\r', .3)
        self.assertIn('scratch-fs', details)
        self.assertNotIn('Review installation', details)
        self.assertEqual(screen, term.send('\x1b'))
        self.assertEqual(term.trace.read_text(), '')

    def test_empty_inventory_has_no_install_entry(self):
        term = self.terminal(size=(80, 24), EMPTY='1')
        empty = term.send('3', .35)
        self.assertIn('No installed packages', empty)
        self.assertNotIn('I to install', empty)
        self.assert_no_installer(empty.splitlines()[-1])
        self.assertEqual(empty, term.send('iauy\x12\r'))
        self.assertIn('No matching packages', term.send('sscratch-fs\r'))
        self.assertEqual(term.trace.read_text(), '')

    def test_remove_and_rollback_still_need_confirmation(self):
        term = self.terminal(size=(80, 24), STORED='1')
        term.send('3', .35)
        for key, title, action in [('z', 'Roll back', 'rollback'), ('d', 'Remove', 'remove')]:
            before = term.trace.read_text()
            self.assertIn(title, term.send(key))
            term.send('\x1b')
            self.assertEqual(before, term.trace.read_text())
            self.assertIn(title, term.send(key))
            term.send('y', .4)
            self.assertEqual(term.trace.read_text(), before + action + ' qwen-05b\n')
