"""Drive real curses through a PTY. Optional libvterm decodes displayed cells."""

from pathlib import Path

import subprocess
import tempfile
import unittest
import termios
import ctypes
import select
import signal
import json
import time
import sys
import pty
import os

ROOT = Path(__file__).resolve().parents[1]


class Rect(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int) for k in ('r1', 'r2', 'c1', 'c2')]


class Terminal:
    def __init__(self, base, size=(80, 24), root=ROOT, **settings):
        lib = self.lib = ctypes.CDLL('libvterm.so.0')
        lib.vterm_new.restype = lib.vterm_obtain_screen.restype = ctypes.c_void_p
        self.w, self.h = size
        self.vt = ctypes.c_void_p(lib.vterm_new(self.h, self.w))
        lib.vterm_set_utf8(self.vt, 1)
        self.screen = ctypes.c_void_p(lib.vterm_obtain_screen(self.vt))
        lib.vterm_screen_enable_altscreen(self.screen, 1)
        lib.vterm_screen_reset(self.screen, 1)
        self.fd, slave = pty.openpty()
        termios.tcsetwinsize(slave, (self.h, self.w))
        self.trace = base / 'trace'
        self.trace.write_text('')
        env = dict(PATH='/usr/bin', TERM='xterm-256color', LANG='C.UTF-8', HOME=str(base),
                   XDG_RUNTIME_DIR=str(base), TRACE=str(self.trace), PYTHONPATH=str(root)) | settings
        self.proc = subprocess.Popen([sys.executable, '-B', str(ROOT / 'tests/terminal_fixture.py')], env=env,
                                     stdin=slave, stdout=slave, stderr=slave, start_new_session=True, cwd=base)
        os.close(slave)
        self.output = bytearray()
        self.send('', 0.45)

    def send(self, keys, delay=.09):
        if keys:
            os.write(self.fd, keys.encode())
        until = time.monotonic() + delay
        while time.monotonic() < until:
            if select.select([self.fd], [], [], max(0, until - time.monotonic()))[0]:
                try:
                    raw = os.read(self.fd, 65536)
                except OSError:
                    break
                self.output.extend(raw)
                self.lib.vterm_input_write(self.vt, raw, len(raw))
        buf = ctypes.create_string_buffer(self.w * self.h * 8)
        end = self.lib.vterm_screen_get_text(self.screen, buf, len(buf), Rect(0, self.h, 0, self.w))
        text = buf.raw[:end].decode(errors='replace')
        if self.proc.poll() not in (0, None):
            raise AssertionError(text)
        return text

    def resize(self, w, h):
        self.w, self.h = w, h
        termios.tcsetwinsize(self.fd, (h, w))
        self.lib.vterm_set_size(self.vt, h, w)
        self.proc.send_signal(signal.SIGWINCH)
        return self.send('', .24)

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
        self.proc.wait(timeout=3)
        os.close(self.fd)
        self.lib.vterm_free(self.vt)


class TerminalTests(unittest.TestCase):
    def terminal(self, **kw):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        try:
            term = Terminal(base, **kw)
        except OSError as exc:
            if 'libvterm' in str(exc):
                self.skipTest(str(exc))
            raise
        self.addCleanup(term.close)
        return term

    def test_sizes_and_keys(self):
        term = self.terminal()
        for w, h in [(120, 36), (108, 32), (80, 24), (45, 19)]:
            term.send('1')
            screen = term.resize(w, h)
            for label in ('Resources', 'Recipes', 'Dependencies', 'Bench', 'F3', 'Whisper Large V3', 'RAM', 'Add model'):
                self.assertIn(label, screen)
            self.assertRegex(screen, r'Resources +Recipes +Dependencies +Bench(?:marks)? +.*F3')
            self.assertNotIn('Packages', screen)
            cpu, rest = screen.split('GPU 0', 1)
            gpu0, gpu1 = rest.split('GPU 1', 1)
            self.assertIn('CPU', cpu)
            self.assertIn('RAM', cpu)
            self.assertLess(cpu.index('System & other apps'), cpu.index('Add model'))
            self.assertNotIn('Bonsai', cpu)
            self.assertNotIn('Whisper', cpu)
            if h >= 24:
                self.assertIn('155.0 / 500.0 GiB', gpu1)
                self.assertIn('/mnt/ssd', gpu1)
            for block, other, model in ((gpu0, 'Other processes', 'Bonsai 2.5'),
                                        (gpu1, 'Other processes', 'Whisper Large')):
                self.assertLess(block.index(other), block.index(model))
                self.assertLess(block.index(model), block.index('Add model'))
            footer = screen.splitlines()[-1]
            self.assertIn('Tab switch', footer)
            self.assertIn('V presets', footer)
            self.assertNotIn('1–4', footer)
            self.assertNotIn('Shoo', screen)
            self.assertNotIn('Inference', screen)
            self.assertIn('display', term.send('i'))
            term.send('\x1b')
            screen = term.send('\r')
            self.assertIn('Muse Glimmer', screen)
            self.assertIn('Whisper Large V3', screen)
            self.assertIn('PrismML', screen)
            self.assertIn('● GPU 0', screen)
            self.assertIn('● GPU 1', screen)
            self.assertIn('CPU 17%', screen)
            self.assertNotIn('idle', screen)
            if w >= 80:
                self.assertRegex(screen, r'Recipe +Engine +Format +Device')
                self.assertRegex(screen, r'Bonsai 2.5 27B +PrismML +GGUF PTQ1_0 MTP +● GPU 0')
                self.assertRegex(screen, r'Whisper Large V3 +CTranslate2 +FP16 +● GPU 1')
                self.assertRegex(screen, r'GPT OSS 20B Uncensored +Ollama +MXFP4 *\n\n +FLUX')
            else:
                self.assertNotIn('Format', screen)
                self.assertIn('Format', term.send(']'))
                term.send('[')
        self.assertIn('Place model', term.send('\r'))
        self.assertIn('Replace model', term.send('jj\r'))
        term.resize(44, 18)
        term.send('j\rx')
        self.assertEqual(term.trace.read_text(), '')
        self.assertIn('Replace model', term.resize(80, 24))
        term.send('j\r', .4)
        self.assertIn('start muse-glimmer-1.5-30b fake-a unit0 False', term.trace.read_text())
        self.assertIn('Test ready', term.send('l'))
        term.send('\x1b')
        self.assertIn('supported range', term.send('p80\r'))
        term.send('\x1b')
        term.send('2s\r8192\r')
        self.assertIn('Unsaved', term.send('\x1b'))
        self.assertIn('8192', term.send('\r'))
        term.resize(44, 19)
        term.send('s')
        self.assertNotIn('saved', term.trace.read_text())
        term.resize(45, 19)
        term.send('s')
        self.assertIn('saved', term.trace.read_text())
        term.resize(108, 32)
        self.assertIn('Muse Glimmer', term.send('3', .32))
        self.assertIn('Qwen Chat', term.send('2/qwen-chat', .5))
        term.send('\x1b')
        self.assertIn('fixture', term.send('2', .3))
        term.send(' ')
        self.assertIn('Overnight benchmark', term.send('4b'))
        self.assertNotIn('job', term.trace.read_text())
        term.send('\r', .3)
        term.send('y', .35)
        self.assertIn('job', term.trace.read_text())
        self.assertNotIn('install', term.trace.read_text())
        term.send('й', .3)
        self.assertEqual(term.proc.wait(timeout=2), 0)

    def test_offload_is_one_service_and_a_read_only_allocation(self):
        term = self.terminal(size=(120, 36), OFFLOAD='1')
        for w, h in [(120, 36), (108, 32), (80, 24), (45, 19)]:
            screen = term.resize(w, h)
            cpu, rest = screen.split('GPU 0', 1)
            self.assertLess(cpu.index('System & other apps'), cpu.index('HyperQwen'))
            self.assertIn('offload', cpu)
            self.assertIn('5.0 GiB', cpu)
            self.assertNotIn(':8000', cpu)
            self.assertNotIn('Whisper', cpu)
            self.assertIn('HyperQwen', rest)
            if w >= 95:
                self.assertIn('2 running', screen)
                self.assertIn(':8000', rest)
        term.resize(80, 24)
        self.assertIn('vLLM CPU parameters', term.send('ci'))
        term.send('\x1bkx')
        self.assertEqual(term.trace.read_text(), '')
        term.send('jx', .3)
        self.assertIn('stop fake-a', term.trace.read_text())

    def test_save_and_update_full_preset_without_launching(self):
        term = self.terminal()
        self.assertIn('Save current models', term.send('v', .3))
        self.assertIn('Preset name', term.send('s'))
        self.assertIn('Presets', term.send('Editing\x1b'))
        screen = term.send('sEditing\r', .35)
        self.assertIn('Save preset', screen)
        self.assertIn('Bonsai 2.5', screen)
        self.assertIn('Whisper Large V3', screen)
        self.assertNotIn('fixture', screen)
        self.assertEqual(term.trace.read_text(), '')
        term.resize(44, 18)
        term.send('y')
        self.assertIn('Save preset', term.resize(45, 19))
        self.assertEqual(term.trace.read_text(), '')
        self.assertIn('Preset saved', term.send('y', .4))
        self.assertIn('Editing', term.send('v', .3))
        self.assertIn('Previously saved', term.send('sEDITING\r', .35))
        term.send('\x1b')
        self.assertIn('Update preset', term.send('u', .35))
        term.send('y', .4)
        term.send('v', .3)
        self.assertIn('Delete preset', term.send('d'))
        self.assertIn('Editing', term.send('\x1b'))
        term.send('dy', .4)
        self.assertNotIn('Editing', term.send('v', .3))
        self.assertEqual(term.trace.read_text().splitlines(), [
            'save-layout Editing new', 'save-layout Editing capture', 'remove-layout Editing capture'])

    def test_preset_selector_is_global_and_never_auto_applies(self):
        term = self.terminal(LAYOUT='1')
        for tab in '2341':
            self.assertIn('F3 Presets', term.send(tab))
            self.assertIn('Studio', term.send('\x1bOR', .3))
            self.assertIn('Review preset', term.send('\r', .3))
            term.send('\x1b')
            term.send('\x1b')
        self.assertEqual(term.trace.read_text(), '')

    def test_preview_preset_is_read_only_until_approved(self):
        term = self.terminal(LAYOUT='1')
        screen = term.send('v', .3)
        self.assertIn('Studio', screen)
        self.assertIn('2 models', screen)
        screen = term.send('\r', .35)
        for label in ('Review preset', 'Replace', 'Keep', 'GPU 0', 'GPU 1', 'Bonsai', 'Muse Glimmer',
                      'shoo-model-0-example.service', 'context=8192'):
            self.assertIn(label, screen)
        term.send('\x1b')
        self.assertEqual(term.trace.read_text(), '')
        term.send('\r', .3)
        term.resize(44, 18)
        term.send('y')
        self.assertEqual(term.trace.read_text(), '')
        self.assertIn('Review preset', term.resize(108, 32))
        self.assertIn('Preset applied', term.send('y', .4))
        self.assertEqual(term.trace.read_text(), 'apply-layout Studio reviewed\n')

    def test_preset_requires_a_separate_code_approval_and_current_revision(self):
        term = self.terminal(LAYOUT='1', TRUST_LAYOUT='1')
        term.send('v', .3)
        term.send('\r', .3)
        screen = term.send('y')
        self.assertIn('Third-party code', screen)
        self.assertIn('ab' * 32, screen)
        self.assertIn('No external network', screen)
        term.send('y\x1b')
        self.assertEqual(term.trace.read_text(), '')
        term.send('\r', .3)
        term.send('yt', .4)
        self.assertEqual(term.trace.read_text(), 'apply-layout Studio reviewed ' + 'ab' * 32 + '\n')
        term = self.terminal(LAYOUT='1', STALE_LAYOUT='1')
        term.send('v', .3)
        self.assertIn('This preset changed', term.send('\r', .3))
        term.send('y')
        self.assertEqual(term.trace.read_text(), '')

    def test_tab_navigation_keeps_the_device(self):
        term = self.terminal()
        self.assertIn('› GPU 0  RTX 3090', term.send('\t'))
        self.assertIn('› GPU 1  RTX 5080', term.send('\x1bOC'))
        self.assertIn('Weights', term.send('\t', .3))
        self.assertIn('Job ', term.send('\t'))
        self.assertIn('Add model', term.send('\t'))
        self.assertIn('Job ', term.send('\x1b[Z'))
        self.assertIn('› GPU 1  RTX 5080', term.send('2'))
        self.assertIn('› GPU 0  RTX 3090', term.send('\x1bOD'))
        self.assertIn('1–4   Select tab', term.send('?'))
        self.assertEqual(term.trace.read_text(), '')

    def test_model_and_tool_install_are_explicit(self):
        term = self.terminal(size=(108, 32))
        screen = term.send('2', .3)
        self.assertIn('fixture', screen)
        self.assertNotIn('Qwen2.5', screen)
        self.assertIn('A install', screen)
        self.assertIn('Build recipe', term.send('aqwen-chat\x0e', .55))
        screen = term.send('s')
        self.assertIn('Review recipe', screen)
        self.assertIn('llama-cuda', screen)
        self.assertIn('Files and SHA-256', term.send('i'))
        for _ in range(4):
            term.send('\x1b')
        self.assertEqual(term.trace.read_text(), '')
        term.send('c', .35)
        screen = term.send('/qwen-chat\x0e', .5)
        self.assertIn('llama-cpu', screen)
        self.assertNotIn('llama-cuda', screen)
        term.send('sy', .55)
        self.assertIn('install qwen-05b', term.trace.read_text())
        self.assertIn('Qwen2.5', term.send(''))
        self.assertIn('Recipe preview', term.send('/scratch-fs\r', .5))
        screen = term.send('\r', .4)
        self.assertIn('Review recipe', screen)
        self.assertIn('/mcp/scratch-fs', screen)
        self.assertNotIn('install-recipe scratch-fs', term.trace.read_text())
        screen = term.send('y', .55)
        self.assertIn('install-recipe scratch-fs cpu False', term.trace.read_text())
        self.assertRegex(screen, r'▎ +scratch-fs')
        self.assertNotIn('start', term.trace.read_text())

    def test_compose_with_disk_target_profile_and_launch(self):
        term = self.terminal(size=(108, 32))
        self.assertIn('Build recipe', term.send('2/qwen-chat\x0e', .55))
        term.send('\r\x15Travel\r')
        self.assertIn('Q8_0', term.send('j\rj\r'))
        self.assertIn('RTX 5080', term.send('jj\rj\r'))
        self.assertIn('Weights disk', term.send('j\r', .34))
        term.send('j\r')
        self.assertIn('Profile', term.send('j\rj\r'))
        screen = term.send('s')
        self.assertIn('Review recipe', screen)
        self.assertIn(str(term.trace.parent), screen)
        self.assertIn('RTX 5080', screen)
        self.assertEqual(term.trace.read_text(), '')
        term.send('y', .6)
        self.assertIn('pkg/qwen-05b/q8/llama-cuda', term.trace.read_text())
        self.assertNotIn('start', term.trace.read_text())
        screen = term.send('')
        self.assertIn('Travel', screen)
        self.assertIn('› GPU 1  RTX 5080', screen)
        self.assertIn('Place model', term.send('\r'))
        term.send('j\r', .35)
        self.assertIn('start pkg/qwen-05b/q8/llama-cuda fake-b None True', term.trace.read_text())
        self.assertIn('recipe Travel', term.trace.read_text())
        term.send('2', .35)
        self.assertIn('Forget recipe', term.send('d'))
        self.assertNotIn('Travel', term.send('y', .5))
        self.assertNotIn('remove', term.trace.read_text())

    def test_draft_resize_and_discard_do_not_install(self):
        term = self.terminal()
        self.assertIn('Build recipe', term.send('2/qwen-chat\x0e', .55))
        term.send('\r\x15Mobile\r')
        term.resize(44, 18)
        term.send('sy')
        self.assertIn('Mobile', term.resize(45, 19))
        self.assertIn('Unsaved changes', term.send('\x1b'))
        self.assertIn('Build recipe', term.send('\r'))
        term.send('\x1b')
        screen = term.send('j\r')
        self.assertIn('Find recipe', screen)
        self.assertIn('qwen-chat', screen)
        self.assertIn('Recipes', term.send('\x1b'))
        self.assertEqual(term.trace.read_text(), '')

    def test_package_sections_survive_scrolling_filtering_and_resize(self):
        term = self.terminal(size=(120, 36), STORED='1')
        screen = term.send('3', .35)
        self.assertRegex(screen, r'Weights +Source +Version +On disk')
        self.assertNotIn('type', screen.lower())
        self.assertEqual(screen.count('Weights'), 1)
        self.assertRegex(screen, r'\n +Engines *\n +llama.cpp')
        self.assertRegex(screen, r'\n +MCP *\n +MCP Filesystem')
        self.assertNotIn('Type', term.send(']'))
        term.send('[')
        for size in [(45, 19), (80, 24), (108, 32), (120, 36)]:
            term.send('3')
            screen = term.resize(*size)
            self.assertRegex(screen, r'Weights .*On disk')
            screen = term.send('j' * 13, .22)
            self.assertRegex(screen, r'Engines *\n *▎ llama.cpp · CPU')
            screen = term.send('\x1bOF')
            self.assertRegex(screen, r'\n +MCP *\n *▎ MCP Filesystem')
            self.assertNotIn('Type', screen)
        self.assertIn('Filter packages', term.send('f'))
        screen = term.send('jj\r')
        self.assertRegex(screen, r'Engines +Source +Version +On disk')
        self.assertEqual(screen.count('Engines'), 1)
        self.assertNotIn('Weights', screen)
        self.assertNotIn('MCP', screen)
        self.assertEqual(term.trace.read_text(), '')

    def test_package_disk_monitor_and_confirmed_movement(self):
        term = self.terminal(size=(108, 32), STORED='1')
        screen = term.send('3', .4)
        self.assertIn('155.0 / 500.0 GiB', screen)
        self.assertIn('345 GiB free', screen)
        self.assertIn('/mnt/ssd', screen)
        self.assertIn('384 MiB', screen)
        self.assertIn('M move', screen)
        self.assertIn('Move package to', term.send('m', .3))
        self.assertIn('Move package', term.send('j\r', .35))
        term.resize(44, 18)
        term.send('y')
        term.resize(80, 24)
        term.send('\x1b')
        self.assertEqual(term.trace.read_text(), '')
        for keys, name, size in [('3', 'qwen-05b', '384 MiB'), ('3fjj\r', 'llama-cpu', '122 MiB'),
                                 ('3fjjj\r', 'scratch-fs', '9.0 MiB')]:
            term.send(keys, .3)
            term.send('m', .3)
            screen = term.send('j\r', .3)
            self.assertIn('Move package', screen)
            self.assertIn(size, screen)
            self.assertNotIn(name, term.trace.read_text())
            screen = term.send('y', .55)
            self.assertIn('move ' + name + ' reviewed', term.trace.read_text())
            self.assertIn('› /mnt/ssd', screen)
        self.assertNotIn('install', term.trace.read_text())

    def test_slow_storage_does_not_block_keys(self):
        term = self.terminal(SLOW_DISK='1')
        self.assertIn('Reading disks', term.send('3', .2))
        self.assertIn('Recipes', term.send('2'))
        term.send('q')
        self.assertEqual(term.proc.wait(timeout=1), 0)

    def test_category_filters_and_mcp_lifecycle(self):
        term = self.terminal()
        screen = term.send('2f' + 'j' * 5 + '\r', .45)
        self.assertIn('fixture', screen)
        self.assertNotIn('Bonsai', screen)
        self.assertIn('/mcp/fixture', term.send('i'))
        term.send('\x1b')
        for key in ('\r', 's', 'x'):
            term.send(key, .35)
        self.assertEqual(term.trace.read_text().splitlines(), [
            'tool fixture', 'restart-tool fixture', 'stop-tool fixture'])
        self.assertIn('Engine', term.send('3fjj\r'))
        self.assertNotIn('Qwen2.5', term.send(''))
        self.assertIn('Dependencies', term.send('i', .35))
        term.send('\x1b')
        self.assertNotIn('install', term.trace.read_text())

    def test_layer_split_manual_confirmation_and_resize(self):
        term = self.terminal(SPLIT='1')
        self.assertIn('Plain GGUF', term.send('2', .3))
        self.assertIn('Second GPU', term.send('g'))
        self.assertIn('target share', term.send('\r'))
        screen = term.send('40\r')
        for label in ('Split layers', '60%', '40%', 'RTX 3090', 'RTX 5080'):
            self.assertIn(label, screen)
        term.resize(44, 18)
        term.send('y')
        self.assertEqual(term.trace.read_text(), '')
        term.resize(80, 24)
        term.send('\x1b')
        self.assertEqual(term.trace.read_text(), '')
        term.send('g\r40\ry', .55)
        self.assertIn('split fake-b 40', term.trace.read_text())

    def test_reference_choice_and_confirmation(self):
        term = self.terminal(size=(108, 32))
        self.assertIn('Find recipe', term.send('2a'))
        term.send('hf/Owner/Model@v2')
        self.assertEqual(term.trace.read_text(), '')
        screen = term.send('\r', .5)
        self.assertIn('Review recipe', screen)
        self.assertIn('trust & install', screen)
        self.assertIn('Q4_K_M', screen)
        self.assertIn('Files and SHA-256', term.send('i'))
        term.send('\x1b')
        term.resize(44, 18)
        term.send('y')
        self.assertEqual(term.trace.read_text().splitlines(), ['inspect hf/Owner/Model@v2'])
        self.assertIn('Review recipe', term.resize(108, 32))
        self.assertIn('Recipe saved', term.send('y', .5))
        self.assertEqual(term.trace.read_text().splitlines()[1:], ['install-recipe qwen-05b fake-a False'])

    def test_reference_and_recipe_require_review(self):
        term = self.terminal(size=(45, 19), LONG_REF='1')
        term.send('2c/', .4)
        self.assertIn('CPU', term.send(''))
        self.assertIn('Review recipe', term.send('github/team/example@v1\r', .5))
        term.send('y')
        self.assertIn('review and confirm', term.send(''))
        self.assertNotIn('install-recipe', term.trace.read_text())
        screen = term.send('\x1bOF')
        self.assertIn('Save recipe   Travel', screen)
        self.assertIn('Recipe saved', term.send('y', .5))
        self.assertIn('install-recipe qwen-05b cpu False', term.trace.read_text())
        self.assertNotIn('start', term.trace.read_text())

    def test_reference_preview_cancellation(self):
        term = self.terminal(SLOW_REF='1')
        term.send('2/hf/owner/model')
        term.send('\x1b')
        self.assertEqual(term.trace.read_text(), '')
        self.assertIn('Read recipe', term.send('agithub/org/repo@v2\r', .3))
        self.assertIn('Find recipe', term.send('\x1b'))
        self.assertEqual(term.trace.read_text().splitlines(), ['inspect github/org/repo@v2'])
        term.send('\x1b')
        term.send('q')
        self.assertEqual(term.proc.wait(timeout=1), 0)

    def test_local_recipe_appears_without_running_anything(self):
        term = self.terminal(size=(108, 32))
        path = term.trace.parent / 'local recipe.toml'
        path.write_text('name="Local chat"\nweights="shoo/qwen-05b"\nquant="Q8_0"\n')
        term.send('2/' + str(path), .35)
        screen = term.send('\r', .5)
        self.assertIn('Review recipe', screen)
        self.assertIn('Local chat', screen)
        self.assertIn('q8', screen)
        self.assertEqual(term.trace.read_text(), '')
        self.assertIn('local recipe.toml', term.send('\x1b'))
        self.assertEqual(term.trace.read_text(), '')

    def test_recipe_transfer_progress_and_cancel(self):
        term = self.terminal(size=(120, 36), SLOW_DOWNLOAD='1')
        self.assertIn('Review recipe', term.send('2/qwen-chat\x02', .6))
        screen = term.send('y', .55)
        for item in ('Downloading', 'fixture.gguf', 'MiB/s', 'ETA', '^X cancel'):
            self.assertIn(item, screen)
        self.assertIn('^X cancel', term.resize(45, 19))
        self.assertIn('Transfer cancelled', term.send('\x18', .5))
        self.assertEqual(term.trace.read_text(), '')

    def test_recipe_preview_information_and_profile(self):
        term = self.terminal(size=(120, 36))
        screen = term.send('2/gpt-oss', .6)
        for label in ('GPT OSS 20B', 'Low VRAM', 'llama.cpp', 'Free VRAM', '16,384 tokens', 'ggml-org/'):
            self.assertIn(label, screen)
        self.assertIn('RTX 5080', term.send('\x1bOC', .65))
        screen = term.send('\x1bOQ', .25)
        self.assertIn('Recipe preview', screen)
        self.assertIn('4,096 tokens', screen)
        self.assertIn('SHA-256', term.send('\x1bOQ'))
        self.assertIn('Profile', term.send('\x1bOQp', .5))
        self.assertIn('Review recipe', term.send('jj\r', .45))
        self.assertIn('context=16384', term.send(''))
        self.assertIn('Find recipe', term.send('\x1b'))
        self.assertEqual(term.trace.read_text(), '')

    def test_install_and_launch_requires_review_of_placement(self):
        term = self.terminal(size=(120, 36))
        term.send('2/qwen-chat', .6)
        self.assertIn('Recipe preview', term.send('\r'))
        self.assertIn('Device in use', term.send('r', .4))
        screen = term.send('j\r', .5)
        self.assertIn('Replace    unit0', screen)
        self.assertIn('Start after installation', screen)
        self.assertEqual(term.trace.read_text(), '')
        term.resize(44, 18)
        term.send('y\r')
        term.resize(80, 24)
        self.assertIn('Find recipe', term.send('\x1b'))
        self.assertEqual(term.trace.read_text(), '')

    def test_installed_info_scrolling_and_settings(self):
        term = self.terminal(size=(108, 32))
        term.send('2j', .35)
        screen = term.send('i', .35)
        for text in ('Recipe info', 'Ready', 'Bonsai 2.5 27B', 'http://127.0.0.1:8086/v1', 'Launch settings', 'PrismML'):
            self.assertIn(text, screen)
        self.assertIn('unit0', term.send('\x1bOQ'))
        self.assertIn('Launch settings', term.send('\x1bOQ'))
        self.assertIn('Recipe info', term.resize(45, 19))
        self.assertIn('/fixture/model', term.send('\x1bOF'))
        term.resize(44, 18)
        term.send('s\r')
        self.assertEqual(term.trace.read_text(), '')
        self.assertIn('Recipe info', term.resize(80, 24))
        self.assertIn('Bonsai', term.send('s'))
        term.send('\x1b')
        self.assertRegex(term.send(''), r'▎ +Bonsai')
        self.assertEqual(term.trace.read_text(), '')

    def test_installed_info_logs_follow_instance_on_another_gpu(self):
        term = self.terminal(size=(108, 32))
        term.send('2j\x1bOC', .45)
        screen = term.send('i', .35)
        self.assertIn('GPU 1 · RTX 5080', screen)
        self.assertIn('Ready · GPU 0', screen)
        self.assertIn('Listening locally', term.send('l', .35))
        self.assertEqual(term.trace.read_text(), '')

    def test_search_narrow_reflow_and_unavailable(self):
        term = self.terminal(size=(45, 19))
        screen = term.send('2/Basalt', .6)
        self.assertIn('Unavailable', screen)
        screen = term.send('\r')
        self.assertIn('Recipe preview', screen)
        self.assertIn('CC 8.6', screen)
        self.assertNotIn('Enter install', screen)
        self.assertIn('Recipe preview', term.send('\r'))
        term.send('\x1b')
        screen = term.send('\x1bOC', .55)
        self.assertIn('Needs RAM', screen)
        self.assertIn('Weights', term.resize(80, 24))
        self.assertIn('NVFP4', term.resize(108, 32))
        self.assertIn('Recipe preview', term.send('\r'))
        self.assertIn('Weights disk', term.send('m', .45))
        term.send('\x1b')
        self.assertIn('Find recipe', term.send(''))
        self.assertEqual(term.trace.read_text(), '')

    def test_explicit_addition_and_resource_selection(self):
        term = self.terminal()
        self.assertIn('Select a running model', term.send('x'))
        self.assertNotIn('stop', term.trace.read_text())
        self.assertIn('› RAM', term.send('c\r'))
        term.send('\x1b')
        term.send('c', .25)
        self.assertIn('Place model', term.send('\r\r'))
        term.send('j\r', .4)
        self.assertIn('fake-a None True', term.trace.read_text())
        self.assertNotIn('stop', term.trace.read_text())
        self.assertIn('Instance', term.send('k\r'))
        self.assertIn('unit0', term.send(''))
        term.send('\x1b')
        term.send('x', .3)
        self.assertIn('stop fake-a', term.trace.read_text())

    def test_terminal_theme_and_cancel(self):
        term = self.terminal()
        path = term.trace.parent / '.config/shoo/theme.json'
        self.assertNotRegex(term.output, rb'\x1b\](?:4|104|11|111)(?:;|\x07|\x1b)')
        self.assertNotRegex(term.output, rb'\x1b\[(?:\d+;)*(?:4[0-8]|10[0-7])(?:;\d+)*m')
        term.send('2j')
        self.assertIn('[Terminal]', term.send(','))
        self.assertIn('[Graphite]', term.send('j'))
        term.resize(44, 18)
        term.send('j\r')
        self.assertFalse(path.exists())
        term.resize(80, 24)
        term.send('\x1b')
        self.assertIn('bonsai-2.5-27b', term.send('i'))
        self.assertFalse(path.exists())
        self.assertEqual(term.trace.read_text(), '')

    def test_theme_persists_across_sessions(self):
        config = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = config / 'shoo/theme.json'
        term = self.terminal(XDG_CONFIG_HOME=str(config))
        self.assertIn('fixture', term.send('2', .32))
        self.assertIn('Terminal', term.send('\x1bOS'))  # F4 in xterm-256color
        self.assertIn('fixture', term.send('j\r', .24))
        self.assertEqual(json.loads(path.read_text()), 'graphite')
        term.send('q')
        self.assertEqual(term.proc.wait(timeout=2), 0)
        term = self.terminal(XDG_CONFIG_HOME=str(config))
        term.send(',j\r', .24)
        self.assertEqual(json.loads(path.read_text()), 'paper')
        self.assertIn('[Terminal]', term.send(',j'))
        term.send('\r')
        self.assertEqual(json.loads(path.read_text()), 'terminal')

    def test_theme_fallback(self):
        config = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = config / 'shoo/theme.json'
        path.parent.mkdir()
        path.write_text('broken')
        term = self.terminal(XDG_CONFIG_HOME=str(config))
        self.assertIn('[Terminal]', term.send(','))
        self.assertEqual(path.read_text(), 'broken')
        for name in ('xterm', 'vt100'):
            term = self.terminal(TERM=name)
            self.assertIn('256 colors', term.send(','))
            self.assertIn('Resources', term.send(''))

    def test_empty_long_slow(self):
        term = self.terminal(EMPTY='1')
        self.assertIn('No recipes', term.send('2'))
        self.assertNotIn('I to install', term.send('3'))
        self.assertIn('No matching packages', term.send('snothing\r'))
        self.assertIn('No installed packages', term.send('\x1b'))
        term = self.terminal(LONG='1', size=(45, 19))
        self.assertIn('длинный/', term.send('2i'))
        term = self.terminal(SLOW='1')
        term.send('q')
        self.assertEqual(term.proc.wait(timeout=1), 0)
