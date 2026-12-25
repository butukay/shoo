"""Install from a release tree with no live services, user settings or downloads."""

from pathlib import Path

import subprocess
import tempfile
import unittest
import shutil
import sys
import os

from shoo import distribution


class DistributionTests(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        source = Path(__file__).resolve().parents[1]
        self.checkout = base / 'release copy'
        for name in ('LICENSE', 'bin/shoo', 'config/desktop.toml', 'recipes.toml', 'install.py'):
            target = self.checkout / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)
        for folder in ('registry', 'shoo'):
            shutil.copytree(source / folder, self.checkout / folder, ignore=shutil.ignore_patterns('__pycache__'))
        self.home = base / 'new user'
        self.home.mkdir(mode=0o700)
        self.link = self.home / '.local/bin/shoo'
        self.root = self.home / '.local/lib/shoo'
        self.env = dict(HOME=str(self.home), PATH='/usr/bin:/bin', LANG='C.UTF-8', XDG_RUNTIME_DIR=str(self.home),
                        XDG_DATA_HOME=str(self.home / 'data'), XDG_CONFIG_HOME=str(self.home / 'config'),
                        XDG_STATE_HOME=str(self.home / 'state'), DBUS_SESSION_BUS_ADDRESS='unix:path=/nonexistent')

    def command(self, *args, fail=False):
        proc = subprocess.run(args, cwd=self.home, env=self.env, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, int(fail), proc.stderr or proc.stdout)
        return proc.stderr if fail else proc.stdout

    def install(self, **kw):
        return self.command(sys.executable, self.checkout / 'install.py', **kw)

    def test_isolated_install_update_and_uninstall(self):
        self.assertEqual(set(distribution.MODULES), {p.stem for p in (self.checkout / 'shoo').glob('*.py')})
        for name in ('.env', 'runtime/engine', 'shoo/private.py', 'config/settings.toml', 'registry/notes.txt'):
            path = self.checkout / name
            path.parent.mkdir(exist_ok=True)
            path.write_text('private')
        for path in (self.home / 'config/shoo/personal.toml', self.home / 'data/shoo/model.bin'):
            path.parent.mkdir(parents=True)
            path.write_text('keep')
        self.assertIn('installed', self.install())
        self.assertTrue(self.link.is_symlink())
        first = self.link.resolve().parents[1]
        for name in ('.env', 'runtime', 'shoo/private.py', 'config/settings.toml', 'registry/notes.txt'):
            self.assertFalse((first / name).exists())
        self.assertIn('already current', self.install())
        self.assertIn('Validated', self.command(self.link, 'package', 'validate'))
        self.assertIn('shoo test', self.command(self.link, 'test', '--help'))
        self.assertIn('gemma4-12b', self.command(self.link, 'recipe', 'search', 'gemma', '--device', 'cpu'))
        (self.checkout / 'LICENSE').write_text('updated')
        self.assertIn('updated', self.command(self.link, 'update', self.checkout))
        second = self.link.resolve().parents[1]
        self.assertNotEqual(first, second)
        self.assertTrue((first / 'bin/shoo').is_file())
        self.assertEqual((second / 'LICENSE').read_text(), 'updated')
        shutil.rmtree(self.checkout)
        self.assertIn('confirm', self.command(self.link, 'uninstall', fail=True))
        self.assertIn('uninstalled', self.command(self.link, 'uninstall', '--yes'))
        self.assertFalse(os.path.lexists(self.link))
        self.assertFalse(self.root.exists())
        self.assertEqual((self.home / 'data/shoo/model.bin').read_text(), 'keep')
        self.assertEqual((self.home / 'config/shoo/personal.toml').read_text(), 'keep')

    def test_foreign_launcher_and_source_links_are_not_followed(self):
        self.link.parent.mkdir(parents=True)
        self.link.write_text('custom launcher')
        self.assertIn('No managed', self.install(fail=True))
        self.assertEqual(self.link.read_text(), 'custom launcher')
        self.link.unlink()
        self.link.symlink_to(self.home / 'missing')
        self.assertIn('No managed', self.install(fail=True))
        self.assertEqual(self.link.readlink(), self.home / 'missing')
        self.link.unlink()
        target = self.checkout / 'config/desktop.toml'
        target.rename(self.home / 'personal')
        target.symlink_to(self.home / 'personal')
        self.assertIn('regular release file', self.install(fail=True))
        self.assertFalse(os.path.lexists(self.link))
        self.assertFalse(self.root.exists())

    def test_failed_upgrade_or_local_edits_keep_the_old_release(self):
        self.install()
        current = self.link.resolve()
        index = self.checkout / 'recipes.toml'
        index.write_text('schema = 1\n')
        self.assertIn('catalog does not match', self.install(fail=True))
        self.assertEqual(self.link.resolve(), current)
        self.assertIn('Validated', self.command(self.link, 'package', 'validate'))
        self.assertIn('shoo test', self.command(self.link, 'test', '--help'))
        edited = current.parents[1] / 'config/desktop.toml'
        edited.write_text('# keep my changes')
        self.assertIn('local edits', self.install(fail=True))
        self.assertIn('local edits', self.command(self.link, 'uninstall', '-y', fail=True))
        self.assertEqual(edited.read_text(), '# keep my changes')
        self.assertEqual(self.link.resolve(), current)
