"""Plan device grants with synthetic NVIDIA UUIDs. No hardware and no package execution."""

from dataclasses import replace
from unittest.mock import patch
from pathlib import Path

import unittest
import json

from shoo import ShooError, registry_sandbox, gpu


class GroupSandboxTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch('subprocess.Popen', side_effect=AssertionError('No execution')))
        self.enterContext(patch.object(registry_sandbox, '_base', side_effect=lambda: ['fixture', '--clearenv']))
        self.enterContext(patch.object(Path, 'is_file', return_value=True))
        self.node = self.enterContext(patch.object(Path, 'is_char_device', return_value=True))
        self.primary = gpu.GPU(4, 'Primary', 'GPU-11111111-2222-3333-4444-555555555555')
        self.second = gpu.GPU(0, 'Secondary', 'GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee')
        self.third = gpu.GPU(3, 'Third', 'GPU-aaaaaaaa-2222-3333-4444-555555555555')
        mapping = {self.primary: 6, self.second: 2, self.third: 9}
        self.minor = self.enterContext(patch.object(gpu, 'minor', side_effect=mapping.__getitem__))

    def wrap(self, primary, extra=(), **kwargs):
        return registry_sandbox.wrap(['/runtime/server'], kwargs.pop('env', {}), '/runtime',
                                     port=kwargs.pop('port', 8080), mounts={}, device=primary,
                                     extra_devices=extra, **kwargs)

    def nodes(self, argv):
        return [argv[i + 1:i + 3] for i, flag in enumerate(argv) if flag == '--dev-bind']

    def test_exact_nodes_and_order_survive_verification(self):
        checks = {'/runtime/server': 'a' * 64}
        for extra in [(self.second,), [self.third, self.second]]:
            with self.subTest(extra=extra):
                argv, outer, cwd = self.wrap(self.primary, extra, checks=checks, env={'CUDA_VISIBLE_DEVICES': 'all'})
                cards = [self.primary, *extra]
                nodes = [f'/dev/nvidia{self.minor(card)}' for card in cards] + ['/dev/nvidiactl', '/dev/nvidia-uvm']
                self.assertEqual(self.nodes(argv), [[node, node] for node in nodes])
                self.assertEqual(argv.count('/proc/driver/nvidia/version'), 2)
                self.assertEqual(outer, registry_sandbox.SAFE)
                self.assertEqual(cwd, Path('/'))
                verify = argv.index('verify')
                self.assertEqual(json.loads(argv[verify + 1]), checks)
                env = json.loads(argv[verify + 2])
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], ','.join(card.uuid for card in cards))
                self.assertEqual(env['CUDA_DEVICE_ORDER'], 'PCI_BUS_ID')

    def test_single_gpu_cpu_and_stdio_paths(self):
        argv, _, _ = self.wrap(self.primary)
        self.assertEqual([pair[0] for pair in self.nodes(argv)], ['/dev/nvidia6', '/dev/nvidiactl', '/dev/nvidia-uvm'])
        self.assertEqual(argv[argv.index('CUDA_VISIBLE_DEVICES') + 1], self.primary.uuid)
        self.minor.reset_mock()
        for device in (None, gpu.cpu()):
            argv, _, _ = self.wrap(device, port=None)
            self.assertFalse(self.nodes(argv))
            self.assertNotIn('CUDA_VISIBLE_DEVICES', argv)
        self.minor.assert_not_called()

    def test_invalid_assignments_rejected_before_driver_lookup(self):
        for primary, extra in [
            (None, (self.second,)), (gpu.cpu(), (self.second,)), (self.primary, (gpu.cpu(),)),
            (self.primary, (self.primary,)), (self.primary, (self.second, self.second)),
            (self.primary, (replace(self.second, uuid=self.primary.uuid),)),
            (self.primary, (replace(self.second, index=self.primary.index),)),
            (self.primary, (replace(self.second, vendor='amd'),)),
            (self.primary, (replace(self.second, index=-1),)),
            (self.primary, (replace(self.second, uuid='GPU-123'),)),
            (replace(self.primary, uuid='0,1'), (self.second,)),
            (self.primary, ('0',)), (self.primary, {self.second}), (self.primary, None),
        ]:
            with self.subTest(primary=primary, extra=extra), self.assertRaises(ShooError):
                self.wrap(primary, extra)
        self.minor.assert_not_called()
        self.node.assert_not_called()

    def test_cannot_bind_duplicate_invalid_or_missing_devices(self):
        for other in (6, -1, True, None, '2', OSError('unavailable'), KeyError('unknown'), ValueError('invalid')):
            self.minor.side_effect = [6, other]
            with self.subTest(other=other), self.assertRaises(ShooError):
                self.wrap(self.primary, (self.second,))
        self.node.assert_not_called()
        self.minor.side_effect = [6, 2]
        self.node.side_effect = [True, False]
        with self.assertRaisesRegex(ShooError, '/dev/nvidia2'):
            self.wrap(self.primary, (self.second,))
