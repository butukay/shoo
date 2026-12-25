from types import SimpleNamespace
from unittest.mock import patch

import unittest
import json

from shoo import ShooError, resources, offload, runtime, cli, gpu

# Journal query order is newest first.
SPLIT = """load_tensors:   CUDA0 model buffer size = 3000.00 MiB
load_tensors: CPU_Mapped model buffer size = 2048.50 MiB
load_tensors: offloaded 20/33 layers to GPU"""


class PlacementTests(unittest.TestCase):
    def setUp(self):
        offload.journal.cache_clear()
        self.addCleanup(offload.journal.cache_clear)
        self.card = gpu.GPU(0, 'test', 'GPU-a', 5000, 10000)
        self.record = dict(engine='llama.cpp', model='test', label='Test', unit='shoo-model-1.service',
                           invocation='1' * 32, gpu='GPU-a', state='active', ready=True, loaded=True,
                           cgroup='/app/test', port=5000)
        self.worker = dict(unit=self.record['unit'], pid=12, kind='C+G', mib=3600, pss=3200)
        self.stats = dict(gpus=[dict(uuid='GPU-a', processes=[self.worker, self.worker])],
                          ram=dict(total=16384, available=8192), processes=[
                              self.worker, self.worker, dict(unit=self.record['unit'], pid=13, pss=900)])
        self.enterContext(patch.object(resources, 'snapshot', return_value=self.stats))
        self.journal = self.enterContext(patch.object(runtime, 'command', return_value=SimpleNamespace(stdout=SPLIT)))

    def groups(self):
        records = [self.record]
        stats = resources.overview([self.card], records)
        return resources.allocations([self.card, gpu.cpu()], records, stats)

    def test_partial_layers_are_capped_by_live_pss_and_scoped_to_invocation(self):
        cpu, card = self.groups()
        self.assertEqual(cpu['managed'], 2048.5)
        self.assertEqual(cpu['other'], 8192 - 2048.5)
        self.assertFalse(cpu['assignments'][0]['resident'])
        self.assertEqual(card['managed'], 3600)
        self.assertTrue(card['assignments'][0]['resident'])
        self.assertIn('_SYSTEMD_INVOCATION_ID=' + self.record['invocation'], self.journal.call_args.args[0])
        self.worker.update(pss=1500)
        cpu, card = self.groups()
        self.assertEqual(cpu['managed'], 1500)
        self.assertTrue(cpu['assignments'][0]['partial'])
        self.record.update(invocation='2' * 32)
        self.journal.return_value.stdout = SPLIT.replace('20/33', '33/33')
        self.assertEqual(self.groups()[0]['assignments'], [])

    def test_gpu_offload_needs_matching_live_compute_buffers(self):
        self.record.update(gpu='cpu')
        cpu, card = self.groups()
        self.assertEqual(card['managed'], 3000)
        self.assertEqual(card['other'], 2000)
        self.assertFalse(card['assignments'][0]['resident'])
        self.assertEqual(cpu['managed'], 4100)
        self.worker.update(mib=120)
        self.assertEqual(self.groups()[1]['assignments'], [])
        self.worker.update(kind='G', mib=5000)
        self.assertEqual(self.groups()[1]['assignments'], [])
        self.worker.update(kind='C')
        self.stats['gpus'].append(dict(uuid='GPU-b', processes=[self.worker]))
        self.assertEqual(self.groups()[1]['assignments'], [])

    def test_zero_layers_keep_helper_in_other(self):
        self.journal.return_value.stdout = '\n'.join(SPLIT.replace('20/33', '0/33').splitlines()[1:])
        self.worker['mib'] = 85
        cpu, card = self.groups()
        self.assertTrue(cpu['assignments'][0]['resident'])
        self.assertEqual(card['assignments'], [])
        self.assertEqual(card['other'], 5000)

    def test_full_gpu_with_host_input_and_draft_does_not_duplicate(self):
        self.journal.return_value.stdout = SPLIT.replace('20/33', '3/4') + '\n' + SPLIT.replace('20/33', '33/33')
        self.record.update(engine='Glimmer')
        self.assertEqual(self.groups()[0]['assignments'], [])

    def test_no_inference_from_options_process_size_or_missing_logs(self):
        self.record.update(options=dict(layers=20, cpu_offload=5))
        self.journal.side_effect = ShooError('no journal')
        self.assertEqual(self.groups()[0]['assignments'], [])
        self.record.update(engine='Whisper')
        self.assertEqual(self.groups()[0]['assignments'], [])
        self.record.update(gpu='cpu')
        self.assertEqual(self.groups()[1]['assignments'], [])

    def test_sleeping_failed_and_missing_pid_do_not_keep_an_offload(self):
        for changed in [dict(loaded=False), dict(ready=False), dict(state='failed')]:
            with patch.dict(self.record, changed):
                self.assertEqual(self.groups()[0]['assignments'], [])
        self.journal.assert_not_called()
        self.worker['pss'] = None
        self.assertEqual(self.groups()[0]['assignments'], [])

    def test_vllm_uses_last_actual_value_and_cli_has_one_instance(self):
        self.record.update(engine='vLLM', options=dict(cpu_offload=5))
        self.journal.return_value.stdout = ('[worker] Total CPU offloaded parameters: 2.25\n'
                                           'Total CPU offloaded parameters: 0.50')
        with patch.object(cli, 'output') as output, patch('sys.argv', ['shoo', 'resources']), patch.object(
                gpu, 'read', return_value=([self.card], '')), patch.object(runtime, 'instances',
                return_value=[self.record]) as instances, patch.object(resources, 'cpu'):
            self.assertEqual(cli.main(), 0)
        instances.assert_called_once_with(health=True)
        cpu, card = output.call_args.args[0]['allocations']
        self.assertEqual(cpu['managed'], 2304)
        self.assertEqual(cpu['assignments'][0]['record']['unit'], card['assignments'][0]['record']['unit'])

    def test_imagegen_only_after_load_reports_worker_pss_as_estimate(self):
        self.record.update(engine='ImageGen', options=dict(offload='model'))
        with patch.object(runtime.catalog, 'discover', return_value={'test': SimpleNamespace(settings={})}):
            for loaded, mode, amount in [(False, 'model', 0), (True, 'model', 3200),
                                         (True, 'none', 0), (True, 'sequential', 3200)]:
                with patch.object(runtime, 'request', return_value=json.dumps(dict(loaded=loaded, offload=mode))):
                    runtime.probe(self.record)
                cpu, card = self.groups()
                self.assertEqual(cpu['managed'], amount)
                if amount:
                    self.assertTrue(cpu['assignments'][0]['partial'])
        self.journal.assert_not_called()

    def test_ollama_matches_model_and_validates_actual_vram(self):
        self.record.update(engine='Ollama', model='ollama/demo:latest')
        for tag, vram, amount in [('demo:latest', 2048, 1024), ('other', 2048, 0),
                                  ('demo:latest', 3072, 0), ('demo:latest', 4096, 0)]:
            body = json.dumps(dict(models=[dict(name=tag, size=3072 << 20, size_vram=vram << 20)]))
            with patch.object(runtime, 'request', return_value=body):
                runtime.probe(self.record)
            self.assertEqual(self.groups()[0]['managed'], amount)
        self.journal.assert_not_called()
