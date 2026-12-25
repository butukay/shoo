"""Model placement reported by the running engine, independent of launch options."""

from functools import lru_cache

import time
import re

from . import ShooError, runtime

LLAMA = {'llama.cpp', 'PrismML', 'Glimmer'}
LAYERS = re.compile(r'load_tensors:\s+offloaded (\d{1,5})/(\d{1,5}) layers to GPU\s*$')
BUFFER = re.compile(r'load_tensors:\s+(CPU(?:_Mapped)?|CUDA_Host|CUDA0) model buffer size\s*=\s*'
                    r'(\d{1,9}(?:\.\d+)?) MiB\s*$')
PARAMETERS = re.compile(r'Total CPU offloaded parameters:\s*(\d{1,9}(?:\.\d+)?)(?: GiB)?\s*$')


def llama_report(lines):
    # journalctl --reverse returns the buffers followed by the layer count.
    # A speculative draft has its own set of buffers. Keep the main model only.
    reports = []
    host = card = 0
    for line in lines:
        if match := BUFFER.search(line):
            if match[1] == 'CUDA0':
                card += float(match[2])
            else:
                host += float(match[2])
        elif match := LAYERS.search(line):
            loaded, total = map(int, match.groups())
            if 0 <= loaded <= total and total and (host or card):
                reports.append((total, loaded, host, card))
            host = card = 0
    if not reports:
        return None
    total, loaded, host, card = max(reports, key=lambda row: row[0])
    # Even a fully GPU-resident model can keep an input buffer on the host.
    if loaded == total:
        host = 0
    if (loaded and not card) or (loaded < total and not host):
        return None
    return dict(cpu_mib=host, gpu_mib=card if loaded else 0, source=f'{loaded}/{total} layers on GPU')


@lru_cache(maxsize=64)
def journal(unit, invocation, engine, interval):
    pattern = ('Total CPU offloaded parameters:' if engine == 'vLLM' else
               r'load_tensors:\s+(offloaded \d+/\d+ layers to GPU|\S+ model buffer size\s*=)')
    try:
        log = runtime.command(['journalctl', '--user', '-u', unit, '_SYSTEMD_INVOCATION_ID=' + invocation,
                               '--no-pager', '--quiet', '--reverse', '-n', '32', '-o', 'cat',
                               '--grep', pattern], timeout=1)
    except (ShooError, UnicodeError):
        return None
    lines = re.sub(r'\x1b\[[0-9;]*m', '', log.stdout).splitlines()
    if engine in LLAMA:
        return llama_report(lines)
    for line in lines:
        if match := PARAMETERS.search(line):
            # vLLM reports a cumulative GiB counter, not a per-module delta.
            if size := float(match[1]):
                return dict(cpu_mib=size * 1024, gpu_mib=None, source='vLLM CPU parameters')
            break
    return None


def report(record):
    if record.get('state') != 'active' or not record.get('ready') or record.get('loaded') is False:
        return None
    engine = record.get('engine')
    if engine == 'ImageGen' and record.get('loaded') and record.get('image_offload') in ('model', 'sequential'):
        return dict(cpu_mib=None, gpu_mib=None, source='ImageGen ' + record['image_offload'])
    if engine == 'Ollama' and record.get('loaded') and record.get('ollama_memory'):
        size, vram = record['ollama_memory']
        return dict(cpu_mib=(size - vram) / 2**20, gpu_mib=vram / 2**20, source='Ollama /api/ps')
    invocation = record.get('invocation', '')
    if engine in LLAMA | {'vLLM'} and re.fullmatch('[a-f0-9]{32}', invocation):
        return journal(record['unit'], invocation, engine, int(time.monotonic() // 60))
    return None


def locate(record, stats):
    """Match one visible CUDA device to live compute workers in this unit."""
    target = record['gpu']
    data = report(record)
    if not data:
        return None
    ram, vram = data['cpu_mib'], data['gpu_mib']
    if vram == 0:
        return dict(primary='cpu', source=data['source'])
    if ram == 0 and target != 'cpu':
        return None
    candidates = []
    for card in stats['gpus']:
        if target != 'cpu' and card['uuid'] != target:
            continue
        workers = {p['pid']: p['mib'] for p in card['processes'] if p.get('unit') == record['unit']
                   and 'C' in p.get('kind', '').split('+') and p.get('mib')}
        if workers and sum(workers.values()) + 1 >= (vram or 0):
            candidates.append((card['uuid'], workers))
    if len(candidates) != 1:
        return None
    uuid, workers = candidates[0]
    if target == 'cpu':
        if not vram:
            return None
        if ram == 0:
            return dict(primary=uuid, source=data['source'])
        return dict(primary=target, secondary=uuid, mib=min(vram, sum(workers.values())),
                    partial=False, source=data['source'])
    # Do not charge a supervisor, UI, or unrelated helper's PSS to the offloaded weights.
    host = {p['pid']: p.get('pss') for p in stats['processes']
            if p.get('unit') == record['unit'] and p['pid'] in workers}
    measured = sum(n or 0 for n in host.values())
    if not measured:
        return None
    return dict(primary=target, secondary='cpu', mib=min(measured, ram) if ram else measured,
                partial=ram is None or measured < ram, source=data['source'])
