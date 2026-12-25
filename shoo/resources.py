"""Read-only Linux accounting. One snapshot never adds process RSS to system usage."""

from xml.etree import ElementTree
from dataclasses import asdict
from pathlib import Path

import subprocess
import threading
import time
import json
import os

from . import ShooError, offload, runtime, gpu

PROC = Path('/proc')
_cpu_lock = threading.Lock()
_last_cpu = None


def proc_memory(path, keys):
    rows = (line.split() for line in path.read_text().splitlines())
    data = {row[0].rstrip(':'): int(row[1]) / 1024 for row in rows
            if len(row) == 3 and row[-1] == 'kB'}
    return {out: data.get(key) for out, key in keys.items()}


def memory():
    return proc_memory(PROC / 'meminfo', {'available': 'MemAvailable', 'total': 'MemTotal',
                                         'swap_free': 'SwapFree', 'swap_total': 'SwapTotal'})


def cpu():
    global _last_cpu
    with _cpu_lock:
        counts = list(map(int, (PROC / 'stat').read_text().splitlines()[0].split()[1:9]))
        total, idle = sum(counts), sum(counts[3:5])
        previous = _last_cpu
        if not previous or total - previous[0] > 0:
            _last_cpu = total, idle
        if previous and total > previous[0] and idle >= previous[1]:
            return round(max(0, 100 * (1 - (idle - previous[1]) / (total - previous[0]))), 1)
    return None


def process(pid, records, root=None):
    folder = (root or PROC) / str(pid)
    result = dict(pid=pid, name='?', instance=None, unit=None, pss=None, swap=None)
    try:
        result['name'] = (folder / 'comm').read_text(errors='replace').strip()
        paths = [line.split(':', 2)[-1] for line in (folder / 'cgroup').read_text().splitlines()]
        for record in records:
            group = record.get('cgroup')
            if any((group and (path == group or path.startswith(group + '/')))
                   or record['unit'] in path.split('/') for path in paths):
                result.update(instance=record['instance'], unit=record['unit'])
                break
        result.update(proc_memory(folder / 'smaps_rollup', {'pss': 'Pss', 'swap': 'SwapPss'}))
    except (OSError, ValueError):
        result['partial'] = True
    return result


def nvidia_processes():
    result = subprocess.run([gpu.driver()[0], '-q', '-x'], env=gpu.environment(), capture_output=True,
                            timeout=5, check=True)
    parsed = {}
    for card in ElementTree.fromstring(result.stdout).findall('gpu'):
        node = card.find('processes')
        if node is None or (node.text or '').strip() in ('N/A', '[Not Supported]'):
            continue
        processes = parsed[card.findtext('uuid')] = {}
        for item in node.findall('process_info'):
            pid = int(item.findtext('pid'))
            kinds = set(item.findtext('type', '?').split('+'))
            used = gpu.number((item.findtext('used_memory') or '?').split()[0])
            if pid in processes:
                kinds.update(processes[pid]['kind'].split('+'))
                previous = processes[pid]['mib']
                if previous is not None:
                    used = previous if used is None else max(previous, used)
            processes[pid] = dict(kind='+'.join(sorted(kinds)), mib=used)
    return parsed


def snapshot(devices=None, records=None):
    errors = []
    if devices is None:
        devices, error = gpu.read()
        if error:
            errors.append(error)
    if records is None:
        try:
            records = runtime.instances()
        except (ShooError, OSError, ValueError) as exc:
            records = []
            errors.append(str(exc))
    result = dict(gpus=[], ram={}, cpu=None, errors=errors, time=time.time())
    try:
        result.update(ram=memory(), cpu=cpu(), load=os.getloadavg()[0], threads=os.cpu_count())
    except (OSError, ValueError, IndexError) as exc:
        errors.append(str(exc))
    tasks = {}
    if any(d.vendor == 'nvidia' for d in devices):
        try:
            tasks = nvidia_processes()
        except (subprocess.SubprocessError, OSError, ValueError, TypeError, ElementTree.ParseError) as exc:
            errors.append(f'GPU processes unavailable · {exc}')
    pids = {}
    for device in devices:
        if device.vendor == 'cpu':
            continue
        card = dict(asdict(device), processes=[], unattributed=None, free=None, errors=[])
        result['gpus'].append(card)
        if device.total is not None and device.used is not None:
            card['free'] = max(0, device.total - device.used)
        if device.uuid not in tasks:
            card['errors'].append('Process data unavailable' if device.vendor == 'nvidia'
                                  else 'Detection only · no compute adapter')
            continue
        known = 0
        for pid, row in tasks[device.uuid].items():
            if pid not in pids:
                pids[pid] = process(pid, records)
            card['processes'].append(row | pids[pid])
            known += row['mib'] or 0
        if any(p.get('partial') or p['mib'] is None for p in card['processes']):
            card['errors'].append('Some PID or memory details are unavailable')
        if device.used is not None:
            card['unattributed'] = max(0, device.used - known)
            if known > device.used:
                card['errors'].append('Samples overlap or VRAM is shared')
    # cgroup includes CPU workers and offloaded pages. PSS apportions shared pages.
    for record in records:
        group = record.get('cgroup', '')
        if group == '/' or not group.startswith('/') or '..' in group.split('/'):
            continue
        folder = Path('/sys/fs/cgroup') / group.lstrip('/')
        try:
            for file in folder.rglob('cgroup.procs'):
                for line in file.read_text().splitlines():
                    if (pid := int(line)) not in pids:
                        pids[pid] = process(pid, records)
        except (OSError, ValueError):
            errors.append(f'Incomplete cgroup {record["unit"]}')
    result['processes'] = list(pids.values())
    return result


def overview(devices, records):
    """Collect placement evidence off the UI thread, outside benchmark sampling."""
    stats = snapshot(devices, records)
    stats['placements'] = {r['unit']: placement for r in records if (placement := offload.locate(r, stats))}
    return stats


def estimate(model, device, options):
    """Separate disk size, an engine's own allocation budget and local high-water marks."""
    from . import model_settings, catalog, bench

    values = {k: v.default for k, v in model_settings.fields(model, device).items()} | options
    source = model.source
    files = []
    if model.engine == 'Ollama':
        manifest = json.loads((source / model.manifest).read_text())
        files = [source / 'blobs' / item['digest'].replace(':', '-') for item in manifest['layers']]
    elif package := model.settings.get('package'):
        folder = model.weight_directory
        files = [folder / name for name in package['files']]
    elif source.is_file():
        files = [source]
        if '-00001-of-' in source.name:
            files = list(source.parent.glob(source.name.replace('-00001-of-', '-?????-of-')))
        if values.get('vision', 'off') != 'off' and (projector := catalog.projector(model)):
            files.append(projector)
        if model.engine == 'Glimmer':
            files.extend(sorted(source.parent.glob('*dflash*.gguf'))[:1])
    elif source.is_dir():
        files = [p for p in source.rglob('*') if p.suffix in {'.safetensors', '.bin'} and p.is_file()]
    weights = sum(p.stat().st_size for p in set(files)) / 2**20 if files else None
    budget = None
    if model.engine == 'ImageGen' and values['vram_gb']:
        budget = values['vram_gb'] * 1024
    if model.engine == 'vLLM' and device.total:
        budget = values['gpu_memory'] * device.total
    best = bench.best_info(model, device) or {}
    matching = best if best.get('options') == options else {}
    return dict(weights_mib=weights, budget_mib=budget, cpu_offload_gib=values.get('cpu_offload'),
                free_mib=device.total - device.used if device.total and device.used is not None else None,
                local_peak_mib=matching.get('peak_vram_mib'), local_ram_peak_mib=matching.get('peak_ram_mib'),
                measured_at_watts=matching.get('watts'), recommended=bool(best))


def allocations(devices, records, stats):
    """List each instance once, with a second allocation only for confirmed offload."""
    result = []
    for device in sorted(devices, key=lambda item: item.uuid != 'cpu'):
        host = device.uuid == 'cpu'
        card = next((g for g in stats.get('gpus', []) if g['uuid'] == device.uuid), {})
        if host:
            ram = stats.get('ram', {})
            total, free = ram.get('total'), ram.get('available')
            used = total - free if None not in (total, free) else None
            tasks, key = stats.get('processes', []), 'pss'
        else:
            total, used = device.total, device.used
            free = max(0, total - used) if None not in (total, used) else None
            tasks, key = card.get('processes', []), 'mib'
        assigned = []
        errors = list(card.get('errors', []))
        for rec in records:
            if rec['state'] not in runtime.ACTIVE | {'unknown', 'failed'}:
                continue
            placement = stats.get('placements', {}).get(rec['unit'], {})
            if placement.get('secondary') == device.uuid:
                assigned.append(dict(record=rec, mib=placement['mib'], partial=placement['partial'],
                                     resident=False, source=placement['source']))
                continue
            secondary = bool(rec.get('split') and rec['split'][0] == device.uuid)
            if not secondary and placement.get('primary', rec['gpu']) != device.uuid:
                continue
            matched = {p['pid']: p.get(key) for p in tasks if p.get('unit') == rec['unit']}
            known = [n for n in matched.values() if n is not None]
            size = sum(known) if known else None
            entry = dict(record=rec, mib=size, partial=len(known) < len(matched), resident=not secondary)
            if secondary:
                entry.update(source=f'Layer split · target {rec["split"][1]}%', split=True)
            assigned.append(entry)
        managed = sum(entry['mib'] or 0 for entry in assigned)
        other = max(0, used - managed) if used is not None else None
        if used is not None and managed > used:
            errors.append('Process and device samples overlap or were taken at different times.')
        result.append(dict(device=device, capacity=total, used=used, free=free, managed=managed,
                           other=other, assignments=assigned, processes=tasks, errors=errors,
                           unattributed=card.get('unattributed'), load=stats.get('cpu') if host else device.utilization))
    return result


def check_shared(model, device, options, occupants):
    """Check a requested additional placement. Do not treat free memory as an allocation guarantee."""
    if any(r['state'] != 'active' or r.get('owner') for r in occupants):
        raise ShooError('Wait for the other launch or benchmark to finish.')
    planned = estimate(model, device, options)
    ram = memory()['available']
    cpu = device.uuid == 'cpu'
    free = ram if cpu else planned['free_mib']
    if free is None or free <= 0:
        raise ShooError('Cannot confirm available memory on the device.')
    needed = planned['budget_mib']
    if cpu or model.engine in {'Whisper', 'Glimmer', 'PrismML'}:
        needed = planned['weights_mib']
    if model.engine == 'llama.cpp' and options.get('layers', -1) != 0:
        # llama.cpp can offload to RAM, so avoid fitting by the file size alone.
        if not cpu and ram is not None and planned['weights_mib'] and planned['weights_mib'] > ram + free:
            raise ShooError('The weight files exceed the free RAM and VRAM combined.')
    if model.engine == 'Glimmer' or model.id == 'hyperqwen-uncensored':
        needed = max(needed or 0, 22000)
    if needed and needed > free:
        raise ShooError(f'Additional placement needs about {needed / 1024:.1f} GiB. Only {free / 1024:.1f} GiB free.')
    offload = planned['cpu_offload_gib'] or 0
    if offload and (ram is None or offload * 1024 > ram):
        raise ShooError('Insufficient available RAM for the requested offload.')
