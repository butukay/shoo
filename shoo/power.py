"""Per-device exclusion, crash-safe temporary limits, GPU telemetry. No persistent preferences."""

from contextlib import contextmanager
from pathlib import Path

import subprocess
import threading
import tempfile
import ctypes
import fcntl
import json
import math
import stat
import time
import os
import re

from . import ShooError, runtime, gpu

_local = threading.local()


def durable(path, value):
    """Atomic replacement including a directory barrier before any dependent operation."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            json.dump(value, file, ensure_ascii=False, allow_nan=False)
            file.flush()
            os.fsync(file.fileno())
            tmp.replace(path)
            sync_dir(path.parent)
        finally:
            tmp.unlink(missing_ok=True)


def sync_dir(directory):
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Busy(ShooError):
    pass


@contextmanager
def guard(uuid, *, recovery=False):
    """Non-blocking, re-entrant on the caller thread (runtime.start uses this too)."""
    if not re.fullmatch(r'[A-Za-z0-9._:-]+', uuid):
        raise ShooError('Invalid device ID.')
    if uuid in getattr(_local, 'devices', ()):
        yield
        return
    root = runtime.STATE / 'temporary-power'
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    metadata = root.lstat()
    if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.getuid() or metadata.st_mode & 0o077:
        raise ShooError('The temporary power directory must be private and owned by you.')
    with (root / f'{uuid}.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Busy(f'{uuid}: device in use by another run or benchmark.') from None
        if not recovery and (root / f'{uuid}.json').exists():
            raise ShooError(f'{uuid}: run shoo bench recover first.')
        _local.devices = getattr(_local, 'devices', set()) | {uuid}
        try:
            yield
        finally:
            _local.devices.remove(uuid)


class Driver:
    def read(self, uuid):
        devices, _ = gpu.read()
        return gpu.choose(devices, uuid)

    def permitted(self, uuid, values, *, check=None):
        # Called only by a worker with prior consent, or when recovering its journal.
        if not Path(gpu.POWER).is_file() or not re.fullmatch(gpu.UUID, uuid):
            return False
        for watts in set(values):
            if check:
                check()
            try:
                result = subprocess.run(['/usr/bin/sudo', '-n', '-l', gpu.POWER, uuid, str(watts)],
                                        stdin=subprocess.DEVNULL, capture_output=True, timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                return False
            if result.returncode:
                return False
        return True

    def write(self, device, watts):
        gpu.set_power(device, watts)


def validate(device, values):
    if not re.fullmatch(gpu.UUID, device.uuid):
        raise ShooError('Temporary limits require an NVIDIA GPU UUID.')
    if any(v is None or not math.isfinite(v) for v in (device.minimum, device.maximum, device.limit)):
        raise ShooError('The driver did not report the power limit and range.')
    if any(type(w) not in (int, float) or not device.minimum <= w <= device.maximum for w in values):
        raise ShooError(f'{device.uuid}: outside the allowed range of {device.minimum:g}–{device.maximum:g} W.')


def _same(a, b):
    return a is not None and abs(a - b) < 0.01


def _check_consent(entry):
    # A journal by itself is insufficient to authorise automatic privileged recovery.
    from . import bench

    job = entry['job']
    plan = bench.job_plan(job)
    status = runtime.read_json(bench._folder(job) / 'status.json', {})
    if not (status.get('id') == job and status.get('measure_only') is False
            and status.get('consent') == plan['id'] == entry['consent']
            and plan['gpu'] == entry['gpu'] and entry['expected'] in plan['watts'] + plan['refine_watts']
            and _same(entry['original'], plan['power_limits']['original'])):
        raise ShooError('The recovery log does not match the approved device and range.')


def _restore(path, driver, *, recovery=False):
    metadata = path.lstat()
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid() or metadata.st_mode & 0o077:
        raise ShooError('The recovery log must be private and owned by you.')
    entry = json.loads(path.read_text())
    uuid = path.stem
    if entry['gpu'] != uuid or not re.fullmatch('[a-f0-9]{64}', entry['consent']):
        raise ShooError(f'{path}: invalid approval record.')
    if recovery and isinstance(driver, Driver):
        _check_consent(entry)
    current = driver.read(uuid)
    original, expected = entry['original'], entry['expected']
    validate(current, [original, expected])
    if not _same(current.limit, original):
        if not _same(current.limit, expected):
            # Keep evidence for the operator. Do not retry an obsolete intent later.
            path.replace(path.with_suffix('.intervention'))
            sync_dir(path.parent)
            raise ShooError(f'{uuid}: external change detected. Keeping {current.limit:g} W.')
        if not driver.permitted(uuid, [original]):
            raise ShooError(f'{uuid}: permission denied restoring {original:g} W. Recovery log retained.')
        fresh = driver.read(uuid)
        if not _same(fresh.limit, expected):
            raise ShooError(f'{uuid}: power limit changed during recovery.')
        driver.write(fresh, original)
        if not _same(driver.read(uuid).limit, original):
            raise ShooError(f'{uuid}: could not verify restoration to {original:g} W.')
    path.unlink()
    sync_dir(path.parent)


def recover(driver=None):
    warnings = []
    for path in (runtime.STATE / 'temporary-power').glob('*.json'):
        try:
            with guard(path.stem, recovery=True):
                if path.exists():
                    _restore(path, driver or Driver(), recovery=True)
        except Busy:
            continue
        except (ShooError, OSError, ValueError, TypeError, KeyError) as exc:
            warnings.append(f'{path.stem}: {exc}')
    return warnings


@contextmanager
def temporary(uuid, watts, consent, idle, *, job='', driver=None):
    """One change per trial. Release before another limit, even across cancellation."""
    if not re.fullmatch('[a-f0-9]{64}', consent or ''):
        raise ShooError('Temporary power limit not approved.')
    driver = driver or Driver()
    path = runtime.STATE / 'temporary-power' / f'{uuid}.json'
    with guard(uuid):
        initial = driver.read(uuid)
        validate(initial, [watts, initial.limit])
        if _same(initial.limit, watts):
            idle()
            yield
            return
        if not driver.permitted(uuid, [watts, initial.limit]):
            raise ShooError('Permission required to set and restore the power limit.')
        idle()
        fresh = driver.read(uuid)
        if not _same(fresh.limit, initial.limit):
            raise ShooError('The initial power limit changed externally.')
        entry = dict(job=job, gpu=uuid, original=fresh.limit, expected=watts, consent=consent, time=time.time())
        if isinstance(driver, Driver):
            _check_consent(entry)
        durable(path, entry)
        sync_dir(path.parent.parent)
        if not _same(driver.read(uuid).limit, fresh.limit):
            path.replace(path.with_suffix('.intervention'))
            sync_dir(path.parent)
            raise ShooError('Power limit changed externally before the update.')
        try:
            driver.write(fresh, watts)
            if not _same(driver.read(uuid).limit, watts):
                raise ShooError('The driver did not confirm the requested power limit.')
            yield
        finally:
            _restore(path, driver)


class Memory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ('total', 'free', 'used')]


class Sensor:
    """Optional read-only NVML, lazily opened in the worker. Values are GPU wide."""
    def __init__(self, uuid):
        self.uuid = uuid
        self.lib = None
        self.handle = ctypes.c_void_p()
        if not re.fullmatch(gpu.UUID, uuid):
            return
        _, compat = gpu.driver()
        try:
            path = str(compat / 'lib/libnvidia-ml.so.1') if compat else 'libnvidia-ml.so.1'
            lib = ctypes.CDLL(path)
            if lib.nvmlInit_v2() == 0:
                if lib.nvmlDeviceGetHandleByUUID(uuid.encode(), ctypes.byref(self.handle)) == 0:
                    self.lib = lib
                else:
                    lib.nvmlShutdown()
        except (OSError, AttributeError):
            pass

    def close(self):
        if self.lib:
            self.lib.nvmlShutdown()
            self.lib = None

    def _value(self, name, *args, kind=ctypes.c_uint, scale=1):
        output = kind()
        fn = getattr(self.lib, 'nvmlDeviceGet' + name, None)
        if fn and fn(self.handle, *args, ctypes.byref(output)) == 0:
            return output.value if scale == 1 else output.value / scale

    def sample(self):
        point = {'time': time.monotonic(), 'energy_mj': None, 'draw': None, 'limit': None,
                 'temperature': None, 'vram': None, 'ram': None, 'throttle_mask': None}
        if self.lib:
            mem = Memory()
            if self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(mem)) == 0:
                point['vram'] = mem.used / 1048576
            point.update(energy_mj=self._value('TotalEnergyConsumption', kind=ctypes.c_ulonglong),
                         draw=self._value('PowerUsage', scale=1000),
                         limit=self._value('PowerManagementLimit', scale=1000),
                         temperature=self._value('Temperature', 0),
                         throttle_mask=self._value('CurrentClocksThrottleReasons', kind=ctypes.c_ulonglong))
        elif re.fullmatch(gpu.UUID, self.uuid):
            device = Driver().read(self.uuid)
            point.update(draw=device.draw, limit=device.limit, temperature=device.temperature, vram=device.used)
        try:
            fields = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
            point['ram'] = (int(fields['MemTotal'].split()[0]) - int(fields['MemAvailable'].split()[0])) / 1024
        except (OSError, ValueError, KeyError):
            pass
        return point


def metrics(samples):
    """Do not splice two NVML counter epochs. Fallback only for a complete power trace."""
    def peak(key):
        return max((p[key] for p in samples if p.get(key) is not None), default=None)

    pairs = list(zip(samples, samples[1:]))
    reset = any(a['energy_mj'] > b['energy_mj'] for a, b in pairs
                if a['energy_mj'] is not None and b['energy_mj'] is not None)
    energy, source = None, 'unavailable'
    if pairs and not reset and all(s['energy_mj'] is not None for s in samples):
        delta = samples[-1]['energy_mj'] - samples[0]['energy_mj']
        if delta > 0:
            energy, source = delta / 1000, 'NVML mJ'
    if pairs and energy is None and all(s['draw'] is not None for s in samples):
        energy = sum((b['time'] - a['time']) * (a['draw'] + b['draw']) / 2 for a, b in pairs)
        source = 'integral W'
    masks = {s['throttle_mask'] for s in samples if s.get('throttle_mask') is not None}
    return {'joules': energy, 'source': source, 'scope': 'GPU', 'counter_reset': reset,
            'uncertainty': 'unknown' if source != 'integral W' else 'estimate, unknown sensor averaging',
            'gap_s': max((b['time'] - a['time'] for a, b in pairs), default=None),
            'peak_vram_mib': peak('vram'), 'peak_ram_mib': peak('ram'), 'max_c': peak('temperature'),
            'throttle_masks': sorted(masks) if masks else None}
