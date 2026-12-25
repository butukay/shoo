from dataclasses import dataclass
from pathlib import Path

import subprocess
import ctypes
import math
import csv
import os
import re

from . import ShooError

COMPAT = Path('/usr/local/lib/shoo/nvidia')
POWER = '/usr/local/libexec/shoo-power'
UUID = r'GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}'
FIELDS = ('index', 'name', 'uuid', 'memory.used', 'memory.total', 'power.draw',
          'power.limit', 'power.min_limit', 'power.max_limit', 'power.default_limit',
          'temperature.gpu', 'utilization.gpu', 'compute_cap', 'driver_version')


@dataclass(frozen=True)
class GPU:
    index: int
    name: str
    uuid: str
    used: float | None = None
    total: float | None = None
    draw: float | None = None
    limit: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    default: float | None = None
    temperature: float | None = None
    utilization: float | None = None
    cc: str = ''
    driver: str = ''
    vendor: str = 'nvidia'
    cuda: str = ''

    @property
    def label(self):
        return self.name.removeprefix('NVIDIA GeForce ').removeprefix('NVIDIA ')


def driver():
    try:
        match = re.search(r'\b(\d+\.\d+\.\d+)\b', Path('/proc/driver/nvidia/version').read_text())
    except OSError:
        match = None
    directory = COMPAT / match[1] / 'usr' if match else None
    if directory and (directory / 'bin/nvidia-smi').is_file():
        return str(directory / 'bin/nvidia-smi'), directory
    return '/usr/bin/nvidia-smi', None


def environment():
    env = os.environ.copy()
    _, directory = driver()
    if directory:
        for name, child in (('LD_LIBRARY_PATH', 'lib'), ('PATH', 'bin')):
            env[name] = os.pathsep.join(filter(None, (str(directory / child), env.get(name))))
    return env


def number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except ValueError:
        return None


def cpu():
    return GPU(-1, 'CPU', 'cpu', vendor='cpu')


def minor(device):
    # The driver minor is not the CUDA / nvidia-smi index.
    for file in Path('/proc/driver/nvidia/gpus').glob('*/information'):
        info = dict(line.split(':', 1) for line in file.read_text().splitlines() if ':' in line)
        if info.get('GPU UUID', '').strip() == device.uuid:
            return int(info['Device Minor'])
    raise ShooError(f'No NVIDIA device for {device.uuid}.')


def cuda_version():
    _, directory = driver()
    library = 'libnvidia-ml.so.1'
    try:
        nvml = ctypes.CDLL(str(directory / 'lib' / library) if directory else library)
        version = ctypes.c_int()
        if nvml.nvmlInit_v2() == 0:
            try:
                if nvml.nvmlSystemGetCudaDriverVersion_v2(ctypes.byref(version)) == 0:
                    return f'{version.value // 1000}.{(version.value % 1000) // 10}'
            finally:
                nvml.nvmlShutdown()
    except (OSError, AttributeError):
        pass
    return ''


def nvidia():
    executable, _ = driver()
    try:
        result = subprocess.run([executable, '--query-gpu=' + ','.join(FIELDS),
                                 '--format=csv,noheader,nounits'], env=environment(),
                                capture_output=True, text=True, timeout=4, check=True)
        cuda = cuda_version()
        devices = [GPU(int(index), name, uuid, *map(number, metrics[:-2]),
                       cc=metrics[-2], driver=metrics[-1], cuda=cuda)
                   for index, name, uuid, *metrics in csv.reader(result.stdout.splitlines(), skipinitialspace=True)
                   if re.fullmatch(UUID, uuid) and len(metrics) == len(FIELDS) - 3]
        if devices:
            return sorted(devices, key=lambda item: item.index), ''
        return [], 'No NVIDIA GPUs found'
    except subprocess.CalledProcessError as exc:
        error = (exc.stderr or exc.stdout).strip().splitlines()[0:1]
        error = error[0] if error else 'NVML error'
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        error = str(exc)
    devices = []
    for path in sorted(Path('/proc/driver/nvidia/gpus').glob('*/information')):
        try:
            info = dict(line.split(':', 1) for line in path.read_text().splitlines() if ':' in line)
            devices.append(GPU(int(info['Device Minor']), info['Model'].strip(), info['GPU UUID'].strip()))
        except (OSError, ValueError, KeyError):
            continue
    return sorted(devices, key=lambda item: item.index), error


def drm_devices(start, root=Path('/sys/class/drm')):
    # Discovery only. A DRM node is not evidence that a CUDA engine can use it.
    for card in sorted(root.glob('card[0-9]*')):
        if not re.fullmatch(r'card[0-9]+', card.name):
            continue
        try:
            path = (card / 'device').resolve()
            vendor = {'0x1002': 'amd', '0x8086': 'intel'}.get((path / 'vendor').read_text().strip())
            if vendor:
                yield GPU(start, f'{vendor.upper()} {path.name}', f'{vendor}-{path.name}', vendor=vendor)
                start += 1
        except OSError:
            continue


def read():
    devices, error = nvidia()
    devices.extend(drm_devices(max((gpu.index for gpu in devices), default=-1) + 1))
    return devices, error


def choose(devices, selector):
    if selector == 'cpu':
        return cpu()
    matches = [item for item in devices if selector in (str(item.index), item.uuid)]
    if not matches:
        raise ShooError(f'GPU {selector} not found. Use an index or UUID from shoo status.')
    return matches[0]


def set_power(device, watts):
    if device.limit is None or device.minimum is None or device.maximum is None:
        raise ShooError(f'{device.label}: the driver does not support power limits.')
    if not device.minimum <= watts <= device.maximum:
        raise ShooError(f'{device.label}: supported range is {device.minimum:g} to {device.maximum:g} W.')
    if abs(device.limit - watts) < 0.01:
        return
    if not Path(POWER).is_file():
        raise ShooError('The administrator has not installed the shoo-power helper.')
    try:
        subprocess.run(['/usr/bin/sudo', '-n', POWER, device.uuid, str(watts)],
                       capture_output=True, text=True, timeout=12, check=True)
    except subprocess.CalledProcessError as exc:
        raise ShooError((exc.stderr or exc.stdout).strip()) from None
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ShooError(str(exc)) from None
    devices, error = read()
    actual = choose(devices, device.uuid).limit
    if actual is None:
        raise ShooError(error or 'The driver did not confirm the new power limit.')
    if abs(actual - watts) > 0.01:
        raise ShooError(f'The driver reports {actual:g} W instead of {watts:g} W.')
