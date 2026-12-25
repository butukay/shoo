"""One llama.cpp instance with an ordered pair of visible NVIDIA devices."""

import re

from . import ShooError, gpu


def pair(primary, placement):
    if not isinstance(placement, tuple) or len(placement) != 2:
        raise ShooError('Specify a second GPU and its layer share in percent.')
    second, percent = placement
    if type(percent) is not int or not 1 <= percent <= 99:
        raise ShooError('The second GPU share must be an integer from 1 to 99.')
    for card in (primary, second):
        if (not isinstance(card, gpu.GPU) or card.vendor != 'nvidia' or card.uuid == 'cpu'
                or type(card.index) is not int or card.index < 0 or not isinstance(card.uuid, str)
                or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9-]*', card.uuid)):
            raise ShooError('Layer splitting requires two NVIDIA GPUs.')
    if primary.uuid == second.uuid or primary.index == second.index:
        raise ShooError('Select two different GPUs for layer splitting.')
    return second, percent


def check(model, primary, placement, options, records):
    """Check both targets for the preview and again while holding the launch locks."""
    from . import selection, runtime

    second, _ = pair(primary, placement)
    if model.engine != 'llama.cpp':
        raise ShooError('Layer splitting is available only for llama.cpp.')
    for device in (primary, second):
        if not device.total:
            raise ShooError(f'GPU {device.index} · CUDA memory size unavailable.')
        selection.check(model, device, options)
        for record in runtime.on_device(records, device):
            if record.get('state') not in ('failed', 'inactive'):
                raise ShooError(f'GPU {device.index} is busy or its state is unknown. A split needs two free GPUs.')
    if (options or {}).get('layers') in (0, 1):
        raise ShooError('Layer splitting needs at least two GPU layers or automatic placement.')


def parse(value, devices):
    target, _, share = value.partition(':')
    if not target or not re.fullmatch(r'[1-9][0-9]?', share):
        raise ShooError('Use --split GPU:PERCENT, for example --split 1:40.')
    return gpu.choose(devices, target), int(share)


def describe(primary, placement):
    second, percent = pair(primary, placement)
    return dict(mode='layer', primary=primary.uuid, secondary=second.uuid, shares=[100 - percent, percent])


def touches(record, targets):
    return record.get('gpu') in targets or bool(record.get('split') and record['split'][0] in targets)
