"""One transfer per foreground operation. Only the worker invokes callbacks."""

from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from contextvars import ContextVar
from threading import Event, Lock

import socket
import time

from . import ShooError

_current = ContextVar('shoo_transfer', default=None)


def _amount(value):
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if value < 1024 or unit == 'TiB':
            return f'{value:.0f} {unit}' if value >= 100 or unit == 'B' else f'{value:.1f} {unit}'
        value /= 1024


def _duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return (f'{hours}:' if hours else '') + f'{minutes:02}:{seconds:02}'


@dataclass(frozen=True)
class Progress:
    stage: str
    name: str
    done: int
    total: int
    speed: float
    eta: float | None

    def format(self, width=80):
        if width <= 0:
            return ''
        amount = _amount(self.done)
        percent = f'{min(100, self.done * 100 // self.total)}%' if self.total else ''
        if self.total:
            amount += '/' + _amount(self.total)
        speed = _amount(self.speed) + '/s' if self.speed else ''
        eta = 'ETA ' + _duration(self.eta) if self.eta is not None else ''
        name = self.name.rsplit('/', 1)[-1]
        for details in ((percent, amount, speed, eta), (percent, speed, eta), (percent,)):
            tail = '  '.join(item for item in details if item)
            space = width - len(self.stage) - len(tail) - 4
            if space >= 6:
                if len(name) > space:
                    name = name[:space - 1] + '…'
                return f'{self.stage}  {name}  {tail}'.rstrip()
        return f'{self.stage} {percent}'.rstrip()[:width]


class Transfer:
    """Enter on the worker thread. Observe or cancel from any thread."""

    def __init__(self, callback=None):
        self.callback = callback
        self._lock = Lock()
        self._cancel = Event()
        self._progress = self._socket = None
        self._next = 0

    def __enter__(self):
        self._token = _current.set(self)
        return self

    def __exit__(self, *exc):
        _current.reset(self._token)

    @property
    def cancelled(self):
        return self._cancel.is_set()

    def cancel(self):
        self._cancel.set()
        with self._lock:
            if self._progress:
                self._progress = replace(self._progress, stage='Cancelling', speed=0, eta=None)
            # Wake a blocked read without closing a buffered stream from another thread.
            if self._socket:
                with suppress(OSError):
                    self._socket.shutdown(socket.SHUT_RDWR)

    def check(self):
        if self.cancelled:
            raise ShooError('Transfer cancelled.')

    def snapshot(self):
        with self._lock:
            return self._progress

    def format(self, width=80):
        progress = self.snapshot()
        return progress.format(width) if progress else ''

    def _publish(self, progress, now):
        with self._lock:
            self.check()
            changed = not self._progress or self._progress.stage != progress.stage
            self._progress = progress
        if self.callback and (changed or now >= self._next or progress.done == progress.total):
            self._next = now + .2
            self.callback(progress)
            self.check()


def current():
    return _current.get()


def check():
    if transfer := current():
        transfer.check()


@contextmanager
def suspended():
    """Cleanup after cancellation must run to completion."""
    token = _current.set(None)
    try:
        yield
    finally:
        _current.reset(token)


@contextmanager
def interruptible(response):
    transfer = current()
    # urllib wraps HTTPResponse.fp in a buffered reader on CPython. Other
    # streams still support cancellation between reads and a socket timeout.
    raw = getattr(getattr(response, 'fp', None), 'raw', None)
    sock = getattr(raw, '_sock', None)
    if not transfer or not isinstance(sock, socket.socket):
        yield
        return
    with transfer._lock:
        transfer.check()
        transfer._socket = sock
    try:
        yield
    finally:
        with transfer._lock:
            transfer._socket = None
        transfer.check()


def meter(stage, name, total, start=0):
    """Return a byte counter. Cached prefixes don't count toward network speed."""
    transfer = current()
    if not transfer:
        return lambda _: None
    name = ''.join(c if c.isprintable() else ' ' for c in name)
    started = time.monotonic()
    done = start

    def advance(count):
        nonlocal done
        done += count
        now = time.monotonic()
        elapsed = now - started
        speed = (done - start) / elapsed if elapsed > .02 else 0
        eta = (total - done) / speed if speed and total > done else None
        transfer._publish(Progress(stage, name, done, total, speed, eta), now)

    advance(0)
    return advance
