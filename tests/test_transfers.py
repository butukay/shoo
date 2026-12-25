"""Resumable downloads against a loopback-only publisher with generated files."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread
from itertools import groupby
from unittest.mock import patch
from pathlib import Path

import tempfile
import unittest
import hashlib
import stat
import time
import os

from shoo import registry_store as store
from shoo import transfers, ShooError

BODY = bytes(range(256)) * 1024
FIRST = 65783


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(store, 'DATA', self.home))
        self.requests = []
        self.mode = 'resume'
        self.release = Event()
        test = self

        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                requested = self.headers.get('Range')
                test.requests.append(requested)
                offset = int(requested[6:-1]) if requested else 0
                mode = test.mode
                if offset and mode == 'reject':
                    self.send_error(416)
                    return
                if mode == 'ignore':
                    offset = 0
                body = BODY[offset:]
                if mode == 'corrupt':
                    body = b'?' * len(body)
                self.send_response(206 if offset else 200)
                if offset:
                    start = 0 if mode == 'bad-range' else offset
                    self.send_header('Content-Range', f'bytes {start}-{len(BODY) - 1}/{len(BODY)}')
                self.send_header('Content-Length', str(len(body) + int(mode == 'bad-size')))
                self.end_headers()
                try:
                    if mode in ('disconnect', 'stall'):
                        self.wfile.write(body[:FIRST])
                        if mode == 'stall':
                            test.release.wait(5)
                    else:
                        self.wfile.write(body)
                except (ConnectionResetError, BrokenPipeError):
                    pass

        server = self.enterContext(ThreadingHTTPServer(('127.0.0.1', 0), Upstream))
        Thread(target=server.serve_forever, args=(.02,), daemon=True).start()
        self.addCleanup(server.shutdown)
        self.addCleanup(self.release.set)
        self.step = dict(name='a.gguf', size=len(BODY), sha256=hashlib.sha256(BODY).hexdigest(),
                         url=f'http://127.0.0.1:{server.server_port}/a.gguf')
        self.blob = self.home / 'cache' / self.step['sha256']
        self.part = self.blob.with_suffix('.part')

    def get(self):
        return store._download(self.step, None, self.home)

    def interrupted(self):
        self.mode = 'disconnect'
        with self.assertRaises(ShooError):
            self.get()
        self.assertFalse(self.blob.exists())
        self.assertEqual(self.part.read_bytes(), BODY[:FIRST])
        self.assertEqual(stat.S_IMODE(self.part.stat().st_mode), 0o600)
        self.mode = 'resume'

    def test_disconnect_range_resume_and_verified_cache(self):
        self.interrupted()
        events = []
        with transfers.Transfer(events.append) as job:
            self.assertEqual(job.format(), '')
            self.assertEqual(self.get(), self.blob)
            self.assertEqual(job.snapshot().done, len(BODY))
            self.assertEqual(self.get(), self.blob)
            self.assertEqual(job.snapshot().stage, 'Verifying')
        self.assertEqual([stage for stage, _ in groupby(p.stage for p in events)],
                         ['Verifying', 'Downloading', 'Verifying'])
        resumed = next(p for p in events if p.stage == 'Downloading')
        self.assertEqual((resumed.done, resumed.total), (FIRST, len(BODY)))
        self.assertEqual(self.requests, [None, f'bytes={FIRST}-'])
        self.assertEqual(self.blob.read_bytes(), BODY)
        self.assertEqual(stat.S_IMODE(self.blob.stat().st_mode), 0o400)
        self.assertFalse(self.part.exists())

    def test_range_ignored_or_rejected_falls_back_to_full_get(self):
        for mode in ('ignore', 'reject'):
            with self.subTest(mode=mode):
                self.interrupted()
                self.mode = mode
                self.assertEqual(self.get().read_bytes(), BODY)
                self.assertEqual(self.requests, [None, f'bytes={FIRST}-'] + ([None] if mode == 'reject' else []))
                self.assertFalse(self.part.exists())
                self.blob.unlink()
                self.requests.clear()

    def test_malformed_headers_cannot_change_existing_prefix(self):
        self.interrupted()
        for self.mode in ('bad-range', 'bad-size'):
            with self.subTest(mode=self.mode), self.assertRaises(ShooError):
                self.get()
            self.assertFalse(self.blob.exists())
            self.assertEqual(self.part.read_bytes(), BODY[:FIRST])

    def test_corrupt_prefix_recovers_and_corrupt_publisher_is_rejected(self):
        self.interrupted()
        self.part.write_bytes(b'?' * FIRST)
        self.assertEqual(self.get().read_bytes(), BODY)
        self.assertEqual(self.requests, [None, f'bytes={FIRST}-', None])
        self.blob.unlink()
        self.mode = 'corrupt'
        with self.assertRaisesRegex(ShooError, 'SHA-256'):
            self.get()
        self.assertFalse(self.part.exists())
        self.assertFalse(self.blob.exists())

    def test_publication_failure_can_retry_without_requesting_the_file_again(self):
        with patch.object(os, 'replace', side_effect=OSError), self.assertRaises(ShooError):
            self.get()
        self.assertFalse(self.blob.exists())
        self.assertEqual(self.get().read_bytes(), BODY)
        self.assertEqual(self.requests, [None])

    def test_full_unpublished_file_rechecked_after_crash(self):
        self.part.parent.mkdir(mode=0o700)
        self.part.touch(mode=0o600)
        self.part.write_bytes(BODY)
        self.assertEqual(self.get().read_bytes(), BODY)
        self.assertEqual(self.requests, [])
        self.assertFalse(self.part.exists())

    def test_unsafe_incomplete_targets_never_opened_for_writing(self):
        other = self.home / 'unrelated'
        other.touch(mode=0o600)
        other.write_bytes(b'private')
        self.part.parent.mkdir(mode=0o700)
        for link in (os.symlink, os.link):
            link(other, self.part)
            with self.subTest(link=link), self.assertRaises(ShooError):
                self.get()
            self.assertEqual(other.read_bytes(), b'private')
            self.assertTrue(self.part.samefile(other))
            self.part.unlink()
        self.assertEqual(self.requests, [])

    def test_cancel_stalled_download_from_ui_and_resume(self):
        self.mode = 'stall'
        job = transfers.Transfer()

        def run():
            with job:
                store.stage(dict(kind='models', id='fixture', fetch=[self.step],
                                 artifacts=[dict(id='q4', files=['a.gguf'])]), ['q4'])

        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(run)
            try:
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    progress = job.snapshot()
                    if progress and progress.done == FIRST:
                        break
                    time.sleep(.01)
                self.assertEqual(job.snapshot().done, FIRST)
                job.cancel()
                self.assertEqual(job.snapshot().stage, 'Cancelling')
                with self.assertRaisesRegex(ShooError, 'cancelled'):
                    future.result(timeout=1)
            finally:
                self.release.set()
        self.assertEqual(list(self.home.iterdir()), [self.home / 'cache'])
        self.assertEqual(self.part.read_bytes(), BODY[:FIRST])
        self.mode = 'resume'
        self.assertEqual(self.get().read_bytes(), BODY)
        self.assertEqual(self.requests[-1], f'bytes={FIRST}-')

    def test_limits_and_speed_ignore_existing_bytes(self):
        with patch.object(store, 'time') as clock:
            clock.monotonic.side_effect = [0, 7201]
            with self.assertRaisesRegex(ShooError, 'time or size'):
                self.get()
        self.assertFalse(self.blob.exists())
        with transfers.Transfer() as job, patch.object(transfers, 'time') as clock:
            clock.monotonic.side_effect = [0, 0, 2]
            update = transfers.meter('Downloading', 'folder/' + 'a' * 100, 8 << 20, 2 << 20)
            update(2 << 20)
            current = job.snapshot()
            self.assertEqual((current.done, current.speed, current.eta), (4 << 20, 1 << 20, 4))
            for part in ('Downloading', '50%', '4.0 MiB/8.0 MiB', '1.0 MiB/s', 'ETA 00:04'):
                self.assertIn(part, job.format(80))
            for width in range(120):
                self.assertLessEqual(len(job.format(width)), width)
        self.assertIsNone(transfers.current())
