"""W1-16: opt-in engine package downloads reuse setup.parallel_download, never a new update trigger.

A local threaded server that answers Range stands in for GitHub's release assets (they answer ranged 206).  Resume, the SHA-256 check, the one-stream fallback and the streaming hash are what
`transfer.download` always did; the new part is the pieces: several connections, the finished pieces kept in <partial>.chunks, a server without Range read as one stream, cancel keeps the pieces.
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import threading
import tracemalloc
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import setup  # noqa: E402
import test_setup_download as base  # noqa: E402
from strata_control import transfer, updater  # noqa: E402
from tests.terminal import test_updater as update  # noqa: E402


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Parallel(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.partial = Path(self.td.name) / "partial" / "package.part"
        stack = base.small_pieces()
        stack.__enter__()
        self.addCleanup(stack.__exit__, None, None, None)

    def go(self, srv, data=base.DATA, **kw):
        return transfer.download(srv.url, self.partial, size=len(data), sha256=sha(data), parallel_engine=True, **kw)

    def siblings(self):
        return sorted(p.name for p in self.partial.parent.iterdir())

    def test_only_explicit_opted_in_engine_packages_use_ranges(self):
        for component, opt, automatic, enabled in (("engine", "", False, False), ("engine", "1", True, False),
                                                    ("control", "1", False, False), ("app", "1", False, False),
                                                    ("engine", "1", False, True)):
            with self.subTest(component=component, opt=opt, automatic=automatic), base.Server() as srv:
                ctx = updater.Context(Path(self.td.name), "", {}, {}, automatic=automatic,
                                      environ={"STRATA_PARALLEL_ENGINE_DOWNLOAD": opt})
                feed = mock.Mock()
                feed.url.return_value = srv.url
                result = updater._download(ctx, component, "test.tar", len(base.DATA), sha(base.DATA), "test", feed)
                self.assertEqual(result.read_bytes(), base.DATA)
                self.assertEqual((0, 0) in srv.gets, enabled)  # range probe
                result.unlink()

    def test_serial_fallback_keeps_only_the_contiguous_prefix_of_a_sparse_file(self):
        self.partial.parent.mkdir(parents=True)
        with self.partial.open("wb") as out:
            out.write(base.DATA[:base.CHUNK])
            out.seek(40 * base.CHUNK)
            out.write(base.DATA[40 * base.CHUNK:])
        self.assertTrue(setup._save_pieces(self.partial, len(base.DATA), {0, 40}))
        with base.Server() as srv:
            got = transfer.download(srv.url, self.partial, size=len(base.DATA), sha256=sha(base.DATA), parallel_engine=False)
            self.assertEqual(got.read_bytes(), base.DATA)
            self.assertEqual(srv.gets, [(base.CHUNK, len(base.DATA) - 1)])
        self.assertEqual(self.siblings(), ["package.part"])

    def test_sparse_file_with_a_finished_tail_still_needs_its_middle_pieces(self):
        self.partial.parent.mkdir(parents=True)
        with self.partial.open("wb") as out:
            out.write(base.DATA[:base.CHUNK])
            out.seek(40 * base.CHUNK)
            out.write(base.DATA[40 * base.CHUNK:])
        self.assertTrue(setup._save_pieces(self.partial, len(base.DATA), {0, 40}))
        with base.Server() as srv:
            self.assertEqual(self.go(srv).read_bytes(), base.DATA)
            self.assertEqual(sorted(base.asked(srv)), list(range(1, 40)))
        self.assertEqual(self.siblings(), ["package.part"])

    def test_without_the_local_downloader_the_existing_serial_path_still_works(self):
        with base.Server() as srv, mock.patch.object(transfer, "_setup_module", return_value=None):
            self.assertEqual(self.go(srv).read_bytes(), base.DATA)
            self.assertEqual(srv.gets, [(0, len(base.DATA) - 1)])

    def test_policy_failure_in_a_worker_stops_without_a_serial_retry(self):
        open_url = setup._urlopen

        def refuse_piece(req, timeout):
            if req.get_header("Range") != "bytes=0-0":
                raise transfer.TransferError("refused redirect")
            return open_url(req, timeout)

        with base.Server() as srv, mock.patch.object(setup, "_urlopen", side_effect=refuse_piece):
            with self.assertRaisesRegex(transfer.TransferError, "refused redirect"):
                self.go(srv)
            self.assertEqual(srv.gets, [(0, 0)])

    def test_acquisition_forbidden_still_blocks_the_probe(self):
        from strata_control import acquisition
        with acquisition.forbidden(), base.Server() as srv, self.assertRaises(acquisition.AcquisitionRefused):
            self.go(srv)
        self.assertEqual(srv.gets, [])

    def test_already_cancelled_skips_the_range_probe(self):
        cancel = threading.Event()
        cancel.set()
        with base.Server() as srv, self.assertRaises(transfer.Cancelled):
            self.go(srv, cancel=cancel)
        self.assertEqual(srv.gets, [])

    def test_a_package_comes_in_pieces_over_several_connections(self):
        seen = []
        # Hold the first two range bodies until both requests have arrived.
        # No timing assumptions or extra waits on the working parallel path.
        pair = threading.Barrier(2, timeout=5)

        def together(path, start, end, nth):
            if start < 2 * base.CHUNK and end > 0 and nth == 1:
                pair.wait()

        with base.Server(faults=together) as srv:
            got = self.go(srv, progress=lambda done, total: seen.append((done, total)))
            self.assertEqual(Path(got).read_bytes(), base.DATA)
            self.assertGreater(srv.max_streams, 1)
            self.assertLessEqual(srv.max_streams, 4)
            self.assertEqual(sorted(base.asked(srv)), list(range(41)), "every piece once, none twice")
        self.assertEqual(self.siblings(), ["package.part"], "no piece list left behind")
        self.assertEqual(seen[-1], (len(base.DATA), len(base.DATA)), "the last progress is the whole file")
        self.assertTrue(all(a <= b for (a, _), (b, _) in zip(seen, seen[1:])), "progress only goes up")

    def test_a_stopped_download_keeps_its_pieces_and_the_next_one_continues(self):
        cancel = threading.Event()
        marks = []

        def progress(done, total):
            marks.append(done)
            if done >= 10 * base.CHUNK:
                cancel.set()
        with base.Server(hold_from=20 * base.CHUNK) as srv:                  # (no byte from piece 20 on until the test lets go: the stop comes with the file part way)
            with self.assertRaises(transfer.Cancelled):
                self.go(srv, progress=progress, cancel=cancel)
            srv.release.set()
            self.assertTrue(self.partial.with_name("package.part.chunks").is_file(), "the finished pieces are kept")
            self.assertLess(len(base.asked(srv)), 41)
            srv.gets.clear()
            got = self.go(srv)
            self.assertEqual(Path(got).read_bytes(), base.DATA)
            again = base.asked(srv)
            self.assertLess(len(again), 41, "the pieces that were whole are not fetched again")
            self.assertEqual(len(set(again)), len(again))
        self.assertEqual(self.siblings(), ["package.part"])

    def test_a_host_without_range_support_is_one_stream(self):
        with base.Server(ranges=False) as srv:
            got = self.go(srv)
            self.assertEqual(Path(got).read_bytes(), base.DATA)
            self.assertEqual(srv.max_streams, 1)
        self.assertEqual(self.siblings(), ["package.part"])

    def test_a_one_stream_part_from_before_is_continued_as_one_stream(self):
        self.partial.parent.mkdir(parents=True)
        self.partial.write_bytes(base.DATA[:100_000])
        with base.Server() as srv:
            got = self.go(srv)
            self.assertEqual(Path(got).read_bytes(), base.DATA)
            self.assertEqual(srv.max_streams, 1)
            self.assertIn((100_000, len(base.DATA) - 1), srv.gets, "it asked for the rest, not for pieces")

    def test_the_one_connection_variable_and_a_small_file_are_one_stream(self):
        with base.Server() as srv, mock.patch.dict(os.environ, {"STRATA_DL_CONNECTIONS": "1"}):
            self.assertEqual(Path(self.go(srv)).read_bytes(), base.DATA)
            self.assertEqual(srv.max_streams, 1)
        self.partial.unlink()
        with mock.patch.object(setup, "DL_MIN_PARALLEL", len(base.DATA) + 1), base.Server() as srv:
            self.assertEqual(Path(self.go(srv)).read_bytes(), base.DATA)
            self.assertEqual(srv.max_streams, 1)

    def test_a_wrong_sha256_is_refused_and_nothing_is_left(self):
        with base.Server() as srv:
            with self.assertRaises(transfer.ChecksumMismatch):
                transfer.download(srv.url, self.partial, size=len(base.DATA), sha256=sha(b"another file"), parallel_engine=True)
        self.assertEqual(self.siblings(), [], "the file and its piece list are deleted")

    def test_a_server_that_fails_for_good_is_a_resumable_error_with_the_pieces_kept(self):
        def faults(path, start, end, nth):
            return ("status", 500) if start >= 20 * base.CHUNK else None
        with base.Server(faults=faults) as srv, mock.patch.object(setup, "DL_ROUNDS", 1), mock.patch.object(setup, "DL_CHUNK_TRIES", 1):
            with self.assertRaises(transfer.TransferError) as caught:
                self.go(srv)
            self.assertTrue(caught.exception.resumable)
        self.assertTrue(self.partial.with_name("package.part.chunks").is_file())

    def test_the_hash_is_read_in_blocks_and_the_file_is_never_held_in_memory(self):
        data = base.BIG
        with base.Server(data=data) as srv:
            tracemalloc.start()
            try:
                got = self.go(srv, data=data)
                _current, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertEqual(Path(got).stat().st_size, len(data))
        self.assertLess(peak, len(data) // 3, f"peak {peak:,} bytes for a {len(data):,} byte file")


class SignedEngine(update.UpdaterCase):
    """A real signed test feed and staging directory. No installed engine or model is used."""

    def test_signed_update_keeps_the_old_engine_until_the_ranged_archive_verifies(self):
        self.install_current()
        self.publish(("0.1.46", update.fx.GOOD_ENGINE, {"padding": 800_000}))
        archive = next((self.release / "engine").glob("*.tar.gz")).read_bytes()
        start = mock.Mock(return_value={"mode": "test"})
        ctx = self.ctx(test_start=start)
        ctx.environ["STRATA_PARALLEL_ENGINE_DOWNLOAD"] = "1"
        for corrupt in (True, False):
            data = bytes([archive[0] ^ 1]) + archive[1:] if corrupt else archive
            # The feed fixture handles open-ended ranges only. Use the range-capable
            # loopback server for the package and keep the signed feed unchanged.
            with base.small_pieces(), base.Server(data=data) as srv, \
                    mock.patch.object(update.feedmod.Feed, "url", return_value=srv.url):
                result = updater.run_update(ctx, control=False)
                self.assertIn((0, 0), srv.gets)
                self.assertNotIn((0, len(data) - 1), srv.gets)
                self.assertEqual(result["exit_code"], 5 if corrupt else 0, result)
            self.assertEqual(self.resolved(), "0.1.45" if corrupt else "0.1.46")
            self.assertEqual(start.call_count, 0 if corrupt else 1)
            self.assertEqual(list((self.components / ".updates" / "partial").iterdir()), [])
            self.assert_user_data_untouched()


if __name__ == "__main__":
    unittest.main()
