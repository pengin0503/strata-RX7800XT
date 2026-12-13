# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for Serve Safety Infrastructure: private_dir, file_lock, downgrades, and line_process."""
from __future__ import annotations

import contextlib
import errno
import io
import os
import queue
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import downgrades, file_lock, line_process, private_dir  # noqa: E402


# --------------------------------------------------------------------------- private_dir


@unittest.skipIf(os.name == "nt", "POSIX permission/symlink semantics")
class TestPrivateDirLinux(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        patch = mock.patch.object(private_dir, "WIN", False)
        patch.start()
        self.addCleanup(patch.stop)

    def test_folder_is_private_0700_under_base(self) -> None:
        got = private_dir.folder("vram", str(self.base))
        self.assertEqual(got, self.base / f"xestrata-vram-{private_dir.user()}")
        self.assertTrue(got.is_dir())
        self.assertEqual(got.stat().st_mode & 0o777, 0o700)
        self.assertEqual(list(got.iterdir()), [])

    def test_planted_symlink_is_refused(self) -> None:
        root = self.base / f"xestrata-vram-{private_dir.user()}"
        (self.base / "elsewhere").mkdir()
        root.symlink_to(self.base / "elsewhere")
        with self.assertRaises(PermissionError):
            private_dir.folder("vram", str(self.base))

    def test_file_at_target_name_is_refused(self) -> None:
        (self.base / f"xestrata-vram-{private_dir.user()}").write_text("not a folder", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            private_dir.folder("vram", str(self.base))

    def test_other_user_owned_directory_is_refused(self) -> None:
        if not hasattr(os, "getuid"):
            self.skipTest("POSIX uid check only")
        root = self.base / f"xestrata-vram-{private_dir.user()}"
        root.mkdir(mode=0o700)
        fake_stat = types.SimpleNamespace(st_mode=stat.S_IFDIR | 0o700, st_uid=os.getuid() + 1)
        with mock.patch.object(Path, "lstat", return_value=fake_stat):
            with self.assertRaises(PermissionError):
                private_dir.folder("vram", str(self.base))

    def test_unsafe_permissions_0755_is_refused(self) -> None:
        root = self.base / f"xestrata-vram-{private_dir.user()}"
        root.mkdir(mode=0o755)
        os.chmod(root, 0o755)
        with self.assertRaises(PermissionError):
            private_dir.folder("vram", str(self.base))


class TestPrivateDirWindowsBranches(unittest.TestCase):
    """Windows branches with icacls, write probe, state dir, and temp fallback mocked."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        patch = mock.patch.object(private_dir, "WIN", True)
        patch.start()
        self.addCleanup(patch.stop)

    def root(self, name: str = "vram") -> Path:
        return self.base / f"xestrata-{name}-{private_dir.user()}"

    def test_newly_created_folder_is_granted(self) -> None:
        with mock.patch.object(private_dir, "_grant", return_value=True) as grant, \
                mock.patch.object(private_dir, "_writable", return_value=True):
            got = private_dir.folder("vram", str(self.base))
        self.assertEqual(got, self.root())
        self.assertEqual([c.args[0] for c in grant.call_args_list], [self.root()])

    def test_existing_writable_folder_is_not_regranted(self) -> None:
        self.root().mkdir()
        with mock.patch.object(private_dir, "_grant") as grant, \
                mock.patch.object(private_dir, "_writable", return_value=True):
            got = private_dir.folder("vram", str(self.base))
        self.assertEqual(got, self.root())
        grant.assert_not_called()

    def test_unwritable_folder_is_repaired(self) -> None:
        self.root().mkdir()
        probes: list[Path] = []

        def writable(path: Path) -> bool:
            probes.append(path)
            return len(probes) > 1

        with mock.patch.object(private_dir, "_grant", return_value=True), \
                mock.patch.object(private_dir, "_writable", side_effect=writable):
            got = private_dir.folder("vram", str(self.base))
        self.assertEqual(got, self.root())
        self.assertEqual(probes, [self.root(), self.root()])

    def test_unrepairable_folder_falls_back_to_temp(self) -> None:
        self.root().mkdir()
        temp = self.base / "temp"
        temp.mkdir()
        with mock.patch.object(private_dir, "_base", return_value=self.base), \
                mock.patch.object(private_dir, "_grant", return_value=False) as grant, \
                mock.patch.object(private_dir, "_writable", side_effect=lambda p: p == temp / self.root().name), \
                mock.patch.object(private_dir.tempfile, "gettempdir", return_value=str(temp)):
            got = private_dir.folder("vram")
        self.assertEqual(got, temp / self.root().name)
        self.assertEqual([c.args[0] for c in grant.call_args_list], [self.root(), temp / self.root().name])

    def test_no_writable_folder_raises_permission_error(self) -> None:
        self.root().mkdir()
        temp = self.base / "temp"
        temp.mkdir()
        with mock.patch.object(private_dir, "_base", return_value=self.base), \
                mock.patch.object(private_dir, "_grant", return_value=False), \
                mock.patch.object(private_dir, "_writable", return_value=False), \
                mock.patch.object(private_dir.tempfile, "gettempdir", return_value=str(temp)):
            with self.assertRaises(PermissionError):
                private_dir.folder("vram")

    def test_state_folder_and_parent_are_made_and_granted(self) -> None:
        state = self.base / "xestrata" / "state"
        with mock.patch.object(private_dir, "_user_state_dir", return_value=state), \
                mock.patch.object(private_dir, "_grant", return_value=True) as grant, \
                mock.patch.object(private_dir, "_writable", return_value=True):
            got = private_dir.folder("disk")
        self.assertEqual(got, state / f"xestrata-disk-{private_dir.user()}")
        self.assertEqual([c.args[0] for c in grant.call_args_list], [state.parent, state, got])


# --------------------------------------------------------------------------- file_lock


class TestFileLock(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.lock_path = Path(tmp.name) / "shared.lock"
        self.lock_path.write_text("0", encoding="utf-8")

    def _run_child_try_lock(self, blocking: bool = False) -> subprocess.CompletedProcess[str]:
        terminal_dir = str(Path(__file__).resolve().parents[1])
        script = (
            "import sys\n"
            f"sys.path.insert(0, {terminal_dir!r})\n"
            "from serve import file_lock\n"
            f"with open({str(self.lock_path)!r}, 'r+b') as f:\n"
            "    try:\n"
            f"        file_lock.acquire(f, blocking={blocking!r})\n"
            "    except OSError:\n"
            "        sys.exit(42)\n"
            "    file_lock.release(f)\n"
            "    sys.exit(0)\n"
        )
        return subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=10)

    def test_cross_process_contention_and_release(self) -> None:
        with open(self.lock_path, "r+b") as f:
            file_lock.acquire(f, blocking=False)
            # While parent holds lock, another process cannot acquire non-blocking
            contended = self._run_child_try_lock(blocking=False)
            self.assertEqual(contended.returncode, 42, contended.stderr)

            # Release without closing f; another process can now acquire immediately
            file_lock.release(f)
            acquired = self._run_child_try_lock(blocking=False)
            self.assertEqual(acquired.returncode, 0, acquired.stderr)

    def test_cross_process_blocking_acquire_waits_for_release(self) -> None:
        terminal_dir = str(Path(__file__).resolve().parents[1])
        script = (
            "import sys\n"
            f"sys.path.insert(0, {terminal_dir!r})\n"
            "from serve import file_lock\n"
            f"with open({str(self.lock_path)!r}, 'r+b') as f:\n"
            "    file_lock.acquire(f, blocking=True)\n"
            "    print('ACQUIRED', flush=True)\n"
            "    file_lock.release(f)\n"
        )
        with open(self.lock_path, "r+b") as f:
            file_lock.acquire(f, blocking=False)
            child = subprocess.Popen(
                [sys.executable, "-c", script],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                time.sleep(0.15)
                self.assertIsNone(child.poll(), "child should still be blocked waiting for lock")
                file_lock.release(f)
                out, err = child.communicate(timeout=10)
                self.assertEqual(child.returncode, 0, err)
                self.assertEqual(out.strip(), "ACQUIRED")
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=5)

    def test_windows_msvcrt_locking_branch(self) -> None:
        calls: list[tuple[int, int, int]] = []
        fake_msvcrt = types.SimpleNamespace(
            LK_NBLCK=2,
            LK_UNLCK=0,
            locking=lambda fd, mode, nbytes: calls.append((fd, mode, nbytes)),
        )
        fake_file = mock.Mock()
        fake_file.fileno.return_value = 7
        with mock.patch.object(file_lock.os, "name", "nt"), \
                mock.patch.dict(sys.modules, {"msvcrt": fake_msvcrt}):
            file_lock.acquire(fake_file, blocking=False, rewind=True)
            file_lock.release(fake_file)
        self.assertEqual(fake_file.seek.call_args_list, [mock.call(0), mock.call(0)])
        self.assertEqual(calls, [(7, 2, 1), (7, 0, 1)])

        # blocking=True retries on lock-contention errors (EACCES / winerror 33)
        attempts = 0
        win_lock_err = OSError("lock violation")
        win_lock_err.winerror = 33  # type: ignore[attr-defined]

        def flaky_locking(fd, mode, nbytes):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise OSError(errno.EACCES, "contended")
            if attempts == 2:
                raise win_lock_err

        retry_msvcrt = types.SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=flaky_locking)
        with mock.patch.object(file_lock.os, "name", "nt"), \
                mock.patch.dict(sys.modules, {"msvcrt": retry_msvcrt}), \
                mock.patch.object(file_lock.time, "sleep") as mocked_sleep:
            file_lock.acquire(fake_file, blocking=True)
        self.assertEqual(attempts, 3)
        self.assertEqual(mocked_sleep.call_count, 2)

        # blocking=True fails fast on non-contention errors like EBADF
        ebadf_attempts = 0

        def bad_fd_locking(fd, mode, nbytes):
            nonlocal ebadf_attempts
            ebadf_attempts += 1
            raise OSError(errno.EBADF, "bad file descriptor")

        ebadf_msvcrt = types.SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=bad_fd_locking)
        with mock.patch.object(file_lock.os, "name", "nt"), \
                mock.patch.dict(sys.modules, {"msvcrt": ebadf_msvcrt}), \
                mock.patch.object(file_lock.time, "sleep") as mocked_sleep:
            with self.assertRaises(OSError) as ctx:
                file_lock.acquire(fake_file, blocking=True)
        self.assertEqual(ctx.exception.errno, errno.EBADF)
        self.assertEqual(ebadf_attempts, 1)
        mocked_sleep.assert_not_called()


# --------------------------------------------------------------------------- downgrades


class TestDowngrades(unittest.TestCase):
    def setUp(self) -> None:
        downgrades.clear()
        self.addCleanup(downgrades.clear)

    def test_note_records_and_logs_once_per_key(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            downgrades.note("flash_attn_disabled", "text engine")
            downgrades.note("flash_attn_disabled", "image engine")
            downgrades.note("", "text engine")
        snap = downgrades.snapshot()
        self.assertEqual(snap, {"flash_attn_disabled": "text engine"})
        lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
        self.assertEqual(len(lines), 1)
        self.assertIn("flash_attn_disabled", lines[0])
        self.assertIn("text engine", lines[0])

    def test_from_info_line_parses_and_ignores_other_lines(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertFalse(downgrades.from_info_line("INFO ready=1", "text engine"))
            self.assertFalse(downgrades.from_info_line("READY", "text engine"))
            self.assertTrue(downgrades.from_info_line("INFO downgrade=cpu_vision_fallback  \n", "vision engine"))
        self.assertEqual(downgrades.snapshot(), {"cpu_vision_fallback": "vision engine"})

    def test_snapshot_is_defensive_copy(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            downgrades.note("fp16_fallback", "image engine")
        snap = downgrades.snapshot()
        snap["injected"] = "fake"
        self.assertEqual(downgrades.snapshot(), {"fp16_fallback": "image engine"})

    def test_concurrent_notes_are_thread_safe(self) -> None:
        buf = io.StringIO()
        threads = [
            threading.Thread(target=downgrades.note, args=(f"key_{i % 5}", f"engine_{i}"))
            for i in range(25)
        ]
        with contextlib.redirect_stdout(buf):
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5)
        snap = downgrades.snapshot()
        self.assertEqual(set(snap.keys()), {f"key_{i}" for i in range(5)})


# --------------------------------------------------------------------------- line_process


class TestLineProcess(unittest.TestCase):
    def test_quit_then_terminate_then_kill(self) -> None:
        proc = mock.Mock()
        proc.poll.return_value = None
        proc.stdin = io.StringIO()
        proc.wait.side_effect = [
            subprocess.TimeoutExpired("engine", 1),
            subprocess.TimeoutExpired("engine", 1),
            0,
        ]
        self.assertTrue(line_process.shutdown(proc, 1, 1, 1, close_stdin=True))
        self.assertTrue(proc.stdin.closed)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()
        self.assertEqual(proc.wait.call_count, 3)

    def test_shutdown_returns_false_on_final_kill_timeout(self) -> None:
        proc = mock.Mock()
        proc.poll.return_value = None
        proc.stdin = io.StringIO()
        proc.wait.side_effect = [
            subprocess.TimeoutExpired("engine", 1),
            subprocess.TimeoutExpired("engine", 1),
            subprocess.TimeoutExpired("engine", 1),
        ]
        self.assertFalse(line_process.shutdown(proc, 1, 1, 1))

    def test_shutdown_noop_for_none_or_exited(self) -> None:
        self.assertTrue(line_process.shutdown(None, 1, 1))
        done = mock.Mock()
        done.poll.return_value = 0
        self.assertTrue(line_process.shutdown(done, 1, 1))
        done.terminate.assert_not_called()

    def test_windows_block_explained_for_image_engine(self) -> None:
        for code in (4551, 1260):
            blocked = OSError("blocked")
            blocked.winerror = code  # type: ignore[attr-defined]
            with mock.patch.object(line_process, "lifeline", None), \
                    mock.patch.object(line_process.subprocess, "Popen", side_effect=blocked):
                with self.assertRaisesRegex(OSError, "Smart App Control"):
                    line_process.popen("the XeStrata image engine", ["xestrata-image.exe"])

    def test_popen_fallback_when_lifeline_unavailable(self) -> None:
        fake_proc = mock.Mock()
        with mock.patch.object(line_process, "lifeline", None), \
                mock.patch.object(line_process.subprocess, "Popen", return_value=fake_proc) as mocked_popen:
            got = line_process.popen("engine", ["echo", "hi"], role="engine", text=True)
        self.assertIs(got, fake_proc)
        mocked_popen.assert_called_once_with(["echo", "hi"], text=True)

    def test_real_line_buffered_subprocess_ready_only_and_graceful_quit(self) -> None:
        script = (
            "import sys\n"
            "print('INFO boot=1', flush=True)\n"
            "print('READY ok', flush=True)\n"
            "print('AFTER_READY', flush=True)\n"
            "for line in sys.stdin:\n"
            "    if line.strip() == 'QUIT':\n"
            "        print('BYE', flush=True)\n"
            "        break\n"
        )
        proc = line_process.popen(
            "test line engine",
            [sys.executable, "-u", "-c", script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        try:
            q: queue.Queue[str | None] = queue.Queue()
            line_process.pump_lines(proc, q, strip=True, ready_only=True)
            lines = []
            while not q.empty():
                lines.append(q.get_nowait())
            self.assertEqual(lines, ["INFO boot=1", "READY ok"])

            # Remaining stdout lines stay available for the normal reader
            self.assertEqual(proc.stdout.readline().strip(), "AFTER_READY")

            # Graceful QUIT shutdown
            self.assertTrue(line_process.shutdown(proc, quit_wait=5.0, term_wait=2.0, kill_wait=2.0, close_stdin=True))
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(proc.stdout.readline().strip(), "BYE")
        finally:
            line_process.end_gpu_process(proc, grace=2.0)
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()

    def test_pump_lines_puts_none_sentinel_on_eof(self) -> None:
        script = "print('line1', flush=True)\nprint('line2', flush=True)\n"
        proc = line_process.popen(
            "short engine",
            [sys.executable, "-u", "-c", script],
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        try:
            q: queue.Queue[str | None] = queue.Queue()
            line_process.pump_lines(proc, q, strip=True)
            items = []
            while not q.empty():
                items.append(q.get_nowait())
            self.assertEqual(items, ["line1", "line2", None])
            proc.wait(timeout=5)
        finally:
            if proc.stdout:
                proc.stdout.close()

    def test_end_gpu_process_terminates_running_child(self) -> None:
        proc = line_process.popen(
            "sleeping engine",
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            self.assertIsNone(proc.poll())
            line_process.end_gpu_process(proc, grace=3.0)
            self.assertIsNotNone(proc.poll())
        finally:
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
