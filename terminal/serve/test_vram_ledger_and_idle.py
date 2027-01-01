# SPDX-FileCopyrightText: 2026 MistVVK and the Strata / XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Combined unit tests for serve.vram_ledger (VRAM ledger + RX 7800 XT Dual-OS presets)
and serve.idle_watch (Watch scheduler + DeepSleepGuard).
"""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import idle_watch, vram_ledger  # noqa: E402
from serve.idle_watch import FAIL_LIMIT, DeepSleepGuard, Watch  # noqa: E402


def sleeper() -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ledger = vram_ledger.Ledger("gpu0", margin_mib=100, settle_s=0.5, folder=self.tmp.name)
        self.procs: list[subprocess.Popen] = []

    def tearDown(self):
        for p in self.procs:
            p.kill()
            p.wait()
        self.tmp.cleanup()

    def other(self) -> int:
        p = sleeper()
        self.procs.append(p)
        return p.pid

    def test_shared_margin_and_device_totals(self):
        for total, expected in ((0, 256), (5783, 256), (8192, 256), (12288, 384), (16304, 509), (31023, 768)):
            self.assertEqual(vram_ledger.device_margin_mib(total), expected)
        image = vram_ledger.Ledger("shared", total_mib=11902, engine_total=True, folder=self.tmp.name)
        translation = vram_ledger.Ledger("shared", total_mib=12282, folder=self.tmp.name)
        self.assertEqual(translation.room(10000), 9617)
        self.assertEqual(image.room(10000), 9629)
        self.assertEqual(translation.room(None), 9629)
        self.assertEqual(image.room(None), 9629)
        self.assertEqual(vram_ledger.Ledger("unknown", folder=self.tmp.name).room(10000), 9744)

    def test_report_that_does_not_move(self):
        a = self.ledger.reserve(5000, "translate", 8000, pid=self.other())
        self.assertIsNotNone(a)
        self.assertTrue(self.ledger.allocated(a))
        self.assertIsNone(self.ledger.reserve(3000, "image", 8000, pid=self.other()))
        self.assertIsNotNone(self.ledger.reserve(2800, "image", 8000, pid=self.other()))

    def test_outsider_in_the_report(self):
        self.assertEqual(self.ledger.room(8000), 7900)
        self.assertEqual(self.ledger.room(5000), 4900)

    def test_failed_allocation(self):
        a = self.ledger.reserve(6000, "translate", 8000, pid=self.other())
        self.assertIsNone(self.ledger.reserve(3000, "image", 8000, pid=self.other()))
        self.ledger.remove(a)
        self.assertEqual(self.ledger.entries(), [])
        self.assertIsNotNone(self.ledger.reserve(3000, "image", 8000, pid=self.other()))

    def test_release_boundary(self):
        a = self.ledger.reserve(6000, "translate", 8000, pid=self.other())
        self.ledger.allocated(a)
        self.ledger.releasing(a)
        self.assertIsNone(self.ledger.reserve(3000, "image", 8000, pid=self.other()))
        self.ledger.remove(a)
        self.assertIsNone(self.ledger.reserve(3000, "image", 2000, pid=self.other()))
        self.assertEqual(self.ledger.room(2000), 1900)
        time.sleep(0.6)
        self.assertEqual(self.ledger.room(8000), 7900)

    def test_base_not_lowered_early(self):
        self.assertEqual(self.ledger.room(8000), 7900)
        a = self.ledger.reserve(1000, "image", 8000, pid=self.other())
        self.ledger.allocated(a)
        self.ledger.remove(a)
        self.ledger.room(3000)
        self.assertEqual(self.ledger.room(9000), 7900)

    def test_dead_owner(self):
        p = sleeper()
        a = self.ledger.reserve(6000, "translate", 8000, pid=p.pid)
        self.assertIsNotNone(a)
        p.kill()
        p.wait()
        self.assertEqual(self.ledger.entries(), [])
        self.assertIsNotNone(self.ledger.reserve(6000, "image", 8000, pid=self.other()))

    def test_reused_pid(self):
        pid = self.other()
        a = self.ledger.reserve(6000, "translate", 8000, pid=pid)
        state = self.ledger._read()
        state["entries"][0]["start"] -= 100.0
        self.ledger._write(state)
        self.assertEqual(self.ledger.entries(), [])
        self.assertFalse(self.ledger.allocated(a))

    def test_report_not_known(self):
        self.assertIsNone(self.ledger.room(None))
        a = self.ledger.reserve(3000, "translate", None, pid=self.other())
        self.assertIsNotNone(a)
        self.assertEqual(self.ledger.room(8000), 4900)
        self.ledger.remove(a)
        time.sleep(0.6)
        self.assertEqual(self.ledger.room(8000), 7900)
        self.ledger.reserve(5000, "image", 8000, pid=self.other())
        self.assertEqual(self.ledger.room(None), 2900)
        self.assertIsNone(self.ledger.reserve(3000, "translate", None, pid=self.other()))

    def test_owner_moves_to_the_engine(self):
        a = self.ledger.reserve(1000, "translate", 8000)
        engine = self.other()
        self.assertTrue(self.ledger.allocated(a, pid=engine))
        self.assertEqual(self.ledger.entries()[0]["pid"], engine)
        self.assertNotEqual(engine, os.getpid())

    def test_helper_card_lent_and_filled_again(self):
        text = self.other()
        self.ledger.hold("helper", 9000, text, in_base=True)
        self.assertIsNone(self.ledger.room(None))
        self.ledger.hold("helper", 0, text)
        self.assertEqual(self.ledger.room(11000), 10900)
        image = self.other()
        self.ledger.hold("image", 8000, image, exact=False)
        self.assertEqual(self.ledger.room(None), 2900)
        self.ledger.hold("image", 1000, image)
        self.ledger.hold("helper", 9000, text)
        self.assertEqual(self.ledger.room(None), 900)
        self.ledger.hold("helper", 0, text)
        self.assertEqual(self.ledger.room(None), 9900)

    def test_give_back_of_a_holder_in_the_base(self):
        text = self.other()
        self.ledger.hold("text", 6000, text, in_base=True)
        self.assertEqual(self.ledger.room(4000), 3900)
        self.ledger.hold("text", 2000, text)
        self.assertEqual(self.ledger.room(None), 7900)
        self.assertEqual(self.ledger.room(4000), 3900)
        self.ledger.hold("text", 6000, text)
        self.assertEqual(self.ledger.room(None), 3900)

    def test_base_read_again_only_with_exact_entries(self):
        self.assertEqual(self.ledger.room(8000), 7900)
        image = self.other()
        self.ledger.hold("image", 3000, image, exact=False)
        time.sleep(0.6)
        self.assertEqual(self.ledger.room(5000), 4900)
        self.assertEqual(self.ledger.room(9000), 4900)
        self.ledger.hold("image", 3000, image)
        time.sleep(0.6)
        self.assertEqual(self.ledger.room(5000), 4900)
        self.assertEqual(self.ledger.room(None), 4900)

    def test_base_read_with_a_new_holder(self):
        self.assertEqual(self.ledger.room(20000), 19900)
        time.sleep(0.6)
        self.ledger.hold("image", 5000, self.other())
        self.assertEqual(self.ledger.room(12000), 11900)
        self.assertEqual(self.ledger.room(None), 11900)

    def test_whole_holder_in_the_base_lets_go(self):
        image = self.other()
        self.ledger.hold("image", 5000, image, whole=True)
        self.assertEqual(self.ledger.room(6000), 5900)
        self.ledger.remove(self.ledger.find("image", image))
        self.assertEqual(self.ledger.room(None), 10900)

    def test_holder_in_the_base_ends(self):
        p = sleeper()
        self.ledger.hold("text", 6000, p.pid, in_base=True)
        self.assertEqual(self.ledger.room(4000), 3900)
        p.kill()
        p.wait()
        self.assertIsNone(self.ledger.room(None))
        self.assertEqual(self.ledger.room(10000), 9900)
        self.assertIsNone(self.ledger.find("text", p.pid))

    def test_part_of_the_base_given_back_settles(self):
        p = sleeper()
        self.ledger.hold("text", 6000, p.pid, in_base=True)
        self.assertEqual(self.ledger.room(4000), 3900)
        p.kill()
        p.wait()
        self.assertEqual(self.ledger.entries(), [])
        self.assertEqual(self.ledger.room(4000), 3900)
        self.assertEqual(self.ledger.room(10000), 9900)
        time.sleep(0.6)
        self.assertEqual(self.ledger.room(10000), 9900)
        self.assertIsNotNone(self.ledger.reserve(9000, "image", 10000, pid=self.other()))


class LedgerFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_files_live_in_a_private_folder_and_temporary_names_are_unique(self):
        led = vram_ledger.Ledger("gpu0", folder=str(self.folder))
        led.reserve(100, "translate", 8000, pid=os.getpid())
        root = self.folder / f"strata-vram-{vram_ledger.private_user()}"
        self.assertTrue(root.is_dir())
        if os.name != "nt":
            self.assertEqual(root.stat().st_mode & 0o777, 0o700)
        self.assertTrue((root / "gpu0.json").is_file())
        self.assertTrue((root / "gpu0.lock").is_file())
        self.assertEqual(list(root.glob("*.tmp")), [])
        seen = []
        real = os.replace

        def spy(src, dst):
            seen.append(Path(src).name)
            return real(src, dst)

        with mock.patch.object(vram_ledger.os, "replace", spy):
            led.entries()
            self.assertEqual(seen, [], "reading an unchanged ledger must not rewrite it")
            for purpose in ("video", "audio"):
                self.assertIsNotNone(led.reserve(10, purpose, 8000, pid=os.getpid()))
        self.assertEqual(len(seen), 2)
        self.assertNotEqual(*seen)
        for name in seen:
            self.assertTrue(name.startswith("gpu0.json.") and name.endswith(".tmp"), name)
        self.assertEqual(list(root.glob("*.tmp")), [])

    def test_a_planted_folder_is_refused(self):
        root = self.folder / f"strata-vram-{vram_ledger.private_user()}"
        (self.folder / "someone-else").mkdir()
        try:
            root.symlink_to(self.folder / "someone-else")
        except OSError:
            if os.name != "nt":
                raise
            self.skipTest("symlink privilege required on Windows")
        with self.assertRaises(PermissionError):
            vram_ledger.Ledger("gpu0", folder=str(self.folder))


class OtherHolders(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.procs: list[subprocess.Popen] = []

    def tearDown(self):
        for p in self.procs:
            p.kill()
            p.wait()

    def live(self) -> int:
        p = sleeper()
        self.procs.append(p)
        return p.pid

    def test_the_live_entries_are_named_biggest_first(self):
        led = vram_ledger.Ledger("gpu0", folder=str(self.folder))
        self.assertEqual(vram_ledger.other_holders("gpu0", folder=str(self.folder)), "")
        text, image = self.live(), self.live()
        led.hold("text", 2748, text, in_base=True)
        led.hold("image", 1640, image)
        self.assertEqual(
            vram_ledger.other_holders("gpu0", folder=str(self.folder)),
            f"; another engine holds the GPU's VRAM: text 2748 MiB (pid {text}), image 1640 MiB (pid {image})",
        )

    def test_a_dead_holder_is_not_named(self):
        led = vram_ledger.Ledger("gpu0", folder=str(self.folder))
        p = sleeper()
        led.hold("image", 1640, p.pid)
        p.kill()
        p.wait()
        self.assertEqual(vram_ledger.other_holders("gpu0", folder=str(self.folder)), "")

    def test_a_ledger_that_cannot_be_read_is_no_clause(self):
        with mock.patch.object(vram_ledger, "Ledger", side_effect=PermissionError("not this user's")):
            self.assertEqual(vram_ledger.other_holders("gpu0", folder=str(self.folder)), "")


class Rx7800XtPresetsAndFdinfoTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_dual_os_vram_ceiling_presets(self):
        expected = {
            "ubuntu_2404_display": (15360, 14848),
            "ubuntu_2404_headless": (15872, 15360),
            "windows_11_wddm": (14848, 14336),
        }
        for profile, (cap, ceiling) in expected.items():
            preset = vram_ledger.get_rx7800xt_preset(profile)
            self.assertEqual(preset.safe_cap_mib, cap)
            self.assertEqual(preset.usable_ceiling_mib, ceiling)
            self.assertEqual(preset.safe_cap_mib - preset.margin_mib, ceiling)

            led = vram_ledger.Ledger.for_rx7800xt(f"rx7800xt_{profile}", os_profile=profile, folder=str(self.folder))
            # Raw 16 GiB free report is capped to preset safe_cap_mib minus 512 MiB safety margin.
            self.assertEqual(led.room(16304), ceiling)
            self.assertIsNone(led.reserve(ceiling + 1, "text", 16304, pid=os.getpid()))
            self.assertIsNotNone(led.reserve(ceiling, "text", 16304, pid=os.getpid()))

        # Aliases and fail-safe unknown profile
        self.assertEqual(vram_ledger.get_rx7800xt_preset("linux-display").usable_ceiling_mib, 14848)
        self.assertEqual(vram_ledger.get_rx7800xt_preset("linux-headless").usable_ceiling_mib, 15360)
        self.assertEqual(vram_ledger.get_rx7800xt_preset("win11-wddm").usable_ceiling_mib, 14336)
        self.assertEqual(vram_ledger.get_rx7800xt_preset("unknown-os").profile, "windows_11_wddm")

    def test_zero_forbidden_flags_enforced(self):
        dirty = {
            "STRATA_HC_Q8": "1",
            "STRATA_KV_FP8": "1",
            "STRATA_DRIVE_TEMP": "/tmp/ssd_swap",
            "CUSTOM_KEEP": "yes",
        }
        clean = vram_ledger.sanitize_rx7800xt_env(dirty, os_profile="ubuntu_2404_headless")
        self.assertEqual(clean["STRATA_HC_Q8"], "0")
        self.assertEqual(clean["STRATA_KV_FP8"], "0")
        self.assertNotIn("STRATA_DRIVE_TEMP", clean)
        self.assertEqual(clean["STRATA_HIP_SAFE_CAP_MIB"], "15872")
        self.assertEqual(clean["STRATA_VRAM_CEILING_MIB"], "15360")
        self.assertEqual(clean["CUSTOM_KEEP"], "yes")
        vram_ledger.assert_no_forbidden_flags(clean)

        for bad in (
            {"STRATA_HC_Q8": "1", "STRATA_KV_FP8": "0"},
            {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "1"},
            {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0", "STRATA_DRIVE_TEMP": "/tmp/x"},
            {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0", "STRATA_DRIVE_TEMP": ""},
        ):
            with self.assertRaises(ValueError):
                vram_ledger.assert_no_forbidden_flags(bad)

    def test_drm_process_memory_amdgpu_dedupes_clients(self):
        fdinfo = self.folder / "1234" / "fdinfo"
        fdinfo.mkdir(parents=True)
        # Two fds belonging to the same DRM client (id 7): should count max, not sum.
        (fdinfo / "3").write_text(
            "drm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\ndrm-client-id:\t7\ndrm-memory-vram:\t2048 MiB\n",
            encoding="utf-8",
        )
        (fdinfo / "4").write_text(
            "drm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\ndrm-client-id:\t7\ndrm-memory-vram:\t1024 MiB\n",
            encoding="utf-8",
        )
        # Second client on the same RX 7800 XT PCI device: should add.
        (fdinfo / "5").write_text(
            "drm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\ndrm-client-id:\t8\ndrm-memory-vram:\t524288 KiB\n",
            encoding="utf-8",
        )
        # Different PCI device: ignored.
        (fdinfo / "6").write_text(
            "drm-driver:\tamdgpu\ndrm-pdev:\t0000:09:00.0\ndrm-client-id:\t9\ndrm-memory-vram:\t4096 MiB\n",
            encoding="utf-8",
        )
        self.assertEqual(vram_ledger.drm_process_memory_mib(1234, "0000:03:00.0", proc=self.folder), 2560)

    def test_process_memory_nvml_absent_returns_none(self):
        self.assertIsNone(vram_ledger.process_memory_mib(os.getpid(), "0000:03:00.0", source="nvml"))


class IdleWatchTest(unittest.TestCase):
    def test_one_shot_does_not_delay_other_actions(self):
        watch = Watch()
        started, release, other = threading.Event(), threading.Event(), threading.Event()

        def slow():
            started.set()
            release.wait(2)

        watch.add(0.01, slow)
        self.assertTrue(started.wait(1))
        try:
            watch.add(0.01, other.set)
            self.assertTrue(other.wait(1))
        finally:
            release.set()

    def test_repeats_do_not_overlap(self):
        watch = Watch()
        started, release, finished = threading.Event(), threading.Event(), threading.Event()
        calls = []

        def action():
            calls.append(1)
            if len(calls) == 1:
                started.set()
                release.wait(1)
            else:
                finished.set()
                return False
            return None

        watch.add(0.01, action, repeat=True)
        self.assertTrue(started.wait(1))
        self.assertFalse(finished.wait(0.1))
        release.set()
        self.assertTrue(finished.wait(1))

    def test_a_repeating_failure_is_said_and_dropped(self):
        watch = Watch()
        calls = []

        def failing():
            calls.append(1)
            raise OSError("the daemon's log is closed")

        other = threading.Event()
        with contextlib.redirect_stdout(io.StringIO()) as log:
            watch.add(0.01, failing, repeat=True)
            watch.add(0.01, other.set)
            self.assertTrue(other.wait(2))
            deadline = time.monotonic() + 2
            while len(calls) < FAIL_LIMIT and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(len(calls), FAIL_LIMIT)
            time.sleep(0.1)
            self.assertEqual(len(calls), FAIL_LIMIT)
            self.assertIn("the daemon's log is closed", log.getvalue())
            self.assertIn("failing", log.getvalue())

    def test_a_success_between_failures_resets_the_count(self):
        watch = Watch()
        calls = []

        def flaky():
            calls.append(1)
            if len(calls) in (1, 3, 5, 6, 7):
                raise OSError("busy")
            return None

        with contextlib.redirect_stdout(io.StringIO()):
            watch.add(0.01, flaky, repeat=True)
            deadline = time.monotonic() + 3
            while len(calls) < 7 and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.1)
        self.assertEqual(len(calls), 7)

    def test_a_lone_failure_keeps_the_repeat(self):
        watch = Watch()
        calls = []

        def flaky():
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("the engine was busy")
            return False

        with contextlib.redirect_stdout(io.StringIO()) as log:
            watch.add(0.01, flaky, repeat=True)
            deadline = time.monotonic() + 2
            while len(calls) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(len(calls), 2)
        self.assertIn("the engine was busy", log.getvalue())

    def test_deep_sleep_guard_transitions_and_stop(self):
        now = [100.0]
        events: list[str] = []
        guard = DeepSleepGuard(
            idle_timeout_s=30.0,
            on_enter_sleep=lambda: events.append("sleep"),
            on_wake=lambda: events.append("wake"),
            clock=lambda: now[0],
        )
        self.assertTrue(guard.poll())
        self.assertFalse(guard.sleeping)
        self.assertEqual(events, [])

        now[0] = 130.0
        self.assertTrue(guard.poll())
        self.assertTrue(guard.sleeping)
        self.assertEqual(events, ["sleep"])

        # Polling again while already sleeping does not re-trigger on_enter_sleep.
        now[0] = 160.0
        self.assertTrue(guard.poll())
        self.assertEqual(events, ["sleep"])

        # Activity wakes cleanly.
        self.assertTrue(guard.touch())
        self.assertFalse(guard.sleeping)
        self.assertEqual(events, ["sleep", "wake"])
        self.assertFalse(guard.touch())

        # Armed on a Watch scheduler and stopped cleanly.
        watch = Watch()
        slept = threading.Event()
        w_guard = DeepSleepGuard(idle_timeout_s=0.02, on_enter_sleep=slept.set)
        w_guard.arm(watch, check_interval_s=0.01)
        self.assertTrue(slept.wait(1.0))
        w_guard.stop()
        self.assertFalse(w_guard.poll())
        self.assertIsInstance(idle_watch.watch, Watch)


if __name__ == "__main__":
    unittest.main()
