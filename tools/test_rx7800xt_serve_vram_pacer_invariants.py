#!/usr/bin/env python3
"""Hardware-free invariants for model-agnostic & quant-agnostic Serve VRAM Ledger,
OOMD Pacer, Entropy Spec Co-Scheduler, and Disk Watch on RX 7800 XT (gfx1101 / ROCm 10.2).

Verifies:
  1. Python syntax compilation (`py_compile`) for all four owned modules and this test.
  2. Static hot-path invariants (pre-compiled regexes & struct unpackers, os.scandir
     with non-DRM fast skip, ring-buffer inverted-index AutoSAMTracker, cached
     /proc/mounts parsing, and 0-SSD default no-op persistence).
  3. `vram_ledger`: RX 7800 XT 16 GiB Dual-OS presets (512 MiB safety margin), zero
     forbidden flags, fdinfo DRM client deduplication, PID-cached dead-owner purge,
     zero-write steady-state `room()`/`find()`, and `MultiGpuLedgerPool` isolation.
  4. `oomd_pacer`: cgroup/oomd limit parsing, `Pacer` pause/resume/trim/rollback/budget
     state machine, GGUF v3 header PLE tensor detection, and `make_room` cache drop.
  5. `entropy_spec_coscheduler`: opt-in default-OFF, 32768 min-think floor, AutoSAMTracker
     ring-buffer wraparound & O(1) repetition_ratio parity, ToolCallGuard fast path &
     vllm#44676 EAT lock, verify-cost-optimal K parity, and benchmark speedup invariants.
  6. `disk_watch`: opt-in default-OFF, 0-SSD read-only guarantee, exact warn/danger
     thresholds & hysteresis, repeat backoff, device-deduplicated `collect()`, and
     mount-point unescaping.
"""
from __future__ import annotations

import importlib.util
import math
import os
import py_compile
import re
import struct
import sys
import tempfile
import threading
import unittest
from collections import namedtuple
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SERVE_DIR = ROOT / "terminal" / "serve"

VRAM_LEDGER_PATH = SERVE_DIR / "vram_ledger.py"
OOMD_PACER_PATH = SERVE_DIR / "oomd_pacer.py"
COSCHEDULER_PATH = SERVE_DIR / "entropy_spec_coscheduler.py"
DISK_WATCH_PATH = SERVE_DIR / "disk_watch.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


vram_ledger = _load_module("_r54_s6_vram_ledger", VRAM_LEDGER_PATH)
oomd_pacer = _load_module("_r54_s6_oomd_pacer", OOMD_PACER_PATH)
coscheduler = _load_module("_r54_s6_entropy_spec_coscheduler", COSCHEDULER_PATH)
disk_watch = _load_module("_r54_s6_disk_watch", DISK_WATCH_PATH)


class _FakeClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def time(self) -> float:
        return self.t

    def monotonic(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def _build_synthetic_gguf(tensor_names: list[bytes], with_kv_array: bool = True) -> bytes:
    """Build a minimal valid GGUF v3 header containing the given tensor names."""
    parts: list[bytes] = []
    n_kv = 2 if with_kv_array else 0
    parts.append(b"GGUF")
    parts.append(struct.pack("<IQQ", 3, len(tensor_names), n_kv))
    if with_kv_array:
        # KV 1: string key -> u32 scalar (type 4)
        k1 = b"general.architecture"
        parts.append(struct.pack("<Q", len(k1)) + k1 + struct.pack("<II", 4, 1))
        # KV 2: string key -> array (type 9) of u32 (elem type 4), count 3
        k2 = b"general.layers"
        parts.append(struct.pack("<Q", len(k2)) + k2 + struct.pack("<IIQIII", 9, 4, 3, 10, 20, 30))
    for idx, name in enumerate(tensor_names):
        parts.append(struct.pack("<Q", len(name)) + name)
        parts.append(struct.pack("<IQQIQ", 2, 16, 16, 0, idx * 512))
    return b"".join(parts)


class TestSyntaxCompilation(unittest.TestCase):
    def test_all_owned_modules_compile_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for path in (
                VRAM_LEDGER_PATH,
                OOMD_PACER_PATH,
                COSCHEDULER_PATH,
                DISK_WATCH_PATH,
                Path(__file__).resolve(),
            ):
                with self.subTest(path=str(path)):
                    cfile = str(Path(td) / f"{path.stem}.pyc")
                    py_compile.compile(str(path), cfile=cfile, doraise=True)


class TestStaticHotPathInvariants(unittest.TestCase):
    def test_precompiled_patterns_and_structs_exist(self) -> None:
        self.assertIsInstance(vram_ledger._NON_WORD_RE, re.Pattern)
        self.assertIsInstance(vram_ledger._SAFE_KEY_RE, re.Pattern)
        self.assertIsInstance(vram_ledger._DRM_DRIVERS, frozenset)
        self.assertIsInstance(vram_ledger._DRM_UNIT_MULT_BYTES, dict)

        self.assertIsInstance(oomd_pacer._USER_MANAGER, re.Pattern)
        self.assertIsInstance(oomd_pacer._AVG10_RE, re.Pattern)
        self.assertIsInstance(oomd_pacer._GGUF_SPLIT_RE, re.Pattern)
        self.assertIsInstance(oomd_pacer._GGUF_HDR_STRUCT, struct.Struct)
        self.assertIsInstance(oomd_pacer._GGUF_U64_STRUCT, struct.Struct)
        self.assertIsInstance(oomd_pacer._GGUF_U32_STRUCT, struct.Struct)
        self.assertIsInstance(oomd_pacer._GGUF_ARR_STRUCT, struct.Struct)

        self.assertIsInstance(coscheduler._DECS_NRP_COMBINED_RE, re.Pattern)
        self.assertIsInstance(coscheduler._TOKEN_SPLIT_RE, re.Pattern)
        self.assertIsInstance(coscheduler._TOOL_CALL_TAG_RE, re.Pattern)

        self.assertIsInstance(disk_watch._MOUNT_ESCAPE_RE, re.Pattern)
        self.assertIsInstance(disk_watch._INTERNAL_SNAP_KEYS, frozenset)

    def test_source_hot_path_guards(self) -> None:
        vl_src = VRAM_LEDGER_PATH.read_text(encoding="utf-8")
        self.assertIn("os.scandir(fdinfo_dir)", vl_src)
        self.assertIn('b"drm-pdev:" not in raw', vl_src)
        self.assertIn("write_on_clean", vl_src)

        es_src = COSCHEDULER_PATH.read_text(encoding="utf-8")
        self.assertNotIn("del self._history[:-self.window_size]", es_src)
        self.assertIn("self._positions", es_src)
        self.assertIn("self._repeated_count", es_src)

        dw_src = DISK_WATCH_PATH.read_text(encoding="utf-8")
        self.assertIn("_read_proc_mounts", dw_src)
        self.assertIn("self.save is _noop_save", dw_src)


class TestVramLedgerInvariants(unittest.TestCase):
    def test_rx7800xt_dual_os_presets_and_forbidden_flags(self) -> None:
        self.assertEqual(vram_ledger.RX7800XT_VRAM_SAFETY_MARGIN_MIB, 512)
        cases = {
            "ubuntu_2404_display": (15360, 14848),
            "linux-display": (15360, 14848),
            "ubuntu_2404_headless": (15872, 15360),
            "linux-headless": (15872, 15360),
            "windows_11_wddm": (14848, 14336),
            "win11-wddm": (14848, 14336),
            "unknown-profile": (14848, 14336),
        }
        for profile, (cap, usable) in cases.items():
            preset = vram_ledger.get_rx7800xt_preset(profile)
            self.assertEqual(preset.safe_cap_mib, cap)
            self.assertEqual(preset.usable_ceiling_mib, usable)
            self.assertEqual(preset.margin_mib, 512)

        sanitized = vram_ledger.sanitize_rx7800xt_env(
            {"STRATA_HC_Q8": "1", "STRATA_KV_FP8": "1", "STRATA_DRIVE_TEMP": "/tmp/bad", "KEEP": "yes"},
            os_profile="linux-display",
        )
        vram_ledger.assert_no_forbidden_flags(sanitized)
        self.assertEqual(sanitized["STRATA_HC_Q8"], "0")
        self.assertEqual(sanitized["STRATA_KV_FP8"], "0")
        self.assertNotIn("STRATA_DRIVE_TEMP", sanitized)
        self.assertEqual(sanitized["STRATA_HIP_SAFE_CAP_MIB"], "15360")
        self.assertEqual(sanitized["STRATA_VRAM_CEILING_MIB"], "14848")
        self.assertEqual(sanitized["KEEP"], "yes")

        with self.assertRaises(ValueError):
            vram_ledger.assert_no_forbidden_flags({"STRATA_HC_Q8": "1", "STRATA_KV_FP8": "0"})
        with self.assertRaises(ValueError):
            vram_ledger.assert_no_forbidden_flags({"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0", "STRATA_DRIVE_TEMP": "1"})

    def test_drm_process_memory_mib_skips_non_drm_and_dedupes_clients(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fdinfo = Path(td) / "4242" / "fdinfo"
            fdinfo.mkdir(parents=True)
            # 40 non-DRM FDs
            for i in range(40):
                (fdinfo / str(i)).write_text(f"pos:\t0\nflags:\t02000002\nmnt_id:\t25\nino:\t{i}\n", encoding="utf-8")
            # Two duplicate FDs for same amdgpu client on target PCI (keep max: 3 GiB)
            (fdinfo / "100").write_text(
                "pos:\t0\ndrm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\n"
                "drm-client-id:\t7\ndrm-memory-vram:\t2048 MiB\n",
                encoding="utf-8",
            )
            (fdinfo / "101").write_text(
                "pos:\t0\ndrm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\n"
                "drm-client-id:\t7\ndrm-memory-vram:\t3 GiB\n",
                encoding="utf-8",
            )
            # Second distinct client on same PCI (512 MiB)
            (fdinfo / "102").write_text(
                "drm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\n"
                "drm-client-id:\t8\ndrm-memory-vram:\t524288 KiB\n",
                encoding="utf-8",
            )
            # Different PCI device (must be ignored)
            (fdinfo / "103").write_text(
                "drm-driver:\tamdgpu\ndrm-pdev:\t0000:04:00.0\n"
                "drm-client-id:\t9\ndrm-memory-vram:\t4096 MiB\n",
                encoding="utf-8",
            )
            used = vram_ledger.drm_process_memory_mib(4242, "0000:03:00.0", proc=Path(td))
            self.assertEqual(used, 3 * 1024 + 512)

    def test_zero_write_steady_state_room_find_and_pid_cached_purge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            led = vram_ledger.Ledger.for_rx7800xt("gfx1101", os_profile="linux-display", folder=td)
            pid = os.getpid()
            eid1 = led.reserve(4096, "text-engine", device_free_mib=15360, pid=pid)
            self.assertIsNotNone(eid1)
            eid2 = led.reserve(1024, "kv-pool", device_free_mib=15360, pid=pid)
            self.assertIsNotNone(eid2)
            # Initial room check establishes/keeps base; steady-state polls must not rewrite file
            first_room = led.room(15360)
            self.assertEqual(first_room, 15360 - 5120 - 512)

            writes = 0
            orig_write = led._write

            def spy_write(state):
                nonlocal writes
                writes += 1
                return orig_write(state)

            pstart_calls = 0
            orig_pstart = vram_ledger.process_start

            def spy_pstart(p):
                nonlocal pstart_calls
                pstart_calls += 1
                return orig_pstart(p)

            with mock.patch.object(led, "_write", spy_write), mock.patch.object(
                vram_ledger, "process_start", spy_pstart
            ):
                self.assertEqual(led.room(15360), first_room)
                self.assertEqual(led.find("kv-pool", pid), eid2)
            # Zero writes on steady-state read-only room() and find()
            self.assertEqual(writes, 0)
            # 2 entries share the same PID -> only 1 process_start() per _purge call (2 calls total)
            self.assertEqual(pstart_calls, 2)

            self.assertTrue(led.allocated(eid1))
            self.assertTrue(led.releasing(eid2))
            led.remove(eid2)
            self.assertIsNone(led.find("kv-pool", pid))
            led.remove(eid1)

    def test_multi_gpu_ledger_pool_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pool = vram_ledger.MultiGpuLedgerPool.for_dream_team(folder=td)
            self.assertEqual(set(pool.keys()), {"rocm-rx7800xt", "cuda-rtx3060"})
            rooms = pool.rooms({"rocm-rx7800xt": 15360, "cuda-rtx3060": 11776})
            self.assertEqual(rooms["rocm-rx7800xt"], 14848)
            self.assertEqual(rooms["cuda-rtx3060"], 11264)
            self.assertEqual(pool.total_room_mib({"rocm-rx7800xt": 15360, "cuda-rtx3060": 11776}), 14848 + 11264)


class TestOomdPacerInvariants(unittest.TestCase):
    def test_manager_cgroup_kill_limit_and_avg10(self) -> None:
        cg_text = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/term.scope\n"
        self.assertEqual(oomd_pacer.manager_cgroup(cg_text), "/user.slice/user-1000.slice/user@1000.service")
        self.assertIsNone(oomd_pacer.manager_cgroup("0::/user.slice/user-1000.slice/session-2.scope\n"))

        show_50 = "ManagedOOMMemoryPressure=kill\nManagedOOMMemoryPressureLimit=2147483648\n"
        self.assertEqual(oomd_pacer.kill_limit_percent(show_50), 50.0)
        show_default = "ManagedOOMMemoryPressure=kill\nManagedOOMMemoryPressureLimit=0\n"
        self.assertEqual(oomd_pacer.kill_limit_percent(show_default), 60.0)
        self.assertIsNone(oomd_pacer.kill_limit_percent("ManagedOOMMemoryPressure=auto\n"))

        self.assertAlmostEqual(
            oomd_pacer.avg10("some avg10=37.25 avg60=12.00 avg300=4.00 total=12345\nfull avg10=0.00\n"),
            37.25,
        )
        self.assertIsNone(oomd_pacer.avg10("invalid line"))

    def test_pacer_pause_resume_trim_and_unstoppable_rollback(self) -> None:
        clock = _FakeClock(0.0)
        signals: list[tuple[int, int]] = []
        messages: list[str] = []
        trims = [0]
        pressures = iter([20.0, 40.0, 42.0, 10.0])
        loading = threading.Event()

        def read_pressure() -> float:
            try:
                return next(pressures)
            except StopIteration:
                loading.set()
                return 5.0

        def fake_kill(pid: int, sig: int) -> None:
            signals.append((pid, sig))

        def fake_sleep(dt: float) -> None:
            clock.advance(dt)

        pacer = oomd_pacer.Pacer(
            pid=9999,
            read=read_pressure,
            limit=50.0,
            say=messages.append,
            alive=lambda: True,
            kill=fake_kill,
            now=clock.monotonic,
            sleep=fake_sleep,
            state=lambda: "T",
            trim=lambda: trims.__setitem__(0, trims[0] + 1),
        )
        self.assertAlmostEqual(pacer.stop_at, 35.0)
        self.assertAlmostEqual(pacer.resume_at, 15.0)
        self.assertAlmostEqual(pacer.trim_at, 15.0)
        pacer.run(loading)
        self.assertEqual(pacer.pauses, 1)
        self.assertGreaterEqual(trims[0], 1)
        self.assertEqual(signals, [(9999, oomd_pacer.SIGSTOP), (9999, oomd_pacer.SIGCONT)])

        # Unstoppable (stuck in 'D' state) must immediately roll back with SIGCONT
        clock2 = _FakeClock(0.0)
        sig2: list[tuple[int, int]] = []
        loading2 = threading.Event()
        calls = [0]

        def read_once() -> float:
            calls[0] += 1
            if calls[0] > 1:
                loading2.set()
            return 45.0

        pacer2 = oomd_pacer.Pacer(
            pid=8888,
            read=read_once,
            limit=50.0,
            say=lambda _m: None,
            alive=lambda: True,
            kill=lambda p, s: sig2.append((p, s)),
            now=clock2.monotonic,
            sleep=clock2.advance,
            state=lambda: "D",
        )
        pacer2.run(loading2)
        self.assertEqual(pacer2.pauses, 0)
        self.assertEqual(pacer2.unstoppable, 1)
        self.assertEqual(sig2, [(8888, oomd_pacer.SIGSTOP), (8888, oomd_pacer.SIGCONT)])

    def test_gguf_ple_detection_and_make_room(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            shard1 = d / "model-00001-of-00002.gguf"
            shard2 = d / "model-00002-of-00002.gguf"
            shard1.write_bytes(_build_synthetic_gguf([b"blk.0.attn_q.weight"]))
            shard2.write_bytes(_build_synthetic_gguf([b"per_layer_token_embd.weight"]))
            self.assertFalse(oomd_pacer._gguf_has_tensor(shard1))
            self.assertTrue(oomd_pacer._gguf_has_tensor(shard2))

            args = ["--native", str(shard1)]
            self.assertEqual(oomd_pacer.ple_table_file(args), shard2)
            self.assertEqual(oomd_pacer.trim_files(args), [shard1])

            dropped: list[Path] = []
            cache_vals = iter([4 << 30, 2 << 30])
            freed = oomd_pacer.make_room(
                args,
                say=lambda _m: None,
                environ={},
                found=(d / "memory.pressure", 50.0),
                drop=lambda p: dropped.append(p) or True,
                cache_of=lambda: next(cache_vals),
                free_of=lambda: 100,
                sizes=lambda _p: 4 << 30,
            )
            self.assertEqual(freed, 2 << 30)
            # PLE shard2 must be preserved, non-PLE shard1 dropped
            self.assertEqual(dropped, [shard1])
            # Disabled via STRATA_OOMD_ROOM=0
            self.assertEqual(oomd_pacer.make_room(args, environ={"STRATA_OOMD_ROOM": "0"}), 0)


class TestEntropySpecCoSchedulerInvariants(unittest.TestCase):
    def test_opt_in_default_off_and_min_think_floor(self) -> None:
        cfg = coscheduler.CoSchedulerConfig()
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.min_think_max_tokens, 32768)
        with self.assertRaises(ValueError):
            coscheduler.CoSchedulerConfig(min_think_max_tokens=16384)

        sched = coscheduler.EntropySpecCoScheduler(cfg)
        res = sched.step(entropy_nats=2.2, in_think=True, token_text="exploring")
        self.assertEqual(res.k_draft, cfg.default_fixed_k)
        self.assertFalse(res.should_trigger_eat)
        self.assertTrue(res.diagnostics["passthrough"])

    def test_auto_sam_ring_buffer_wraparound_and_reset(self) -> None:
        sam = coscheduler.AutoSAMTracker(window_size=16, max_ngram=6)
        # Feed 16 distinct tokens to fill window completely
        for i in range(16):
            mlen, rep = sam.observe(f"tok{i}")
            self.assertEqual(mlen, 0)
            self.assertEqual(rep, 0.0)
        # Repeat a 4-token suffix that is still inside the window
        sam.observe("tok12 tok13 tok14 tok15")
        mlen, rep = sam.observe("tok12 tok13 tok14")
        self.assertGreaterEqual(mlen, 3)
        self.assertGreater(rep, 0.0)
        # Push 20 brand-new tokens to evict old entries cleanly
        for i in range(100, 120):
            mlen, _ = sam.observe(f"fresh{i}")
            self.assertEqual(mlen, 0)
        self.assertEqual(sam.repetition_ratio(), 0.0)
        sam.reset()
        self.assertEqual(sam.repetition_ratio(), 0.0)
        self.assertEqual(sam.observe("alpha"), (0, 0.0))

    def test_tool_call_guard_fast_path_and_eat_lock(self) -> None:
        guard = coscheduler.ToolCallGuard()
        self.assertFalse(guard.observe("normal token without angle brackets"))
        self.assertFalse(guard.observe("partial <tool_"))
        self.assertTrue(guard.observe("call>{\"name\":\"read\"}"))
        self.assertTrue(guard.observe("still inside tool call"))
        self.assertFalse(guard.observe("</tool_call>"))

        # Verify vllm#44676 lock prevents EAT inside unclosed <tool_call>
        sched = coscheduler.EntropySpecCoScheduler(coscheduler.CoSchedulerConfig(enabled=True))
        res = sched.step(
            entropy_nats=0.15,
            in_think=True,
            token_text='<tool_call>{"name": "cmd"}',
            decs_nrp_marker=True,
            think_tokens_used=200,
        )
        self.assertFalse(res.should_trigger_eat)
        self.assertEqual(res.phase_state, coscheduler.CoScheduleState.TOOL_CALL_LOCKED)
        self.assertTrue(res.diagnostics["vllm_44676_guard_active"])

    def test_verify_cost_optimal_k_matches_raw_spec_tok_s(self) -> None:
        for bs in (1, 2, 4):
            cfg = coscheduler.CoSchedulerConfig(enabled=True, batch_size=bs)
            for boost in (False, True):
                for alpha in (0.0, 0.25, 0.55, 0.85, 0.9999, float("nan")):
                    k_opt, best_tps = coscheduler.compute_verify_cost_optimal_k(
                        alpha, 1, 5, cfg, sam_tree_boost=boost
                    )
                    ref = max(
                        ((coscheduler.raw_spec_tok_s(k, alpha, cfg, sam_tree_boost=boost), -k) for k in range(1, 6)),
                        key=lambda x: x[0],
                    )
                    self.assertEqual(k_opt, -ref[1])
                    self.assertAlmostEqual(best_tps, ref[0], places=9)

    def test_benchmark_simulation_speedup_and_guards(self) -> None:
        report = coscheduler.run_benchmark_simulation(coscheduler.CoSchedulerConfig(enabled=True))
        agg = report["aggregate"]
        self.assertGreater(agg["speedup_ratio"], 1.35)
        self.assertTrue(agg["all_tool_guards_preserved"])
        self.assertGreater(agg["total_wasted_think_tokens_saved"], 0)


class TestDiskWatchInvariants(unittest.TestCase):
    def setUp(self) -> None:
        disk_watch.reset()

    def tearDown(self) -> None:
        disk_watch.reset()

    def test_opt_in_default_off_and_zero_ssd_guarantee(self) -> None:
        self.assertFalse(disk_watch.is_enabled(env={}))
        self.assertTrue(disk_watch.is_enabled(env={"STRATA_DISK_WATCH": "1"}))
        self.assertIsNone(disk_watch.start(env={}))

        with tempfile.TemporaryDirectory() as td:
            w = disk_watch.Watcher([("root", Path(td))], env={})
            self.assertFalse(w.enabled)
            self.assertIs(w.save, disk_watch._noop_save)
            self.assertFalse(w.check())
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_thresholds_hysteresis_and_repeat_backoff(self) -> None:
        G = disk_watch.G
        warn, danger = disk_watch.thresholds(1000 * G)
        self.assertEqual(warn, 100 * G)
        self.assertEqual(danger, 30 * G)
        warn_s, danger_s = disk_watch.thresholds(50 * G)
        self.assertEqual(warn_s, int(0.25 * 50 * G))
        self.assertEqual(danger_s, int(0.10 * 50 * G))

        Usage = namedtuple("Usage", ["total", "used", "free"])
        clock = _FakeClock(1000.0)
        emitted: list[str] = []
        free_bytes = [500 * G]

        with tempfile.TemporaryDirectory() as td:
            w = disk_watch.Watcher([("root", Path(td))], say=emitted.append, clock=clock, enabled=True)
            with mock.patch.object(disk_watch, "disk_usage", lambda _p: Usage(1000 * G, 0, free_bytes[0])), \
                 mock.patch.object(disk_watch, "_mount_kind", lambda _p: "disk"):
                self.assertTrue(w.check())
                self.assertEqual(w.level, disk_watch.OK)
                self.assertEqual(emitted, [])

                # Drop into DANGER
                free_bytes[0] = 20 * G
                clock.advance(15.0)
                w.check()
                self.assertEqual(w.level, disk_watch.DANGER)
                self.assertEqual(len(emitted), 1)
                self.assertEqual(disk_watch.severity(emitted[-1]), "ERROR")

                # Hysteresis holds DANGER at 35 GiB (< 30 + 20 GiB)
                free_bytes[0] = 35 * G
                clock.advance(15.0)
                w.check()
                self.assertEqual(w.level, disk_watch.DANGER)

                # Repeat fires after FIRST_REPEAT_S (60s)
                clock.advance(60.0)
                w.check()
                self.assertEqual(w.repeats, 1)
                self.assertIn("(repeat 1)", emitted[-1])

                # Recover above warn + hysteresis (120 GiB)
                free_bytes[0] = 200 * G
                clock.advance(15.0)
                w.check()
                self.assertEqual(w.level, disk_watch.OK)
                self.assertEqual(disk_watch.severity(emitted[-1]), "INFO")

    def test_collect_dedupes_disk_usage_per_device_and_unescapes_mounts(self) -> None:
        self.assertEqual(disk_watch._unescape_mount("/mnt/my\\040ssd\\011vol\\134a"), "/mnt/my ssd\tvol\\a")
        self.assertEqual(disk_watch._unescape_mount("/var/lib/strata"), "/var/lib/strata")

        Usage = namedtuple("Usage", ["total", "used", "free"])
        usage_calls = 0

        def spy_usage(_p):
            nonlocal usage_calls
            usage_calls += 1
            return Usage(500 * disk_watch.G, 100 * disk_watch.G, 400 * disk_watch.G)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            subs = []
            for name in ("a", "b", "c", "d"):
                sub = d / name
                sub.mkdir()
                subs.append((name, sub))
            with mock.patch.object(disk_watch, "disk_usage", spy_usage):
                vols = disk_watch.collect(subs)
            self.assertEqual(len(vols), 1)
            # Only ONE disk_usage syscall for 4 directories on the same filesystem device
            self.assertEqual(usage_calls, 1)
            self.assertEqual(vols[0]["volume"], "a")
            self.assertEqual(vols[0]["labels"], ["b", "c", "d"])


if __name__ == "__main__":
    unittest.main()
