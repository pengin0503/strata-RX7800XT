#!/usr/bin/env python3
"""Invariants and RDNA3 static audits for GPU device, stream, and event synchronization.

Covers pengin0503/strata-RX7800XT R52 Stream 3:
  - engine/src/core/device.cu
  - engine/include/strata/core/device.hpp

Verifies:
  1. Non-timing sync events (`cudaEventDisableTiming` / `hipEventDisableTiming`) on all event
     creation sites and zero bare `cudaEventCreate(` / `hipEventCreate(` calls.
  2. Non-blocking streams (`cudaStreamNonBlocking`), zero bare `cudaStreamCreate(`, zero
     `cudaDeviceSynchronize(` / `hipDeviceSynchronize(`, and pooled sync event in `DeviceArena`.
  3. Lock-free caching for device count, device properties, and driver/runtime versions, plus
     redundant-switch-free `ensure_device` and bounded per-device `SyncEventPool`.
  4. Dynamic env hygiene (zero `static const ... std::getenv`, zero raw `atoi(getenv(...))` / `std::atoi`).
  5. `audit_shared_align.py --fail-on P2` and `audit_rdna3_roofline.py --fail-on P2 --audit`
     report `P0=0 P1=0 P2=0` on `engine/src/core/device.cu`.
"""
from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEVICE_CU = ROOT / "engine" / "src" / "core" / "device.cu"
DEVICE_HPP = ROOT / "engine" / "include" / "strata" / "core" / "device.hpp"
TARGET_FILES = (DEVICE_CU, DEVICE_HPP)


def _strip_comments(src: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


class TestRx7800xtDeviceSyncInvariants(unittest.TestCase):
    def setUp(self):
        self.texts = {p: p.read_text(encoding="utf-8") for p in TARGET_FILES}
        self.codes = {p: _strip_comments(txt) for p, txt in self.texts.items()}

    def test_sync_events_use_disable_timing_flag(self):
        bare_event_re = re.compile(r"\b(?:cuda|hip)EventCreate\s*\(")
        for p, code in self.codes.items():
            self.assertNotRegex(
                code,
                bare_event_re,
                f"{p.name}: must not call bare cudaEventCreate/hipEventCreate without DisableTiming",
            )

        cu_code = self.codes[DEVICE_CU]
        event_with_flags = re.findall(r"\b(?:cuda|hip)EventCreateWithFlags\s*\([^;]+\)", cu_code)
        self.assertGreaterEqual(
            len(event_with_flags),
            2,
            "device.cu must create sync events via cudaEventCreateWithFlags",
        )
        self.assertIn(
            "cudaEventDisableTiming",
            cu_code,
            "device.cu must pass cudaEventDisableTiming on non-timing sync events",
        )
        # Verify both SyncEvent constructor and SyncEventPool::acquire pass cudaEventDisableTiming
        self.assertRegex(
            cu_code,
            r"const\s+unsigned\s+int\s+flags\s*=\s*cudaEventDisableTiming\s*\|\s*\(blocking_sync\s*\?\s*cudaEventBlockingSync\s*:\s*0u\)",
        )
        self.assertIn(
            "cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)",
            cu_code,
        )

        hpp_code = self.codes[DEVICE_HPP]
        for sym in ("class SyncEvent", "class PooledSyncEvent", "class SyncEventPool", "sync_event_pool()"):
            self.assertIn(sym, hpp_code, f"device.hpp missing {sym}")

    def test_non_blocking_streams_and_zero_device_sync(self):
        bare_stream_re = re.compile(r"\b(?:cuda|hip)StreamCreate\s*\(")
        dev_sync_re = re.compile(r"\b(?:cuda|hip)DeviceSynchronize\s*\(")
        for p, code in self.codes.items():
            self.assertNotRegex(code, bare_stream_re, f"{p.name}: must use cudaStreamCreateWithFlags(cudaStreamNonBlocking)")
            self.assertNotRegex(code, dev_sync_re, f"{p.name}: must not call cudaDeviceSynchronize/hipDeviceSynchronize")

        cu_code = self.codes[DEVICE_CU]
        self.assertIn("cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)", cu_code)
        self.assertNotIn("cudaStreamSynchronize(nullptr)", cu_code)
        self.assertIn("sync_event_pool().acquire(ordinal)", cu_code)
        self.assertIn("class NonBlockingStream", self.codes[DEVICE_HPP])

    def test_lock_free_device_caches_and_ensure_device(self):
        cu_code = self.codes[DEVICE_CU]
        hpp_code = self.codes[DEVICE_HPP]

        # Lock-free caches present
        self.assertIn("cached_device_count(", cu_code)
        self.assertIn("cached_device_properties(", cu_code)
        self.assertIn("cached_runtime_versions(", cu_code)

        # Exactly one raw cudaGetDeviceCount call (inside cached_device_count)
        raw_count_calls = re.findall(r"\bcudaGetDeviceCount\s*\(", cu_code)
        self.assertEqual(
            len(raw_count_calls),
            1,
            f"Expected exactly 1 raw cudaGetDeviceCount call (inside cached_device_count), found {len(raw_count_calls)}",
        )

        # ensure_device avoids redundant cudaSetDevice when already on ordinal
        self.assertIn("void ensure_device(int ordinal);", hpp_code)
        self.assertIn("cudaGetDevice(&cur)", cu_code)
        raw_set_calls = re.findall(r"\bcudaSetDevice\s*\(", cu_code)
        self.assertEqual(
            len(raw_set_calls),
            1,
            f"Expected exactly 1 raw cudaSetDevice call (inside ensure_device_err), found {len(raw_set_calls)}",
        )

        # Thread-safe primary device and bounded SyncEventPool
        self.assertIn("std::atomic<int> g_primary_device", cu_code)
        self.assertIn("kMaxEventsPerDevice", hpp_code)
        self.assertIn("kMaxDevices", hpp_code)
        self.assertIn("std::lock_guard<std::mutex>", cu_code)

    def test_env_hygiene_no_static_const_getenv_or_raw_atoi(self):
        static_env_re = re.compile(r"\bstatic\s+const\b[^;]*\b(?:std::)?getenv\s*\(", re.DOTALL)
        raw_atoi_re = re.compile(r"\b(?:std::)?atoi\s*\(")
        for p, code in self.codes.items():
            self.assertNotRegex(
                code,
                static_env_re,
                f"{p.name}: forbidden static const getenv caching",
            )
            self.assertNotRegex(
                code,
                raw_atoi_re,
                f"{p.name}: forbidden raw atoi/std::atoi",
            )

    def test_rdna3_static_audits_zero_findings(self):
        align_script = ROOT / "tools" / "audit_shared_align.py"
        roofline_script = ROOT / "tools" / "audit_rdna3_roofline.py"

        res_align = subprocess.run(
            [sys.executable, str(align_script), "--fail-on", "P2", str(DEVICE_CU)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            res_align.returncode,
            0,
            f"audit_shared_align failed:\nSTDOUT:\n{res_align.stdout}\nSTDERR:\n{res_align.stderr}",
        )
        self.assertIn("P0=0 P1=0 P2=0", res_align.stdout)

        res_roofline = subprocess.run(
            [sys.executable, str(roofline_script), "--fail-on", "P2", "--audit", str(DEVICE_CU)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            res_roofline.returncode,
            0,
            f"audit_rdna3_roofline failed:\nSTDOUT:\n{res_roofline.stdout}\nSTDERR:\n{res_roofline.stderr}",
        )
        self.assertIn("P0=0 P1=0 P2=0", res_roofline.stdout)


if __name__ == "__main__":
    unittest.main()
