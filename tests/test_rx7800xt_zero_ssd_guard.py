#!/usr/bin/env python3
"""Unit tests for Phase 9 Item 5: Linux eBPF tracepoint:vmscan 0-SSD Guard."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
BPF_SOURCE = TOOLS_DIR / "ebpf" / "strata_zero_ssd_vmscan.bpf.c"
GUARD_SCRIPT = TOOLS_DIR / "strata_zero_ssd_guard.py"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import strata_zero_ssd_guard as guard_mod  # noqa: E402


class TestEbpfVmscanSource(unittest.TestCase):
    """Verify strata_zero_ssd_vmscan.bpf.c contains all required hooks, maps, and license."""

    def setUp(self) -> None:
        self.assertTrue(BPF_SOURCE.exists(), f"Missing eBPF C file: {BPF_SOURCE}")
        self.src = BPF_SOURCE.read_text(encoding="utf-8")

    def test_contains_all_three_vmscan_tracepoint_hooks(self) -> None:
        required_hooks = [
            'SEC("tracepoint/vmscan/mm_vmscan_direct_reclaim_begin")',
            'SEC("tracepoint/vmscan/mm_vmscan_writepage")',
            'SEC("tracepoint/vmscan/mm_vmscan_kswapd_wake")',
        ]
        for hook in required_hooks:
            self.assertIn(hook, self.src, f"Missing required eBPF hook: {hook}")

    def test_contains_gpl_license_and_spdx_header(self) -> None:
        self.assertIn("SPDX-License-Identifier: GPL-2.0", self.src)
        self.assertIn('SEC("license") = "GPL"', self.src)

    def test_contains_system_wide_array_and_per_pid_hash_maps(self) -> None:
        self.assertIn("BPF_MAP_TYPE_ARRAY", self.src)
        self.assertIn("BPF_MAP_TYPE_LRU_HASH", self.src)
        self.assertIn('SEC(".maps")', self.src)
        self.assertIn("bpf_get_current_pid_tgid()", self.src)
        self.assertIn("__sync_fetch_and_add", self.src)


class TestProcParsersAndBackendDetection(unittest.TestCase):
    """Test /proc/vmstat, /proc/pressure/memory, CAP_BPF, and bpftrace parsers."""

    def test_parse_proc_vmstat_extracts_swap_faults_and_direct_reclaim(self) -> None:
        sample_text = "\n".join(
            [
                "nr_free_pages 123456",
                "pswpin 7",
                "pswpout 42",
                "pgmajfault 319",
                "allocstall_normal 4",
                "allocstall_movable 2",
                "pgsteal_direct 19",
                "malformed_line_without_number abc",
                "",
            ]
        )
        parsed = guard_mod.parse_proc_vmstat(sample_text)
        self.assertEqual(parsed.pswpin, 7)
        self.assertEqual(parsed.pswpout, 42)
        self.assertEqual(parsed.pgmajfault, 319)
        self.assertEqual(parsed.allocstall_direct, 6)
        self.assertEqual(parsed.pgsteal_direct, 19)

    def test_parse_proc_pressure_memory_extracts_some_and_full_psi(self) -> None:
        psi_text = (
            "some avg10=1.75 avg60=0.80 avg300=0.25 total=451200\n"
            "full avg10=0.45 avg60=0.10 avg300=0.05 total=98100\n"
        )
        parsed = guard_mod.parse_proc_pressure_memory(psi_text)
        self.assertTrue(parsed.available)
        self.assertAlmostEqual(parsed.some_avg10, 1.75)
        self.assertAlmostEqual(parsed.some_avg60, 0.80)
        self.assertAlmostEqual(parsed.some_avg300, 0.25)
        self.assertEqual(parsed.some_total_us, 451200)
        self.assertAlmostEqual(parsed.full_avg10, 0.45)
        self.assertAlmostEqual(parsed.full_avg60, 0.10)
        self.assertAlmostEqual(parsed.full_avg300, 0.05)
        self.assertEqual(parsed.full_total_us, 98100)

    def test_parse_proc_pressure_memory_handles_empty_unavailable(self) -> None:
        parsed = guard_mod.parse_proc_pressure_memory("")
        self.assertFalse(parsed.available)
        self.assertEqual(parsed.some_avg10, 0.0)
        self.assertEqual(parsed.full_avg10, 0.0)

    def test_parse_cap_eff_has_bpf_bit39_and_sys_admin_bit21(self) -> None:
        cap_bpf_mask = f"{1 << guard_mod.CAP_BPF_BIT:016x}"
        cap_admin_mask = f"{1 << guard_mod.CAP_SYS_ADMIN_BIT:016x}"
        self.assertTrue(guard_mod.parse_cap_eff_has_bpf(f"Name:\tpy\nCapEff:\t{cap_bpf_mask}\n"))
        self.assertTrue(guard_mod.parse_cap_eff_has_bpf(f"Name:\tpy\nCapEff:\t{cap_admin_mask}\n"))
        self.assertFalse(guard_mod.parse_cap_eff_has_bpf("Name:\tpy\nCapEff:\t0000000000000000\n"))

    def test_parse_bpftrace_line(self) -> None:
        parsed = guard_mod.parse_bpftrace_line(
            "STRATA_BPF direct_reclaim=5 writepage=2 kswapd_wake=1\n"
        )
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.direct_reclaim_begin, 5)
        self.assertEqual(parsed.writepage, 2)
        self.assertEqual(parsed.kswapd_wake, 1)
        self.assertIsNone(guard_mod.parse_bpftrace_line("Attaching 4 probes...\n"))

    def test_detect_backend_switches_between_ebpf_and_procfs_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            status_unpriv = Path(tmp) / "status_unpriv"
            status_unpriv.write_text("CapEff:\t0000000000000000\n", encoding="utf-8")

            caps_unpriv = guard_mod.detect_backend(
                status_path=status_unpriv,
                euid=1000,
                bpftrace_bin="/usr/bin/bpftrace",
            )
            self.assertEqual(caps_unpriv.selected_backend, "procfs_psi_fallback")
            self.assertFalse(caps_unpriv.has_cap_bpf)

            status_priv = Path(tmp) / "status_priv"
            status_priv.write_text(
                f"CapEff:\t{1 << guard_mod.CAP_BPF_BIT:016x}\n", encoding="utf-8"
            )
            caps_priv = guard_mod.detect_backend(
                status_path=status_priv,
                euid=1000,
                bpftrace_bin="/usr/bin/bpftrace",
            )
            self.assertEqual(caps_priv.selected_backend, "ebpf_tracepoint")
            self.assertTrue(caps_priv.has_cap_bpf)

            caps_no_bin = guard_mod.detect_backend(
                status_path=status_priv,
                euid=0,
                bpftrace_bin="",
            )
            self.assertEqual(caps_no_bin.selected_backend, "procfs_psi_fallback")


class TestVerdictTransitions(unittest.TestCase):
    """Test kGreen -> kThrottleBatch -> kAbortZeroSsdViolation transitions."""

    def test_full_verdict_transition_chain_and_dual_server_recommendations(self) -> None:
        guard = guard_mod.ZeroSsdGuard(
            backend="procfs_psi_fallback",
            server_profile="both",
        )

        # 1. Clean baseline -> kGreen
        ev1 = guard.evaluate(
            guard_mod.VmstatSample(pswpin=0, pswpout=0, pgmajfault=10, allocstall_direct=0),
            guard_mod.MemoryPsiSample(some_avg10=0.20, full_avg10=0.00, available=True),
            ebpf_delta=guard_mod.EbpfVmscanDelta(0, 0, 0),
        )
        self.assertEqual(ev1.verdict, "kGreen")
        self.assertEqual(ev1.transition, "kGreen->kGreen")
        self.assertIn("strata-nemochonk", ev1.recommendations)
        self.assertIn("qwen4", ev1.recommendations)

        # 2. PSI >= 1% + direct reclaim -> kThrottleBatch
        ev2 = guard.evaluate(
            guard_mod.VmstatSample(pswpin=0, pswpout=0, pgmajfault=12, allocstall_direct=1),
            guard_mod.MemoryPsiSample(some_avg10=1.85, full_avg10=0.25, available=True),
            ebpf_delta=guard_mod.EbpfVmscanDelta(direct_reclaim_begin=2, writepage=0, kswapd_wake=1),
        )
        self.assertEqual(ev2.verdict, "kThrottleBatch")
        self.assertEqual(ev2.transition, "kGreen->kThrottleBatch")
        self.assertEqual(ev2.direct_reclaim_delta, 3)

        # 3. pswpout_delta > 0 -> kAbortZeroSsdViolation
        ev3 = guard.evaluate(
            guard_mod.VmstatSample(pswpin=0, pswpout=4, pgmajfault=15, allocstall_direct=1),
            guard_mod.MemoryPsiSample(some_avg10=2.50, full_avg10=1.20, available=True),
            ebpf_delta=guard_mod.EbpfVmscanDelta(direct_reclaim_begin=0, writepage=0, kswapd_wake=0),
        )
        self.assertEqual(ev3.verdict, "kAbortZeroSsdViolation")
        self.assertEqual(ev3.transition, "kThrottleBatch->kAbortZeroSsdViolation")
        self.assertEqual(ev3.pswpout_delta, 4)

    def test_writepage_alone_triggers_abort_zero_ssd_violation(self) -> None:
        guard = guard_mod.ZeroSsdGuard(backend="ebpf_tracepoint", server_profile="qwen4")
        guard.evaluate(
            guard_mod.VmstatSample(pswpin=0, pswpout=0, pgmajfault=0),
            guard_mod.MemoryPsiSample(some_avg10=0.0, full_avg10=0.0, available=True),
        )
        ev = guard.evaluate(
            guard_mod.VmstatSample(pswpin=0, pswpout=0, pgmajfault=0),
            guard_mod.MemoryPsiSample(some_avg10=0.1, full_avg10=0.0, available=True),
            ebpf_delta=guard_mod.EbpfVmscanDelta(direct_reclaim_begin=0, writepage=1, kswapd_wake=0),
        )
        self.assertEqual(ev.verdict, "kAbortZeroSsdViolation")
        self.assertEqual(ev.writepage_delta, 1)
        self.assertIn("qwen4", ev.recommendations)
        self.assertNotIn("strata-nemochonk", ev.recommendations)


class TestMockCliAndJsonOut(unittest.TestCase):
    """Test tools/strata_zero_ssd_guard.py --mock and --json-out CLI execution."""

    def test_cli_mock_exits_zero_and_writes_valid_ci_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "zero_ssd_guard_ci.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(GUARD_SCRIPT),
                    "--mock",
                    "--json-out",
                    str(json_path),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Expected exit 0, got {proc.returncode}. stderr={proc.stderr}",
            )
            self.assertIn("kGreen", proc.stdout)
            self.assertIn("kThrottleBatch", proc.stdout)
            self.assertIn("kAbortZeroSsdViolation", proc.stdout)

            self.assertTrue(json_path.exists(), "Expected --json-out file to be created")
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["mode"], "mock")
            self.assertEqual(
                payload["verdict_sequence"],
                ["kGreen", "kThrottleBatch", "kAbortZeroSsdViolation"],
            )
            self.assertEqual(len(payload["events"]), 3)
            self.assertIn("strata-nemochonk", payload["events"][1]["recommendations"])
            self.assertIn("qwen4", payload["events"][1]["recommendations"])


if __name__ == "__main__":
    unittest.main()
