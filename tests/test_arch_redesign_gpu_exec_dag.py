#!/usr/bin/env python3
"""Hardware-free regression tests for Priority A: gfx1101 GPU Execution Substrate Overhaul.

Verifies:
  (a) DeviceVerifyCommitMailbox cache-line alignment (alignas(64)) & monotonic epoch protocol,
      including live C++20 host verification when g++ is available.
  (b) Wave32 single-workgroup fused verify_commit_seed_mailbox_kernel & HIP Graph DAG wiring
      with zero cross-workgroup global barrier deadlock risk and guarded __threadfence_system().
  (c) Zero `static const ... std::getenv` or `atoi(getenv)` across all owned C++/HIP files.
  (d) Balanced `#if` / `#ifdef` / `#ifndef` / `#endif` preprocessor directives.
  (e) `tools/audit_shared_align.py` reports `P0=0 P1=0 P2=0`.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent

OWNED_CPP_FILES = (
    ROOT / "engine/include/strata/core/verify_replay.hpp",
    ROOT / "engine/include/strata/kernels/verify_kernels.hpp",
    ROOT / "engine/src/kernels/cuda/verify_kernels.cu",
    ROOT / "engine/src/kernels/cuda/verify_kernels_head.cuh",
    ROOT / "engine/src/core/verify_capture.inl",
    ROOT / "engine/src/core/verify_runtime.inl",
)


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text


class TestArchRedesignGpuExecDag(unittest.TestCase):
    def test_a_mailbox_alignment_and_epoch_protocol(self) -> None:
        vk_hpp = (ROOT / "engine/include/strata/kernels/verify_kernels.hpp").read_text(encoding="utf-8")
        vr_hpp = (ROOT / "engine/include/strata/core/verify_replay.hpp").read_text(encoding="utf-8")

        self.assertIn("struct alignas(64) DeviceVerifyCommitMailbox", vk_hpp)
        for field in (
            "verified_tokens[kVerifyMailboxMaxTokens]",
            "accepted_count",
            "next_slot_offset",
            "mtp_draft_seed_token",
            "next_pos",
            "epoch",
            "host_visible_epoch",
        ):
            self.assertIn(field, vk_hpp, f"Missing field {field} in DeviceVerifyCommitMailbox")
        self.assertIn("static_assert(alignof(DeviceVerifyCommitMailbox) == 64", vk_hpp)
        self.assertIn("static_assert(sizeof(DeviceVerifyCommitMailbox) == 128", vk_hpp)

        self.assertIn("using strata::kernels::DeviceVerifyCommitMailbox;", vr_hpp)
        self.assertIn("STRATA_GFX11_DEVICE_COMMIT_DAG", vr_hpp)
        self.assertIn("std::strtol", vr_hpp)
        self.assertIn("std::atomic<int>", vr_hpp)
        self.assertIn("class VerifyCommitDagLifecycle", vr_hpp)

        # If g++ is available, compile and run a live C++20 check of alignment, epoch, and env toggle.
        gxx = shutil.which("g++")
        if gxx:
            cpp_probe = r"""
#include <cassert>
#include <cstdlib>
#include <cstring>
#include "strata/core/verify_replay.hpp"
#include "strata/kernels/verify_kernels.hpp"

int main() {
    using strata::core::DeviceVerifyCommitMailbox;
    using strata::core::VerifyCommitDagLifecycle;
    using strata::core::gfx11_device_commit_dag_enabled;

    static_assert(alignof(DeviceVerifyCommitMailbox) == 64);
    static_assert(sizeof(DeviceVerifyCommitMailbox) == 128);

    DeviceVerifyCommitMailbox mb{};
    assert((reinterpret_cast<uintptr_t>(&mb) & 63u) == 0u);

    VerifyCommitDagLifecycle lc;
    assert(!lc.is_captured());
    assert(lc.committed_epoch() == 0);
    lc.mark_captured(1);
    assert(lc.is_captured());
    assert(lc.alias_generation() == 1);
    const uint64_t e1 = lc.next_commit_epoch();
    const uint64_t e2 = lc.next_commit_epoch();
    assert(e1 == 1 && e2 == 2);
    mb.epoch = 1;
    assert(!lc.validate_mailbox_epoch(mb));
    mb.epoch = 2;
    assert(lc.validate_mailbox_epoch(mb));
    lc.reset();
    assert(!lc.is_captured());
    assert(lc.alias_generation() == 2);

    // Default ON on gfx1101, OFF on non-gfx1101 when env is unset
    unsetenv("STRATA_GFX11_DEVICE_COMMIT_DAG");
    assert(gfx11_device_commit_dag_enabled(true) == true);
    assert(gfx11_device_commit_dag_enabled(false) == false);

    // Explicit env overrides
    setenv("STRATA_GFX11_DEVICE_COMMIT_DAG", "0", 1);
    assert(gfx11_device_commit_dag_enabled(true) == false);
    setenv("STRATA_GFX11_DEVICE_COMMIT_DAG", "1", 1);
    assert(gfx11_device_commit_dag_enabled(false) == true);
    return 0;
}
"""
            with tempfile.TemporaryDirectory() as td:
                src_file = Path(td) / "probe.cpp"
                bin_file = Path(td) / "probe"
                src_file.write_text(cpp_probe, encoding="utf-8")
                comp = subprocess.run(
                    [gxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{ROOT / 'engine/include'}",
                     str(src_file), "-o", str(bin_file)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(comp.returncode, 0, f"g++ compile failed:\n{comp.stderr}")
                run = subprocess.run([str(bin_file)], capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, f"C++ probe failed:\n{run.stderr}")

    def test_b_fused_kernel_and_dag_wiring_no_cross_wg_barrier(self) -> None:
        vkh = (ROOT / "engine/src/kernels/cuda/verify_kernels_head.cuh").read_text(encoding="utf-8")
        vc = (ROOT / "engine/src/core/verify_capture.inl").read_text(encoding="utf-8")
        vr = (ROOT / "engine/src/core/verify_runtime.inl").read_text(encoding="utf-8")

        # Fused Wave32 single-workgroup kernel present and launched as <<<1, 32>>>
        self.assertIn("verify_commit_seed_mailbox_kernel(", vkh)
        self.assertIn("verify_commit_seed_mailbox_kernel<<<1, 32", vkh)
        self.assertIn("__shared__ __align__(16) int32_t s_tok[kVerifyMailboxMaxTokens];", vkh)

        # Extract kernel body and verify zero cross-workgroup global barrier primitives
        m = re.search(
            r"verify_commit_seed_mailbox_kernel\s*\([^)]*\)\s*\{(?P<body>.*?)\n\}",
            vkh,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(m, "Could not locate verify_commit_seed_mailbox_kernel body")
        body = m.group("body")
        for forbidden in ("cooperative_groups", "this_grid", "grid.sync", "cg::sync", "atomicAdd"):
            self.assertNotIn(forbidden, body, f"Forbidden cross-WG barrier/atomic primitive: {forbidden}")

        # __threadfence_system() must only appear inside `if (host_visible_commit)`
        fence_matches = list(re.finditer(r"__threadfence_system\s*\(\s*\)", body))
        self.assertEqual(len(fence_matches), 1, "Expected exactly one guarded __threadfence_system()")
        guard_m = re.search(r"if\s*\(\s*host_visible_commit\s*\)\s*\{[^}]*__threadfence_system\s*\(\s*\)", body, flags=re.DOTALL)
        self.assertIsNotNone(guard_m, "__threadfence_system() must be guarded by if (host_visible_commit)")

        # HIP Graph DAG capture & runtime wiring + buffer-lifetime aliasing + safe non-graph fallback
        self.assertIn("verify_commit_dag::device_commit_dag_active", vc)
        self.assertIn("verify_commit_dag::ensure_slot", vc)
        self.assertIn("alias_matches", vc)
        self.assertIn("verify_commit_seed_mailbox(", vc)
        self.assertIn("graph_capture_disabled()", vc)

        self.assertIn("verify_commit_dag::device_commit_dag_active", vr)
        self.assertIn("verify_commit_dag::graph_capture_disabled()", vr)
        self.assertIn("verify_commit_seed_mailbox(", vr)
        self.assertIn("/*host_visible_commit=*/true", vr)

    def test_c_zero_static_const_getenv_or_atoi_getenv(self) -> None:
        pat_static_const_getenv = re.compile(
            r"\bstatic\s+const\b[^;]*\bstd::getenv\b",
            flags=re.DOTALL,
        )
        pat_atoi = re.compile(r"\b(?:std::)?atoi\s*\(")

        for path in OWNED_CPP_FILES:
            cleaned = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(
                pat_static_const_getenv.search(cleaned),
                f"Found forbidden `static const ... std::getenv` in {path.relative_to(ROOT)}",
            )
            self.assertIsNone(
                pat_atoi.search(cleaned),
                f"Found forbidden `atoi(...)` in {path.relative_to(ROOT)}; use std::strtol",
            )

    def test_d_balanced_preprocessor_conditionals(self) -> None:
        open_re = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef)\b")
        close_re = re.compile(r"^\s*#\s*endif\b")
        for path in OWNED_CPP_FILES:
            depth = 0
            for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if open_re.match(line):
                    depth += 1
                elif close_re.match(line):
                    depth -= 1
                    self.assertGreaterEqual(
                        depth,
                        0,
                        f"Unmatched #endif at {path.relative_to(ROOT)}:{idx}",
                    )
            self.assertEqual(
                depth,
                0,
                f"Unbalanced #if/#endif (remaining depth={depth}) in {path.relative_to(ROOT)}",
            )

    def test_e_audit_shared_align_zero_findings(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/audit_shared_align.py"),
                str(ROOT / "engine/src/kernels/cuda/verify_kernels.cu"),
                str(ROOT / "engine/src/kernels/cuda/verify_kernels_head.cuh"),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, f"audit_shared_align failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("P0=0 P1=0 P2=0", proc.stdout)


if __name__ == "__main__":
    unittest.main()
