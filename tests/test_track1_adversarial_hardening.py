#!/usr/bin/env python3
"""Unit tests for Track 1 adversarial review hardening patcher."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

# Ensure tools/ is importable regardless of working directory.
REPO_PACK_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_PACK_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import apply_track1_adversarial_hardening as patcher


SYNTHETIC_MIX_MAD1_CU = """\
#include <hip/hip_runtime.h>
#include <cstdint>

void launch_mix_bf16_gemm(int M, int N, int K, hipStream_t stream) {
    if (N == 4) {
        mix_bf16_gemm_n4_kernel<<<grid, block, 0, stream>>>(M, K);
        return;
    }
    mix_bf16_gemm_exact_kernel<<<grid, block, 0, stream>>>(M, N, K);
}
"""

SYNTHETIC_MIX_MAIN_CPP = """\
#include <iostream>
#include <string>

int resolve_prefill_chunk(size_t headroom_bytes) {
    // --prefill-chunk auto lower bound
    int prefill_chunk = 128;
    return prefill_chunk;
}
"""

SYNTHETIC_CMAKE = """\
cmake_minimum_required(VERSION 3.24)
project(strata_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
add_link_options(-Wl,--disable-new-dtags)
"""

SYNTHETIC_MAKEFILE = """\
CXX := g++
CXXFLAGS := -O3 -std=c++20
LDFLAGS := -L/opt/rocm/lib

all:
\t$(CXX) $(CXXFLAGS) main.cpp $(LDFLAGS) -o strata
"""

SYNTHETIC_LEDGER_MD = """\
# KV Cache Verification Ledger

| Context | Pos | Status | Notes |
| --- | --- | --- | --- |
| 512K | pos=15 | filled | smoke allocation check |
| 1M | pos=15 | ok | initial alloc test |
| 512K | pos=524288 | filled | full context prefill |
| 1M | pos=1048576 | filled | full 1M decode |
| 32K | pos=15 | filled | small context |
"""


class TestTrack1AdversarialHardening(unittest.TestCase):
    def _create_synthetic_repo(self, root: Path) -> dict[str, Path]:
        cu_path = root / "engine" / "src" / "kernels" / "cuda" / "mix_mad1_gfx1101.cu"
        cu_path.parent.mkdir(parents=True, exist_ok=True)
        cu_path.write_text(SYNTHETIC_MIX_MAD1_CU, encoding="utf-8")

        cpp_path = root / "engine" / "src" / "mix" / "mix_main.cpp"
        cpp_path.parent.mkdir(parents=True, exist_ok=True)
        cpp_path.write_text(SYNTHETIC_MIX_MAIN_CPP, encoding="utf-8")

        cmake_path = root / "CMakeLists.txt"
        cmake_path.write_text(SYNTHETIC_CMAKE, encoding="utf-8")

        ledger_path = root / "docs" / "kv_snapshot_ledger.md"
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(SYNTHETIC_LEDGER_MD, encoding="utf-8")

        return {
            "cu": cu_path,
            "cpp": cpp_path,
            "cmake": cmake_path,
            "ledger": ledger_path,
        }

    # --- (a) mix_bf16_gemm_n4_kernel opt-in guard & exact default-OFF ---

    def test_n4_opt_in_default_off_for_exact_baseline(self) -> None:
        self.assertFalse(patcher.is_n4_kernel_opt_in({}))
        self.assertFalse(patcher.is_n4_kernel_opt_in({"STRATA_MIX_DPP_REDUCE": "0"}))
        self.assertFalse(patcher.is_n4_kernel_opt_in({"STRATA_MIX_PF_FUSE": "0"}))
        self.assertFalse(patcher.is_n4_kernel_opt_in({"STRATA_MIX_DPP_REDUCE": "true"}))
        self.assertTrue(patcher.is_n4_kernel_opt_in({"STRATA_MIX_DPP_REDUCE": "1"}))
        self.assertTrue(patcher.is_n4_kernel_opt_in({"STRATA_MIX_PF_FUSE": "1"}))
        self.assertTrue(
            patcher.is_n4_kernel_opt_in(
                {"STRATA_MIX_DPP_REDUCE": "1", "STRATA_MIX_PF_FUSE": "1"}
            )
        )

    def test_patch_mix_mad1_n4_guard_and_idempotency(self) -> None:
        patched, changed, _ = patcher.patch_mix_mad1_n4_guard(SYNTHETIC_MIX_MAD1_CU)
        self.assertTrue(changed)
        self.assertIn("STRATA_MIX_DPP_REDUCE", patched)
        self.assertIn("STRATA_MIX_PF_FUSE", patched)
        self.assertIn("if (N == 4 && strata_mix_n4_opt_in_enabled())", patched)
        self.assertIn("0.000000", patched)
        self.assertTrue(patcher.is_n4_guard_applied(patched))

        # Applying twice must be a strict no-op.
        patched_again, changed_again, _ = patcher.patch_mix_mad1_n4_guard(patched)
        self.assertFalse(changed_again)
        self.assertEqual(patched, patched_again)

    def test_patch_mix_mad1_missing_anchor_is_safe(self) -> None:
        unrelated = "void foo() { return; }\n"
        out, changed, details = patcher.patch_mix_mad1_n4_guard(unrelated)
        self.assertFalse(changed)
        self.assertEqual(out, unrelated)
        self.assertIn("anchor missing", details)

    # --- (b) Avalon --prefill-chunk auto lower-bound OOM guard ---

    def test_choose_safe_prefill_chunk_standard_and_64_32_fallbacks(self) -> None:
        # Linear workspace model: 1 MiB per token
        ws_fn = lambda c: c * 1024 * 1024

        # Plenty of headroom -> picks 512 with no warning
        dec_512 = patcher.choose_safe_prefill_chunk(600 * 1024 * 1024, ws_fn)
        self.assertEqual(dec_512.chunk_size, 512)
        self.assertIsNone(dec_512.warning)

        # Exactly ws(128) -> picks 128 with no warning
        dec_128 = patcher.choose_safe_prefill_chunk(128 * 1024 * 1024, ws_fn)
        self.assertEqual(dec_128.chunk_size, 128)
        self.assertIsNone(dec_128.warning)

        # Below ws(128), >= ws(64) -> fallback to 64 + explicit warning
        dec_64 = patcher.choose_safe_prefill_chunk(80 * 1024 * 1024, ws_fn)
        self.assertEqual(dec_64.chunk_size, 64)
        self.assertIsNotNone(dec_64.warning)
        assert dec_64.warning is not None
        self.assertIn("64", dec_64.warning)
        self.assertIn("WARNING", dec_64.warning)

        # Below ws(64), >= ws(32) -> fallback to 32 + explicit warning
        dec_32 = patcher.choose_safe_prefill_chunk(40 * 1024 * 1024, ws_fn)
        self.assertEqual(dec_32.chunk_size, 32)
        self.assertIsNotNone(dec_32.warning)
        assert dec_32.warning is not None
        self.assertIn("32", dec_32.warning)
        self.assertIn("WARNING", dec_32.warning)

        # Below ws(32) -> clamps to 32 + explicit OOM risk warning
        dec_oom = patcher.choose_safe_prefill_chunk(10 * 1024 * 1024, ws_fn)
        self.assertEqual(dec_oom.chunk_size, 32)
        self.assertIsNotNone(dec_oom.warning)
        assert dec_oom.warning is not None
        self.assertIn("OOM", dec_oom.warning)

    def test_patch_mix_main_avalon_guard_and_idempotency(self) -> None:
        patched, changed, _ = patcher.patch_mix_main_avalon_guard(SYNTHETIC_MIX_MAIN_CPP)
        self.assertTrue(changed)
        self.assertIn("strata_choose_safe_prefill_chunk", patched)
        self.assertIn("prefill_chunk=64", patched)
        self.assertIn("prefill_chunk=32", patched)
        self.assertTrue(patcher.is_avalon_oom_guard_applied(patched))

        patched_again, changed_again, _ = patcher.patch_mix_main_avalon_guard(patched)
        self.assertFalse(changed_again)
        self.assertEqual(patched, patched_again)

    # --- (c) Build flags verifier/injector ---

    def test_build_flags_cmake_and_makefile_injection(self) -> None:
        pre = patcher.verify_build_flags(SYNTHETIC_CMAKE)
        self.assertFalse(pre["ok"])
        self.assertTrue(pre["has_disable_new_dtags"])

        patched_cmake, changed, _ = patcher.patch_build_flags_text(
            SYNTHETIC_CMAKE, "CMakeLists.txt"
        )
        self.assertTrue(changed)
        post = patcher.verify_build_flags(patched_cmake)
        self.assertTrue(post["ok"])
        self.assertIn("-march=znver5", patched_cmake)
        self.assertIn("-Wl,--enable-new-dtags", patched_cmake)
        self.assertNotIn("--disable-new-dtags", patched_cmake)

        # Idempotency on CMakeLists.txt
        again, changed_again, _ = patcher.patch_build_flags_text(
            patched_cmake, "CMakeLists.txt"
        )
        self.assertFalse(changed_again)
        self.assertEqual(patched_cmake, again)

        # Makefile support
        patched_mk, changed_mk, _ = patcher.patch_build_flags_text(
            SYNTHETIC_MAKEFILE, "Makefile"
        )
        self.assertTrue(changed_mk)
        self.assertTrue(patcher.verify_build_flags(patched_mk)["ok"])
        again_mk, changed_mk_again, _ = patcher.patch_build_flags_text(
            patched_mk, "Makefile"
        )
        self.assertFalse(changed_mk_again)
        self.assertEqual(patched_mk, again_mk)

    # --- (d) Ledger / snapshot empty KV alloc row labeler ---

    def test_tag_empty_kv_alloc_rows_and_idempotency(self) -> None:
        tagged = patcher.tag_empty_kv_alloc_rows(SYNTHETIC_LEDGER_MD)
        lines = tagged.splitlines()

        row_512k_pos15 = next(l for l in lines if "| 512K | pos=15 |" in l)
        self.assertIn("alloc/smoke (pos=15)", row_512k_pos15)
        self.assertNotIn("filled", row_512k_pos15.lower())

        row_1m_pos15 = next(l for l in lines if "| 1M | pos=15 |" in l)
        self.assertIn("alloc/smoke (pos=15)", row_1m_pos15)

        # Truly filled rows and small contexts must remain untouched.
        row_512k_full = next(l for l in lines if "| 512K | pos=524288 |" in l)
        self.assertIn("| filled |", row_512k_full)
        self.assertNotIn("alloc/smoke (pos=15)", row_512k_full)

        row_1m_full = next(l for l in lines if "| 1M | pos=1048576 |" in l)
        self.assertIn("| filled |", row_1m_full)
        self.assertNotIn("alloc/smoke (pos=15)", row_1m_full)

        row_32k_pos15 = next(l for l in lines if "| 32K | pos=15 |" in l)
        self.assertIn("| filled |", row_32k_pos15)
        self.assertNotIn("alloc/smoke (pos=15)", row_32k_pos15)

        # Idempotency
        self.assertEqual(tagged, patcher.tag_empty_kv_alloc_rows(tagged))

    # --- End-to-end CLI: --dry-run, --verify-only, apply, idempotency, --json ---

    def test_cli_dry_run_verify_only_apply_and_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = self._create_synthetic_repo(root)

            # 1. --verify-only before apply -> exit 1, all needs_patch
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = patcher.main(["--repo-root", str(root), "--verify-only", "--json"])
            self.assertEqual(rc, 1)
            report = json.loads(buf.getvalue())
            self.assertFalse(report["ok"])
            self.assertEqual(report["mode"], "verify_only")
            self.assertTrue(all(r["status"] == "needs_patch" for r in report["results"]))

            # 2. --dry-run -> exit 0, files untouched
            before_snapshots = {k: p.read_text(encoding="utf-8") for k, p in files.items()}
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = patcher.main(["--repo-root", str(root), "--dry-run", "--json"])
            self.assertEqual(rc, 0)
            dry_report = json.loads(buf.getvalue())
            self.assertTrue(dry_report["ok"])
            self.assertEqual(dry_report["mode"], "dry_run")
            self.assertTrue(all(r["status"] == "would_patch" for r in dry_report["results"]))
            for k, p in files.items():
                self.assertEqual(p.read_text(encoding="utf-8"), before_snapshots[k])

            # 3. Apply -> exit 0, all patched
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = patcher.main(["--repo-root", str(root), "--json"])
            self.assertEqual(rc, 0)
            apply_report = json.loads(buf.getvalue())
            self.assertTrue(apply_report["ok"])
            self.assertEqual(apply_report["mode"], "apply")
            self.assertTrue(all(r["status"] == "patched" for r in apply_report["results"]))

            after_first_apply = {k: p.read_text(encoding="utf-8") for k, p in files.items()}

            # 4. Re-apply (idempotency) -> exit 0, all already_patched, zero file changes
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = patcher.main(["--repo-root", str(root), "--json"])
            self.assertEqual(rc, 0)
            second_report = json.loads(buf.getvalue())
            self.assertTrue(second_report["ok"])
            self.assertTrue(
                all(
                    r["status"] == "already_patched" and r["changed"] is False
                    for r in second_report["results"]
                )
            )
            for k, p in files.items():
                self.assertEqual(p.read_text(encoding="utf-8"), after_first_apply[k])

            # 5. --verify-only after apply -> exit 0, all already_patched
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = patcher.main(["--repo-root", str(root), "--verify-only", "--json"])
            self.assertEqual(rc, 0)
            verify_report = json.loads(buf.getvalue())
            self.assertTrue(verify_report["ok"])
            self.assertTrue(
                all(r["status"] == "already_patched" for r in verify_report["results"])
            )


if __name__ == "__main__":
    unittest.main()
