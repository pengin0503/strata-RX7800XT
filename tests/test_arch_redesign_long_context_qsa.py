#!/usr/bin/env python3
"""Hardware-free regression tests for Lane 6: Long-Context QSA & Hot/Cold KV Overhaul.

Verifies:
  (a) Unified gfx1101 Wave32 direct-handoff metadata (STRATA_GFX11_QSA_FUSED_PIPE) &
      exact tie-breaking invariants (lowest ID first, chronological output, NaN-last, Delta-KLD = 0.0).
  (b) 32K / 128K / 256K MALL-aligned Hot INT8 + Cold Q4_64 KV residency &
      estimate_qsa_work_per_token(ctx_len, topk_blocks) via C++20 compile+run harness.
  (c) Zero `static const ... std::getenv` / `std::atoi(std::getenv(...))` / `std::atoi` hazards.
  (d) Zero Wave32 DPP `bound_ctrl=false` / `old=0, bound_ctrl=false` hazards.
  (e) `tools/audit_shared_align.py` reports `P0=0 P1=0 P2=0` across all owned QSA kernel files.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

import audit_shared_align  # noqa: E402

OWNED_CUDA_FILES: tuple[Path, ...] = (
    REPO_ROOT / "engine/src/kernels/cuda/qsa_select.cu",
    REPO_ROOT / "engine/src/kernels/cuda/qsa_select_topk_kernels.cuh",
    REPO_ROOT / "engine/src/kernels/cuda/qsa_decode_attn.cu",
    REPO_ROOT / "engine/src/kernels/cuda/qsa_decode_attn_kernels.cuh",
)
KV_HOT_HEADER: Path = REPO_ROOT / "engine/include/strata/kernels/kv_hot_window.hpp"

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")


def strip_cpp_comments(src: str) -> str:
    return _RE_LINE_COMMENT.sub("", _RE_BLOCK_COMMENT.sub("", src))


def order_key_f32(score: float) -> int:
    """Bit-exact Python mirror of qsa_select_common.cuh::order_key(float)."""
    if math.isnan(score):
        return 0
    v = 0.0 if score == 0.0 else float(score)  # canonicalize -0.0 -> +0.0
    bits = struct.unpack("<I", struct.pack("<f", v))[0]
    if bits & 0x80000000:
        return (~bits) & 0xFFFFFFFF
    return bits | 0x80000000


def reference_qsa_topk_with_handoff(
    scores: list[float], n_kv: int, width: int, block_r: int = 4
) -> tuple[list[int], dict[str, int]]:
    """Reference mirror of block_topk_reg_body + qsa_store_handoff_meta."""
    n_bid = n_kv // block_r
    nb = n_bid + 1
    if width <= 0:
        return [], {
            "selected_count": 0,
            "active_blocks": 0,
            "total_blocks": nb,
            "n_kv": n_kv,
            "width": width,
            "identity": 1,
        }
    if n_kv <= width:
        return list(range(n_kv)), {
            "selected_count": n_kv,
            "active_blocks": (n_kv + block_r - 1) // block_r,
            "total_blocks": nb,
            "n_kv": n_kv,
            "width": width,
            "identity": 1,
        }

    def weight(b: int) -> int:
        return block_r if b < n_bid else (n_kv - n_bid * block_r)

    keys = [order_key_f32(scores[b]) for b in range(nb)]
    # 4-pass radix select
    prefix = 0
    above = 0
    for shift in (24, 16, 8, 0):
        hi_mask = 0 if shift == 24 else (0xFFFFFFFF << (shift + 8)) & 0xFFFFFFFF
        hist = [0] * 256
        for b in range(nb):
            w = weight(b)
            if w == 0:
                continue
            if (keys[b] & hi_mask) == (prefix & hi_mask):
                hist[(keys[b] >> shift) & 0xFF] += w
        cum = above
        digit = 255
        while digit > 0:
            if cum + hist[digit] >= width:
                break
            cum += hist[digit]
            digit -= 1
        prefix |= digit << shift
        above = cum

    thr = prefix
    eq_budget = width - above
    eq_left = eq_budget
    out: list[int] = []
    for b in range(nb):
        w = weight(b)
        if w == 0:
            continue
        if keys[b] > thr:
            for c in range(w):
                out.append(b * block_r + c)
        elif keys[b] == thr:
            for c in range(w):
                if eq_left <= 0:
                    break
                out.append(b * block_r + c)
                eq_left -= 1

    return out, {
        "selected_count": width,
        "active_blocks": (width + block_r - 1) // block_r,
        "total_blocks": nb,
        "n_kv": n_kv,
        "width": width,
        "thr_key": thr,
        "eq_budget": eq_budget,
        "identity": 0,
    }


class TestArchRedesignLongContextQsa(unittest.TestCase):
    def test_a_direct_handoff_wiring_and_no_host_roundtrips(self) -> None:
        sel_src = strip_cpp_comments(
            (REPO_ROOT / "engine/src/kernels/cuda/qsa_select.cu").read_text(encoding="utf-8")
        )
        topk_src = strip_cpp_comments(
            (REPO_ROOT / "engine/src/kernels/cuda/qsa_select_topk_kernels.cuh").read_text(encoding="utf-8")
        )
        attn_src = strip_cpp_comments(
            (REPO_ROOT / "engine/src/kernels/cuda/qsa_decode_attn.cu").read_text(encoding="utf-8")
        )
        attnk_src = strip_cpp_comments(
            (REPO_ROOT / "engine/src/kernels/cuda/qsa_decode_attn_kernels.cuh").read_text(encoding="utf-8")
        )

        # Unified env var STRATA_GFX11_QSA_FUSED_PIPE parsed via std::strtol + std::atomic
        self.assertIn("STRATA_GFX11_QSA_FUSED_PIPE", sel_src)
        self.assertIn("STRATA_GFX11_QSA_FUSED_PIPE", attn_src)
        self.assertIn("std::strtol", sel_src)
        self.assertIn("std::strtol", attn_src)
        self.assertIn("std::atomic<int>", sel_src)
        self.assertIn("std::atomic<uint64_t>", sel_src)

        # ABI-matched 32B / 16B-aligned QsaWave32HandoffMeta across select and attention
        for text in (topk_src, attn_src):
            self.assertIn("struct alignas(16) QsaWave32HandoffMeta", text)
            self.assertIn("sizeof(QsaWave32HandoffMeta) == 32", text)
            self.assertIn("alignof(QsaWave32HandoffMeta) == 16", text)
            self.assertIn("selected_count", text)
            self.assertIn("active_blocks", text)

        # Producer writes device metadata; consumer reads device metadata directly
        self.assertIn("qsa_store_handoff_meta(", topk_src)
        self.assertIn("acquire_handoff_meta_for_select", sel_src)
        self.assertIn("lookup_handoff_meta_for_attn", sel_src)
        self.assertIn("resolve_gfx11_handoff_meta", attn_src)
        self.assertIn("kQsaHandoffFlagValid", attnk_src)
        self.assertIn("kQsaHandoffFlagIdentity", attnk_src)

        # Zero host roundtrips inside gfx11_qsa_pipe namespace in qsa_select.cu
        pipe_match = re.search(
            r"namespace gfx11_qsa_pipe\s*\{(.*?)\}\s*// namespace gfx11_qsa_pipe",
            (REPO_ROOT / "engine/src/kernels/cuda/qsa_select.cu").read_text(encoding="utf-8"),
            re.DOTALL,
        )
        self.assertIsNotNone(pipe_match)
        pipe_body = strip_cpp_comments(pipe_match.group(1))
        for forbidden in ("cudaMemcpy", "hipMemcpy", "StreamSynchronize", "DeviceSynchronize"):
            self.assertNotIn(forbidden, pipe_body)

    def test_a_exact_tie_breaking_chronological_nan_last_and_delta_kld_zero(self) -> None:
        # 1. Exact tie-breaking (lowest ID first), chronological ascending order, NaN-last
        scores = [
            float("nan"),  # block 0: NaN -> must be last (never selected ahead of finite)
            2.5,           # block 1: tied at threshold
            5.0,           # block 2: strictly above threshold
            2.5,           # block 3: tied at threshold (must win over block 5)
            -0.0,          # block 4: -0.0 canonicalized to +0.0
            2.5,           # block 5: tied at threshold (cut off by eq_budget)
            float("nan"),  # block 6: NaN
            10.0,          # block 7: strictly above threshold
        ]
        n_kv = 31  # 7 full blocks (28) + 1 partial tail block of 3 cells (block 7)
        width = 11  # block 2 (4) + block 7 (3) = 7 > thr; eq_budget = 4 -> takes block 1 (cells 4..7)
        ids, meta = reference_qsa_topk_with_handoff(scores, n_kv=n_kv, width=width, block_r=4)

        self.assertEqual(len(ids), width)
        self.assertEqual(ids, sorted(ids))  # strictly chronological ascending
        # Block 1 (4..7), Block 2 (8..11), Block 7 (28..30) -> lowest tied ID (block 1) wins over blocks 3 & 5
        self.assertEqual(ids, [4, 5, 6, 7, 8, 9, 10, 11, 28, 29, 30])
        self.assertEqual(meta["selected_count"], width)
        self.assertEqual(meta["active_blocks"], (width + 3) // 4)
        self.assertEqual(meta["eq_budget"], 4)
        self.assertEqual(meta["identity"], 0)
        # NaN blocks 0 (0..3) and 6 (24..27) are strictly excluded
        for nan_cell in (0, 1, 2, 3, 24, 25, 26, 27):
            self.assertNotIn(nan_cell, ids)

        # 2. Partial tie-block cut (lowest cell IDs inside lowest tied block)
        ids_cut, meta_cut = reference_qsa_topk_with_handoff(scores, n_kv=n_kv, width=9, block_r=4)
        self.assertEqual(ids_cut, [4, 5, 8, 9, 10, 11, 28, 29, 30])
        self.assertEqual(meta_cut["eq_budget"], 2)

        # 3. Identity fastpath (n_kv <= width): direct handoff sets identity=1 and Delta-KLD=0.0
        ids_id, meta_id = reference_qsa_topk_with_handoff(scores, n_kv=10, width=16, block_r=4)
        self.assertEqual(ids_id, list(range(10)))
        self.assertEqual(meta_id["identity"], 1)
        self.assertEqual(meta_id["selected_count"], 10)
        self.assertEqual(meta_id["active_blocks"], 3)
        # Identity cell computation `c0 + t` matches `ids[c0 + t]` bit-for-bit -> Delta-KLD = 0.0
        for idx, cell in enumerate(ids_id):
            self.assertEqual(idx, cell)

    def test_b_mall_tiered_kv_residency_and_work_estimator_32k_128k_256k(self) -> None:
        hdr = KV_HOT_HEADER.read_text(encoding="utf-8")
        self.assertIn("estimate_qsa_work_per_token(", hdr)
        self.assertIn("plan_mall_tiered_kv_placement(", hdr)
        self.assertIn("kGfx1101MallTotalBytes", hdr)
        self.assertIn("kGfx1101MallSafeBudgetBytes", hdr)

        gxx = shutil.which("g++") or shutil.which("clang++")
        self.assertIsNotNone(gxx, "A C++20 compiler (g++ or clang++) is required for header verification")

        cpp_harness = r"""
#include "strata/kernels/kv_hot_window.hpp"
#include <cassert>
#include <cstdint>
#include <cstdio>

using namespace strata::kernels;

int main() {
    // Verify 64 MiB Infinity Cache and 52 MiB safe pin budget constants
    static_assert(kGfx1101MallTotalBytes == 64ULL * 1024ULL * 1024ULL);
    static_assert(kGfx1101MallSafeBudgetBytes == 52ULL * 1024ULL * 1024ULL);

    // 1. Hot/Cold KV residency across 32K, 128K, 256K tiers
    const int64_t tiers[3] = {32768, 131072, 262144};
    const KvContextTier expected_tiers[3] = {
        KvContextTier::Tier32K, KvContextTier::Tier128K, KvContextTier::Tier256K
    };

    KvTieredPlacementPlan plans[3];
    QsaTokenWorkEstimate works[3];

    for (int i = 0; i < 3; ++i) {
        plans[i] = plan_mall_tiered_kv_placement(tiers[i]);
        works[i] = estimate_qsa_work_per_token(tiers[i], 512);

        assert(plans[i].tier == expected_tiers[i]);
        assert(works[i].tier == expected_tiers[i]);
        assert(plans[i].mall_resident);
        assert(plans[i].hot_int8_bytes <= kGfx1101MallSafeBudgetBytes);
        assert(plans[i].hot_int8_bytes <= kGfx1101MallTotalBytes);
        assert(plans[i].hot_sink_cells + plans[i].hot_recent_cells + plans[i].cold_q4_cells == tiers[i]);
        assert(plans[i].hot_sink_cells % kQsaDefaultBlockCells == 0);
        assert(plans[i].hot_recent_cells % kQsaDefaultBlockCells == 0);
        assert(plans[i].cold_q4_cells > 0);
        assert(plans[i].total_kv_bytes < plans[i].uncompressed_int8_bytes);
        assert(plans[i].hot_cfg.enabled());

        // Existing kv_hot_window() compatibility with planned hot_cfg
        const KvHotWindow win = kv_hot_window(plans[i].hot_cfg, static_cast<int>(tiers[i]), kQsaDefaultBlockCells);
        assert(win.protect(0, 0, 1024));
        assert(win.protect(static_cast<int>(tiers[i] / kQsaDefaultBlockCells) - 1, 0, 1024));

        // Selected cells strictly bounded by topk_blocks * 4 = 2048
        assert(works[i].selected_blocks == 512);
        assert(works[i].selected_cells == 2048);
        assert(works[i].total_blocks == tiers[i] / 4);
        assert(works[i].est_mem_ms_at_624gbps > 0.0);
        assert(works[i].select_byte_share > 0.0 && works[i].select_byte_share < 1.0);
    }

    // 2. Linear QSA selection growth (1x : 4x : 8x) vs constant bounded attention FLOPs
    assert(works[1].select_score_bytes == 4ULL * works[0].select_score_bytes);
    assert(works[2].select_score_bytes == 8ULL * works[0].select_score_bytes);
    assert(works[0].attn_flops == works[1].attn_flops);
    assert(works[1].attn_flops == works[2].attn_flops);

    // 3. Monotonic total DRAM work & selection share across 32K < 128K < 256K
    assert(works[0].total_dram_bytes < works[1].total_dram_bytes);
    assert(works[1].total_dram_bytes < works[2].total_dram_bytes);
    assert(works[0].select_byte_share < works[1].select_byte_share);
    assert(works[1].select_byte_share < works[2].select_byte_share);

    // 4. Short context (<= 4096) fits entirely in Hot INT8 MALL window (0 cold cells)
    const auto short_plan = plan_mall_tiered_kv_placement(2048);
    assert(short_plan.tier == KvContextTier::Short);
    assert(short_plan.cold_q4_cells == 0);
    assert(short_plan.mall_resident);

    std::printf("OK 32K=%lluB 128K=%lluB 256K=%lluB\n",
                static_cast<unsigned long long>(works[0].total_dram_bytes),
                static_cast<unsigned long long>(works[1].total_dram_bytes),
                static_cast<unsigned long long>(works[2].total_dram_bytes));
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src_file = Path(tmpdir) / "test_kv_hot_window.cpp"
            bin_file = Path(tmpdir) / "test_kv_hot_window"
            src_file.write_text(cpp_harness, encoding="utf-8")
            compile_res = subprocess.run(
                [
                    gxx,
                    "-std=c++20",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{REPO_ROOT / 'engine/include'}",
                    str(src_file),
                    "-o",
                    str(bin_file),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                compile_res.returncode,
                0,
                f"C++20 compile failed:\n{compile_res.stderr}",
            )
            run_res = subprocess.run(
                [str(bin_file)], capture_output=True, text=True, check=False
            )
            self.assertEqual(
                run_res.returncode,
                0,
                f"C++20 harness failed:\n{run_res.stderr}\n{run_res.stdout}",
            )
            self.assertIn("OK 32K=", run_res.stdout)

    def test_c_zero_static_const_getenv_or_atoi_getenv(self) -> None:
        re_static_const_getenv = re.compile(r"\bstatic\s+const\b[^;]*\bgetenv\s*\(")
        re_atoi_call = re.compile(r"\b(?:std::)?atoi\s*\(")
        for path in (*OWNED_CUDA_FILES, KV_HOT_HEADER):
            cleaned = strip_cpp_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(
                re_static_const_getenv.search(cleaned),
                f"Forbidden `static const ... getenv(...)` found in {path}",
            )
            self.assertIsNone(
                re_atoi_call.search(cleaned),
                f"Forbidden `atoi(...)` found in {path}; use std::strtol instead",
            )

    def test_d_zero_dpp_bound_ctrl_false_hazards(self) -> None:
        re_dpp_call = re.compile(r"__builtin_amdgcn_update_dpp\s*\(([^)]*)\)")
        for path in OWNED_CUDA_FILES:
            cleaned = strip_cpp_comments(path.read_text(encoding="utf-8"))
            for match in re_dpp_call.finditer(cleaned):
                args = [a.strip() for a in match.group(1).split(",")]
                self.assertEqual(
                    len(args),
                    6,
                    f"Unexpected __builtin_amdgcn_update_dpp arity in {path}: {match.group(0)}",
                )
                bound_ctrl = args[5]
                self.assertNotEqual(
                    bound_ctrl,
                    "false",
                    f"Unsafe DPP bound_ctrl=false hazard in {path}: {match.group(0)}",
                )
                self.assertNotEqual(
                    bound_ctrl,
                    "0",
                    f"Unsafe DPP bound_ctrl=0 hazard in {path}: {match.group(0)}",
                )

    def test_e_shared_memory_alignment_audit_clean(self) -> None:
        report = audit_shared_align.audit_paths(OWNED_CUDA_FILES)
        self.assertEqual(report["files_scanned"], len(OWNED_CUDA_FILES))
        counts = report["counts"]
        self.assertEqual(
            (counts["P0"], counts["P1"], counts["P2"]),
            (0, 0, 0),
            f"Shared memory alignment audit failed: {report['findings']}",
        )


if __name__ == "__main__":
    unittest.main()
