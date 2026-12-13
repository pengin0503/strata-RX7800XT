# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pytest harness compiling & running C++17 ASan/UBSan tests for XeStrata Dynamic Vision Loan Core
ported into strata_repo and adapted for AMD Radeon RX 7800 XT (16 GiB VRAM, gfx1101)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIR = REPO_ROOT / "engine" / "include"

CPP_TEST_SOURCE = r"""
#include "strata/core/vision_loan.hpp"
#include "strata/core/vision_preprocess.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_checks = 0;

bool expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "xestrata_vision_loan_test FAIL: %s\n", msg);
        return false;
    }
    return true;
}

bool test_lend_floor() {
    using strata::core::image_lend_floor;
    using strata::core::image_lend_floor_rows;
    using strata::core::verify_zero_ssd_loan_range;

    // Ported from XeStrata vision_loan_test.cpp:
    // Empty in_ram means every expert is RAM-backed -> floor 0.
    std::vector<int32_t> slots = {0, 1, 2, 5, 8, -1};
    std::vector<uint8_t> empty_ram;
    if (!expect(image_lend_floor(slots, empty_ram, 16) == 0, "empty in_ram floor == 0")) return false;

    // All RAM-backed -> floor 0.
    std::vector<uint8_t> all_ram(slots.size(), 1);
    if (!expect(image_lend_floor(slots, all_ram, 16) == 0, "all ram-backed floor == 0")) return false;

    // Mixed: experts at slots 2 and 5 lack RAM copies -> floor == 6.
    std::vector<uint8_t> mixed = {1, 1, 0, 0, 1, 0};
    if (!expect(image_lend_floor(slots, mixed, 16) == 6, "mixed floor == highest non-ram + 1")) return false;
    if (!expect(verify_zero_ssd_loan_range(slots, mixed, 16, 6), "slot 6 satisfies 0-SSD")) return false;
    if (!expect(!verify_zero_ssd_loan_range(slots, mixed, 16, 5), "slot 5 violates 0-SSD")) return false;

    // Unbacked expert at highest live slot (15) -> floor == live (16, refuses lending).
    std::vector<int32_t> full_slots = {15};
    std::vector<uint8_t> none_ram = {0};
    if (!expect(image_lend_floor(full_slots, none_ram, 16) == 16, "top unbacked slot refuses lending")) return false;
    if (!expect(!verify_zero_ssd_loan_range(full_slots, none_ram, 16, 15), "top unbacked fails 0-SSD check"))
        return false;

    // Layer-split row range: ignore rows outside [row0, row1).
    if (!expect(image_lend_floor_rows(slots, mixed, 16, 0, 3) == 3, "row range [0, 3) stops at slot 2 + 1"))
        return false;
    if (!expect(image_lend_floor_rows(slots, mixed, 16, 4, 6) == 0, "row range [4, 6) all ram-backed or uncached"))
        return false;
    return true;
}

bool test_pack_and_plan() {
    using strata::core::ArenaBlockPlacement;
    using strata::core::pack_arena_blocks;
    using strata::core::plan_vision_loan_slots;

    // Ported from XeStrata vision_loan_test.cpp:
    // Multi-span packing with 256-byte alignment across split pieces.
    std::vector<std::pair<uint8_t*, uint64_t>> spans = {
        {reinterpret_cast<uint8_t*>(0x100000), 2048},
        {reinterpret_cast<uint8_t*>(0x200000), 4096},
    };
    std::vector<uint64_t> blocks = {1000, 1500, 1200};
    std::vector<ArenaBlockPlacement> placed;
    if (!expect(pack_arena_blocks(spans, blocks, placed), "pack across 2 spans")) return false;
    if (!expect(placed.size() == 3, "placed count")) return false;
    if (!expect(placed[0].span_index == 0 && placed[0].offset == 0, "block 0 in span 0")) return false;
    if (!expect(placed[1].span_index == 1 && placed[1].offset == 0, "block 1 in span 1")) return false;
    if (!expect(placed[2].span_index == 1 && placed[2].offset == 1536, "block 2 aligned to 256 in span 1"))
        return false;

    // Insufficient space fails cleanly.
    std::vector<uint64_t> too_big = {5000};
    if (!expect(!pack_arena_blocks(spans, too_big, placed), "oversized single block rejected")) return false;

    // Zero-sized block and nullptr span handling.
    std::vector<std::pair<uint8_t*, uint64_t>> null_first = {
        {nullptr, 8192},
        {reinterpret_cast<uint8_t*>(0x300000), 1024},
    };
    std::vector<uint64_t> with_zero = {0, 512};
    if (!expect(pack_arena_blocks(null_first, with_zero, placed), "skip nullptr span and allow zero block"))
        return false;
    if (!expect(placed[1].span_index == 1 && placed[1].offset == 0, "non-zero block placed in valid span 1"))
        return false;

    // Tail-slot planner: 10 slots of 1024 bytes each, lend_floor = 4 -> at most 6 slots (6144 B) borrowable.
    auto collect_contiguous = [](int64_t first_slot, std::vector<std::pair<uint8_t*, uint64_t>>& out) {
        out.clear();
        if (first_slot < 10) {
            out.emplace_back(reinterpret_cast<uint8_t*>(0x100000 + static_cast<size_t>(first_slot) * 1024),
                             static_cast<uint64_t>(10 - first_slot) * 1024);
        }
    };
    std::vector<std::pair<uint8_t*, uint64_t>> chosen;
    std::vector<uint64_t> need_3kb = {1000, 1000, 900};  // 1024*3 = 3072 -> 3 tail slots (first = 7)
    const int64_t first = plan_vision_loan_slots(10, 4, collect_contiguous, need_3kb, chosen);
    if (!expect(first == 7 && !chosen.empty(), "minimal tail start slot == 7")) return false;

    // Need 7 KiB > 6 KiB borrowable above floor 4 -> must return -1 so caller falls back to CPU.
    std::vector<uint64_t> need_7kb = {3500, 3500};
    const int64_t refused = plan_vision_loan_slots(10, 4, collect_contiguous, need_7kb, chosen);
    if (!expect(refused == -1 && chosen.empty(), "refuse borrowing below lend_floor")) return false;
    return true;
}

bool test_rx7800xt_budgets() {
    using namespace strata::core;

    // Verify RX 7800 XT 16 GiB profile caps & 512 MiB safety margin.
    if (!expect(kRx7800XtPhysicalVramMiB == 16384ULL, "physical VRAM == 16384 MiB")) return false;
    if (!expect(kRx7800XtVisionLoanSafetyMarginMiB == 512ULL, "safety margin == 512 MiB")) return false;
    if (!expect(rx7800xt_profile_cap_mib(Rx7800XtVramProfile::Win11Wddm) == 14848ULL, "Win11 WDDM cap == 14848"))
        return false;
    if (!expect(rx7800xt_profile_cap_mib(Rx7800XtVramProfile::LinuxDisplay) == 15360ULL, "Linux display cap == 15360"))
        return false;
    if (!expect(rx7800xt_profile_cap_mib(Rx7800XtVramProfile::LinuxHeadless) == 15872ULL,
                "Linux headless cap == 15872"))
        return false;

    if (!expect(rx7800xt_effective_budget_mib(Rx7800XtVramProfile::Win11Wddm) == 14336ULL,
                "Win11 effective == 14336 MiB"))
        return false;
    if (!expect(rx7800xt_effective_budget_mib(Rx7800XtVramProfile::LinuxDisplay) == 14848ULL,
                "LinuxDisplay effective == 14848 MiB"))
        return false;
    if (!expect(rx7800xt_effective_budget_mib(Rx7800XtVramProfile::LinuxHeadless) == 15360ULL,
                "LinuxHeadless effective == 15360 MiB"))
        return false;

    // Boundary & overflow checks.
    const uint64_t win_ceil = 14336ULL * kVisionLoanMiB;
    if (!expect(rx7800xt_vram_within_budget(Rx7800XtVramProfile::Win11Wddm, win_ceil, 0ULL),
                "exact Win11 effective ceiling fits"))
        return false;
    if (!expect(!rx7800xt_vram_within_budget(Rx7800XtVramProfile::Win11Wddm, win_ceil + 1ULL, 0ULL),
                "Win11 ceiling + 1 byte rejected"))
        return false;
    if (!expect(!rx7800xt_vram_within_budget(Rx7800XtVramProfile::LinuxHeadless, win_ceil,
                                             std::numeric_limits<uint64_t>::max()),
                "overflow extra_alloc rejected"))
        return false;

    // Opt-in default OFF: VisionLoanConfig default and env var parsing.
    VisionLoanConfig def_cfg;
    if (!expect(!def_cfg.enabled && def_cfg.require_zero_ssd, "default config is opt-in OFF + 0-SSD ON"))
        return false;
    if (!expect(!vision_loan_enabled_from_env("STRATA_DYNAMIC_VISION_LOAN_UNSET_TEST_VAR"),
                "unset env var -> OFF"))
        return false;
    return true;
}

bool test_state_machine_boundaries() {
    using namespace strata::core;

    constexpr int64_t kLiveSlots = 64;
    constexpr uint64_t kSlotBytes = 64ULL * kVisionLoanMiB;  // 64 MiB per expert slot (4096 MiB total cache)
    std::vector<int32_t> slots(kLiveSlots);
    std::vector<uint8_t> in_ram(kLiveSlots, 1);
    for (int64_t i = 0; i < kLiveSlots; ++i) slots[static_cast<size_t>(i)] = static_cast<int32_t>(i);

    auto collect_rx7800xt_spans = [](int64_t first_slot, std::vector<std::pair<uint8_t*, uint64_t>>& out) {
        out.clear();
        if (first_slot >= kLiveSlots) return;
        // Split into 2 USM-like spans at slot 48 to exercise multi-span packing.
        if (first_slot < 48) {
            out.emplace_back(reinterpret_cast<uint8_t*>(0x10000000ULL + static_cast<uint64_t>(first_slot) * kSlotBytes),
                             static_cast<uint64_t>(48 - first_slot) * kSlotBytes);
            out.emplace_back(reinterpret_cast<uint8_t*>(0x80000000ULL),
                             static_cast<uint64_t>(kLiveSlots - 48) * kSlotBytes);
        } else {
            out.emplace_back(reinterpret_cast<uint8_t*>(0x80000000ULL + static_cast<uint64_t>(first_slot - 48) * kSlotBytes),
                             static_cast<uint64_t>(kLiveSlots - first_slot) * kSlotBytes);
        }
    };

    // 1. Default-OFF opt-in rejects cleanly and keeps 0 active borrowed bytes.
    {
        DynamicVisionLoanManager mgr;  // default config: enabled == false
        std::vector<uint64_t> blocks = {256ULL * kVisionLoanMiB, 128ULL * kVisionLoanMiB};
        auto dec = mgr.request_loan(slots, in_ram, kLiveSlots, 12000ULL * kVisionLoanMiB, blocks,
                                    collect_rx7800xt_spans);
        if (!expect(!dec.granted && dec.reject_reason == VisionLoanRejectReason::DisabledOptInOff,
                    "default-OFF rejects with DisabledOptInOff"))
            return false;
        if (!expect(mgr.is_idle() && mgr.accounting().active_borrowed_bytes == 0 &&
                        mgr.accounting().total_rejects == 1,
                    "default-OFF remains Idle with 0 bytes"))
            return false;
    }

    // 2. RX 7800 XT budget boundary: LinuxDisplay (15360 - 512 = 14848 MiB) exact fit vs +1 byte reject.
    {
        VisionLoanConfig cfg;
        cfg.enabled = true;
        cfg.profile = Rx7800XtVramProfile::LinuxDisplay;
        DynamicVisionLoanManager mgr(cfg);
        const uint64_t exact_ceiling = 14848ULL * kVisionLoanMiB;
        std::vector<uint64_t> blocks = {300ULL * kVisionLoanMiB, 200ULL * kVisionLoanMiB};  // 500 MiB -> 8 slots (512 MiB)

        auto over = mgr.request_loan(slots, in_ram, kLiveSlots, exact_ceiling + 1ULL, blocks, collect_rx7800xt_spans);
        if (!expect(!over.granted && over.reject_reason == VisionLoanRejectReason::VramBudgetExceeded,
                    "LinuxDisplay ceiling + 1 byte rejected"))
            return false;

        auto ok = mgr.request_loan(slots, in_ram, kLiveSlots, exact_ceiling, blocks, collect_rx7800xt_spans);
        if (!expect(ok.granted && ok.reject_reason == VisionLoanRejectReason::None,
                    "LinuxDisplay exact ceiling granted"))
            return false;
        if (!expect(mgr.is_borrowed() && ok.lent_slots == 8 && ok.first_slot == 56,
                    "borrows minimal 8 tail slots [56, 64)"))
            return false;
        if (!expect(mgr.accounting().active_borrowed_bytes == 512ULL * kVisionLoanMiB &&
                        mgr.accounting().peak_borrowed_bytes == 512ULL * kVisionLoanMiB,
                    "active & peak borrowed bytes == 512 MiB"))
            return false;

        // Double borrow while active must be rejected.
        auto dup = mgr.request_loan(slots, in_ram, kLiveSlots, exact_ceiling, blocks, collect_rx7800xt_spans);
        if (!expect(!dup.granted && dup.reject_reason == VisionLoanRejectReason::AlreadyActive,
                    "double borrow rejected with AlreadyActive"))
            return false;

        // Reclaim transitions Borrowed -> Reclaiming -> Idle with 0 idle VRAM & 0 SSD reads.
        if (!expect(mgr.begin_reclaim() && mgr.is_reclaiming(), "begin_reclaim enters Reclaiming")) return false;
        if (!expect(!mgr.begin_reclaim(), "second begin_reclaim rejected")) return false;
        if (!expect(mgr.finish_reclaim(0ULL) && mgr.is_idle(), "finish_reclaim(0) returns Idle")) return false;
        if (!expect(mgr.accounting().active_borrowed_bytes == 0 && mgr.accounting().active_lent_slots == 0 &&
                        mgr.accounting().total_borrows == 1 && mgr.accounting().total_reclaims == 1 &&
                        mgr.accounting().total_ssd_reads == 0,
                    "reclaimed accounting zeroes active loan with 0 SSD reads"))
            return false;
        if (!expect(!mgr.finish_reclaim(0ULL), "finish_reclaim when Idle returns false")) return false;
    }

    // 3. 0-SSD invariant & LinuxHeadless (15872 - 512 = 15360 MiB) multi-span loan & rejection.
    {
        VisionLoanConfig cfg;
        cfg.enabled = true;
        cfg.profile = Rx7800XtVramProfile::LinuxHeadless;
        DynamicVisionLoanManager mgr(cfg);

        // Unbacked expert at slot 63 -> floor == 64 -> ZeroSsdFloorRefused.
        std::vector<uint8_t> top_unbacked = in_ram;
        top_unbacked[63] = 0;
        std::vector<uint64_t> small_blocks = {64ULL * kVisionLoanMiB};
        auto dec_top = mgr.request_loan(slots, top_unbacked, kLiveSlots, 15360ULL * kVisionLoanMiB, small_blocks,
                                        collect_rx7800xt_spans);
        if (!expect(!dec_top.granted && dec_top.reject_reason == VisionLoanRejectReason::ZeroSsdFloorRefused,
                    "top unbacked expert triggers ZeroSsdFloorRefused"))
            return false;

        // Unbacked expert at slot 59 -> floor == 60 -> only 4 slots (256 MiB) borrowable; asking for 320 MiB fails.
        std::vector<uint8_t> mid_unbacked = in_ram;
        mid_unbacked[59] = 0;
        std::vector<uint64_t> too_large = {320ULL * kVisionLoanMiB};
        auto dec_room = mgr.request_loan(slots, mid_unbacked, kLiveSlots, 15360ULL * kVisionLoanMiB, too_large,
                                         collect_rx7800xt_spans);
        if (!expect(!dec_room.granted && dec_room.reject_reason == VisionLoanRejectReason::NoRoomInTailSpans,
                    "exceeding tail above floor triggers NoRoomInTailSpans"))
            return false;

        // Multi-span borrow crossing slot 48 (20 slots = 1280 MiB across 2 spans) succeeds when all RAM-backed.
        std::vector<uint64_t> multi_blocks = {700ULL * kVisionLoanMiB, 500ULL * kVisionLoanMiB};
        auto dec_multi = mgr.request_loan(slots, in_ram, kLiveSlots, 15360ULL * kVisionLoanMiB, multi_blocks,
                                          collect_rx7800xt_spans);
        if (!expect(dec_multi.granted && dec_multi.spans.size() == 2 && dec_multi.first_slot < 48,
                    "multi-span borrow across slot 48 succeeds"))
            return false;
        // One-step reclaim with non-zero SSD read reports invariant violation (returns false) while resetting to Idle.
        if (!expect(!mgr.reclaim(1ULL) && mgr.is_idle() && mgr.accounting().total_ssd_reads == 1ULL,
                    "reclaim flags unexpected SSD read and still restores Idle"))
            return false;
    }

    // 4. Win11 WDDM (14848 - 512 = 14336 MiB) boundary check.
    {
        VisionLoanConfig cfg;
        cfg.enabled = true;
        cfg.profile = Rx7800XtVramProfile::Win11Wddm;
        DynamicVisionLoanManager mgr(cfg);
        std::vector<uint64_t> blocks = {128ULL * kVisionLoanMiB};
        auto reject_over = mgr.request_loan(slots, in_ram, kLiveSlots, 14336ULL * kVisionLoanMiB + 1ULL, blocks,
                                            collect_rx7800xt_spans);
        if (!expect(!reject_over.granted && reject_over.reject_reason == VisionLoanRejectReason::VramBudgetExceeded,
                    "Win11Wddm > 14336 MiB rejected"))
            return false;
        auto accept_ok = mgr.request_loan(slots, in_ram, kLiveSlots, 14336ULL * kVisionLoanMiB, blocks,
                                          collect_rx7800xt_spans);
        if (!expect(accept_ok.granted && mgr.reclaim(0ULL) && mgr.is_idle(),
                    "Win11Wddm == 14336 MiB granted and cleanly reclaimed"))
            return false;
    }

    return true;
}

bool test_vision_preprocess() {
    using strata::core::VisionOut;
    using namespace strata::core::vision_prep;

    // 1. reader_size alignment & clamping to [min_tokens, max_tokens].
    const Size sz_mid = reader_size(640, 480, 32, 64, 512);
    if (!expect(sz_mid.w > 0 && sz_mid.h > 0 && sz_mid.w % 32 == 0 && sz_mid.h % 32 == 0,
                "reader_size aligns to 32"))
        return false;
    const int64_t mid_tokens = (sz_mid.w / 32) * (sz_mid.h / 32);
    if (!expect(mid_tokens >= 64 && mid_tokens <= 512, "reader_size tokens within [64, 512]")) return false;

    const Size sz_big = reader_size(4096, 2048, 32, 64, 256);
    if (!expect((sz_big.w / 32) * (sz_big.h / 32) <= 256 && sz_big.w % 32 == 0 && sz_big.h % 32 == 0,
                "reader_size clamps large image to max_tokens"))
        return false;

    const Size sz_small = reader_size(16, 16, 32, 16, 256);
    if (!expect((sz_small.w / 32) * (sz_small.h / 32) >= 16 && sz_small.w % 32 == 0 && sz_small.h % 32 == 0,
                "reader_size expands tiny image to min_tokens"))
        return false;

    const Size sz_bad = reader_size(0, 100, 32, 16, 256);
    if (!expect(sz_bad.w == 0 && sz_bad.h == 0, "reader_size guards invalid input")) return false;

    // 2. picture_planes Pillow-bicubic resize + black canvas centering + [-1, 1] range.
    // 16x8 solid white RGBA8 resized into 32x32 -> scaled to 32x16 centered vertically (y in [8, 24)).
    std::vector<uint8_t> white_rgba(16 * 8 * 4, 255);
    const std::vector<float> planes = picture_planes(white_rgba, 16, 8, {32, 32});
    if (!expect(planes.size() == 3 * 32 * 32, "picture_planes returns 3*W*H floats")) return false;
    for (float v : planes) {
        if (!expect(std::isfinite(v) && v >= -1.0001f && v <= 1.0001f, "plane values within [-1, 1]")) return false;
    }
    // Top border (y=0, x=16) should be black (-1.0f); center (y=16, x=16) should be white (+1.0f).
    if (!expect(std::fabs(planes[0 * 32 + 16] - (-1.0f)) < 1e-4f, "top letterbox bar is black (-1.0)")) return false;
    if (!expect(std::fabs(planes[16 * 32 + 16] - 1.0f) < 1e-4f, "centered white pixel is +1.0")) return false;

    // 3. SVE1 write & read round-trip.
    const auto tmp_dir = std::filesystem::temp_directory_path() / "strata_vision_prep_test";
    std::filesystem::create_directories(tmp_dir);
    const auto sve_path = tmp_dir / "sample.sve";
    VisionOut out;
    out.rows = 2;
    out.grid_w = 2;
    out.grid_h = 1;
    out.dim = 3;
    out.main = {1.0f, -0.5f, 0.25f, 2.0f, 3.0f, -4.0f};
    std::string err;
    if (!expect(write_sve1_file(sve_path.string(), out, err), "write_sve1_file succeeds")) return false;

    VisionOut roundtrip;
    if (!expect(read_sve1_file(sve_path.string(), roundtrip, err), "read_sve1_file succeeds")) return false;
    if (!expect(roundtrip.rows == 2 && roundtrip.grid_w == 2 && roundtrip.grid_h == 1 && roundtrip.dim == 3 &&
                    roundtrip.main == out.main,
                "SVE1 roundtrip matches payload"))
        return false;

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = (argc > 1) ? std::string(argv[1]) : std::string("all");
    bool ok = true;
    if (mode == "all" || mode == "lend_floor") ok = ok && test_lend_floor();
    if (mode == "all" || mode == "pack_and_plan") ok = ok && test_pack_and_plan();
    if (mode == "all" || mode == "rx7800xt_budgets") ok = ok && test_rx7800xt_budgets();
    if (mode == "all" || mode == "state_machine") ok = ok && test_state_machine_boundaries();
    if (mode == "all" || mode == "vision_preprocess") ok = ok && test_vision_preprocess();
    if (!ok) return 1;
    std::printf("xestrata_vision_loan_test [%s] OK (%d checks)\n", mode.c_str(), g_checks);
    return 0;
}
"""



def _compiler_supports_sanitizers(gpp: Optional[str]) -> bool:
    if not gpp:
        return False
    with tempfile.TemporaryDirectory(prefix="strata_san_probe_") as td:
        ext = ".exe" if os.name == "nt" else ""
        src = Path(td) / "probe.cpp"
        binary = Path(td) / f"probe{ext}"
        src.write_text("int main() { return 0; }\n", encoding="utf-8")
        proc = subprocess.run(
            [
                gpp,
                "-std=c++17",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                str(src),
                "-o",
                str(binary),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            return False
        run = subprocess.run([str(binary)], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        return run.returncode == 0


class TestXeStrataVisionLoan(unittest.TestCase):
    gpp: Optional[str] = None
    san_ok: bool = False
    temp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
    bin_path: Optional[Path] = None
    compile_proc: Optional[subprocess.CompletedProcess[str]] = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.gpp = shutil.which("g++")
        if not cls.gpp:
            return
        cls.san_ok = _compiler_supports_sanitizers(cls.gpp)
        if not cls.san_ok:
            return
        cls.temp_dir = tempfile.TemporaryDirectory(prefix="strata_vision_loan_asan_")
        tmp = Path(cls.temp_dir.name)
        ext = ".exe" if os.name == "nt" else ""
        src_path = tmp / "test_xestrata_vision_loan.cpp"
        cls.bin_path = tmp / f"test_xestrata_vision_loan{ext}"
        src_path.write_text(CPP_TEST_SOURCE, encoding="utf-8")

        compile_cmd = [
            cls.gpp,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            f"-I{INCLUDE_DIR}",
            str(src_path),
            "-o",
            str(cls.bin_path),
        ]
        cls.compile_proc = subprocess.run(compile_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.temp_dir is not None:
            cls.temp_dir.cleanup()

    def _require_compiled(self) -> Path:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        if not self.san_ok or self.compile_proc is None or self.bin_path is None:
            self.skipTest("ASan/UBSan not supported by host g++")
        self.assertEqual(
            self.compile_proc.returncode,
            0,
            f"C++17 ASan/UBSan compilation failed:\nSTDOUT:\n{self.compile_proc.stdout}\nSTDERR:\n{self.compile_proc.stderr}",
        )
        self.assertEqual(
            self.compile_proc.stderr.strip(),
            "",
            f"Expected zero compiler warnings, got:\n{self.compile_proc.stderr}",
        )
        return self.bin_path

    def _run_case(self, case_name: str, extra_env: dict[str, str] | None = None) -> str:
        binary = self._require_compiled()
        env = os.environ.copy()
        env.setdefault("ASAN_OPTIONS", "detect_leaks=1:halt_on_error=1")
        env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run([str(binary), case_name], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, check=False)
        self.assertEqual(
            proc.returncode,
            0,
            f"ASan/UBSan test '{case_name}' failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn(f"[{case_name}] OK", proc.stdout)
        return proc.stdout

    def test_headers_exist_and_compile_asan_ubsan_cleanly(self) -> None:
        self.assertTrue((INCLUDE_DIR / "strata" / "core" / "vision_loan.hpp").is_file())
        self.assertTrue((INCLUDE_DIR / "strata" / "core" / "vision_preprocess.hpp").is_file())
        binary = self._require_compiled()
        self.assertTrue(binary.is_file())

    def test_lend_floor_and_layer_split_rows(self) -> None:
        self._run_case("lend_floor")

    def test_pack_arena_blocks_and_plan_slots(self) -> None:
        self._run_case("pack_and_plan")

    def test_rx7800xt_16gib_budget_profiles_and_opt_in_default_off(self) -> None:
        self._run_case("rx7800xt_budgets")

    def test_rx7800xt_loan_reclaim_reject_boundaries(self) -> None:
        self._run_case("state_machine")

    def test_vision_preprocess_reader_size_bicubic_and_sve1(self) -> None:
        self._run_case("vision_preprocess")


if __name__ == "__main__":
    unittest.main()
