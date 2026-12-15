#!/usr/bin/env python3
"""Hardware-free regression tests for Lane 7: GDN Recurrence & Zero-Copy Speculative Rollback/Commit Overhaul."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import audit_shared_align  # noqa: E402

OWNED_CUDA_FILES: tuple[Path, ...] = (
    REPO_ROOT / "engine/src/kernels/cuda/fused_gdn.cu",
    REPO_ROOT / "engine/src/kernels/cuda/native_gdn.cu",
    REPO_ROOT / "engine/src/kernels/cuda/verify_kernels_gdn.cuh",
)

OWNED_HEADER_FILES: tuple[Path, ...] = (
    REPO_ROOT / "engine/include/strata/kernels/fused_gdn.hpp",
    REPO_ROOT / "engine/include/strata/kernels/gdn_rolling_layout.hpp",
)

ALL_OWNED_CPP_FILES: tuple[Path, ...] = OWNED_CUDA_FILES + OWNED_HEADER_FILES

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")


def _strip_comments(text: str) -> str:
    no_block = _RE_BLOCK_COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    return _RE_LINE_COMMENT.sub("", no_block)


def _pick_exec_temp_root() -> str | None:
    """Return a writable temp root without noexec (falls back to /var/tmp on hardened Linux)."""
    candidates = [os.environ.get("TMPDIR"), tempfile.gettempdir(), "/var/tmp"]
    for cand in candidates:
        if not cand or not os.path.isdir(cand) or not os.access(cand, os.W_OK):
            continue
        if sys.platform.startswith("linux") and os.path.exists("/proc/mounts"):
            resolved = os.path.realpath(cand)
            best_mp, best_opts = "", ""
            with open("/proc/mounts", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 4 and (resolved == parts[1] or resolved.startswith(parts[1].rstrip("/") + "/")):
                        if len(parts[1]) > len(best_mp):
                            best_mp, best_opts = parts[1], parts[3]
            if "noexec" in best_opts.split(","):
                continue
        return cand
    return None


CPP_RING_SLOT_HARNESS = r"""
#include "strata/kernels/gdn_rolling_layout.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using strata::kernels::gdn_rolling::GdnSpecRingLayout;
using strata::kernels::gdn_rolling::GdnSpecRingSlot;

static bool check_ring_invariants(uint32_t cap) {
    GdnSpecRingSlot slot{};
    slot.slot_index = 0u;
    slot.capacity = cap;
    slot.pending_depth = 0u;
    slot.generation = 0u;
    if (!slot.valid()) return false;
    if (slot.active_slot() != 0u) return false;
    if (slot.stage_speculative(cap)) return false;  // depth >= capacity must fail
    if (!slot.stage_speculative(cap - 1u)) return false;

    uint32_t expected = 0u;
    uint64_t expected_gen = 0u;
    const uint32_t sequence[] = {0u, 1u, 2u, 3u, 1u, 0u, cap - 1u, 2u, 1u, 3u, 0u, 2u};
    for (uint32_t step : sequence) {
        const uint32_t d = step >= cap ? (cap - 1u) : step;
        if (!slot.stage_speculative(d)) return false;
        if (d == 0u) {
            const uint32_t before = slot.active_slot();
            const uint32_t after = slot.rollback();
            ++expected_gen;
            if (after != before || slot.active_slot() != expected || slot.pending_depth != 0u ||
                slot.generation != expected_gen) {
                return false;
            }
        } else {
            const uint32_t predicted = slot.slot_for_step(d);
            const uint32_t committed = slot.commit_accept_count(d);
            expected = (expected + d) % cap;
            ++expected_gen;
            if (predicted != expected || committed != expected || slot.active_slot() != expected ||
                slot.pending_depth != 0u || slot.generation != expected_gen) {
                return false;
            }
        }
    }
    return true;
}

static bool check_bit_exact_speculative_equivalence() {
    constexpr uint32_t kLayers = 4u;
    constexpr uint32_t kCap = 8u;
    constexpr int kHv = 2;
    constexpr int kStateSize = 8;  // compact test geometry
    constexpr int kConvCh = 12;
    constexpr std::size_t kStateElems = static_cast<std::size_t>(kStateSize) * kStateSize * kHv;
    constexpr std::size_t kConvElems = static_cast<std::size_t>(kConvCh) * 3u;

    const auto layout = GdnSpecRingLayout::make_contiguous(kLayers, kCap, kHv, kConvCh, kStateSize);
    if (!layout.valid()) return false;
    if ((layout.slot_stride_elems & 3u) != 0u || (layout.conv_offset_elems & 3u) != 0u) return false;

    std::vector<float> ring(layout.total_elems(), 0.0f);
    std::vector<std::vector<float>> ref_state(kLayers, std::vector<float>(kStateElems, 0.0f));
    std::vector<std::vector<float>> ref_conv(kLayers, std::vector<float>(kConvElems, 0.0f));

    // Seed initial committed state & conv history identically in ring slot 0 and reference.
    for (uint32_t z = 0; z < kLayers; ++z) {
        float* s0 = layout.state_ptr(ring.data(), z, 0u);
        float* c0 = layout.conv_ptr(ring.data(), z, 0u);
        for (std::size_t i = 0; i < kStateElems; ++i) {
            const float val = 0.01f * static_cast<float>((z * 37u + i) % 97u) - 0.5f;
            s0[i] = val;
            ref_state[z][i] = val;
        }
        for (std::size_t i = 0; i < kConvElems; ++i) {
            const float val = 0.02f * static_cast<float>((z * 19u + i) % 53u) - 0.3f;
            c0[i] = val;
            ref_conv[z][i] = val;
        }
    }

    GdnSpecRingSlot slot{};
    slot.slot_index = 0u;
    slot.capacity = kCap;

    // 25 speculative rounds with mixed full accept, partial accept, and full reject (0), wrapping ring multiple times.
    const uint32_t rounds[][2] = {
        {4u, 2u}, {4u, 0u}, {5u, 5u}, {3u, 1u}, {6u, 0u},
        {4u, 4u}, {5u, 3u}, {4u, 0u}, {3u, 2u}, {7u, 6u},
        {4u, 1u}, {5u, 0u}, {4u, 3u}, {6u, 5u}, {3u, 3u},
    };

    uint32_t token_id = 1u;
    for (const auto& rd : rounds) {
        const uint32_t n_tok = rd[0];
        const uint32_t n_accept = rd[1];
        if (!slot.stage_speculative(n_tok)) return false;

        // Speculative verify: write step t+1 into slot_for_step(t+1), never touching active_slot().
        for (uint32_t z = 0; z < kLayers; ++z) {
            for (uint32_t t = 0; t < n_tok; ++t) {
                const float* s_prev = layout.const_state_ptr(ring.data(), z, slot.slot_for_step(t));
                float* s_next = layout.state_ptr(ring.data(), z, slot.slot_for_step(t + 1u));
                const float* c_prev = layout.const_conv_ptr(ring.data(), z, slot.slot_for_step(t));
                float* c_next = layout.conv_ptr(ring.data(), z, slot.slot_for_step(t + 1u));
                const float decay = 0.93f - 0.01f * static_cast<float>((token_id + t + z) % 5u);
                const float delta = 0.05f * static_cast<float>((token_id + t * 3u + z) % 11u) - 0.25f;
                for (std::size_t i = 0; i < kStateElems; ++i) {
                    s_next[i] = std::fmaf(decay, s_prev[i], delta * (0.1f + 0.001f * static_cast<float>(i)));
                }
                for (int ch = 0; ch < kConvCh; ++ch) {
                    c_next[ch * 3 + 0] = c_prev[ch * 3 + 1];
                    c_next[ch * 3 + 1] = c_prev[ch * 3 + 2];
                    c_next[ch * 3 + 2] = 0.1f * static_cast<float>((token_id + t + ch + z) % 23u);
                }
            }
        }

        // O(1) zero-copy commit or rollback
        if (n_accept == 0u) {
            slot.rollback();
        } else {
            slot.commit_accept_count(n_accept);
        }

        // Advance reference state by exactly n_accept tokens
        for (uint32_t z = 0; z < kLayers; ++z) {
            for (uint32_t t = 0; t < n_accept; ++t) {
                const float decay = 0.93f - 0.01f * static_cast<float>((token_id + t + z) % 5u);
                const float delta = 0.05f * static_cast<float>((token_id + t * 3u + z) % 11u) - 0.25f;
                for (std::size_t i = 0; i < kStateElems; ++i) {
                    ref_state[z][i] = std::fmaf(decay, ref_state[z][i], delta * (0.1f + 0.001f * static_cast<float>(i)));
                }
                for (int ch = 0; ch < kConvCh; ++ch) {
                    ref_conv[z][ch * 3 + 0] = ref_conv[z][ch * 3 + 1];
                    ref_conv[z][ch * 3 + 1] = ref_conv[z][ch * 3 + 2];
                    ref_conv[z][ch * 3 + 2] = 0.1f * static_cast<float>((token_id + t + ch + z) % 23u);
                }
            }
            // Bit-exact comparison (memcmp == 0)
            const float* active_s = layout.active_state_ptr(ring.data(), z, slot);
            const float* active_c = layout.active_conv_ptr(ring.data(), z, slot);
            if (std::memcmp(active_s, ref_state[z].data(), kStateElems * sizeof(float)) != 0) return false;
            if (std::memcmp(active_c, ref_conv[z].data(), kConvElems * sizeof(float)) != 0) return false;
        }
        token_id += n_accept + 1u;
    }
    return true;
}

int main() {
    const uint32_t caps[] = {2u, 4u, 5u, 7u, 8u, 16u};
    bool ring_ok = true;
    for (uint32_t c : caps) {
        if (!check_ring_invariants(c)) {
            ring_ok = false;
            break;
        }
    }
    const bool bit_exact_ok = check_bit_exact_speculative_equivalence();
    std::printf("{\"ring_ok\":%s,\"bit_exact_ok\":%s}\n",
                ring_ok ? "true" : "false", bit_exact_ok ? "true" : "false");
    return (ring_ok && bit_exact_ok) ? 0 : 1;
}
"""


class TestArchRedesignGdnZeroCopy(unittest.TestCase):
    def test_ring_slot_o1_commit_rollback_and_bit_exact_equivalence(self) -> None:
        """(a) Verify ring-slot O(1) commit & rollback wrap-around invariants and bit-exact equivalence."""
        compiler = shutil.which("g++") or shutil.which("clang++")
        self.assertIsNotNone(compiler, "C++ host compiler (g++/clang++) required for ring-slot harness")
        tmp_root = _pick_exec_temp_root()
        with tempfile.TemporaryDirectory(dir=tmp_root) as tmpdir:
            src_path = Path(tmpdir) / "ring_slot_test.cpp"
            bin_path = Path(tmpdir) / "ring_slot_test"
            src_path.write_text(CPP_RING_SLOT_HARNESS, encoding="utf-8")
            compile_cmd = [
                compiler,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                f"-I{REPO_ROOT / 'engine/include'}",
                str(src_path),
                "-o",
                str(bin_path),
            ]
            comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
            self.assertEqual(comp.returncode, 0, f"Host compile failed:\n{comp.stderr}")
            run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, f"Ring-slot harness failed:\n{run.stdout}\n{run.stderr}")
            payload = json.loads(run.stdout.strip())
            self.assertTrue(payload["ring_ok"])
            self.assertTrue(payload["bit_exact_ok"])

    def test_fused_wave32_path_and_lockfree_atomic_env_parsing(self) -> None:
        """(b) Verify fused Wave32 GDN path, launch bounds, and lock-free std::atomic + std::strtol env parsing."""
        fused_hpp = (REPO_ROOT / "engine/include/strata/kernels/fused_gdn.hpp").read_text(encoding="utf-8")
        fused_cu = (REPO_ROOT / "engine/src/kernels/cuda/fused_gdn.cu").read_text(encoding="utf-8")
        native_cu = (REPO_ROOT / "engine/src/kernels/cuda/native_gdn.cu").read_text(encoding="utf-8")
        verify_cuh = (REPO_ROOT / "engine/src/kernels/cuda/verify_kernels_gdn.cuh").read_text(encoding="utf-8")
        layout_hpp = (REPO_ROOT / "engine/include/strata/kernels/gdn_rolling_layout.hpp").read_text(encoding="utf-8")

        # Ring-slot descriptor & O(1) commit/rollback symbols
        for sym in ("struct GdnSpecRingSlot", "struct GdnSpecRingLayout", "commit_accept_count", "rollback"):
            self.assertIn(sym, layout_hpp, f"Missing {sym} in gdn_rolling_layout.hpp")
        for sym in ("gdn_spec_ring_step_layers_kernel", "gdn_spec_ring_commit_kernel", "gdn_spec_ring_rollback_kernel"):
            self.assertIn(sym, verify_cuh, f"Missing {sym} in verify_kernels_gdn.cuh")

        # Fused Wave32 decode path symbols & launch bounds
        for sym in ("fused_gdn_gfx11_zero_copy_enabled", "fused_gdn_decode_wave32", "fused_gdn_decode_wave32_silu"):
            self.assertIn(sym, fused_hpp, f"Missing {sym} in fused_gdn.hpp")
            self.assertIn(sym, fused_cu, f"Missing {sym} in fused_gdn.cu")
        self.assertIn("gdn_decode_wave32_fused_kernel", fused_cu)
        self.assertIn("__launch_bounds__", fused_cu)
        self.assertIn("__launch_bounds__", native_cu)
        self.assertIn("__launch_bounds__", verify_cuh)

        # STRATA_GFX11_GDN_ZERO_COPY parsed lock-free via std::atomic + std::strtol (default ON on gfx1101)
        for path, text in (
            ("fused_gdn.cu", fused_cu),
            ("native_gdn.cu", native_cu),
            ("verify_kernels_gdn.cuh", verify_cuh),
        ):
            self.assertIn("STRATA_GFX11_GDN_ZERO_COPY", text, f"Missing STRATA_GFX11_GDN_ZERO_COPY in {path}")
            self.assertIn("std::atomic<int>", text, f"Missing std::atomic<int> in {path}")
            self.assertIn("std::strtol", text, f"Missing std::strtol in {path}")
            self.assertIn("__gfx1101__", text, f"Missing __gfx1101__ default-ON guard in {path}")

        # Forbidden anti-patterns: static const ... std::getenv or std::atoi(std::getenv(...))
        re_static_const_getenv = re.compile(r"\bstatic\s+const\b[^;\n]*\bgetenv\s*\(")
        re_atoi_getenv = re.compile(r"\b(?:std::)?atoi\s*\(\s*(?:std::)?getenv\s*\(")
        for path in ALL_OWNED_CPP_FILES:
            cleaned = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(
                re_static_const_getenv.search(cleaned),
                f"Forbidden static const std::getenv found in {path.name}",
            )
            self.assertIsNone(
                re_atoi_getenv.search(cleaned),
                f"Forbidden atoi(getenv(...)) found in {path.name}",
            )

    def test_balanced_preprocessor_conditionals(self) -> None:
        """(c) Verify balanced #if/#ifdef/#ifndef/#elif/#else/#endif in all owned C++/HIP files."""
        directive_re = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b")
        for path in ALL_OWNED_CPP_FILES:
            cleaned = _strip_comments(path.read_text(encoding="utf-8"))
            stack: list[tuple[int, str, bool]] = []
            for lineno, line in enumerate(cleaned.splitlines(), start=1):
                m = directive_re.match(line)
                if not m:
                    continue
                kw = m.group(1)
                if kw in ("if", "ifdef", "ifndef"):
                    stack.append((lineno, kw, False))
                elif kw in ("elif", "else"):
                    self.assertTrue(stack, f"{path.name}:{lineno}: #{kw} without matching #if")
                    open_line, open_kw, saw_else = stack[-1]
                    self.assertFalse(saw_else, f"{path.name}:{lineno}: #{kw} after #else (opened at {open_line})")
                    if kw == "else":
                        stack[-1] = (open_line, open_kw, True)
                elif kw == "endif":
                    self.assertTrue(stack, f"{path.name}:{lineno}: #endif without matching #if")
                    stack.pop()
            self.assertEqual(stack, [], f"{path.name}: unclosed preprocessor blocks: {stack}")

    def test_zero_dpp_bound_ctrl_false_hazards(self) -> None:
        """(d) Verify zero DPP bound_ctrl=false hazards across all owned C++/HIP files."""
        dpp_start_re = re.compile(r"__builtin_amdgcn_(?:update|mov)_dpp\s*\(")
        total_dpp_calls = 0
        for path in ALL_OWNED_CPP_FILES:
            cleaned = _strip_comments(path.read_text(encoding="utf-8"))
            for m in dpp_start_re.finditer(cleaned):
                idx = m.end()
                depth = 1
                args: list[str] = []
                cur: list[str] = []
                while idx < len(cleaned) and depth > 0:
                    ch = cleaned[idx]
                    if ch == "(":
                        depth += 1
                        cur.append(ch)
                    elif ch == ")":
                        depth -= 1
                        if depth > 0:
                            cur.append(ch)
                    elif ch == "," and depth == 1:
                        args.append("".join(cur).strip())
                        cur = []
                    else:
                        cur.append(ch)
                    idx += 1
                if cur:
                    args.append("".join(cur).strip())
                self.assertEqual(depth, 0, f"{path.name}: unclosed DPP call")
                self.assertGreaterEqual(len(args), 5, f"{path.name}: malformed DPP call: {args}")
                total_dpp_calls += 1
                bound_ctrl = args[-1]
                self.assertNotIn(
                    bound_ctrl,
                    ("false", "0"),
                    f"{path.name}: DPP bound_ctrl=false hazard detected: {args}",
                )
        self.assertGreater(total_dpp_calls, 0, "Expected at least one DPP call to verify")

    def test_audit_shared_align_zero_findings(self) -> None:
        """(e) Verify audit_shared_align.py reports P0=0 P1=0 P2=0 on owned CUDA/HIP files."""
        report = audit_shared_align.audit_paths(OWNED_CUDA_FILES)
        self.assertEqual(report["files_scanned"], len(OWNED_CUDA_FILES))
        self.assertEqual(
            report["counts"],
            {"P0": 0, "P1": 0, "P2": 0},
            f"Shared alignment findings detected: {report['findings']}",
        )


if __name__ == "__main__":
    unittest.main()
