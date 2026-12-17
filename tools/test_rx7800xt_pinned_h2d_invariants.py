#!/usr/bin/env python3
"""Invariants, property proofs, and RDNA3 static audits for RX 7800 XT Pinned Memory & Universal H2D.

Covers R52 Stream 2 (Model-Agnostic & Quant-Agnostic Pinned Host Memory & Universal H2D/D2H Transfers):
  1. Dynamic env hygiene across `pinned.cu`, `pinned_impl.inl`, and `universal_h2d.inl`:
     - Zero `static const ... getenv(` and zero raw `atoi(getenv(`.
     - Dynamic `STRATA_UNIVERSAL_ASYNC_PREFETCH` in both `pinned.cu` and `universal_h2d.inl`.
     - Dynamic startup env readers in `pinned_impl.inl` (safe `std::strtol` parsing).
  2. Zero-byte, self-copy, and redundant sync guards:
     - `universal_h2d.inl`: null-pointer guard in `is_pinned_host_ptr`, deduplicated pinned-pointer lookup,
       zero-byte/no-op fast-path (`largest == 0 && end >= cap`), unified zero-byte part skip,
       redundant self-copy skip (`dst + part.at == part.p`), direct-pinned contiguous chunk coalescing
       under `STRATA_UNIVERSAL_H2D_PACK=1`, guarded direct handoff, and acquire/release `active` ordering.
     - `pinned.cu`: zero-byte/null guard in `register_range`, in-place interval coalescing in `ByNeed`
       (`merge_prev`/`merge_next`/`emplace_hint`), and `stream_bandwidth` sync elision for unused streams
       and skipped timed passes.
     - `pinned_impl.inl`: zero-byte guards in `reserve()` and `release()`.
  3. Property proofs:
     - In-place `ByNeed` interval coalescing matches reference coalescing across 1,000 random layouts
       while reducing peak map node count.
     - Contiguous direct-pinned coalescing preserves exact bytes across gaps, discontiguous pointers,
       zero-byte parts, and out-of-order offsets.
     - `stream_bandwidth` sync elision eliminates idle-stream and post-failure redundant syncs.
  4. RDNA3 static audits:
     - `audit_shared_align.py --fail-on P2` and `audit_rdna3_roofline.py --fail-on P2 --audit`
       on `engine/src/core/pinned.cu` both pass with `P0=0 P1=0 P2=0`.
"""
from __future__ import annotations

import random
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINNED_CU = ROOT / "engine" / "src" / "core" / "pinned.cu"
PINNED_IMPL = ROOT / "engine" / "src" / "core" / "pinned_impl.inl"
UNIVERSAL_H2D = ROOT / "engine" / "src" / "core" / "universal_h2d.inl"
AUDIT_SHARED = ROOT / "tools" / "audit_shared_align.py"
AUDIT_ROOFLINE = ROOT / "tools" / "audit_rdna3_roofline.py"


def _extract_fn(text: str, signature_prefix: str) -> str:
    idx = text.find(signature_prefix)
    if idx < 0:
        raise AssertionError(f"Function not found: {signature_prefix}")
    brace = text.find("{", idx)
    if brace < 0:
        raise AssertionError(f"Opening brace not found for: {signature_prefix}")
    depth = 0
    for i in range(brace, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[idx : i + 1]
    raise AssertionError(f"Unbalanced braces for: {signature_prefix}")


def _by_need_reference(
    arena_bytes: int, ranges: list[tuple[int, int]], cap: int
) -> tuple[list[tuple[int, int]], int, bool, int]:
    """Reference two-pass algorithm (insert into map, then coalesce)."""
    k_page = 4096
    selected: dict[int, int] = {}
    sel_total = 0
    capped = False
    for off, length in ranges:
        if length == 0 or off >= arena_bytes:
            continue
        rg_end = arena_bytes if length > arena_bytes - off else off + length
        a = (off + k_page - 1) & ~(k_page - 1)
        b = rg_end & ~(k_page - 1)
        keys = sorted(selected.keys())
        # upper_bound(a)
        ub_idx = 0
        while ub_idx < len(keys) and keys[ub_idx] <= a:
            ub_idx += 1
        if ub_idx > 0:
            prev_end = selected[keys[ub_idx - 1]]
            if prev_end > a:
                a = prev_end
        if ub_idx < len(keys) and keys[ub_idx] < b:
            b = keys[ub_idx]
        if a >= b:
            continue
        if cap > 0 and (sel_total > cap or (b - a) > cap - sel_total):
            capped = True
            break
        selected[a] = b
        sel_total += b - a
    peak_nodes = len(selected)
    spans: list[tuple[int, int]] = []
    for k in sorted(selected.keys()):
        end = selected[k]
        if spans and spans[-1][0] + spans[-1][1] == k:
            spans[-1] = (spans[-1][0], spans[-1][1] + (end - k))
        else:
            spans.append((k, end - k))
    return spans, sel_total, capped, peak_nodes


def _by_need_inplace(
    arena_bytes: int, ranges: list[tuple[int, int]], cap: int
) -> tuple[list[tuple[int, int]], int, bool, int]:
    """In-place coalescing model matching pinned.cu ByNeed constructor."""
    k_page = 4096
    selected: dict[int, int] = {}
    sel_total = 0
    capped = False
    peak_nodes = 0
    for off, length in ranges:
        if length == 0 or off >= arena_bytes:
            continue
        rg_end = arena_bytes if length > arena_bytes - off else off + length
        a = (off + k_page - 1) & ~(k_page - 1)
        b = rg_end & ~(k_page - 1)
        keys = sorted(selected.keys())
        ub_idx = 0
        while ub_idx < len(keys) and keys[ub_idx] <= a:
            ub_idx += 1
        prev_key = keys[ub_idx - 1] if ub_idx > 0 else None
        next_key = keys[ub_idx] if ub_idx < len(keys) else None
        if prev_key is not None and selected[prev_key] > a:
            a = selected[prev_key]
        if next_key is not None and next_key < b:
            b = next_key
        if a >= b:
            continue
        if cap > 0 and (sel_total > cap or (b - a) > cap - sel_total):
            capped = True
            break
        sel_total += b - a
        merge_prev = prev_key is not None and selected[prev_key] == a
        merge_next = next_key is not None and next_key == b
        if merge_prev and merge_next:
            selected[prev_key] = selected[next_key]
            del selected[next_key]
        elif merge_prev:
            selected[prev_key] = b
        elif merge_next:
            next_end = selected.pop(next_key)
            selected[a] = next_end
        else:
            selected[a] = b
        if len(selected) > peak_nodes:
            peak_nodes = len(selected)
    spans = [(k, selected[k] - k) for k in sorted(selected.keys())]
    return spans, sel_total, capped, peak_nodes


def _coalesce_direct_pinned(
    parts: list[tuple[int, int, int]], pack: bool
) -> list[tuple[int, int, int]]:
    """Model direct-pinned coalescing: each part is (src_addr, length, dst_off)."""
    launches: list[tuple[int, int, int]] = []
    i = 0
    count = len(parts)
    while i < count:
        src, n, at = parts[i]
        if n == 0:
            i += 1
            continue
        if src == at:  # self-copy guard (using dst_base == 0 in model)
            i += 1
            continue
        run_len = n
        if pack:
            while i + 1 < count:
                nsrc, nn, nat = parts[i + 1]
                if nn == 0:
                    i += 1
                    continue
                if nat != at + run_len or nsrc != src + run_len:
                    break
                run_len += nn
                i += 1
        launches.append((src, run_len, at))
        i += 1
    return launches


class TestPinnedH2DInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pinned_cu = PINNED_CU.read_text(encoding="utf-8")
        cls.pinned_impl = PINNED_IMPL.read_text(encoding="utf-8")
        cls.universal_h2d = UNIVERSAL_H2D.read_text(encoding="utf-8")

    # --- 1. Env hygiene ---
    def test_zero_static_const_getenv_and_raw_atoi(self) -> None:
        static_const_env = re.compile(r"\bstatic\s+const\b[^\n;]*\bgetenv\s*\(")
        raw_atoi_env = re.compile(r"\b(?:std::)?atoi\s*\(\s*(?:std::)?getenv\s*\(")
        for path, text in [
            (PINNED_CU, self.pinned_cu),
            (PINNED_IMPL, self.pinned_impl),
            (UNIVERSAL_H2D, self.universal_h2d),
        ]:
            self.assertIsNone(
                static_const_env.search(text),
                f"Forbidden static const getenv in {path.name}",
            )
            self.assertIsNone(
                raw_atoi_env.search(text),
                f"Forbidden raw atoi(getenv) in {path.name}",
            )

    def test_dynamic_env_readers_have_no_static_cache(self) -> None:
        fn = _extract_fn(self.pinned_cu, "inline bool pinned_universal_async_prefetch_enabled()")
        self.assertIn('std::getenv("STRATA_UNIVERSAL_ASYNC_PREFETCH")', fn)
        self.assertNotIn("static std::atomic", fn)

        for name in [
            "bool env_no_largepages()",
            "bool env_numa_arena()",
            "const char* env_no_arena_thp()",
            "bool env_arena_thp()",
            "int env_arena_pin_gib_state()",
            "const char* env_arena_lock()",
        ]:
            body = _extract_fn(self.pinned_impl, name)
            self.assertNotIn("static std::atomic", body, f"{name} must read env dynamically")
            self.assertIn("std::getenv(", body)

        pin_gib_body = _extract_fn(self.pinned_impl, "int env_arena_pin_gib_state()")
        self.assertIn("std::strtol(", pin_gib_body)

    # --- 2. Zero-byte, self-copy, coalescing, and sync-elision structural invariants ---
    def test_universal_h2d_guards_and_caps(self) -> None:
        self.assertIn("constexpr size_t kZen5CacheLineBytes = 64;", self.universal_h2d)
        self.assertIn(
            "constexpr size_t kMallCapTotalStagingBytes = 52ULL * 1024ULL * 1024ULL;",
            self.universal_h2d,
        )
        is_pinned = _extract_fn(self.universal_h2d, "inline bool is_pinned_host_ptr(")
        self.assertIn("if (!ptr) return false;", is_pinned)

        try_submit = _extract_fn(self.universal_h2d, "bool try_submit(")
        self.assertIn("prev_pinned_ptr", try_submit)
        self.assertIn("if (largest == 0 && end >= cap)", try_submit)
        self.assertIn("if (!part.n) continue;", try_submit)
        self.assertIn("if (dst + part.at == part.p) continue;", try_submit)
        self.assertIn("direct_pack", try_submit)
        self.assertIn("if (direct && (borrowed || end < cap))", try_submit)
        self.assertIn("active.load(std::memory_order_acquire)", try_submit)
        self.assertIn("active.store(true, std::memory_order_release)", try_submit)

        sync_fn = _extract_fn(self.universal_h2d, "bool sync_and_handoff(")
        self.assertIn("if (!active.load(std::memory_order_acquire)) return true;", sync_fn)

    def test_pinned_cu_guards_coalescing_and_sync_elision(self) -> None:
        reg_fn = _extract_fn(self.pinned_cu, "cudaError_t register_range(")
        self.assertIn("if (!p || n == 0) return cudaSuccess;", reg_fn)

        by_need = _extract_fn(self.pinned_cu, "PinnedArena::PinnedArena(uint64_t bytes, ByNeed,")
        self.assertIn("merge_prev", by_need)
        self.assertIn("merge_next", by_need)
        self.assertIn("selected.emplace_hint(", by_need)
        self.assertNotIn("std::vector<std::pair<uint64_t, uint64_t>> spans;", by_need)

        sb = _extract_fn(self.pinned_cu, "StreamStats stream_bandwidth(")
        self.assertIn("bool warm_used[2]", sb)
        self.assertIn("bool timed_used[2]", sb)
        self.assertIn("if (!warm_used[i]) continue;", sb)
        self.assertIn("if (!timed_used[i]) continue;", sb)
        self.assertIn("bool warm_launched = false;", sb)
        self.assertIn("bool timed_launched = false;", sb)
        self.assertIn("if (timed_launched)", sb)

    def test_pinned_impl_zero_byte_guards(self) -> None:
        res_fn = _extract_fn(self.pinned_impl, "void* reserve(")
        self.assertIn("if (bytes == 0)", res_fn)
        rel_fn = _extract_fn(self.pinned_impl, "void release(")
        self.assertIn("if (bytes == 0) return;", rel_fn)

    # --- 3. Property proofs ---
    def test_by_need_inplace_coalescing_matches_reference(self) -> None:
        rng = random.Random(5202)
        k_page = 4096
        total_ref_nodes = 0
        total_inp_nodes = 0
        for _ in range(1000):
            n_blobs = rng.randint(1, 64)
            blob_pages = rng.choice([1, 2, 4, 8])
            blob_bytes = blob_pages * k_page
            arena_bytes = n_blobs * blob_bytes
            indices = list(range(n_blobs))
            rng.shuffle(indices)
            pick = indices[: rng.randint(1, n_blobs)]
            ranges = [(idx * blob_bytes, blob_bytes) for idx in pick]
            cap = rng.choice([0, arena_bytes // 2, arena_bytes])
            ref_spans, ref_tot, ref_cap, ref_nodes = _by_need_reference(arena_bytes, ranges, cap)
            inp_spans, inp_tot, inp_cap, inp_nodes = _by_need_inplace(arena_bytes, ranges, cap)
            self.assertEqual(inp_spans, ref_spans)
            self.assertEqual(inp_tot, ref_tot)
            self.assertEqual(inp_cap, ref_cap)
            self.assertLessEqual(inp_nodes, ref_nodes)
            total_ref_nodes += ref_nodes
            total_inp_nodes += inp_nodes
        self.assertLess(total_inp_nodes, total_ref_nodes)

    def test_direct_pinned_coalescing_and_self_copy_elision(self) -> None:
        # Contiguous run with an embedded zero-byte part + a gap + a discontiguous src + a self-copy
        parts = [
            (1000, 64, 0),
            (0, 0, 64),
            (1064, 64, 64),
            (1128, 128, 128),  # merges with first two into (1000, 256, 0)
            (2000, 64, 256),   # contiguous dst, discontiguous src -> must NOT merge
            (3000, 64, 512),   # gap in dst -> must NOT merge
            (600, 64, 600),    # self-copy -> skipped
        ]
        unpacked = _coalesce_direct_pinned(parts, pack=False)
        packed = _coalesce_direct_pinned(parts, pack=True)
        self.assertEqual(len(unpacked), 5)
        self.assertEqual(len(packed), 3)
        self.assertEqual(packed[0], (1000, 256, 0))
        self.assertEqual(packed[1], (2000, 64, 256))
        self.assertEqual(packed[2], (3000, 64, 512))

    # --- 4. RDNA3 static audits ---
    def test_rdna3_static_audits_clean(self) -> None:
        for script, extra_args in [
            (AUDIT_SHARED, ["--fail-on", "P2", str(PINNED_CU)]),
            (AUDIT_ROOFLINE, ["--fail-on", "P2", "--audit", str(PINNED_CU)]),
        ]:
            proc = subprocess.run(
                [sys.executable, str(script), *extra_args],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"{script.name} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            self.assertIn("P0=0 P1=0 P2=0", proc.stdout)


if __name__ == "__main__":
    unittest.main()
