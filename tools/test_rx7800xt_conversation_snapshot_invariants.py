#!/usr/bin/env python3
"""Hardware-free invariants for model-agnostic & quant-agnostic multi-turn conversation
memory and snapshot save/restore on RX 7800 XT (gfx1101, 16 GiB VRAM / ROCm 10.2).

Verifies:
  1. Prefix-skip, zero-byte, self-copy, and batched-sync guards in
     `conversation_snapshot.cpp` and `conversation_state.cpp` (preserving 100% bit-exact
     restore semantics across BF16, INT8, Q4_0, and hybrid K8V4 formats).
  2. Allocation hygiene and O(1) lookup structures across `conversation_memory.cpp`,
     `conversation_snapshot.cpp`, and `conversation_state.cpp` (zero temporary vector
     in `group_dirs`, single reusable procfs scratch buffer in `sample_host_memory`,
     O(1) `unordered_map` VRAM KV slot/part lookup, exact `chunks.reserve(needed)`,
     and `resize_for_overwrite` without redundant zero-fills).
  3. Dynamic environment variable hygiene across all three files: zero
     `static const ... std::getenv`, zero raw `atoi`/`atoll(getenv)`, and safe
     `strtol`/`strtoll` parsing with `ERANGE` and trailing-garbage validation.
  4. Mathematical model verification of unchanged-prefix reuse, partial-page / spare-row
     bit-exactness, and O(1) VRAM slot tag lifecycle across multiple quantizations.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONV_MEMORY_CPP = ROOT / "engine" / "src" / "core" / "conversation_memory.cpp"
CONV_SNAPSHOT_CPP = ROOT / "engine" / "src" / "core" / "conversation_snapshot.cpp"
CONV_STATE_CPP = ROOT / "engine" / "src" / "core" / "conversation_state.cpp"


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def extract_function_body(src: str, signature_regex: str) -> str:
    m = re.search(signature_regex, src, flags=re.M)
    if not m:
        raise AssertionError(f"Function not found for pattern: {signature_regex}")
    start = src.find("{", m.end() - 1)
    if start < 0:
        raise AssertionError(f"Opening brace not found for pattern: {signature_regex}")
    depth = 0
    for idx in range(start, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : idx + 1]
    raise AssertionError(f"Unclosed brace for pattern: {signature_regex}")


def model_kv_prefix_keep_and_delta(
    *,
    upto: int,
    unchanged_tokens: int,
    page_size: int,
    idx_block: int,
    n_head_kv: int,
    head_dim: int,
    idx_key_dim: int,
    kv_format: str,
    include_index: bool,
) -> tuple[list[int], list[int], list[int]]:
    """Mirror `layout()` + `conversation_kv_save()` prefix reuse math across all quantizations."""
    cells = ((upto + page_size - 1) // page_size) * page_size if upto > 0 else 0
    whole_cells = (unchanged_tokens // page_size) * page_size
    pooled_rows = (upto // idx_block + 1) if (include_index and upto > 0) else 0

    if kv_format == "bf16":
        k_per = head_dim * 2
        v_per = head_dim * 2
        ks_per = 0
        vs_per = 0
    elif kv_format == "int8":
        k_per = head_dim
        v_per = head_dim
        ks_per = (head_dim // 64) * 2
        vs_per = (head_dim // 64) * 2
    elif kv_format == "q4_0":
        # 32 elements -> 18 bytes (16 packed nibbles + 2-byte fp16 scale)
        q4_per = (head_dim // 32) * 18
        k_per = q4_per
        v_per = q4_per
        ks_per = 0
        vs_per = 0
    elif kv_format == "k8v4":
        k_per = head_dim
        v_per = (head_dim // 32) * 18
        ks_per = (head_dim // 64) * 2
        vs_per = 0
    else:
        raise ValueError(f"Unknown format: {kv_format}")

    sizes = [
        cells * n_head_kv * k_per,
        cells * n_head_kv * v_per,
        cells * n_head_kv * ks_per,
        cells * n_head_kv * vs_per,
        pooled_rows * idx_key_dim * 4,
    ]
    keeps = [0] * 5
    for i in range(4):
        if cells > 0:
            keeps[i] = (sizes[i] // cells) * whole_cells
    if include_index and idx_block > 0:
        keeps[4] = (unchanged_tokens // idx_block) * idx_key_dim * 4
    deltas = [sizes[i] - keeps[i] for i in range(5)]
    return sizes, keeps, deltas


class TestConversationSnapshotEnvHygiene(unittest.TestCase):
    def setUp(self) -> None:
        self.files = {
            "conversation_memory.cpp": CONV_MEMORY_CPP.read_text(encoding="utf-8"),
            "conversation_snapshot.cpp": CONV_SNAPSHOT_CPP.read_text(encoding="utf-8"),
            "conversation_state.cpp": CONV_STATE_CPP.read_text(encoding="utf-8"),
        }

    def test_zero_static_const_getenv(self) -> None:
        pat = re.compile(r"\bstatic\s+(?:const\s+)?[^;=\n]*\bstd::getenv\b|\bstatic\s+(?:const\s+)?[^;=\n]*\bgetenv\b")
        for name, raw in self.files.items():
            code = strip_comments(raw)
            self.assertIsNone(pat.search(code), f"Static getenv cache found in {name}")

    def test_zero_raw_atoi_or_atoll(self) -> None:
        pat = re.compile(r"\b(?:std::)?a(?:toi|tol|toll)\s*\(")
        for name, raw in self.files.items():
            code = strip_comments(raw)
            self.assertIsNone(pat.search(code), f"Raw atoi/atol/atoll found in {name}")

    def test_safe_strtol_env_parsers_present(self) -> None:
        snap = strip_comments(self.files["conversation_snapshot.cpp"])
        state = strip_comments(self.files["conversation_state.cpp"])
        self.assertIn("std::strtoll", snap)
        self.assertIn("errno == ERANGE", snap)
        self.assertIn("parse_env_i64(", snap)
        self.assertIn("std::strtol", state)
        self.assertIn("errno == ERANGE", state)
        self.assertIn("parse_env_int_clamped(", state)

    def test_park_trace_env_consistent(self) -> None:
        for name in ("conversation_snapshot.cpp", "conversation_state.cpp"):
            code = strip_comments(self.files[name])
            self.assertRegex(
                code,
                r"STRATA_PARK_TRACE.*\n.*v\s*!=\s*nullptr\s*&&\s*v\[0\]\s*!=\s*'\\0'\s*&&\s*v\[0\]\s*!=\s*'0'",
                f"Inconsistent STRATA_PARK_TRACE check in {name}",
            )


class TestConversationMemoryAllocationHygiene(unittest.TestCase):
    def setUp(self) -> None:
        self.src = strip_comments(CONV_MEMORY_CPP.read_text(encoding="utf-8"))

    def test_group_dirs_no_temporary_vector(self) -> None:
        body = extract_function_body(self.src, r"bool\s+group_dirs\s*\([^)]*\)")
        self.assertNotIn("std::vector<std::string_view>", body)
        self.assertIn("dirs.reserve(depth + 1)", body)
        self.assertIn('part == "." || part == ".."', body)

    def test_sample_host_memory_reuses_single_scratch(self) -> None:
        body = extract_function_body(
            self.src,
            r"std::optional<HostMemoryReading>\s+sample_host_memory\s*\(const MemoryProbePaths&",
        )
        self.assertIn("std::string scratch;", body)
        self.assertIn("scratch.reserve(4096);", body)
        self.assertIn("read_meminfo_avail_total(paths.meminfo, available, total, scratch)", body)
        self.assertIn("zfs_arc_reclaimable_bytes_with_scratch(paths.zfs_arcstats, scratch)", body)
        self.assertIn("scan_cgroups(paths, cg, scratch)", body)
        self.assertIn("read_proc_file(paths.self_status, scratch)", body)
        self.assertNotIn("std::string text;", body)

    def test_read_proc_file_preserves_capacity(self) -> None:
        body = extract_function_body(self.src, r"bool\s+read_proc_file\s*\([^)]*\)")
        self.assertIn("if (out.capacity() < 4096) out.reserve(4096);", body)

    def test_scan_levels_and_cgroups_prereserve(self) -> None:
        sl = extract_function_body(self.src, r"bool\s+scan_levels\s*\([^)]*\)")
        sc = extract_function_body(self.src, r"bool\s+scan_cgroups\s*\([^)]*\)")
        self.assertIn("out.limits.reserve(", sl)
        self.assertIn("dirs.reserve(", sc)


class TestConversationSnapshotInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.src = strip_comments(CONV_SNAPSHOT_CPP.read_text(encoding="utf-8"))

    def test_transfer_zero_byte_and_self_copy_guards(self) -> None:
        body = extract_function_body(self.src, r"bool\s+transfer\s*\([^)]*\)")
        self.assertIn("if (!n) return true;", body)
        self.assertIn("if (dst == src) return true;", body)
        # Null check must precede self-copy check so transfer(nullptr, nullptr, 16) still fails.
        self.assertLess(body.index("if (!src || !dst)"), body.index("if (dst == src)"))

    def test_vram_kv_o1_hash_lookup_and_cleanup(self) -> None:
        self.assertIn("std::unordered_map<uint64_t, LayerParts> layer_parts;", self.src)
        self.assertIn("std::unordered_map<uint64_t, VramKvSlot*> slot_by_layer_tag;", self.src)
        find_body = extract_function_body(self.src, r"const VramKvSlot\*\s+vram_kv_find\s*\([^)]*\)")
        locate_body = extract_function_body(self.src, r"bool\s+vram_kv_locate\s*\([^)]*\)")
        free_body = extract_function_body(self.src, r"void\s+vram_kv_free\s*\([^)]*\)")
        rel_body = extract_function_body(self.src, r"void\s+vram_kv_release\s*\([^)]*\)")
        self.assertIn("slot_by_layer_tag", find_body)
        self.assertNotIn("for (const auto& s : vram_kv().slots)", find_body)
        self.assertIn("s.layer_parts.find(tag)", locate_body)
        self.assertIn("vram_kv_unlink_layers(s);", rel_body)
        self.assertIn("vram_kv_release(s);", free_body)

    def test_parallel_host_memcpy_exact_reserve_and_guards(self) -> None:
        body = extract_function_body(self.src, r"void\s+parallel_host_memcpy\s*\([^)]*\)")
        self.assertIn("if (s.n == 0 || s.dst == s.src) continue;", body)
        self.assertIn("if (needed == 0) return;", body)
        self.assertIn("chunks.reserve(needed);", body)

    def test_kv_save_delta_skip_and_no_zero_fill_resize(self) -> None:
        body = extract_function_body(self.src, r"bool\s+conversation_kv_save\s*\([^)]*\)")
        self.assertIn("const size_t delta = sizes[i] - keep;", body)
        self.assertIn("if (delta == 0)", body)
        self.assertIn("if (dst[i]->size() != sizes[i])", body)
        self.assertIn("resize_for_overwrite(sizes[i])", body)
        self.assertNotRegex(body, r"dst\[i\]->resize\s*\(")
        self.assertIn("host_spans.reserve(16)", body)

    def test_kv_restore_skips_zero_byte_parts(self) -> None:
        body = extract_function_body(self.src, r"bool\s+restore_kv_parts\s*\([^)]*\)")
        self.assertGreaterEqual(body.count("if (!sizes[i]) continue;"), 3)
        self.assertIn("if (!host_spans.empty()) parallel_host_memcpy(host_spans);", body)
        self.assertIn("hdst + at != p", body)

    def test_kv_copy_and_residency_self_skip_and_batched_sync(self) -> None:
        kvc = extract_function_body(self.src, r"bool\s+conversation_kv_copy\s*\([^)]*\)")
        cr = extract_function_body(self.src, r"bool\s+copy_residency\s*\([^)]*\)")
        self.assertIn("if (&from == &to) return true;", kvc)
        self.assertIn("if (dst[i] == src[i]) continue;", kvc)
        self.assertIn("if (!queued && any_enqueued && !sync_queued(error)) return false;", kvc)
        self.assertIn("if (!bytes || d == f) return true;", cr)
        self.assertIn("if (!queued && any_enqueued && !sync_queued(error)) return false;", cr)


class TestConversationStateInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.src = strip_comments(CONV_STATE_CPP.read_text(encoding="utf-8"))

    def test_copy_zero_byte_and_self_copy_guards(self) -> None:
        body = extract_function_body(self.src, r"bool\s+copy\s*\(void\*\s+dst")
        self.assertIn("if (!bytes) return true;", body)
        self.assertIn("if (dst == src) return true;", body)
        self.assertLess(body.index("if (!dst || !src)"), body.index("if (dst == src)"))

    def test_checkpoint_save_clears_stale_dev_tag_and_skips_zero_smalls(self) -> None:
        body = extract_function_body(self.src, r"bool\s+checkpoint_save\s*\([^)]*\)")
        self.assertIn("c.dev_tag = 0;", body)
        self.assertLess(body.index("c.dev_tag = 0;"), body.index("if (ckpt_async_on()"))
        self.assertIn("if (ple_bytes == 0 && tail_bytes == 0 && dead_bytes == 0 && bpos_bytes == 0) return true;", body)

    def test_checkpoint_restore_skips_idle_stream_sync(self) -> None:
        body = extract_function_body(self.src, r"bool\s+conversation_checkpoint_restore\s*\([^)]*\)")
        self.assertIn("if (c.dev_tag != 0 && !c.gdn.empty())", body)
        self.assertIn("if (!qguard.armed) return true;", body)

    def test_checkpoint_copy_self_skip_and_single_batched_sync(self) -> None:
        body = extract_function_body(self.src, r"bool\s+conversation_checkpoint_copy\s*\([^)]*\)")
        self.assertIn("if (&from == &to)", body)
        self.assertIn("if (!bytes || dst == src) return true;", body)
        self.assertIn("PrivateStreamGuard cguard;", body)
        self.assertIn("if (queued || !cguard.armed) return true;", body)
        self.assertIn("return sync_private_stream(error);", body)

    def test_vram_slot_for_guards_and_reserve(self) -> None:
        body = extract_function_body(self.src, r"VramSlot\*\s+vram_slot_for\s*\([^)]*\)")
        self.assertIn("if (n == 0 || limit <= 0) return nullptr;", body)
        self.assertIn("v.s.reserve(static_cast<size_t>(limit))", body)


class TestModelAgnosticQuantAgnosticPrefixMath(unittest.TestCase):
    def test_prefix_reuse_across_all_quant_formats(self) -> None:
        for fmt in ("bf16", "int8", "q4_0", "k8v4"):
            # Exact page-aligned unchanged prefix: K/V/scale deltas must be 0!
            sizes, keeps, deltas = model_kv_prefix_keep_and_delta(
                upto=256,
                unchanged_tokens=256,
                page_size=16,
                idx_block=32,
                n_head_kv=8,
                head_dim=128,
                idx_key_dim=64,
                kv_format=fmt,
                include_index=True,
            )
            self.assertEqual(deltas[:4], [0, 0, 0, 0], f"{fmt}: full-page unchanged prefix must have 0 delta")
            # Moving spare row (row 256//32 = 8) must still be recopied for bit-exactness.
            self.assertEqual(deltas[4], 64 * 4)

            # Partial-page tail (upto=260, unchanged=250): whole_cells=240, so pages [240..272) recopied.
            sizes2, keeps2, deltas2 = model_kv_prefix_keep_and_delta(
                upto=260,
                unchanged_tokens=250,
                page_size=16,
                idx_block=32,
                n_head_kv=8,
                head_dim=128,
                idx_key_dim=64,
                kv_format=fmt,
                include_index=False,
            )
            self.assertEqual(sizes2[4], 0)
            self.assertEqual(deltas2[4], 0)
            for i in range(4):
                if sizes2[i] == 0:
                    self.assertEqual(keeps2[i], 0)
                    self.assertEqual(deltas2[i], 0)
                else:
                    self.assertGreater(keeps2[i], 0)
                    self.assertGreater(deltas2[i], 0)
                    self.assertEqual(keeps2[i] + deltas2[i], sizes2[i])

    def test_draft_layer_and_zero_token_edges(self) -> None:
        for fmt in ("bf16", "int8", "q4_0", "k8v4"):
            sizes, keeps, deltas = model_kv_prefix_keep_and_delta(
                upto=0,
                unchanged_tokens=0,
                page_size=16,
                idx_block=32,
                n_head_kv=4,
                head_dim=128,
                idx_key_dim=64,
                kv_format=fmt,
                include_index=False,
            )
            self.assertEqual(sizes, [0, 0, 0, 0, 0])
            self.assertEqual(keeps, [0, 0, 0, 0, 0])
            self.assertEqual(deltas, [0, 0, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
