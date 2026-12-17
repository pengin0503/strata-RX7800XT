#!/usr/bin/env python3
"""Hardware-free invariants for R58 Stream 4: multi-turn conversation disk cache,
snapshot save/restore, and session execution paths on RX 7800 XT (gfx1101, 16 GiB VRAM).

Covers:
  - engine/src/core/conversation_disk.cpp
  - engine/src/core/conversation_snapshot.cpp
  - engine/src/core/session.cpp
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rx7800xt_test_helpers import (
    REPO_ROOT as ROOT,
    assert_env_hygiene,
    extract_function_body,
    read_repo_text,
    strip_cpp_comments,
)

CONV_DISK_CPP = ROOT / "engine" / "src" / "core" / "conversation_disk.cpp"
CONV_SNAPSHOT_CPP = ROOT / "engine" / "src" / "core" / "conversation_snapshot.cpp"
SESSION_CPP = ROOT / "engine" / "src" / "core" / "session.cpp"
_RE_ATOL_FAMILY = re.compile(r"\b(?:std::)?a(?:toi|tol|toll)\s*\(")


class TestStream4EnvHygiene(unittest.TestCase):
    def test_zero_static_getenv_and_raw_atoi_across_owned_files(self) -> None:
        assert_env_hygiene(
            self,
            (CONV_DISK_CPP, CONV_SNAPSHOT_CPP, SESSION_CPP),
            atoi_pattern=_RE_ATOL_FAMILY,
        )


class TestConversationDiskRobustnessAndHeadroom(unittest.TestCase):
    def setUp(self) -> None:
        self.src = strip_cpp_comments(read_repo_text(CONV_DISK_CPP))

    def test_stream_writer_and_reader_overflow_and_null_guards(self) -> None:
        write_body = extract_function_body(
            self.src, r"bool\s+write\s*\(\s*const\s+void\*\s+data,\s*size_t\s+n,\s*std::string&\s+err\s*\)"
        )
        self.assertIn("if (n == 0) return true;", write_body)
        self.assertIn("if (data == nullptr)", write_body)
        self.assertIn("if (n <= buf_cap_ - buf_used_)", write_body)
        self.assertNotIn("buf_used_ + n <= buf_cap_", write_body)

        finish_body = extract_function_body(
            self.src, r"bool\s+finish_and_publish\s*\([^)]*\)"
        )
        self.assertIn("if (patch_len > 0 && patch_data == nullptr)", finish_body)
        self.assertIn("std::numeric_limits<off_t>::max", finish_body)

        read_body = extract_function_body(
            self.src, r"bool\s+read_exact\s*\(\s*void\*\s+dst,\s*size_t\s+n,\s*std::string&\s+err\s*\)"
        )
        self.assertIn("if (n == 0) return true;", read_body)
        self.assertIn("if (dst == nullptr)", read_body)

    def test_prefix_frame_and_codec_overflow_and_null_guards(self) -> None:
        frame_body = extract_function_body(
            self.src, r"std::vector<uint8_t>\s+build_prefix_frame\s*\([^)]*\)"
        )
        self.assertIn("std::numeric_limits<uint32_t>::max", frame_body)
        self.assertIn("conversation_detail::product", frame_body)
        self.assertIn("length_sz > kMaxHeader", frame_body)

        decode_body = extract_function_body(
            self.src, r"bool\s+decode\s*\(\s*const\s+uint8_t\*\s+raw,\s*size_t\s+raw_len"
        )
        self.assertIn("if (raw == nullptr && raw_len > 0) return false;", decode_body)

        comp_body = extract_function_body(self.src, r"bool\s+conversation_compress\s*\([^)]*\)")
        self.assertIn("if (src == nullptr) return false;", comp_body)
        self.assertIn("(n - 1) / kChunk + 1", comp_body)
        self.assertNotIn("(n + kChunk - 1) / kChunk", comp_body)

        decomp_body = extract_function_body(self.src, r"bool\s+conversation_decompress\s*\([^)]*\)")
        self.assertIn("if (src == nullptr || dst == nullptr) return false;", decomp_body)

    def test_dangling_ref_fix_in_place_lru_rotate_and_shrink_to_fit(self) -> None:
        save_body = extract_function_body(self.src, r"bool\s+ConversationDisk::save_impl\s*\([^)]*\)")
        self.assertIn("prefix_frame.empty()", save_body)
        self.assertIn("const fs::path doomed = e.path;", save_body)
        self.assertIn("remove_file_locked(doomed);", save_body)
        self.assertNotIn("remove_file_locked(e.path);", save_body)
        self.assertIn("e.path = std::move(path);", save_body)

        touch_path = extract_function_body(
            self.src, r"void\s+ConversationDisk::touch_path_locked\s*\([^)]*\)"
        )
        self.assertIn("std::rotate(it, it + 1, entries_.end())", touch_path)
        self.assertNotIn("entries_.erase(", touch_path)

        touch_idx = extract_function_body(
            self.src, r"void\s+ConversationDisk::touch\s*\(\s*size_t\s+index\s*\)"
        )
        self.assertIn("std::rotate(it, it + 1, entries_.end())", touch_idx)
        self.assertNotIn("entries_.erase(", touch_idx)

        close_body = extract_function_body(self.src, r"void\s+ConversationDisk::close\s*\(\s*\)")
        self.assertIn("entries_.shrink_to_fit();", close_body)
        self.assertIn("queue_.shrink_to_fit();", close_body)
        self.assertIn("finished_paths_.shrink_to_fit();", close_body)

        expire_body = extract_function_body(
            self.src, r"size_t\s+conversation_folder_expire\s*\([^)]*\)"
        )
        self.assertIn("kept.push_back(std::move(f));", expire_body)
        self.assertIn("if (!add(left, fbytes))", expire_body)

        open_body = extract_function_body(self.src, r"bool\s+ConversationDisk::open\s*\([^)]*\)")
        self.assertIn("e.path = std::move(found.path);", open_body)
        self.assertLess(
            open_body.index("require_explicit_opt_in(options, &error)"),
            open_body.index("ensure_secure_cache_dir(options.dir, error)"),
        )


class TestConversationSnapshotOverlapAndOverflow(unittest.TestCase):
    def setUp(self) -> None:
        self.src = strip_cpp_comments(read_repo_text(CONV_SNAPSHOT_CPP))

    def test_restore_kv_parts_overlaps_pooled_h2d_and_guards_null_dst(self) -> None:
        body = extract_function_body(self.src, r"bool\s+restore_kv_parts\s*\([^)]*\)")
        h2d_pos = body.index("src[4]->visit(0, sizes[4]")
        memcpy_pos = body.index("if (!host_spans.empty()) parallel_host_memcpy(host_spans);")
        self.assertLess(
            h2d_pos,
            memcpy_pos,
            "GPU pooled-index H2D must be queued before parallel CPU host memcpy for overlap",
        )
        self.assertIn("if (!dst[4])", body)
        self.assertGreaterEqual(body.count("if (!dst[i])"), 3)
        self.assertIn("host_spans.clear();", body)

    def test_layout_vram_take_parallel_memcpy_and_residency_overflow_guards(self) -> None:
        layout_body = extract_function_body(
            self.src, r"bool\s+layout\s*\(\s*const\s+QsaState&\s+st,"
        )
        self.assertIn("(index && s.idx_block <= 0)", layout_body)

        take_body = extract_function_body(self.src, r"VramKvSlot\*\s+vram_kv_take\s*\([^)]*\)")
        self.assertIn("conversation_detail::add(held, v.slots[i]->cap)", take_body)

        memcpy_body = extract_function_body(
            self.src, r"void\s+parallel_host_memcpy\s*\([^)]*\)"
        )
        self.assertIn("(s.n - 1) / kChunk + 1", memcpy_body)
        self.assertNotIn("(s.n + kChunk - 1) / kChunk", memcpy_body)
        self.assertIn("conversation_detail::add(needed, parts)", memcpy_body)

        res_body = extract_function_body(self.src, r"bool\s+copy_residency\s*\([^)]*\)")
        self.assertIn("conversation_detail::product(per_slot", res_body)
        self.assertIn("conversation_detail::product(page_table_bytes", res_body)


class TestSessionDispatchGuardsAndHeadroom(unittest.TestCase):
    def setUp(self) -> None:
        self.src = strip_cpp_comments(read_repo_text(SESSION_CPP))

    def test_overflow_safe_parts_bytes_and_gdn_geometry_guards(self) -> None:
        self.assertIn("checked_mul_size(", self.src)

        gdn_off = extract_function_body(
            self.src, r"inline\s+uint64_t\s+gdn_conv_offset_floats\s*\([^)]*\)"
        )
        self.assertIn("if (g.ssm_state_size <= 0 || g.ssm_v_heads <= 0) return 0;", gdn_off)

        gdn_sz = extract_function_body(
            self.src, r"inline\s+uint64_t\s+gdn_state_floats\s*\([^)]*\)"
        )
        self.assertIn("g.ssm_conv_channels > 0", gdn_sz)

        loop_body = extract_function_body(self.src, r"bool\s+session_loop\s*\([^)]*\)")
        self.assertIn("if (k < 0 || n_embd < 0)", loop_body)
        self.assertIn("s.dispatch.parts_bytes", loop_body)
        self.assertIn("checked_mul_size(", loop_body)
        self.assertIn("if (parts_bytes > 0u)", loop_body)

    def test_zero_byte_copy_guards_capture_guard_and_scratch_shrink(self) -> None:
        post_body = extract_function_body(self.src, r"bool\s+finish_layer_post\s*\([^)]*\)")
        self.assertIn("if (parts_bytes > 0u)", post_body)

        zero_body = extract_function_body(self.src, r"void\s+session_zero\s*\([^)]*\)")
        self.assertIn("if (s.block.R != nullptr && embd_bytes > 0u)", zero_body)
        self.assertIn("if (res_bytes > 0u) cudaMemsetAsync", zero_body)
        self.assertIn("if (gdn_bytes > 0u) cudaMemsetAsync", zero_body)
        self.assertIn("if (s.ple_hist != nullptr && ple_hist_bytes() > 0u)", zero_body)

        stage_body = extract_function_body(self.src, r"void\s+stage_token\s*\([^)]*\)")
        self.assertIn("if (copy_bytes > 0u && src != nullptr)", stage_body)
        self.assertIn("qsa_base[j].host_pos != src", stage_body)

        cap_body = extract_function_body(self.src, r"bool\s+session_capture\s*\([^)]*\)")
        self.assertIn("if (g.n_layers < 0)", cap_body)

        init_body = extract_function_body(self.src, r"bool\s+SessionLoopScratch::init\s*\([^)]*\)")
        self.assertIn("if (parts_bytes > 0u) std::memset(y_miss, 0, parts_bytes);", init_body)

        free_body = extract_function_body(self.src, r"void\s+SessionLoopScratch::free\s*\(\s*\)")
        self.assertIn("alesha_host_r.clear();", free_body)
        self.assertIn("alesha_host_r.shrink_to_fit();", free_body)


class TestMathEquivalence(unittest.TestCase):
    def test_overflow_free_ceil_div_and_lru_rotate_equivalence(self) -> None:
        for chunk in (1, 16, 4096, 4 << 20):
            for n in (1, 2, chunk - 1 if chunk > 1 else 1, chunk, chunk + 1, 3 * chunk - 1, 3 * chunk):
                self.assertEqual((n - 1) // chunk + 1, (n + chunk - 1) // chunk)

        # Verify in-place rotate matches erase + push_back for every index.
        for length in range(1, 7):
            for idx in range(length):
                ref = list(range(length))
                val = ref.pop(idx)
                ref.append(val)

                rot = list(range(length))
                if idx + 1 < length:
                    rot[idx:] = rot[idx + 1 :] + [rot[idx]]
                self.assertEqual(rot, ref)


if __name__ == "__main__":
    unittest.main()
