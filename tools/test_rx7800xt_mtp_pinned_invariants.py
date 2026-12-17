#!/usr/bin/env python3
"""Hardware-free structural and safety invariant tests for R58 Stream 3:
MTP load/bind (`mtp_load_bind.inl`), prefill/draft (`mtp_prefill_draft.inl`),
and host pinned memory (`pinned_impl.inl`) on single AMD Radeon RX 7800 XT (gfx1101).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rx7800xt_test_helpers import (
    REPO_ROOT,
    assert_env_hygiene,
    extract_function_body,
    read_repo_text,
    strip_cpp_comments,
)

MTP_LOAD_BIND = REPO_ROOT / "engine" / "src" / "core" / "mtp_load_bind.inl"
MTP_PREFILL_DRAFT = REPO_ROOT / "engine" / "src" / "core" / "mtp_prefill_draft.inl"
PINNED_IMPL = REPO_ROOT / "engine" / "src" / "core" / "pinned_impl.inl"


def _fn(src: str, sig: str) -> str:
    return extract_function_body(src, sig, literal=True, include_signature=True)


def _model_pin_gib_state(raw: str | None) -> int:
    """Reference model matching pinned_impl.inl env_arena_pin_gib_state()."""
    int_max = (1 << 31) - 1
    if raw is None or raw == "":
        return -4
    if raw == "none":
        return -3
    if raw == "auto":
        return -2
    s = raw.lstrip()
    sign = 1
    if s.startswith("-"):
        sign = -1
        s = s[1:]
    elif s.startswith("+"):
        s = s[1:]
    digits = []
    for ch in s:
        if ch.isdigit():
            digits.append(ch)
        else:
            break
    if not digits:
        return 0
    val = sign * int("".join(digits))
    if val < 0:
        return -1
    if val > int_max:
        return int_max
    return val


class TestR58MtpPinnedInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lb = strip_cpp_comments(read_repo_text(MTP_LOAD_BIND))
        cls.pf = strip_cpp_comments(read_repo_text(MTP_PREFILL_DRAFT))
        cls.pi = strip_cpp_comments(read_repo_text(PINNED_IMPL))

    def test_env_hygiene_across_all_three_files(self) -> None:
        assert_env_hygiene(
            self,
            {
                MTP_LOAD_BIND: self.lb,
                MTP_PREFILL_DRAFT: self.pf,
                PINNED_IMPL: self.pi,
            },
        )

    def test_query_before_synchronize_helpers_and_exclusivity(self) -> None:
        stream_fn = _fn(self.lb, "inline cudaError_t mtp_stream_sync_status(")
        self.assertIn("cudaStreamQuery(stream)", stream_fn)
        self.assertIn("cudaErrorNotReady", stream_fn)
        self.assertIn("cudaStreamSynchronize(stream)", stream_fn)
        self.assertLess(
            stream_fn.index("cudaStreamQuery(stream)"),
            stream_fn.index("cudaStreamSynchronize(stream)"),
        )

        event_fn = _fn(self.lb, "inline bool mtp_event_sync(")
        self.assertIn("cudaEventQuery(ev)", event_fn)
        self.assertIn("cudaErrorNotReady", event_fn)
        self.assertIn("cudaEventSynchronize(ev)", event_fn)
        self.assertLess(
            event_fn.index("cudaEventQuery(ev)"),
            event_fn.index("cudaEventSynchronize(ev)"),
        )

        # Every stream/event sync in both MTP files routes through the Query-before-Sync helpers.
        self.assertEqual(self.lb.count("cudaStreamSynchronize("), 1)
        self.assertEqual(self.lb.count("cudaEventSynchronize("), 1)
        self.assertEqual(self.pf.count("cudaStreamSynchronize("), 0)
        self.assertEqual(self.pf.count("cudaEventSynchronize("), 0)

    def test_mtp_load_bind_overflow_zero_byte_and_rollback(self) -> None:
        q4_dense = _fn(self.lb, "bool MtpDrafter::make_q4_dense(")
        self.assertIn("t.rows < 0 || t.cols < 0 || (t.cols % 32) != 0", q4_dense)
        self.assertIn("if (total == 0) return true;", q4_dense)
        self.assertLess(
            q4_dense.index("if (total == 0) return true;"),
            q4_dense.index("std::vector<uint8_t> host("),
        )
        self.assertIn("cudaFree(dense4_);", q4_dense)

        q4_head = _fn(self.lb, "bool MtpDrafter::make_q4_head(")
        self.assertIn("n_dvocab_ <= 0 || chunk <= 0", q4_head)
        self.assertIn("if (count > 0 &&", q4_head)

        load_fn = _fn(self.lb, "bool MtpDrafter::load(")
        self.assertIn("if (dense_bytes == 0 || dense_bytes > SIZE_MAX)", load_fn)
        self.assertIn("if (sb == 0 || sb > SIZE_MAX)", load_fn)
        self.assertIn("if (count.used == 0 || count.used > SIZE_MAX)", load_fn)
        self.assertIn("(uint64_t) cap_ > (uint64_t(SIZE_MAX) / sizeof(int32_t)) / T", load_fn)
        self.assertIn("cudaFree(dense_);", load_fn)
        self.assertIn("cudaFree(experts_);", load_fn)
        self.assertIn("cudaFree(arena_);", load_fn)

        top2_fn = _fn(self.lb, "void MtpDrafter::record_top2(")
        self.assertIn("if (nv <= 0 || head_logits_ == nullptr", top2_fn)

        exp_bytes_fn = _fn(self.lb, "uint64_t MtpDrafter::experts_bytes()")
        self.assertIn("UINT64_MAX / expert_blob_bytes_", exp_bytes_fn)

        lend_fn = _fn(self.lb, "bool MtpDrafter::experts_lend(")
        self.assertIn("if (bytes > SIZE_MAX)", lend_fn)

        coupled_fn = _fn(self.lb, "bool MtpDrafter::setup_coupled(")
        self.assertIn("auto rollback_coupled = [&]()", coupled_fn)
        self.assertGreaterEqual(coupled_fn.count("rollback_coupled();"), 5)
        self.assertIn("SIZE_MAX / sizeof(int32_t)", coupled_fn)

        bind_fn = _fn(self.lb, "bool MtpDrafter::bind(")
        self.assertIn("auto rollback_draft_head = [&]()", bind_fn)
        self.assertGreaterEqual(bind_fn.count("rollback_draft_head();"), 4)
        self.assertLess(
            bind_fn.index("const auto compact_trial = mtp_front_trial(compact_flag);"),
            bind_fn.index("const bool full_head = full_head_env();"),
        )

    def test_mtp_prefill_draft_direct_pinned_staging_and_hot_env_hoist(self) -> None:
        ensure_fn = _fn(self.pf, "bool ensure_pf_dev_buf(")
        self.assertIn("rows < 0 || per_row <= 0", ensure_fn)
        self.assertIn("if (need == 0 || pf_cap >= need) return true;", ensure_fn)

        reserve_fn = _fn(self.pf, "bool MtpDrafter::reserve_prefill(")
        self.assertIn("if (ring_bytes > 0 && !pf_ring_.reserve(ring_bytes))", reserve_fn)

        prefill_fn = _fn(self.pf, "bool MtpDrafter::prefill(")
        # Both compact and non-compact E-4 paths stage directly into pf_ring_.acquire()
        self.assertEqual(prefill_fn.count("pf_ring_.acquire(bytes)"), 2)
        self.assertEqual(prefill_fn.count("pf_ring_.submit("), 2)
        self.assertNotIn("pf_ring_.h2d(", prefill_fn)

        draft_fn = _fn(self.pf, "bool MtpDrafter::draft(")
        self.assertEqual(draft_fn.count("mtp_distill::capture_path()"), 1)
        self.assertIn("if (dth) g_dt.init();", draft_fn)
        self.assertIn(
            "const bool skip_tail_sync = zero_sync && !dt && !g_mp.on && !force_on_ && !distill_cap && all_ready;",
            draft_fn,
        )

        stage_fn = _fn(self.pf, "bool MtpDrafter::stage_source_R(")
        self.assertIn("window_R_ == nullptr", stage_fn)

        first_fn = _fn(self.pf, "bool MtpDrafter::draft_first(")
        self.assertIn("window_R_ == nullptr", first_fn)

    def test_pinned_impl_overflow_guards_and_negative_pin_gib_clamp(self) -> None:
        pin_fn = _fn(self.pi, "int env_arena_pin_gib_state()")
        self.assertLess(
            pin_fn.index("if (parsed < 0) return -1;"),
            pin_fn.index("if (errno == ERANGE || parsed > (long) INT_MAX) return INT_MAX;"),
        )
        # Verify negative overflow clamps to -1, positive overflow clamps to INT_MAX
        self.assertEqual(_model_pin_gib_state(None), -4)
        self.assertEqual(_model_pin_gib_state(""), -4)
        self.assertEqual(_model_pin_gib_state("none"), -3)
        self.assertEqual(_model_pin_gib_state("auto"), -2)
        self.assertEqual(_model_pin_gib_state("-999999999999999999999999"), -1)
        self.assertEqual(_model_pin_gib_state("-1"), -1)
        self.assertEqual(_model_pin_gib_state("0"), 0)
        self.assertEqual(_model_pin_gib_state("16"), 16)
        self.assertEqual(_model_pin_gib_state("999999999999999999999999"), (1 << 31) - 1)

        pread_fn = _fn(self.pi, "size_t pread_some(")
        self.assertIn("if (n == 0) return 0;", pread_fn)
        self.assertIn("buf == nullptr || off < 0", pread_fn)
        self.assertIn("(std::numeric_limits<off_t>::max)()", pread_fn)

        pwrite_fn = _fn(self.pi, "bool pwrite_exact(")
        self.assertIn("if (n == 0) return true;", pwrite_fn)
        self.assertIn("buf == nullptr || off < 0", pwrite_fn)
        self.assertIn("(std::numeric_limits<off_t>::max)()", pwrite_fn)

        reserve_fn = _fn(self.pi, "void* reserve(")
        self.assertIn("UINT64_MAX / 512u", reserve_fn)
        self.assertIn("max_map - kAlign", reserve_fn)
        self.assertIn("arena size overflows SIZE_T", reserve_fn)

        touch_fn = _fn(self.pi, "void touch_numa_slice_pages(")
        self.assertIn("if (base == nullptr || workers_per_node <= 0) return;", touch_fn)
        self.assertIn("if (fm.up_off > fm.down_off || fm.down_off > blob) continue;", touch_fn)


if __name__ == "__main__":
    unittest.main()
