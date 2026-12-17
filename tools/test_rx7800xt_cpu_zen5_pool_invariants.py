#!/usr/bin/env python3
"""Invariants for R59 Stream 7: Zen 5 AVX-512 CPU expert paths & thread-pool
dispatch, bounds/overflow safety, env hygiene, and teardown/reset invariants."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from rx7800xt_test_helpers import (  # noqa: E402
    assert_env_hygiene,
    extract_function_body,
    read_repo_text,
    strip_cpp_comments,
)

POOL_CPP = "engine/src/kernels/cpu/pool.cpp"
NATIVE_EXPERT_CPP = "engine/src/kernels/cpu/native_expert.cpp"
IQ_AVX512_CPP = "engine/src/kernels/cpu/iq_avx512.cpp"
KQ_AVX512_CPP = "engine/src/kernels/cpu/kq_avx512.cpp"

OWNED_CPP_FILES = (
    POOL_CPP,
    NATIVE_EXPERT_CPP,
    IQ_AVX512_CPP,
    KQ_AVX512_CPP,
)


class CpuZen5PoolEnvHygieneTests(unittest.TestCase):
    """Verify zero static-latched getenv and zero raw atoi across all owned files."""

    def test_zero_static_getenv_and_zero_raw_atoi(self) -> None:
        assert_env_hygiene(self, OWNED_CPP_FILES)

    def test_opt_in_defaults_remain_off_or_unchanged(self) -> None:
        pool_src = read_repo_text(POOL_CPP)
        phys_cap_body = extract_function_body(pool_src, r"bool\s+zen5_phys_cap_on\s*\(\)\s*noexcept")
        self.assertIn('std::getenv("STRATA_ZEN5_PHYS_CAP")', phys_cap_body)
        self.assertIn("v[0] == '1' && v[1] == '\\0'", phys_cap_body)

        ne_src = read_repo_text(NATIVE_EXPERT_CPP)
        self.assertIn('env_int("STRATA_IQ3XXS_TIER1_FAST", 0)', ne_src)
        self.assertIn('env_int("STRATA_IQ512_FUSED_MAX", 0)', ne_src)
        self.assertIn('env_int("STRATA_KQ256", 0)', ne_src)
        self.assertIn('env_int("STRATA_KQ512_MIN", 8)', ne_src)


class PoolInvariantsTests(unittest.TestCase):
    """Verify pool.cpp env parsing, teardown reset, pack_head masking, and spin-loop optimizations."""

    def test_strict_env_parsing_and_dep_on(self) -> None:
        src = read_repo_text(POOL_CPP)
        for fn in (
            r"bool\s+parse_nonneg_long\s*\(",
            r"bool\s+parse_nonneg_ll\s*\(",
        ):
            body = extract_function_body(src, fn)
            self.assertIn("e[0] < '0' || e[0] > '9'", body)
            self.assertIn("errno = 0;", body)
            self.assertIn("errno == ERANGE", body)

        self.assertIn("!(v != nullptr && v[0] == '0' && v[1] == '\\0')", src)
        self.assertNotIn("v == nullptr || v[0] != '0'", src)

    def test_teardown_resets_env_cache_after_thread_join(self) -> None:
        src = read_repo_text(POOL_CPP)
        dtor = extract_function_body(src, r"ExpertPool::~ExpertPool\s*\(\)")
        join_pos = dtor.find("t.join()")
        reset_pos = dtor.find("g_env_cache.reset()")
        self.assertGreater(join_pos, 0, "destructor must join worker threads")
        self.assertGreater(reset_pos, join_pos, "g_env_cache.reset() must run after all worker threads join")

    def test_pack_head_bitmask_and_numa_plan_clamp(self) -> None:
        src = read_repo_text(POOL_CPP)
        pack_body = extract_function_body(src, r"constexpr\s+uint64_t\s+pack_head\s*\(")
        self.assertIn("n & 0xffffu", pack_body)
        self.assertIn("i & 0xffffu", pack_body)

        numa_body = extract_function_body(src, r"int\s+ExpertPool::numa_plan_phase\s*\(")
        self.assertIn("0xffff", numa_body)
        self.assertIn("slice_threads_.size()", numa_body)

    def test_wait_parked_division_free_and_worker_single_epoch_load(self) -> None:
        src = read_repo_text(POOL_CPP)
        wait_body = strip_cpp_comments(extract_function_body(src, r"void\s+ExpertPool::wait_parked\s*\("))
        self.assertIn("if (n_ <= 0) return;", wait_body)
        self.assertNotIn("% n_", wait_body, "wait_parked straggler scan must avoid integer division % n_")
        self.assertIn("if (++i >= n_) i = 0;", wait_body)

        worker_body = extract_function_body(src, r"void\s+ExpertPool::worker\s*\(")
        self.assertIn("uint32_t cur = epoch_.load(std::memory_order_acquire);", worker_body)
        self.assertIn("seen = cur;", worker_body)

    def test_null_guards_on_diag_and_numa_helpers(self) -> None:
        src = read_repo_text(POOL_CPP)
        diag_body = extract_function_body(src, r"void\s+ExpertPool::diag_pool_print\s*\(")
        self.assertIn("if (!dg_w_ || n_ <= 0) return;", diag_body)

        parked_body = extract_function_body(src, r"uint32_t\s+ExpertPool::parked_count\s*\(")
        self.assertIn("if (!wstate_ || n_ <= 0) return 0;", parked_body)
        self.assertIn("if (!nsync_) return 0;", parked_body)

        counters_body = extract_function_body(src, r"std::string\s+ExpertPool::numa_counters\s*\(")
        self.assertIn("if (numa_n_ <= 0 || !nsync_) return {};", counters_body)


class NativeExpertInvariantsTests(unittest.TestCase):
    """Verify native_expert.cpp strict parsing, overflow-safe layout, and stack-frame hygiene."""

    def test_strict_errno_and_int_range_parsing(self) -> None:
        src = read_repo_text(NATIVE_EXPERT_CPP)
        self.assertIn("#include <cerrno>", src)
        self.assertIn("#include <climits>", src)

        strtol_body = extract_function_body(src, r"inline\s+int\s+parse_int_strtol\s*\(")
        self.assertIn("errno = 0;", strtol_body)
        self.assertIn("*end != '\\0'", strtol_body)
        self.assertIn("errno == ERANGE", strtol_body)
        self.assertIn("v < INT_MIN || v > INT_MAX", strtol_body)

        csv_body = extract_function_body(src, r"inline\s+int\s+parse_int_csv_elem\s*\(")
        self.assertIn("errno = 0;", csv_body)
        self.assertIn("*end != '\\0' && *end != ','", csv_body)
        self.assertIn("errno == ERANGE", csv_body)

    def test_native_fmt_overflow_checks_and_tail_off_reset(self) -> None:
        src = read_repo_text(NATIVE_EXPERT_CPP)
        fmt_body = extract_function_body(src, r"bool\s+native_fmt\s*\(")
        self.assertIn("n_embd > INT_MAX || n_ff > INT_MAX", fmt_body)
        self.assertIn("f.tail_off = 0;", fmt_body)
        self.assertIn("mul_overflow_size(f.gu_row", fmt_body)
        self.assertIn("mul_overflow_size(f.d_row", fmt_body)
        self.assertIn("add_overflow_size(down_off", fmt_body)
        self.assertIn("add_overflow_size(f.bytes, kNvfp4Tail", fmt_body)

    def test_batch_end_underflow_guard_and_quant_vec_stack_split(self) -> None:
        src = read_repo_text(NATIVE_EXPERT_CPP)
        end_body = extract_function_body(src, r"void\s+native_env_batch_end\s*\(\)\s*noexcept")
        self.assertIn("if (g_native_batch_depth <= 0) return;", end_body)

        qvec_body = extract_function_body(src, r"void\s+native_quant_vec\s*\(")
        self.assertIn("if (!src || !dst || n <= 0 || n > INT_MAX) return;", qvec_body)
        fast_pos = qvec_body.find("if (!do_had)")
        stack_pos = qvec_body.find("float stack_tmp[4096];")
        self.assertGreater(fast_pos, 0)
        self.assertGreater(stack_pos, fast_pos, "16 KiB stack_tmp must only live in the unlikely do_had branch")

    def test_row_entry_guards_and_overflow_safe_pf_rows(self) -> None:
        src = read_repo_text(NATIVE_EXPERT_CPP)
        gu_body = extract_function_body(src, r"void\s+native_gu_rows_impl\s*\(")
        dn_body = extract_function_body(src, r"void\s+native_down_rows_impl\s*\(")
        self.assertIn("f.n_embd > INT_MAX || f.gu_row == 0", gu_body)
        self.assertIn("f.n_ff > INT_MAX || f.d_row == 0", dn_body)
        self.assertIn("1u + ((size_t) cfg.row_pf_bytes - 1u) / f.gu_row", gu_body)
        self.assertIn("1u + ((size_t) cfg.row_pf_bytes - 1u) / f.d_row", dn_body)


class IqAvx512InvariantsTests(unittest.TestCase):
    """Verify iq_avx512.cpp env hygiene, AlignedScratch512 safety, r0<0 guards, and seqlock ordering."""

    def test_strict_env_parsing_without_atoi(self) -> None:
        src = read_repo_text(IQ_AVX512_CPP)
        self.assertIn("#include <cerrno>", src)
        gather_body = extract_function_body(src, r"inline\s+bool\s+iq_gather_env\s*\(\)\s*noexcept")
        self.assertIn("std::strtol(v, &end, 10)", gather_body)
        self.assertIn("errno = 0;", gather_body)
        self.assertIn("errno == 0", gather_body)

        pf_body = extract_function_body(src, r"inline\s+int\s+iq_prefetch_env\s*\(\)\s*noexcept")
        self.assertIn("errno = 0;", pf_body)
        self.assertIn("errno == ERANGE", pf_body)

    def test_aligned_scratch512_noncopyable_overflow_safe(self) -> None:
        src = read_repo_text(IQ_AVX512_CPP)
        scratch = extract_function_body(src, r"struct\s+AlignedScratch512\b")
        self.assertIn("AlignedScratch512(const AlignedScratch512&) = delete;", scratch)
        self.assertIn("AlignedScratch512& operator=(const AlignedScratch512&) = delete;", scratch)
        self.assertIn("n > kMaxSize - 63u", scratch)
        self.assertIn("new_cap > kMaxSize / sizeof(T)", scratch)
        self.assertIn("cap * 2u > new_cap", scratch)

    def test_all_public_entrypoints_clamp_negative_r0_and_guard_nulls(self) -> None:
        src = read_repo_text(IQ_AVX512_CPP)
        for sig in (
            r"void\s+iq512_gu_rows\s*\(",
            r"void\s+iq512_reference_gu_rows\s*\(",
            r"void\s+iq512_rows\s*\(",
            r"void\s+iq512x_rows\s*\(",
            r"void\s+iq512_fused_gu_rows\s*\(",
            r"void\s+q50_512_down_rows\s*\(",
            r"void\s+dot_rows_wide\s*\(",
        ):
            body = extract_function_body(src, sig)
            self.assertIn("if (r0 < 0) r0 = 0;", body, f"{sig} missing r0 < 0 clamp")
            self.assertIn("if (r0 >= r1) return;", body, f"{sig} missing r0 >= r1 guard")

    def test_seqlock_acq_rel_ordering_in_batch_begin(self) -> None:
        src = read_repo_text(IQ_AVX512_CPP)
        begin_body = extract_function_body(src, r"void\s+iq512_env_batch_begin\s*\(")
        self.assertIn("g_iq_batch_seq.fetch_add(1, std::memory_order_acq_rel);", begin_body)
        self.assertIn("std::atomic_thread_fence(std::memory_order_release);", begin_body)


class KqAvx512InvariantsTests(unittest.TestCase):
    """Verify kq_avx512.cpp shared TLS scratch, overflow guards, zero-work guards, and hoisted prefetch mode."""

    def test_single_shared_tls_scratch_and_overflow_safe_growth(self) -> None:
        src = strip_cpp_comments(read_repo_text(KQ_AVX512_CPP))
        tls_decls = re.findall(r"\bthread_local\s+AlignedScratch\b", src)
        self.assertEqual(len(tls_decls), 1, "kq_avx512.cpp must share one thread_local AlignedScratch via kq_tls_scratch()")
        self.assertIn("kq_tls_scratch().get_bytes(need_bytes)", src)

        scratch = extract_function_body(src, r"struct\s+AlignedScratch\b")
        self.assertIn("AlignedScratch(AlignedScratch&&) = delete;", scratch)
        self.assertIn("need_bytes > kMaxSize - 63u", scratch)
        self.assertIn("cap_bytes * 2u > alloc_bytes", scratch)

    def test_entry_guards_and_overflow_safe_row_bounds(self) -> None:
        src = read_repo_text(KQ_AVX512_CPP)
        gu_body = extract_function_body(src, r"void\s+kq512_gu_rows\s*\(")
        rows_body = extract_function_body(src, r"void\s+kq512_rows\s*\(")

        self.assertIn("gu_row == 0 || !act[0] || !ff[0]", gu_body)
        self.assertIn("row_bytes == 0 || !act[0] || !out[0]", rows_body)
        self.assertIn("mul_overflow_size((size_t) nt, (size_t) nb, need)", gu_body)
        self.assertIn("mul_overflow_size((size_t) nt, (size_t) nb, need)", rows_body)
        self.assertIn("r1 - r >= 2", rows_body)
        self.assertNotIn("r + 1 < r1", rows_body)
        self.assertIn("const int pf_m = pf_mode != 0 ? pf_mode : 2;", gu_body)
        self.assertIn("const int pf_m = pf_mode != 0 ? pf_mode : 2;", rows_body)


if __name__ == "__main__":
    unittest.main()
