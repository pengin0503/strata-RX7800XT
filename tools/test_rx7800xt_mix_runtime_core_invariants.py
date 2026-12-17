#!/usr/bin/env python3
"""Invariants for R60 Stream 7 RX 7800 XT Mix runtime core optimization & hardening.

Covers:
  - engine/src/mix/mix_runtime_init.inl
  - engine/src/mix/mix_runtime_prefill.inl
  - engine/src/mix/mix_runtime_decode.inl
  - engine/src/mix/mix_serve_session.hpp
  - engine/src/mix/mix_lossless_sampler.hpp

Verifies:
  1. Env hygiene: zero static ... getenv, zero raw atoi/atof/atoll(getenv),
     ERANGE-safe parse_env_i64 + overflow guard on STRATA_MIX_PF_GPU_RETAIN_MIB,
     env_flag_enabled on STRATA_MIX_PF_COMPACT_WORKSPACE, opt-in default OFF on
     STRATA_GPU_AUTONOMOUS_DECODE, zero DeviceSynchronize.
  2. Query-before-Synchronize (hipStreamQuery / hipEventQuery before synchronize)
     and sticky GPU error clearing ((void)hipGetLastError()) on failure paths.
  3. Null / zero-length / integer overflow guards across init, prefill, and decode.
  4. C++20 compile-and-run verification of mix_serve_session.hpp and
     mix_lossless_sampler.hpp: zero-realloc buffer reuse, interior-alias safety,
     null-span guards, RAII DraftDenseClearGuard hygiene, and strict Delta-KLD = 0.0
     bit-exact sampling parity.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INIT_INL = ROOT / "engine" / "src" / "mix" / "mix_runtime_init.inl"
PREFILL_INL = ROOT / "engine" / "src" / "mix" / "mix_runtime_prefill.inl"
DECODE_INL = ROOT / "engine" / "src" / "mix" / "mix_runtime_decode.inl"
SESSION_HPP = ROOT / "engine" / "src" / "mix" / "mix_serve_session.hpp"
SAMPLER_HPP = ROOT / "engine" / "src" / "mix" / "mix_lossless_sampler.hpp"

OWNED_FILES = (INIT_INL, PREFILL_INL, DECODE_INL, SESSION_HPP, SAMPLER_HPP)


def _strip_comments(src: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


class TestRx7800xtMixRuntimeCoreInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.texts = {p: p.read_text(encoding="utf-8") for p in OWNED_FILES}
        self.codes = {p: _strip_comments(txt) for p, txt in self.texts.items()}

    def test_env_hygiene_and_optin_defaults_across_all_owned_files(self) -> None:
        static_getenv_re = re.compile(r"\bstatic\b[^;]*\b(?:std::)?getenv\s*\(", re.DOTALL)
        raw_atoi_family_re = re.compile(r"\b(?:std::)?ato(?:i|f|l|ll)\s*\(\s*(?:std::)?getenv\s*\(")
        dev_sync_re = re.compile(r"\b(?:hip|cuda)DeviceSynchronize\s*\(")

        for p, code in self.codes.items():
            self.assertNotRegex(code, static_getenv_re, f"{p.name}: forbidden static getenv")
            self.assertNotRegex(code, raw_atoi_family_re, f"{p.name}: forbidden raw atoi/atof(getenv)")
            self.assertNotRegex(code, dev_sync_re, f"{p.name}: forbidden DeviceSynchronize")

        pf = self.codes[PREFILL_INL]
        self.assertIn('env_flag_enabled("STRATA_MIX_PF_COMPACT_WORKSPACE")', pf)
        self.assertNotIn("std::strtoull(", pf, "STRATA_MIX_PF_GPU_RETAIN_MIB must use ERANGE-safe parse_env_i64")
        self.assertIn('parse_env_i64(std::getenv("STRATA_MIX_PF_GPU_RETAIN_MIB"), retain_mib)', pf)
        self.assertIn("retain_mib >= 0", pf)

        dec = self.codes[DECODE_INL]
        self.assertIn('env_flag_enabled("STRATA_GPU_AUTONOMOUS_DECODE")', dec)
        self.assertNotIn('env_flag_default_on("STRATA_GPU_AUTONOMOUS_DECODE")', dec)

    def test_query_before_synchronize_and_sticky_error_clearing(self) -> None:
        init = self.codes[INIT_INL]
        dec = self.codes[DECODE_INL]
        pf = self.codes[PREFILL_INL]

        # Helpers defined in mix_runtime_init.inl
        self.assertIn("sync_stream_query_first(hipStream_t st, const char* what)", init)
        self.assertIn("sync_event_query_first(hipEvent_t ev, const char* what)", init)
        self.assertIn("hipStreamQuery(st)", init)
        self.assertIn("hipEventQuery(ev)", init)
        self.assertGreaterEqual(init.count("(void)hipGetLastError();"), 4)
        self.assertIn('sync_stream_query_first(stream, "init sync")', init)

        # Decode uses query-first helpers everywhere (zero raw hipStreamSynchronize / hipEventSynchronize)
        self.assertNotRegex(dec, r"\bhipStreamSynchronize\s*\(")
        self.assertNotRegex(dec, r"\bhipEventSynchronize\s*\(")
        self.assertGreaterEqual(dec.count("sync_stream_query_first("), 7)
        self.assertGreaterEqual(dec.count("sync_event_query_first("), 2)
        self.assertGreaterEqual(dec.count("(void)hipGetLastError();"), 5)

        # Prefill uses query-before-synchronize on stream and events + clears sticky errors
        self.assertIn("hipStreamQuery(stream)", pf)
        self.assertIn("hipEventQuery(ev_route_d2h)", pf)
        self.assertIn("hipEventQuery(ev_h2d[next_buf])", pf)
        self.assertIn('sync_event_query_first(ev_h2d[0], "pf wait h2d[0]")', pf)
        self.assertGreaterEqual(pf.count("(void)hipGetLastError();"), 8)

    def test_null_zero_len_and_overflow_guards(self) -> None:
        init = self.codes[INIT_INL]
        dec = self.codes[DECODE_INL]
        pf = self.codes[PREFILL_INL]

        # Init overflow + null/zero guards + stack fast-path in active_lora_count
        self.assertIn("(static_cast<uint64_t>(max_ctx) + 1023ULL) / 1024ULL", init)
        self.assertIn("g_stride > std::numeric_limits<size_t>::max() / 30u", init)
        self.assertIn("n > std::numeric_limits<size_t>::max() / sizeof(float)", init)
        self.assertIn("if (!std::isfinite(user_scale))", init)
        self.assertIn("uint8_t active_stack[kStackAdapters]", init)

        # Decode guards
        self.assertIn("if (N <= 0 || lm_head_loras.empty()) return;", dec)
        self.assertIn("if (N <= 0 || N > kMaxN) return;", dec)
        self.assertIn("if (!win_ids || !h_logits_out || N <= 0) return;", dec)
        self.assertIn("if (!win_ids || N <= 0 || keep <= 0) return;", dec)
        self.assertIn("if (!win_ids || !out_am || N <= 0)", dec)

        # Prefill guards
        self.assertIn("hipblasSetStream(blas, stream) != HIPBLAS_STATUS_SUCCESS", pf)
        self.assertIn("if (has_ple && ple_table)", pf)
        self.assertIn("M_rows <= 0 || N_out <= 0 || K_in <= 0", pf)

    def test_cpp20_session_and_sampler_reuse_hygiene_and_zero_kld(self) -> None:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("No C++ compiler available in PATH")

        harness = r"""
#include "mix_lossless_sampler.hpp"
#include "mix_serve_session.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    using namespace strata::mix;

    // 1. StrictResumePlanner null-pointer guards
    {
        const int32_t req[3] = {10, 20, 30};
        const auto p1 = StrictResumePlanner::plan(nullptr, 5, req, 3, nullptr);
        CHECK(p1.action == ResumeAction::ColdPrefill);
        CHECK(p1.cached_len == 0);
        CHECK(p1.tokens_to_prefill == 3);

        const auto p2 = StrictResumePlanner::plan(req, 3, nullptr, 5, nullptr);
        CHECK(p2.request_len == 0);
        CHECK(p2.tokens_to_prefill == 0);
    }

    // 2. MixServeSession null-span rejection + interior-alias safety + zero-realloc commit
    {
        MixServeSession sess(4, 1024);
        sess.reserve_tokens(64);
        const std::vector<int32_t> init_toks = {1, 2, 3, 4, 5, 6};
        const std::vector<uint8_t> st1(64, 0xAB);
        CHECK(sess.commit_turn_from_span(1, init_toks.data(), init_toks.size(), st1.data(), st1.size()));
        CHECK(sess.cached_tokens().size() == 6);

        // Null pointer with non-zero length must fail without corrupting cached_tokens
        CHECK(!sess.commit_turn_from_span(2, nullptr, 4, st1.data(), st1.size()));
        CHECK(sess.cached_tokens().size() == 6);
        CHECK(sess.cached_tokens()[0] == 1 && sess.cached_tokens()[5] == 6);

        // Interior-slice alias inside cached_tokens_ must memmove safely with zero realloc
        const auto cap_before = sess.cached_tokens().capacity();
        const int32_t* slice_ptr = sess.cached_tokens().data() + 2;
        CHECK(sess.commit_turn_from_span(2, slice_ptr, 4, st1.data(), st1.size()));
        CHECK(sess.cached_tokens().capacity() == cap_before);
        CHECK(sess.cached_tokens().size() == 4);
        CHECK(sess.cached_tokens()[0] == 3 && sess.cached_tokens()[3] == 6);

        // Checkpoint ring overlapping-span alias safety + recycling
        const auto* ck = sess.checkpoints().find_by_turn_id(2);
        CHECK(ck != nullptr && ck->state_bytes.size() == 64);
        CHECK(sess.checkpoints().save_turn_from_span(2, 4, ck->state_bytes.data() + 8, 32));
        const auto* ck2 = sess.checkpoints().find_by_turn_id(2);
        CHECK(ck2 != nullptr && ck2->state_bytes.size() == 32 && ck2->state_bytes[0] == 0xAB);
    }

    // 3. ServeBufferPool reuse & batch append_token_lines
    {
        ServeBufferPool pool(16, 64);
        CHECK(pool.parse_csv_token_ids("1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20", 100));
        CHECK(pool.token_ids().size() == 20);
        const auto tok_cap = pool.token_ids().capacity();
        CHECK(pool.parse_csv_token_ids("5,6,7,8,9,10", 100));
        CHECK(pool.token_ids().capacity() == tok_cap);

        pool.clear_line();
        const int32_t batch[4] = {42, 43, 44, 45};
        pool.append_token_lines(batch, 4);
        CHECK(pool.line_buf() == "T 42\nT 43\nT 44\nT 45\n");
        pool.append_token_lines(nullptr, 4);
        CHECK(pool.line_buf() == "T 42\nT 43\nT 44\nT 45\n");

        const auto sse = pool.format_sse_token_json(42, "hello \"world\"\n", true, "stop");
        CHECK(sse.find("\"token_id\":42") != std::string_view::npos);
        CHECK(sse.find("hello \\\"world\\\"\\n") != std::string_view::npos);
        CHECK(sse.find("\"finish_reason\":\"stop\"") != std::string_view::npos);
    }

    // 4. StartupSlabCoalescer stack fast-path (<=64 layers) vs heap fallback (>64 layers)
    {
        std::vector<uint8_t> d0(100, 0x11), d1(200, 0x22), d2(50, 0x33);
        std::vector<TensorUploadDesc> ups = {
            {1, 0, d0.size(), d0.data()},
            {2, 39, d1.size(), d1.data()},
            {3, 0, d2.size(), d2.data()},
        };
        StartupSlabCoalescer c40(40, 256);
        StartupSlabCoalescer c80(80, 256);
        const auto r40 = c40.coalesce(ups, true);
        const auto r80 = c80.coalesce(ups, true);
        CHECK(r40.slabs.size() == 2 && r80.slabs.size() == 2);
        CHECK(r40.total_slab_bytes == r80.total_slab_bytes);
        CHECK(r40.slabs[0].host_slab_buffer == r80.slabs[0].host_slab_buffer);
        CHECK(r40.slabs[1].host_slab_buffer == r80.slabs[1].host_slab_buffer);
    }

    // 5. LosslessSampler null/zero-len guards + zero-KLD parity + buffer reuse
    {
        const auto mm = detail::find_max_logit_simd(nullptr, 0);
        CHECK(mm.first == -1 && std::isinf(mm.second) && mm.second < 0.0f);
        std::vector<TokenCandidate> cands;
        detail::collect_ge_threshold_simd(nullptr, 0, 0.0f, cands);
        CHECK(cands.empty());

        constexpr size_t V = 1024;
        std::mt19937 gen(20261217u);
        std::normal_distribution<float> dist(0.0f, 2.5f);
        std::vector<float> logits(V);
        for (float& v : logits) v = dist(gen);
        const std::vector<int32_t> hist = {3, 17, 42, 3, 17, 42, 99};

        std::vector<float> reused_dense;
        const SamplerConfig cfgs[4] = {
            SamplerConfig::exact_greedy(),
            SamplerConfig::code_json(),
            SamplerConfig::ja_chat(),
            SamplerConfig::think_reasoning(),
        };
        for (const auto& cfg : cfgs) {
            const auto ref = LosslessSampler::compute_dense_probs(logits, hist, cfg);
            LosslessSampler::compute_dense_probs_into(logits.data(), logits.size(), hist, cfg, reused_dense);
            CHECK(ref == reused_dense);
            double kld = 0.0;
            for (size_t i = 0; i < V; ++i) {
                if (ref[i] > 0.0f) {
                    kld += static_cast<double>(ref[i]) * std::log(static_cast<double>(ref[i]) / static_cast<double>(reused_dense[i]));
                }
            }
            CHECK(kld == 0.0);
        }

        // Speculative verify _into parity vs speculative_verify_logits and speculative_verify_probs
        const std::vector<int32_t> draft_toks = {10, 20, 30};
        std::vector<std::vector<float>> d_logits(3, std::vector<float>(V));
        std::vector<std::vector<float>> t_logits(4, std::vector<float>(V));
        for (auto& row : d_logits) for (float& v : row) v = dist(gen);
        for (auto& row : t_logits) for (float& v : row) v = dist(gen);

        SpeculativeResult res_into;
        for (const auto& cfg : cfgs) {
            std::mt19937 r1(777u), r2(777u);
            const auto res_ref = LosslessSampler::speculative_verify_logits(
                draft_toks, d_logits, t_logits, hist, cfg, r1);
            LosslessSampler::speculative_verify_logits_into(
                draft_toks, d_logits, t_logits, hist, cfg, r2, res_into);
            CHECK(res_ref.tokens == res_into.tokens);
            CHECK(res_ref.num_accepted == res_into.num_accepted);
            CHECK(res_ref.all_accepted == res_into.all_accepted);
            CHECK(res_ref.rejected_index == res_into.rejected_index);
        }
    }

    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src_file = Path(tmpdir) / "test_mix_core.cpp"
            bin_file = Path(tmpdir) / "test_mix_core"
            src_file.write_text(harness, encoding="utf-8")
            comp = subprocess.run(
                [
                    compiler,
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{SESSION_HPP.parent}",
                    str(src_file),
                    "-o",
                    str(bin_file),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, f"C++ compile failed:\n{comp.stderr}")
            run = subprocess.run([str(bin_file)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, f"C++ runtime check failed:\n{run.stderr}")


if __name__ == "__main__":
    unittest.main()
