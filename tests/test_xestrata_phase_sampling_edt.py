#!/usr/bin/env python3
"""Wave 5 Lane 1: Phase-Aware 3-Phase Sampling & Fixed-Reference EDT verification suite.

Compiles and runs a self-contained C++17 test binary against:
  - engine/include/strata/kernels/sampler_edt_host.hpp
  - engine/include/strata/program/phase_sampling.hpp
under both:
  1) g++ -std=c++17 -O2 -Wall -Wextra -Werror
  2) g++ -std=c++17 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
INCLUDE_DIR = REPO_ROOT / "engine" / "include"
PHASE_HEADER = INCLUDE_DIR / "strata" / "program" / "phase_sampling.hpp"
EDT_HEADER = INCLUDE_DIR / "strata" / "kernels" / "sampler_edt_host.hpp"

CPP_TEST_DRIVER = r'''
#include "strata/kernels/sampler_edt_host.hpp"
#include "strata/program/phase_sampling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_failed = 0;

void check(bool cond, const char* name) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", name);
        ++g_failed;
    } else {
        std::printf("PASS: %s\n", name);
    }
}

bool approx(double a, double b, double tol = 1e-6) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

void test_default_off_bit_identical() {
    using namespace strata::kernels;
    using namespace strata::program;

    // 1. Default structs must be strictly opt-in (OFF by default).
    const EdtSamplerParams def_sp{};
    check(!def_sp.edt, "default_edt_off");
    check(approx(def_sp.edt_min, 0.30, 1e-6), "default_edt_min_0_30");
    check(approx(def_sp.edt_max, 0.80, 1e-6), "default_edt_max_0_80");
    check(approx(def_sp.edt_kref, 8.0, 1e-6), "default_edt_kref_8_0");
    check(def_sp.allowed == nullptr, "default_allowed_null");

    const PhaseSampling def_ps{};
    check(!def_ps.active(), "default_phase_sampling_inactive");
    check(!def_ps.has_triggers(), "default_phase_sampling_no_triggers");
    check(!def_ps.has_overrides(), "default_phase_sampling_no_overrides");

    // 2. resolve_phase_sampling with default PhaseSampling & edt=false returns base unchanged.
    EdtSamplerParams base{};
    base.top_k = 20;
    base.top_p = 0.92f;
    base.min_p = 0.02f;
    base.temperature = 0.75f;
    base.penalty_last_n = 32;
    base.penalty_repeat = 1.1f;
    base.penalty_freq = 0.05f;
    base.penalty_present = 0.4f;
    base.seed = 12345;
    base.counter = 77;
    base.edt = false;

    for (SamplingPhase ph : {SamplingPhase::Answer, SamplingPhase::Think, SamplingPhase::Tool}) {
        const EdtSamplerParams r0 = resolve_phase_sampling(base, def_ps, ph, false, 64);
        const EdtSamplerParams r1 = resolve_phase_sampling(base, def_ps, ph, true, 64);
        check(same_phase_sampling(base, r0), "default_off_resolve_unchanged_no_grammar");
        check(same_phase_sampling(base, r1), "default_off_resolve_unchanged_with_grammar");
    }

    // 3. Bit-identical sampling across 64 rows x Philox & Gumbel-max (with penalties & logit_bias).
    constexpr int kRows = 64;
    constexpr int kVocab = 128;
    constexpr int kHist = 16;
    std::mt19937 rng(20261210u);
    std::normal_distribution<float> dist(0.0f, 2.0f);
    std::vector<float> logits(static_cast<size_t>(kRows) * kVocab);
    for (float& x : logits) x = dist(rng);

    std::vector<float> bias(kVocab, 0.0f);
    bias[3] = 0.75f;
    bias[7] = -1.25f;
    base.logit_bias = bias.data();

    std::vector<int> hist(static_cast<size_t>(kRows) * kHist, -1);
    for (int r = 0; r < kRows; ++r) {
        for (int h = 0; h < kHist; ++h) {
            hist[static_cast<size_t>(r) * kHist + static_cast<size_t>(h)] = (r * 7 + h * 3) % kVocab;
        }
    }

    for (bool gumbel : {false, true}) {
        SamplerParams base_plain = static_cast<SamplerParams>(base);
        base_plain.gumbel = gumbel;
        EdtSamplerParams edt_off(base_plain);
        edt_off.edt = false;

        std::vector<int> out_plain(kRows, -1);
        std::vector<int> out_edt_off(kRows, -1);
        sample_tokens_host(logits.data(), kRows, kVocab, hist.data(), kHist, base_plain, out_plain.data());
        sample_tokens_host(logits.data(), kRows, kVocab, hist.data(), kHist, edt_off, out_edt_off.data());
        check(out_plain == out_edt_off, gumbel ? "default_off_gumbel_bit_identical" : "default_off_philox_bit_identical");
    }

    // 4. Greedy ignores EDT and phase overrides.
    EdtSamplerParams greedy_p = base;
    greedy_p.greedy = true;
    greedy_p.edt = true;
    AutoPhaseProfile greedy_prof = make_auto_phase_profile(greedy_p, 1.5f, {10}, {11}, {12}, {13});
    check(!greedy_prof.phase.active(), "greedy_auto_profile_stays_inactive");
    const EdtSamplerParams g_res = resolve_phase_sampling(greedy_p, greedy_prof.phase, SamplingPhase::Think, true);
    check(g_res.greedy && same_phase_sampling(g_res, greedy_p), "greedy_resolve_unchanged");
}

void test_edt_entropy_bounds_and_monotonicity() {
    using namespace strata::kernels;

    // 1. Single finite survivor -> H = 0, alpha = 0, T_eff = edt_min (0.30).
    {
        const float one[1] = {5.0f};
        const EdtResult r = compute_fixed_reference_edt(one, 1, 0.30f, 0.80f, 8.0f);
        check(r.n_finite == 1, "edt_single_n_finite");
        check(approx(r.entropy, 0.0, 1e-12), "edt_single_entropy_zero");
        check(approx(r.alpha, 0.0, 1e-12), "edt_single_alpha_zero");
        check(approx(r.effective_temperature, 0.30, 1e-6), "edt_single_t_eff_min");
    }

    // 2. Uniform K_ref = 8 survivors -> H = ln(8), alpha = 1.0, T_eff = edt_max (0.80).
    {
        const float flat8[8] = {2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f};
        const EdtResult r = compute_fixed_reference_edt(flat8, 8, 0.30f, 0.80f, 8.0f);
        check(r.n_finite == 8, "edt_flat8_n_finite");
        check(approx(r.entropy, std::log(8.0), 1e-12), "edt_flat8_entropy_ln8");
        check(approx(r.alpha, 1.0, 1e-12), "edt_flat8_alpha_one");
        check(approx(r.effective_temperature, 0.80, 1e-6), "edt_flat8_t_eff_max");
    }

    // 3. Uniform K = 16 > K_ref = 8 -> alpha clamped to 1.0, T_eff = edt_max (0.80).
    {
        std::vector<float> flat16(16, 1.25f);
        const EdtResult r = compute_fixed_reference_edt(flat16.data(), 16, 0.30f, 0.80f, 8.0f);
        check(r.n_finite == 16, "edt_flat16_n_finite");
        check(approx(r.entropy, std::log(16.0), 1e-12), "edt_flat16_entropy_ln16");
        check(approx(r.alpha, 1.0, 1e-12), "edt_flat16_alpha_clamped_one");
        check(approx(r.effective_temperature, 0.80, 1e-6), "edt_flat16_t_eff_max");
    }

    // 4. Uniform 2 survivors -> H = ln(2), alpha = ln(2)/ln(8) = 1/3, T_eff = 0.30 + 0.50/3.
    {
        const float flat2[2] = {3.0f, 3.0f};
        const EdtResult r = compute_fixed_reference_edt(flat2, 2, 0.30f, 0.80f, 8.0f);
        check(approx(r.alpha, 1.0 / 3.0, 1e-12), "edt_flat2_alpha_one_third");
        check(approx(r.effective_temperature, 0.30 + 0.50 / 3.0, 1e-6), "edt_flat2_t_eff_exact");
    }

    // 5. Monotonicity across sharpening concentration scales beta.
    {
        const float base_logits[8] = {0.0f, -0.3f, -0.7f, -1.1f, -1.6f, -2.0f, -2.5f, -3.0f};
        const float betas[8] = {0.0f, 0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 8.0f, 32.0f};
        double prev_H = 1e9;
        double prev_alpha = 2.0;
        float prev_t = 2.0f;
        bool mono_H = true, mono_alpha = true, mono_t = true, in_bounds = true;
        for (float beta : betas) {
            float scaled[8] = {};
            for (int i = 0; i < 8; ++i) scaled[i] = base_logits[i] * beta;
            const EdtResult r = compute_fixed_reference_edt(scaled, 8, 0.30f, 0.80f, 8.0f);
            if (r.entropy > prev_H + 1e-12) mono_H = false;
            if (r.alpha > prev_alpha + 1e-12) mono_alpha = false;
            if (r.effective_temperature > prev_t + 1e-6f) mono_t = false;
            if (r.effective_temperature < 0.30f - 1e-6f || r.effective_temperature > 0.80f + 1e-6f) in_bounds = false;
            prev_H = r.entropy;
            prev_alpha = r.alpha;
            prev_t = r.effective_temperature;
        }
        check(mono_H && mono_alpha && mono_t, "edt_strict_monotonicity");
        check(in_bounds, "edt_bounds_within_min_max");
        check(prev_t < 0.35f, "edt_sharp_end_approaches_min");
    }

    // 6. Full sampler_host integration: 8-uniform matches fixed T=0.80; sharp min_p=0.05 hits T_min=0.30.
    {
        constexpr int kRows = 32;
        constexpr int kVocab = 64;
        std::vector<float> flat(static_cast<size_t>(kRows) * kVocab, -30.0f);
        std::vector<float> sharp(static_cast<size_t>(kRows) * kVocab, -30.0f);
        for (int r = 0; r < kRows; ++r) {
            for (int v = 0; v < 8; ++v) flat[static_cast<size_t>(r) * kVocab + static_cast<size_t>(v)] = 2.0f;
            sharp[static_cast<size_t>(r) * kVocab + 0] = 10.0f;
            sharp[static_cast<size_t>(r) * kVocab + 1] = 2.0f;  // exp(2 - 10) = 0.000335 < min_p=0.05 -> cut!
        }

        EdtSamplerParams p_edt{};
        p_edt.top_k = 20;
        p_edt.top_p = 1.0f;
        p_edt.min_p = 0.05f;
        p_edt.temperature = 0.6f;
        p_edt.edt = true;
        p_edt.edt_min = 0.30f;
        p_edt.edt_max = 0.80f;
        p_edt.edt_kref = 8.0f;
        p_edt.seed = 91;
        p_edt.counter = 500;

        EdtSamplerParams p_hi = p_edt;
        p_hi.edt = false;
        p_hi.temperature = 0.80f;

        std::vector<int> out_flat(kRows, -1), out_hi(kRows, -1), out_sharp(kRows, -1);
        std::vector<EdtResult> diag_flat(kRows), diag_sharp(kRows);
        sample_tokens_host(flat.data(), kRows, kVocab, nullptr, 0, p_edt, out_flat.data(), diag_flat.data());
        sample_tokens_host(flat.data(), kRows, kVocab, nullptr, 0, p_hi, out_hi.data(), nullptr);
        sample_tokens_host(sharp.data(), kRows, kVocab, nullptr, 0, p_edt, out_sharp.data(), diag_sharp.data());

        check(out_flat == out_hi, "edt_flat8_matches_fixed_tmax_token_for_token");
        bool sharp_ok = true;
        for (int r = 0; r < kRows; ++r) {
            if (out_sharp[static_cast<size_t>(r)] != 0 ||
                diag_sharp[static_cast<size_t>(r)].n_finite != 1 ||
                !approx(diag_sharp[static_cast<size_t>(r)].effective_temperature, 0.30, 1e-6)) {
                sharp_ok = false;
            }
        }
        check(sharp_ok, "edt_post_minp_single_survivor_hits_tmin");
    }
}

void test_three_phase_transitions_and_auto_profile() {
    using namespace strata::kernels;
    using namespace strata::program;

    // 1. CSV parser checks.
    std::vector<int32_t> ids;
    check(parse_phase_ids_csv("248068,248069,248068", ids) && ids.size() == 2 &&
              ids[0] == 248068 && ids[1] == 248069,
          "parse_phase_ids_csv_dedup");
    check(parse_phase_ids_csv("", ids) && ids.empty(), "parse_phase_ids_csv_empty");
    check(!parse_phase_ids_csv("-1,5", ids) && ids.empty(), "parse_phase_ids_csv_reject_negative");
    check(!parse_phase_ids_csv("12,abc", ids) && ids.empty(), "parse_phase_ids_csv_reject_non_numeric");
    check(!parse_phase_ids_csv("999999999999", ids) && ids.empty(), "parse_phase_ids_csv_reject_overflow");

    // 2. 3-phase auto profile invariants.
    constexpr int32_t kThinkOpen = 1001;
    constexpr int32_t kThinkClose = 1002;
    constexpr int32_t kToolOpen = 1003;
    constexpr int32_t kToolClose = 1004;

    EdtSamplerParams base{};
    base.temperature = 0.60f;
    base.top_k = 64;
    base.top_p = 1.0f;
    base.penalty_present = 1.5f;
    base.penalty_last_n = 0;

    const AutoPhaseProfile prof = make_auto_phase_profile(
        base, -1.0f, {kThinkOpen}, {kThinkClose}, {kToolOpen}, {kToolClose});
    check(prof.phase.active(), "auto_profile_active");
    check(max_phase_penalty_last_n(prof.answer_base, prof.phase) == 64, "max_phase_penalty_stages_64");

    // Thinking phase: 0.9 * T_base = 0.54, presence_penalty preserved (1.5), EDT off.
    const EdtSamplerParams sp_think = resolve_phase_sampling(prof.answer_base, prof.phase, SamplingPhase::Think, false);
    check(approx(sp_think.temperature, 0.9 * 0.60, 1e-6), "phase_think_temp_0_9_tbase");
    check(approx(sp_think.penalty_present, 1.5, 1e-6), "phase_think_presence_preserved");
    check(sp_think.penalty_last_n == 64, "phase_think_penalty_window_64");
    check(!sp_think.edt, "phase_think_edt_off");

    // Answer phase: Min-P 0.05 + fixed-reference EDT [0.30, 0.80], K_ref = 8.0, presence_penalty = 0.
    const EdtSamplerParams sp_ans = resolve_phase_sampling(prof.answer_base, prof.phase, SamplingPhase::Answer, false);
    check(approx(sp_ans.min_p, 0.05, 1e-6), "phase_answer_min_p_0_05");
    check(sp_ans.edt, "phase_answer_edt_on");
    check(approx(sp_ans.edt_min, 0.30, 1e-6), "phase_answer_edt_min_0_30");
    check(approx(sp_ans.edt_max, 0.80, 1e-6), "phase_answer_edt_max_0_80");
    check(approx(sp_ans.edt_kref, 8.0, 1e-6), "phase_answer_edt_kref_8_0");
    check(approx(sp_ans.penalty_present, 0.0, 1e-6), "phase_answer_presence_zero");
    check(sp_ans.penalty_last_n == 0, "phase_answer_penalty_last_n_zero");

    // Tool phase & Grammar clamp: min(0.25 * T_base, T), EDT off.
    const EdtSamplerParams sp_tool = resolve_phase_sampling(prof.answer_base, prof.phase, SamplingPhase::Tool, false);
    check(approx(sp_tool.temperature, 0.25 * 0.60, 1e-6), "phase_tool_temp_0_25_tbase");
    check(!sp_tool.edt, "phase_tool_edt_off");

    const EdtSamplerParams sp_gram = resolve_phase_sampling(prof.answer_base, prof.phase, SamplingPhase::Answer, true);
    check(approx(sp_gram.temperature, 0.25 * 0.60, 1e-6), "phase_grammar_clamp_temp");
    check(!sp_gram.edt, "phase_grammar_edt_off");

    // Tool clamp never raises temperature above base.temperature.
    EdtSamplerParams low_t = prof.answer_base;
    low_t.temperature = 0.10f;
    const EdtSamplerParams sp_tool_low = resolve_phase_sampling(low_t, prof.phase, SamplingPhase::Tool, false);
    check(approx(sp_tool_low.temperature, 0.10, 1e-6), "phase_tool_never_exceeds_base_temp");

    // 3. Token sequence phase state machine transitions.
    const int32_t seq[] = {42, kThinkOpen, 55, 56, kThinkClose, 77, kToolOpen, 88, kToolClose, 99};
    check(phase_after_tokens(prof.phase, seq, 1) == SamplingPhase::Answer, "seq_initial_answer");
    check(phase_after_tokens(prof.phase, seq, 2) == SamplingPhase::Think, "seq_enter_think");
    check(phase_after_tokens(prof.phase, seq, 4) == SamplingPhase::Think, "seq_stay_think");
    check(phase_after_tokens(prof.phase, seq, 5) == SamplingPhase::Answer, "seq_exit_think_to_answer");
    check(phase_after_tokens(prof.phase, seq, 7) == SamplingPhase::Tool, "seq_enter_tool");
    check(phase_after_tokens(prof.phase, seq, 9) == SamplingPhase::Answer, "seq_exit_tool_to_answer");

    // 4. staged_hist_n clamping.
    const EdtSamplerParams sp_clamped = resolve_phase_sampling(prof.answer_base, prof.phase, SamplingPhase::Think, false, 16);
    check(sp_clamped.penalty_last_n == 16, "staged_hist_n_clamps_window");
    const EdtSamplerParams sp_zero = resolve_phase_sampling(prof.answer_base, prof.phase, SamplingPhase::Think, false, 0);
    check(sp_zero.penalty_last_n == 0, "staged_hist_n_zero_disables_window");
}

void test_verify_window_boundary_split_and_bonus_separation() {
    using namespace strata::kernels;
    using namespace strata::program;

    constexpr int32_t kThinkOpen = 10;
    constexpr int32_t kThinkClose = 11;
    constexpr int32_t kToolOpen = 12;
    constexpr int32_t kToolClose = 13;

    EdtSamplerParams base{};
    base.temperature = 0.60f;
    base.top_k = 32;
    base.top_p = 0.95f;
    base.penalty_present = 1.5f;
    base.seed = 777;
    base.counter = 1000;

    const AutoPhaseProfile prof = make_auto_phase_profile(
        base, 1.5f, {kThinkOpen}, {kThinkClose}, {kToolOpen}, {kToolClose});

    // Window [w0, d1, d2, </think>, d4, d5] with T=6 starting in Think:
    // Must truncate at i=3 -> T = i + 1 = 4, split_bonus = true, bonus_phase = Answer.
    const int32_t win[6] = {20, 21, 22, kThinkClose, 24, 25};
    const WindowPhaseCut cut = cut_window_at_phase(prof.phase, SamplingPhase::Think, win, 6);
    check(cut.T == 4, "verify_cut_T_equals_i_plus_1");
    check(cut.split_bonus, "verify_cut_split_bonus_true");
    check(cut.bonus_phase == SamplingPhase::Answer, "verify_cut_bonus_phase_answer");

    // Window with no phase transition -> T unchanged, split_bonus = false.
    const int32_t win_no_cut[4] = {kThinkOpen, 21, 22, 23};
    const WindowPhaseCut no_cut = cut_window_at_phase(prof.phase, SamplingPhase::Think, win_no_cut, 4);
    check(no_cut.T == 4 && !no_cut.split_bonus && no_cut.bonus_phase == SamplingPhase::Think,
          "verify_no_cut_when_only_w0_or_no_trigger");

    // Plan verify window sampling and verify exact parity between batched `sample_token_rows_host`
    // and sequential single-token plain decoding across the </think> boundary!
    const VerifyWindowSamplingPlan plan = plan_verify_window_sampling(
        prof.answer_base, prof.phase, SamplingPhase::Think, win, 6, false, false, 64);
    check(plan.cut.T == 4 && plan.bonus_differs, "verify_plan_bonus_differs");
    check(!plan.main_params.edt && approx(plan.main_params.penalty_present, 1.5, 1e-6),
          "verify_plan_main_is_think");
    check(plan.bonus_params.edt && approx(plan.bonus_params.penalty_present, 0.0, 1e-6),
          "verify_plan_bonus_is_answer");

    const std::vector<EdtSamplerParams> row_params = plan.build_row_params();
    check(row_params.size() == 4, "verify_row_params_size_4");
    for (int r = 0; r < 4; ++r) {
        check(row_params[static_cast<size_t>(r)].counter == 1000u + static_cast<uint64_t>(r),
              "verify_row_counter_aligned");
    }
    check(same_phase_sampling(row_params[0], plan.main_params) &&
              same_phase_sampling(row_params[2], plan.main_params) &&
              same_phase_sampling(row_params[3], plan.bonus_params),
          "verify_row_params_separated");

    constexpr int kVocab = 64;
    constexpr int kHist = 64;
    std::mt19937 rng(424242u);
    std::normal_distribution<float> dist(0.0f, 1.8f);
    std::vector<float> logits(static_cast<size_t>(plan.cut.T) * kVocab);
    for (float& x : logits) x = dist(rng);

    const std::vector<int32_t> tail = {5, 6, 7, kThinkOpen, 20, 21, 5, 6};
    std::vector<int32_t> hist_rows(static_cast<size_t>(plan.cut.T) * kHist, -1);
    penalty_rows(tail.data(), static_cast<int64_t>(tail.size()), win, plan.cut.T, kHist, hist_rows.data());

    std::vector<int> batched_out(static_cast<size_t>(plan.cut.T), -1);
    sample_token_rows_host(logits.data(), plan.cut.T, kVocab, hist_rows.data(), kHist,
                           row_params.data(), batched_out.data());

    // Sequential plain decode: step phase after each window token and sample one row at a time.
    std::vector<int> plain_out(static_cast<size_t>(plan.cut.T), -1);
    SamplingPhase cur_p = SamplingPhase::Think;
    for (int r = 0; r < plan.cut.T; ++r) {
        if (r > 0) cur_p = step_phase(prof.phase, cur_p, win[r]);
        EdtSamplerParams sp = resolve_phase_sampling(prof.answer_base, prof.phase, cur_p, false, kHist);
        sp.counter = 1000u + static_cast<uint64_t>(r);
        const float* row_l = logits.data() + static_cast<size_t>(r) * kVocab;
        const int* row_h = hist_rows.data() + static_cast<size_t>(r) * kHist;
        sample_tokens_host(row_l, 1, kVocab, row_h, kHist, sp, &plain_out[static_cast<size_t>(r)]);
    }
    check(batched_out == plain_out, "verify_boundary_batched_matches_plain_decode_exact");

    // Negative penalty_last_n skips row in sample_token_rows_host.
    std::vector<EdtSamplerParams> skip_params = row_params;
    skip_params[1].penalty_last_n = -1;
    std::vector<int> skip_out = {-99, -99, -99, -99};
    sample_token_rows_host(logits.data(), plan.cut.T, kVocab, hist_rows.data(), kHist,
                           skip_params.data(), skip_out.data());
    check(skip_out[1] == -99 && skip_out[0] == plain_out[0] &&
              skip_out[2] == plain_out[2] && skip_out[3] == plain_out[3],
          "sample_token_rows_negative_penalty_skips_row");
}

void test_edge_cases() {
    using namespace strata::kernels;

    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    const float ninf_v = -std::numeric_limits<float>::infinity();

    // 1. K_ref <= 1, 0, negative, NaN, +inf -> always finite alpha in [0, 1], T_eff >= 1e-6.
    const float pair[2] = {1.0f, 1.0f};
    for (float kref : {1.0f, 0.5f, 0.0f, -4.0f, nan_v, inf_v}) {
        const EdtResult r = compute_fixed_reference_edt(pair, 2, 0.30f, 0.80f, kref);
        const bool ok = std::isfinite(r.entropy) && std::isfinite(r.alpha) &&
                        r.alpha >= 0.0 && r.alpha <= 1.0 &&
                        std::isfinite(r.effective_temperature) && r.effective_temperature >= 1e-6f &&
                        std::isfinite(r.inv_temperature);
        check(ok, "edt_kref_edge_safe");
    }

    // 2. NaN / +inf / -inf in sel_logit for compute_fixed_reference_edt.
    {
        const float mixed_nonfin[5] = {nan_v, 2.0f, ninf_v, 2.0f, inf_v};
        const EdtResult r = compute_fixed_reference_edt(mixed_nonfin, 5, 0.30f, 0.80f, 8.0f);
        check(r.n_finite == 2 && approx(r.entropy, std::log(2.0), 1e-12), "edt_skips_nan_and_inf");
    }

    // 3. Single candidate vocab (n_vocab == 1) with EDT on.
    {
        const float one_logit[1] = {3.5f};
        EdtSamplerParams p{};
        p.edt = true;
        p.temperature = 0.6f;
        int out = -1;
        EdtResult diag{};
        sample_tokens_host(one_logit, 1, 1, nullptr, 0, p, &out, &diag);
        check(out == 0 && diag.n_finite == 1 && approx(diag.effective_temperature, 0.30, 1e-6),
              "edge_single_vocab_candidate");
    }

    // 4. Full sample_tokens_host with all-NaN, all--inf, and +inf rows.
    {
        const float bad_rows[3 * 4] = {
            nan_v, nan_v, nan_v, nan_v,
            ninf_v, ninf_v, ninf_v, ninf_v,
            1.0f, inf_v, nan_v, 2.0f,
        };
        EdtSamplerParams p{};
        p.edt = true;
        p.min_p = 0.05f;
        p.temperature = 0.6f;
        int out[3] = {-1, -1, -1};
        EdtResult diag[3] = {};
        sample_tokens_host(bad_rows, 3, 4, nullptr, 0, p, out, diag);
        check(out[0] == 0 && out[1] == 0 && out[2] == 1, "edge_nan_ninf_posinf_rows_deterministic");
        check(std::isfinite(diag[0].effective_temperature) &&
                  std::isfinite(diag[1].effective_temperature) &&
                  std::isfinite(diag[2].effective_temperature),
              "edge_nan_ninf_posinf_edt_finite");
    }

    // 5. Allowed grammar bitmask bans top token (0), forcing pick of allowed token (2).
    {
        const float row[4] = {10.0f, 8.0f, 1.0f, 0.5f};
        const uint32_t mask[1] = {(1u << 2)};  // only token 2 allowed
        EdtSamplerParams p{};
        p.edt = true;
        p.temperature = 0.6f;
        p.allowed = mask;
        int out = -1;
        sample_tokens_host(row, 1, 4, nullptr, 0, p, &out);
        check(out == 2, "edge_allowed_bitmask_enforced");
    }
}

}  // namespace

int main() {
    test_default_off_bit_identical();
    test_edt_entropy_bounds_and_monotonicity();
    test_three_phase_transitions_and_auto_profile();
    test_verify_window_boundary_split_and_bonus_separation();
    test_edge_cases();
    if (g_failed != 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failed);
        return 1;
    }
    std::printf("ALL PHASE SAMPLING & EDT TESTS PASSED\n");
    return 0;
}
'''


class TestXeStrataPhaseSamplingEdt(unittest.TestCase):
    def test_headers_exist_and_zero_sycl_or_xe_dependencies(self) -> None:
        self.assertTrue(PHASE_HEADER.is_file(), f"Missing {PHASE_HEADER}")
        self.assertTrue(EDT_HEADER.is_file(), f"Missing {EDT_HEADER}")

        forbidden = re.compile(r"\b(sycl|CL/sycl|dpct|ze_api|level_zero|sycl::)\b")
        for hdr in (PHASE_HEADER, EDT_HEADER):
            text = hdr.read_text(encoding="utf-8")
            code_lines = [
                line for line in text.splitlines()
                if not line.lstrip().startswith("//")
            ]
            code_only = "\n".join(code_lines)
            self.assertIsNone(
                forbidden.search(code_only),
                f"Forbidden Intel SYCL/Xe token found in {hdr.name}",
            )

    @staticmethod
    def _compiler_supports_sanitizers() -> bool:
        gpp = shutil.which("g++")
        if not gpp:
            return False
        with tempfile.TemporaryDirectory(prefix="strata_phase_san_") as td:
            ext = ".exe" if os.name == "nt" else ""
            src = Path(td) / "probe.cpp"
            exe = Path(td) / f"probe{ext}"
            src.write_text("int main() { return 0; }\n", encoding="utf-8")
            comp = subprocess.run(
                [gpp, "-std=c++17", "-fsanitize=address,undefined", str(src), "-o", str(exe)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if comp.returncode != 0:
                return False
            run = subprocess.run([str(exe)], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
            return run.returncode == 0

    gpp: str | None = None
    san_ok: bool = False
    results: dict[str, tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str] | None, str]] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.gpp = shutil.which("g++")
        cls.results = {}
        if not cls.gpp:
            return
        cls.san_ok = cls._compiler_supports_sanitizers()
        variants: list[tuple[str, list[str], dict[str, str] | None]] = [
            ("release_O2", ["-O2"], None),
        ]
        if cls.san_ok:
            variants.append((
                "asan_ubsan",
                ["-O0", "-fsanitize=address,undefined"],
                {
                    "ASAN_OPTIONS": "detect_leaks=0:halt_on_error=1",
                    "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
                },
            ))

        def _build_and_run(label: str, extra_flags: list[str], env_overrides: dict[str, str] | None):
            with tempfile.TemporaryDirectory(prefix=f"strata_phase_edt_{label}_") as td:
                ext = ".exe" if os.name == "nt" else ""
                src = Path(td) / "test_phase_edt.cpp"
                exe = Path(td) / f"test_phase_edt{ext}"
                src.write_text(CPP_TEST_DRIVER, encoding="utf-8")
                cmd = [
                    cls.gpp,
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    *extra_flags,
                    f"-I{INCLUDE_DIR}",
                    str(src),
                    "-o",
                    str(exe),
                ]
                comp = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
                run = None
                if comp.returncode == 0 and not comp.stderr.strip():
                    run_env = os.environ.copy()
                    if env_overrides:
                        run_env.update(env_overrides)
                    run = subprocess.run([str(exe)], capture_output=True, text=True, encoding="utf-8", errors="replace", env=run_env, check=False)
                return comp, run, " ".join(extra_flags)

        with ThreadPoolExecutor(max_workers=len(variants)) as pool:
            futs = {label: pool.submit(_build_and_run, label, flags, env_ov) for label, flags, env_ov in variants}
            for label, fut in futs.items():
                cls.results[label] = fut.result()

    def _assert_variant(self, label: str) -> None:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        comp, run, flags_str = self.results[label]
        self.assertEqual(
            comp.returncode,
            0,
            f"Compilation failed ({flags_str}):\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
        )
        self.assertEqual(comp.stderr.strip(), "", f"Unexpected compiler warnings:\n{comp.stderr}")
        self.assertIsNotNone(run)
        assert run is not None
        self.assertEqual(
            run.returncode,
            0,
            f"Test binary failed ({flags_str}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("ALL PHASE SAMPLING & EDT TESTS PASSED", run.stdout)

    def test_cpp17_o2_wall_wextra_werror(self) -> None:
        self._assert_variant("release_O2")

    def test_cpp17_asan_ubsan(self) -> None:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        if not self.san_ok:
            self.skipTest("ASan/UBSan not supported by host g++")
        self._assert_variant("asan_ubsan")


if __name__ == "__main__":
    unittest.main()
