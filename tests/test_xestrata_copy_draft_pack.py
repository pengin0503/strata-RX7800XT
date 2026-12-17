"""Pytest harness compiling and executing a C++17 test binary under both
`-O2 -Wall -Wextra -Werror` and `-fsanitize=address,undefined` against
`engine/include/strata/spec/copy_draft_pack_rx7800xt.hpp`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest
from typing import Dict, Optional

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
HEADER_PATH = (
    REPO_ROOT
    / "engine"
    / "include"
    / "strata"
    / "spec"
    / "copy_draft_pack_rx7800xt.hpp"
)

CPP_TEST_SOURCE = r"""
#include "strata/spec/copy_draft_pack_rx7800xt.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

using namespace strata::spec;

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

const char* g_mock_env_val = nullptr;
const char* mock_env_lookup(const char* name) {
    if (name != nullptr && std::strcmp(name, kCopyDraftPackEnvVar) == 0) {
        return g_mock_env_val;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// 1. Default OFF & RX 7800 XT Invariants (Linear-Only, Zero-GPU, Strict Opt-In)
// ---------------------------------------------------------------------------
void test_default_off_and_invariants() {
    CHECK(!kCopyDraftPackDefaultEnabled);
    CHECK(kCopyDraftPackLinearOnly);
    CHECK(!kCopyDraftPackAllowTreeVerify);
    CHECK(kCopyDraftPackZeroGpuDep);
    CHECK(kCopyDraftPackGdnLayers == 30);

    // Strict opt-in env parser: only exact "1" enables
    g_mock_env_val = nullptr;
    CHECK(!copy_draft_pack_env_enabled(&mock_env_lookup));
    const char* falsy[] = {"", "0", "auto", "true", "TRUE", "yes", "2", "1 "};
    for (const char* v : falsy) {
        g_mock_env_val = v;
        CHECK(!copy_draft_pack_env_enabled(&mock_env_lookup));
    }
    g_mock_env_val = "1";
    CHECK(copy_draft_pack_env_enabled(&mock_env_lookup));

    // Default-constructed components are strictly OFF
    std::vector<int32_t> prompt;
    for (int i = 0; i < 64; ++i) prompt.push_back(100 + i);
    // Append a matching 6-token anchor from prompt
    std::vector<int32_t> anchor(prompt.begin() + 10, prompt.begin() + 16);

    CopyEditDrafter ce_default;
    CHECK(!ce_default.enabled());
    CHECK(!ce_default.copy_index_active());
    CHECK(!ce_default.edit_copy_active());
    ce_default.reset(prompt.data(), prompt.size());
    ce_default.append(anchor.data(), anchor.size());
    auto ce_prop = ce_default.propose(8);
    CHECK(ce_prop.tokens.empty());
    CHECK(ce_prop.linear_only);
    CHECK(ce_prop.branch_factor == 1);

    WideCalibResult fake_calib;
    fake_calib.calibrated = true;
    fake_calib.width_mask = kWideMask32 | kWideMask48 | kWideMask64;
    fake_calib.max_exact_width = 16;
    fake_calib.t_ms = {1.0, 1.8, 2.5, 3.2};

    WideCopyController wide_default(fake_calib, 16);
    CHECK(!wide_default.active());
    CHECK(wide_default.width_mask() == 0u);
    CHECK(wide_default.choose_copy_width(64, 128) == 0);
    CHECK(wide_default.choose_edit_width(64, 4, 0.9, true, 128) == 0);

    // calibrate_wide_copy with opt_in_enabled=false must not invoke callbacks
    int cb_calls = 0;
    std::string err;
    auto disabled_calib = calibrate_wide_copy(
        false, true, 16, 256, 1000,
        [&](const int32_t*, int, int64_t, int32_t*, std::string&) {
            ++cb_calls;
            return true;
        },
        [&](std::string&) {
            ++cb_calls;
            return true;
        },
        err);
    CHECK(!disabled_calib.calibrated);
    CHECK(disabled_calib.width_mask == 0u);
    CHECK(cb_calls == 0);

    GuessGate gate_default(0.5);
    CHECK(!gate_default.enabled());
    CHECK(!gate_default.start(0.99f));
    CHECK(!gate_default.extend(0.99f));

    // Default CopyDraftPack is OFF and produces empty linear proposal
    CopyDraftPack pack_default;
    CHECK(!pack_default.enabled());
    CHECK(pack_default.linear_only());
    pack_default.reset(prompt.data(), prompt.size());
    pack_default.append(anchor.data(), anchor.size());
    auto pack_prop = pack_default.propose(8);
    CHECK(pack_prop.tokens.empty());
    CHECK(pack_prop.source == ProposalSource::None);
    CHECK(pack_prop.linear_only);
    CHECK(pack_prop.branch_factor == 1);

    // Tree-Verify attempt must be rejected by RX 7800 XT invariant guard
    CopyDraftPackConfig bad_cfg;
    bad_cfg.enabled = true;
    bad_cfg.allow_tree_verify = true;
    std::string reason;
    CHECK(!validate_rx7800xt_pack_config(bad_cfg, &reason));
    CHECK(!reason.empty());

    CopyDraftPack rejected_pack(bad_cfg, fake_calib);
    CHECK(!rejected_pack.enabled());
    rejected_pack.reset(prompt.data(), prompt.size());
    rejected_pack.append(anchor.data(), anchor.size());
    CHECK(rejected_pack.propose(8).tokens.empty());

    std::printf("[PASS] test_default_off_and_invariants\n");
}

// ---------------------------------------------------------------------------
// 2. Window Hash Collision Safety & Formatting
// ---------------------------------------------------------------------------
void test_window_hash_collision_safety() {
    // Empty / nullptr returns exact FNV-1a offset basis
    CHECK(window_hash_fnv1a(nullptr, 0) == kWindowHashFnvOffsetBasis);
    const uint8_t dummy = 0x42;
    CHECK(window_hash_fnv1a(&dummy, 0) == kWindowHashFnvOffsetBasis);

    // Determinism & sensitivity to single-bit flips, length, and transpositions
    const char* msg_a = "strata_rx7800xt_window_001";
    const char* msg_b = "strata_rx7800xt_window_002";
    const uint64_t ha = window_hash_fnv1a(msg_a, std::strlen(msg_a));
    const uint64_t ha2 = window_hash_fnv1a(msg_a, std::strlen(msg_a));
    const uint64_t hb = window_hash_fnv1a(msg_b, std::strlen(msg_b));
    CHECK(ha == ha2);
    CHECK(ha != hb);
    CHECK(ha != window_hash_fnv1a(msg_a, std::strlen(msg_a) - 1));

    const uint8_t ab[2] = {0x12, 0x34};
    const uint8_t ba[2] = {0x34, 0x12};
    CHECK(window_hash_fnv1a(ab, 2) != window_hash_fnv1a(ba, 2));

    // Avalanche test: single-bit flips across 32 bytes must all be unique
    std::array<uint8_t, 32> base_buf{};
    for (size_t i = 0; i < base_buf.size(); ++i) {
        base_buf[i] = static_cast<uint8_t>(i * 7 + 3);
    }
    const uint64_t h_base = window_hash_fnv1a(base_buf.data(), base_buf.size());
    std::unordered_set<uint64_t> seen;
    seen.insert(h_base);
    for (size_t byte_i = 0; byte_i < base_buf.size(); ++byte_i) {
        for (int bit = 0; bit < 8; ++bit) {
            auto flipped = base_buf;
            flipped[byte_i] ^= static_cast<uint8_t>(1u << bit);
            const uint64_t hf = window_hash_fnv1a(flipped.data(), flipped.size());
            CHECK(hf != h_base);
            seen.insert(hf);
        }
    }
    CHECK(seen.size() == 1u + 32u * 8u);

    // 2,048 distinct token windows -> 0 collisions
    std::unordered_set<uint64_t> tok_hashes;
    tok_hashes.reserve(2048);
    int32_t win[8];
    for (int w = 0; w < 2048; ++w) {
        for (int j = 0; j < 8; ++j) {
            win[j] = (w * 31) + j * 17;
        }
        tok_hashes.insert(window_hash_tokens(win, 8));
    }
    CHECK(tok_hashes.size() == 2048u);

    // Formatting check (string + FILE*)
    const int32_t argmax[3] = {42, 1337, 7};
    const std::string line =
        format_window_hash_line(5, 128, 16, 0x0123456789abcdefULL, argmax, 3);
    CHECK(line == "5 128 16 0123456789abcdef 42 1337 7");

    std::FILE* tmp = std::tmpfile();
    CHECK(tmp != nullptr);
    if (tmp != nullptr) {
        window_hash_line(tmp, 5, 128, 16, 0x0123456789abcdefULL, argmax, 3);
        std::rewind(tmp);
        char read_buf[128]{};
        CHECK(std::fgets(read_buf, sizeof(read_buf), tmp) != nullptr);
        CHECK(std::string(read_buf) == "5 128 16 0123456789abcdef 42 1337 7\n");
        std::fclose(tmp);
    }

    // Forced hash-table bucket collisions in NgramChain (tiny table_size=16)
    // must never produce false-positive token matches
    NgramChain tiny(3, 16, 256);
    for (int g = 0; g < 20; ++g) {
        const int32_t seq[4] = {1000 + g * 10, 1001 + g * 10, 1002 + g * 10,
                                9000 + g};
        tiny.ingest(seq, 4);
    }
    const int32_t unseen_query[3] = {55551, 55552, 55553};
    int32_t out_toks[4]{};
    int mlen = -1;
    const int got = tiny.propose_after(unseen_query, 3, 4, out_toks, &mlen);
    CHECK(got == 0);
    CHECK(mlen == 0);

    std::printf("[PASS] test_window_hash_collision_safety\n");
}

// ---------------------------------------------------------------------------
// 3. NgramChain Longest-Match & Ring Eviction
// ---------------------------------------------------------------------------
void test_ngram_chain_longest_match_and_ring_eviction() {
    // 3a. 2-gram requires >=2 agreeing observations; >=3-gram activates immediately
    NgramChain ng(2, 4096, 4096);
    const int32_t first_bigram[4] = {1001, 11, 12, 99};
    const int32_t second_bigram[4] = {1002, 11, 12, 99};
    ng.ingest(first_bigram, 4);
    int32_t out[8]{};
    int mlen = 0;
    const int32_t q2[3] = {1003, 11, 12};
    // Only 1 observation -> 2-gram suppressed
    CHECK(ng.propose_after(q2, 3, 4, out, &mlen) == 0);
    CHECK(mlen == 0);

    // Second agreeing observation -> 2-gram activates
    ng.ingest(second_bigram, 4);
    const int k2 = ng.propose_after(q2, 3, 4, out, &mlen);
    CHECK(k2 >= 1);
    CHECK(mlen == 2);
    CHECK(out[0] == 99);

    // 3b. Longest-match precedence (5-gram beats 3-gram)
    ng.reset();
    const int32_t hist[] = {
        // 3-gram: [10, 20, 30] -> [300, 301, 302]
        88, 89, 10, 20, 30, 300, 301, 302,
        // 5-gram: [1, 2, 10, 20, 30] -> [500, 501, 502]
        1, 2, 10, 20, 30, 500, 501, 502,
    };
    ng.ingest(hist, static_cast<int64_t>(sizeof(hist) / sizeof(hist[0])));

    const int32_t q5[5] = {1, 2, 10, 20, 30};
    const int k5 = ng.propose_after(q5, 5, 3, out, &mlen);
    CHECK(k5 == 3);
    CHECK(mlen == 5);
    CHECK(out[0] == 500 && out[1] == 501 && out[2] == 502);

    const int32_t q3[5] = {77, 78, 10, 20, 30};
    const int k3 = ng.propose_after(q3, 5, 3, out, &mlen);
    CHECK(k3 == 3);
    CHECK(mlen == 3);
    // Most recent 3-gram [10, 20, 30] is at the second occurrence (-> 500, 501, 502)
    CHECK(out[0] == 500 && out[1] == 501 && out[2] == 502);

    // Now append a newer distinct 3-gram [10, 20, 30] -> [700, 701] with prefix [66, 67]
    const int32_t newer[] = {66, 67, 10, 20, 30, 700, 701};
    ng.ingest(newer, static_cast<int64_t>(sizeof(newer) / sizeof(newer[0])));

    // 5-gram [1, 2, 10, 20, 30] STILL wins with 500, 501, 502!
    const int k5_again = ng.propose_after(q5, 5, 3, out, &mlen);
    CHECK(k5_again == 3);
    CHECK(mlen == 5);
    CHECK(out[0] == 500 && out[1] == 501 && out[2] == 502);

    // Whereas 3-gram fallback [77, 78, 10, 20, 30] now returns newer [700, 701]
    const int k3_newer = ng.propose_after(q3, 5, 2, out, &mlen);
    CHECK(k3_newer == 2);
    CHECK(mlen == 3);
    CHECK(out[0] == 700 && out[1] == 701);

    // 3c. Ring eviction: small ring_capacity=32, table_size=512
    NgramChain ring_ng(3, 512, 32);
    const int32_t early_pat[6] = {101, 102, 103, 104, 105, 106};
    ring_ng.ingest(early_pat, 6);
    const int32_t q_early[4] = {101, 102, 103, 104};
    CHECK(ring_ng.propose_after(q_early, 4, 2, out, &mlen) == 2);
    CHECK(out[0] == 105 && out[1] == 106);
    CHECK(mlen == 4);

    // Push 40 fresh distinct tokens to wrap the 32-token ring completely
    for (int i = 0; i < 40; ++i) {
        ring_ng.append(2000 + i);
    }
    CHECK(ring_ng.size() == 46);
    CHECK(ring_ng.live_size() == 32);
    CHECK(ring_ng.oldest_valid_pos() == 14);

    // Early pattern is now evicted -> must NOT match or read stale ring data
    CHECK(ring_ng.propose_after(q_early, 4, 2, out, &mlen) == 0);
    CHECK(mlen == 0);

    // Recent pattern inside the live ring window MUST still match cleanly
    const int32_t q_recent[4] = {2015, 2016, 2017, 2018};
    const int k_recent = ring_ng.propose_after(q_recent, 4, 3, out, &mlen);
    CHECK(k_recent == 3);
    CHECK(mlen == 4);
    CHECK(out[0] == 2019 && out[1] == 2020 && out[2] == 2021);

    // Hash-table slot eviction under pressure (tiny table_size=16)
    NgramChain small_tbl(3, 16, 256);
    for (int i = 0; i < 64; ++i) small_tbl.append(4000 + i);
    CHECK(small_tbl.evicted_slots() > 0);

    std::printf("[PASS] test_ngram_chain_longest_match_and_ring_eviction\n");
}

// ---------------------------------------------------------------------------
// 4. CopyEdit & WideCopy on Summary (Verbatim Copy) and Code-Edit Patterns
// ---------------------------------------------------------------------------
void test_copy_edit_and_wide_copy_patterns() {
    // 4a. Summary / verbatim copy pattern (long prompt quoted linearly)
    std::vector<int32_t> doc_prompt;
    for (int i = 0; i < 160; ++i) doc_prompt.push_back(500 + i);

    CopyEditConfig ce_cfg;
    ce_cfg.enabled = true;
    CopyEditDrafter drafter(ce_cfg);
    drafter.reset(doc_prompt.data(), doc_prompt.size());

    // Emit 6 anchor tokens from offset 20..25 of prompt
    std::vector<int32_t> quote_start(doc_prompt.begin() + 20,
                                     doc_prompt.begin() + 26);
    drafter.append(quote_start.data(), quote_start.size());

    auto p1 = drafter.propose(15, 64);
    CHECK(!p1.tokens.empty());
    CHECK(!p1.is_edit);
    CHECK(p1.first_edit == -1);
    CHECK(p1.linear_only);
    CHECK(p1.branch_factor == 1);
    CHECK(p1.tokens.size() >= 63u);
    CHECK(p1.tokens[0] == doc_prompt[26]);
    CHECK(p1.tokens[14] == doc_prompt[40]);

    // Simulate accepting 15 drafts + 1 bonus token (16 total emitted)
    std::vector<int32_t> emitted1(doc_prompt.begin() + 26,
                                  doc_prompt.begin() + 42);
    drafter.append(emitted1.data(), emitted1.size());
    drafter.observe(15, 15, p1);

    // Next round should hit the copy cursor directly!
    auto p2 = drafter.propose(15, 64);
    CHECK(!p2.tokens.empty());
    CHECK(!p2.is_edit);
    CHECK(p2.tokens[0] == doc_prompt[42]);
    CHECK(drafter.stats().cursor_hits >= 1);

    // 4b. Code-edit pattern: repeated refactoring `old_sym` (900) -> `new_sym` (950)
    // Prompt has 4 lines with 6-token anchors (copy_match >= 6 locks EditCopy).
    std::vector<int32_t> code_prompt;
    for (int line = 0; line < 4; ++line) {
        const int base = 1000 + line * 20;
        for (int j = 0; j < 6; ++j) code_prompt.push_back(base + j);
        code_prompt.push_back(900);  // old_sym
        for (int j = 0; j < 6; ++j) code_prompt.push_back(base + 10 + j);
    }

    drafter.reset(code_prompt.data(), code_prompt.size());
    // Emit lines 0 and 1 with 900 -> 950 so EditCopy observes 2 confirmed edits
    std::vector<int32_t> edited_prefix;
    for (int line = 0; line < 2; ++line) {
        const int base = 1000 + line * 20;
        for (int j = 0; j < 6; ++j) edited_prefix.push_back(base + j);
        edited_prefix.push_back(950);  // new_sym
        for (int j = 0; j < 6; ++j) edited_prefix.push_back(base + 10 + j);
    }
    for (size_t i = 0; i < edited_prefix.size(); ++i) {
        drafter.append(edited_prefix[i]);
        (void) drafter.propose(8, 32);
    }
    CHECK(drafter.usable_rules() >= 1);

    // Now start line 2 with its 6-token anchor -> EditCopy should predict 950!
    const int base2 = 1000 + 2 * 20;
    for (int j = 0; j < 6; ++j) drafter.append(base2 + j);
    auto edit_prop = drafter.propose(12, 32);
    CHECK(edit_prop.is_edit);
    CHECK(edit_prop.first_edit == 0);
    CHECK(edit_prop.linear_only);
    CHECK(edit_prop.branch_factor == 1);
    CHECK(!edit_prop.tokens.empty());
    CHECK(edit_prop.tokens[0] == 950);
    CHECK(edit_prop.tokens[1] == base2 + 10);

    // 4c. Slotted + affine code-edit: [500, v, 501] -> [600, v+1, 601]
    std::vector<int32_t> affine_prompt;
    const int32_t vals[3] = {10, 20, 30};
    for (int line = 0; line < 3; ++line) {
        const int base = 3000 + line * 30;
        for (int j = 0; j < 6; ++j) affine_prompt.push_back(base + j);
        affine_prompt.push_back(500);
        affine_prompt.push_back(vals[line]);
        affine_prompt.push_back(501);
        for (int j = 0; j < 6; ++j) affine_prompt.push_back(base + 10 + j);
    }
    drafter.reset(affine_prompt.data(), affine_prompt.size());
    std::vector<int32_t> affine_out;
    for (int line = 0; line < 2; ++line) {
        const int base = 3000 + line * 30;
        for (int j = 0; j < 6; ++j) affine_out.push_back(base + j);
        affine_out.push_back(600);
        affine_out.push_back(vals[line] + 1);
        affine_out.push_back(601);
        for (int j = 0; j < 6; ++j) affine_out.push_back(base + 10 + j);
    }
    for (size_t i = 0; i < affine_out.size(); ++i) {
        drafter.append(affine_out[i]);
        (void) drafter.propose(8, 32);
    }
    CHECK(drafter.usable_rules() >= 1);
    const int base_aff2 = 3000 + 2 * 30;
    for (int j = 0; j < 6; ++j) drafter.append(base_aff2 + j);
    auto aff_prop = drafter.propose(12, 32);
    CHECK(aff_prop.is_edit);
    CHECK(aff_prop.first_edit == 0);
    CHECK(aff_prop.tokens.size() >= 3u);
    CHECK(aff_prop.tokens[0] == 600);
    CHECK(aff_prop.tokens[1] == 31);  // 30 + 1!
    CHECK(aff_prop.tokens[2] == 601);

    // 4d. WideCopy calibration (exact match vs drifting mismatch)
    std::string err;
    auto exact_calib = calibrate_wide_copy(
        true, true, 16, 256, 2048,
        [](const int32_t* toks, int n, int64_t pos0, int32_t* out,
           std::string&) {
            for (int i = 0; i < n; ++i) {
                out[i] = ((toks[i] * 7 + static_cast<int32_t>(pos0 + i)) % 1000) + 1;
            }
            return true;
        },
        [](std::string&) { return true; }, err);
    CHECK(exact_calib.calibrated);
    CHECK(exact_calib.mismatches == 0);
    CHECK(exact_calib.max_exact_width == 16);
    CHECK(exact_calib.width_mask == (kWideMask32 | kWideMask48 | kWideMask64));

    auto drift_calib = calibrate_wide_copy(
        true, true, 16, 256, 2048,
        [](const int32_t* toks, int n, int64_t pos0, int32_t* out,
           std::string&) {
            for (int i = 0; i < n; ++i) {
                int32_t v =
                    ((toks[i] * 7 + static_cast<int32_t>(pos0 + i)) % 1000) + 1;
                if (n > 4 && i == n - 1) v += 1;  // inject drift above width 4
                out[i] = v;
            }
            return true;
        },
        [](std::string&) { return true; }, err);
    CHECK(drift_calib.calibrated);
    CHECK(drift_calib.mismatches > 0);
    CHECK(drift_calib.max_exact_width == 4);

    // 4e. WideCopyController escalation (32/48/64), edit gating, and backoff
    WideCalibResult timed_calib;
    timed_calib.calibrated = true;
    timed_calib.max_exact_width = 16;
    timed_calib.width_mask = kWideMask32 | kWideMask48 | kWideMask64;
    timed_calib.t_ms = {10.0, 18.0, 25.0, 30.0};

    WideCopyController wc(timed_calib, 16, true);
    CHECK(wc.active());
    // Before a full base copy run, choose_copy_width stays at 0
    CHECK(wc.choose_copy_width(64, 128) == 0);
    // Observe 1 full base copy run (15/15 drafts accepted)
    wc.observe(16, 15, 15, false, 10.0);
    CHECK(wc.choose_copy_width(64, 128) == 64);
    CHECK(wc.choose_copy_width(50, 128) == 48);
    CHECK(wc.choose_copy_width(35, 128) == 32);
    CHECK(wc.choose_copy_width(20, 128) == 0);

    // Edit width pays when edit_last_hit=true and hit_rate high, never when false
    CHECK(wc.choose_edit_width(64, 4, 0.90, true, 128) == 64);
    CHECK(wc.choose_edit_width(64, 4, 0.90, false, 128) == 0);

    // Wide pass fails early (only 2/63 accepted in 30ms -> loses vs base 16/10ms)
    wc.observe(64, 2, 63, false, 30.0);
    CHECK(wc.stats().backoffs == 1);
    CHECK(wc.wide_need() == 2);
    CHECK(wc.choose_copy_width(64, 128) == 0);

    // After 2 consecutive full base copy runs, escalation resumes
    wc.observe(16, 15, 15, false, 10.0);
    CHECK(wc.choose_copy_width(64, 128) == 0);
    wc.observe(16, 15, 15, false, 10.0);
    CHECK(wc.choose_copy_width(64, 128) == 64);

    // 4f. Unified CopyDraftPack (opted-in): CopyIndex + WideCopy + NgramChain fallback
    CopyDraftPackConfig pack_cfg;
    pack_cfg.enabled = true;
    pack_cfg.ngram_table_size = 1024;
    pack_cfg.ngram_ring_capacity = 1024;
    CopyDraftPack pack(pack_cfg, timed_calib);
    CHECK(pack.enabled());
    CHECK(pack.linear_only());
    pack.reset(doc_prompt.data(), doc_prompt.size());
    pack.append(quote_start.data(), quote_start.size());
    auto up1 = pack.propose(15, 128);
    CHECK(up1.source == ProposalSource::CopyIndex);
    CHECK(up1.linear_only);
    CHECK(up1.branch_factor == 1);
    CHECK(up1.tokens.size() == 15u);

    // After observing full base copy pass, next propose escalates to wide 64!
    pack.append(emitted1.data(), emitted1.size());
    pack.observe(16, 15, 15, up1, 10.0);
    auto up2 = pack.propose(15, 128);
    CHECK(up2.source == ProposalSource::CopyIndex);
    CHECK(up2.recommended_width == 64);
    CHECK(up2.tokens.size() == 63u);
    CHECK(up2.linear_only);
    CHECK(up2.branch_factor == 1);

    // NgramChain fallback when CopyIndex has no 4-gram match (3-gram only)
    const int32_t ng_prompt[] = {71, 72, 73, 74, 75, 81, 82, 83};
    pack.reset(ng_prompt, 8);
    const int32_t ng_query[3] = {71, 72, 73};
    auto up_ng = pack.propose(4, 32, ng_query, 3);
    CHECK(up_ng.source == ProposalSource::NgramChain);
    CHECK(up_ng.match_len == 3);
    CHECK(up_ng.linear_only);
    CHECK(up_ng.branch_factor == 1);
    CHECK(up_ng.tokens.size() >= 2u);
    CHECK(up_ng.tokens[0] == 74 && up_ng.tokens[1] == 75);

    std::printf("[PASS] test_copy_edit_and_wide_copy_patterns\n");
}

// ---------------------------------------------------------------------------
// 5. GuessGate Backoff, Exploration, and Recovery
// ---------------------------------------------------------------------------
void test_guess_gate_backoff_and_recovery() {
    GuessGate gate(0.5, true);
    CHECK(gate.enabled());
    CHECK(!gate.is_measured(false));

    // Before kMin=3 cost observations, uses fixed theta=0.5
    CHECK(std::fabs(gate.threshold(false) - 0.5) < 1e-9);
    CHECK(gate.start(0.55f));
    CHECK(!gate.start(0.45f));

    // Measure costs: F = 10ms, back[0] = 10ms, back[1] = 12ms (C = 2ms), E = 1ms
    for (int i = 0; i < 4; ++i) {
        gate.observe_front(10.0);
        gate.observe_back(10.0, false);
        gate.observe_back(12.0, true);
        gate.observe_extend(1.0);
    }
    CHECK(gate.is_measured(false));
    CHECK(gate.is_measured(true));
    // With s = 1.0, threshold(false) = 2/10 = 0.20, threshold(true) = 3/10 = 0.30
    CHECK(gate.threshold(false) < 0.25);
    CHECK(gate.threshold(true) < 0.35);
    CHECK(gate.start(0.55f));
    CHECK(gate.extend(0.55f));

    // Backoff: repeated failed guesses + higher contention spike C
    for (int i = 0; i < 30; ++i) {
        gate.observe_guess(0.8f, false);
        gate.observe_back(18.0, true);  // contention rises toward 8ms
    }
    const double high_thresh = gate.threshold(false);
    CHECK(high_thresh > 0.65);
    CHECK(gate.started() == 30);
    CHECK(gate.held() == 0);

    // Refuses p=0.60 for kExplore-1 (15) times, then explores on the 16th!
    for (int i = 0; i < GuessGate::kExplore - 1; ++i) {
        CHECK(!gate.start(0.60f));
    }
    CHECK(gate.refused() == GuessGate::kExplore - 1);
    CHECK(gate.extend(0.60f));   // exploration allows extend at refused == kExplore - 1
    CHECK(gate.start(0.60f));    // 16th call triggers exploration probe
    CHECK(gate.refused() == 0);

    // Recovery: contention subsides & guesses succeed -> threshold drops again
    for (int i = 0; i < 60; ++i) {
        gate.observe_back(11.0, true);
        gate.observe_guess(0.60f, true);
    }
    const double recovered_thresh = gate.threshold(false);
    CHECK(recovered_thresh < high_thresh);
    CHECK(recovered_thresh < 0.45);
    CHECK(gate.start(0.60f));
    CHECK(gate.extend(0.60f));
    CHECK(gate.held() == 60);

    std::printf("[PASS] test_guess_gate_backoff_and_recovery\n");
}

}  // namespace

int main() {
    test_default_off_and_invariants();
    test_window_hash_collision_safety();
    test_ngram_chain_longest_match_and_ring_eviction();
    test_copy_edit_and_wide_copy_patterns();
    test_guess_gate_backoff_and_recovery();

    if (g_failures > 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::printf("ALL_TESTS_PASSED (5/5)\n");
    return 0;
}
"""


def _compiler_supports_sanitizers(gpp: str | None) -> bool:
    if not gpp:
        return False
    with tempfile.TemporaryDirectory(prefix="strata_san_probe_") as tmpdir:
        ext = ".exe" if os.name == "nt" else ""
        src = pathlib.Path(tmpdir) / "probe.cpp"
        binary = pathlib.Path(tmpdir) / f"probe{ext}"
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


def _compile_and_run(gpp: str, extra_flags: list[str]) -> Dict[str, object]:
    include_dir = REPO_ROOT / "engine" / "include"
    with tempfile.TemporaryDirectory(prefix="xestrata_copy_draft_pack_") as tmpdir:
        tmp_path = pathlib.Path(tmpdir)
        ext = ".exe" if os.name == "nt" else ""
        src_file = tmp_path / "test_copy_draft_pack.cpp"
        bin_file = tmp_path / f"test_copy_draft_pack{ext}"
        src_file.write_text(CPP_TEST_SOURCE, encoding="utf-8")

        cmd = [
            gpp,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            *extra_flags,
            f"-I{include_dir}",
            str(src_file),
            "-o",
            str(bin_file),
        ]
        compile_proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
        )
        run_proc = None
        if compile_proc.returncode == 0:
            run_proc = subprocess.run(
                [str(bin_file)], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
            )
        return {"compile_proc": compile_proc, "run_proc": run_proc}


class TestXeStrataCopyDraftPack(unittest.TestCase):
    gpp: Optional[str] = None
    release_build: Optional[Dict[str, object]] = None
    sanitizer_build: Optional[Dict[str, object]] = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.gpp = shutil.which("g++")
        if cls.gpp:
            san_ok = _compiler_supports_sanitizers(cls.gpp)
            if san_ok:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    f_rel = pool.submit(_compile_and_run, cls.gpp, ["-O2"])
                    f_san = pool.submit(
                        _compile_and_run,
                        cls.gpp,
                        ["-O0", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"],
                    )
                    cls.release_build = f_rel.result()
                    cls.sanitizer_build = f_san.result()
            else:
                cls.release_build = _compile_and_run(cls.gpp, ["-O2"])

    def _require_release(self) -> Dict[str, object]:
        if not self.gpp or self.release_build is None:
            self.skipTest("g++ not available on this host")
        return self.release_build

    def _require_sanitizer(self) -> Dict[str, object]:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        if self.sanitizer_build is None:
            self.skipTest("ASan/UBSan not supported by host g++")
        return self.sanitizer_build

    def test_header_exists_and_zero_gpu_dependencies(self) -> None:
        self.assertTrue(HEADER_PATH.is_file(), f"Expected header at {HEADER_PATH}")
        text = HEADER_PATH.read_text(encoding="utf-8")
        for forbidden in (
            "#include <sycl/",
            "#include <CL/",
            "#include <hip/",
            "#include <cuda",
            "sycl::",
            "hipMalloc",
            "cudaMalloc",
        ):
            self.assertNotIn(forbidden, text, f"Forbidden GPU dependency found: {forbidden}")

    def test_release_o2_compiles_and_passes_zero_warnings(self) -> None:
        release_build = self._require_release()
        compile_proc = release_build["compile_proc"]
        self.assertIsInstance(compile_proc, subprocess.CompletedProcess)
        assert isinstance(compile_proc, subprocess.CompletedProcess)
        self.assertEqual(
            compile_proc.returncode,
            0,
            f"O2 compile failed:\nSTDOUT:\n{compile_proc.stdout}\nSTDERR:\n{compile_proc.stderr}",
        )
        self.assertEqual(
            compile_proc.stderr.strip(),
            "",
            f"Expected 0 compiler warnings under -O2, got:\n{compile_proc.stderr}",
        )

        run_proc = release_build["run_proc"]
        self.assertIsInstance(run_proc, subprocess.CompletedProcess)
        assert isinstance(run_proc, subprocess.CompletedProcess)
        self.assertEqual(
            run_proc.returncode,
            0,
            f"O2 test binary failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}",
        )
        self.assertIn("ALL_TESTS_PASSED (5/5)", run_proc.stdout)

    def test_asan_ubsan_compiles_zero_warnings(self) -> None:
        sanitizer_build = self._require_sanitizer()
        compile_proc = sanitizer_build["compile_proc"]
        self.assertIsInstance(compile_proc, subprocess.CompletedProcess)
        assert isinstance(compile_proc, subprocess.CompletedProcess)
        self.assertEqual(
            compile_proc.returncode,
            0,
            f"ASan/UBSan compile failed:\nSTDOUT:\n{compile_proc.stdout}\nSTDERR:\n{compile_proc.stderr}",
        )
        self.assertEqual(
            compile_proc.stderr.strip(),
            "",
            f"Expected 0 compiler warnings under ASan/UBSan, got:\n{compile_proc.stderr}",
        )

    def test_default_off_and_linear_only_invariants(self) -> None:
        sanitizer_build = self._require_sanitizer()
        run_proc = sanitizer_build["run_proc"]
        self.assertIsInstance(run_proc, subprocess.CompletedProcess)
        assert isinstance(run_proc, subprocess.CompletedProcess)
        self.assertEqual(
            run_proc.returncode,
            0,
            f"ASan/UBSan run failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}",
        )
        self.assertIn("[PASS] test_default_off_and_invariants", run_proc.stdout)

    def test_window_hash_collision_safety(self) -> None:
        sanitizer_build = self._require_sanitizer()
        run_proc = sanitizer_build["run_proc"]
        self.assertIsInstance(run_proc, subprocess.CompletedProcess)
        assert isinstance(run_proc, subprocess.CompletedProcess)
        self.assertEqual(run_proc.returncode, 0)
        self.assertIn("[PASS] test_window_hash_collision_safety", run_proc.stdout)

    def test_ngram_chain_longest_match_and_ring_eviction(self) -> None:
        sanitizer_build = self._require_sanitizer()
        run_proc = sanitizer_build["run_proc"]
        self.assertIsInstance(run_proc, subprocess.CompletedProcess)
        assert isinstance(run_proc, subprocess.CompletedProcess)
        self.assertEqual(run_proc.returncode, 0)
        self.assertIn("[PASS] test_ngram_chain_longest_match_and_ring_eviction", run_proc.stdout)

    def test_copy_edit_and_wide_copy_on_code_edit_and_summary_patterns(self) -> None:
        sanitizer_build = self._require_sanitizer()
        run_proc = sanitizer_build["run_proc"]
        self.assertIsInstance(run_proc, subprocess.CompletedProcess)
        assert isinstance(run_proc, subprocess.CompletedProcess)
        self.assertEqual(run_proc.returncode, 0)
        self.assertIn("[PASS] test_copy_edit_and_wide_copy_patterns", run_proc.stdout)

    def test_guess_gate_backoff_and_recovery(self) -> None:
        sanitizer_build = self._require_sanitizer()
        run_proc = sanitizer_build["run_proc"]
        self.assertIsInstance(run_proc, subprocess.CompletedProcess)
        assert isinstance(run_proc, subprocess.CompletedProcess)
        self.assertEqual(run_proc.returncode, 0)
        self.assertIn("[PASS] test_guess_gate_backoff_and_recovery", run_proc.stdout)
        self.assertIn("ALL_TESTS_PASSED (5/5)", run_proc.stdout)


if __name__ == "__main__":
    unittest.main()
