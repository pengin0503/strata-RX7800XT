// SPDX-FileCopyrightText: 2026 pengin0503 and Strata RX 7800 XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Host C++20 unit test for R49 Stream 1 GPU-autonomous zero-CPU-sync decode primitives:
//   - tools/patches/hip_prototypes/rx7800xt_gpu_autonomous_decode.cuh
//   - engine/include/strata/kernels/rx7800xt_hip_optin_wiring.hpp
//
// Verifies:
//   1. 0-ULP bit-exact parity across 1,200+ randomized embedding rows vs Mix1GpuModel::embed_row_f32
//      (covering edge BF16 scales, subnormals, signed zero, negative int8, non-multiple-of-32 blocks).
//   2. Bounds and EOS-stopped guards on embed gather.
//   3. Multi-step K-token autonomous ring-buffer burst advance and circular wrap.
//   4. Early EOS stop behavior on both eos_id and eos_id2 (remaining burst steps become no-ops).
//   5. Dynamic std::getenv("STRATA_GPU_AUTONOMOUS_DECODE") opt-in wiring (default OFF, uncached).

#include "strata/kernels/rx7800xt_hip_optin_wiring.hpp"
#include "rx7800xt_gpu_autonomous_decode.cuh"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_checks = 0;

bool expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "rx7800xt_gpu_autonomous_decode_test FAIL: %s\n", msg);
        return false;
    }
    return true;
}

// Exact copy of Mix1GpuModel::bf16_to_f32_host + Mix1GpuModel::embed_row_f32 for 0-ULP oracle.
float oracle_bf16_to_f32(std::uint16_t u) {
    const std::uint32_t bits = static_cast<std::uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

void oracle_mix1_embed_row_f32(
    const std::int8_t* codes,
    const std::uint16_t* scales,
    std::int32_t token_id,
    std::int32_t embed_dim,
    float* out) {
    const std::int32_t n_blk = embed_dim / 128;
    const std::int8_t* row_c = codes + static_cast<std::size_t>(token_id) * static_cast<std::size_t>(embed_dim);
    const std::uint16_t* row_s = scales + static_cast<std::size_t>(token_id) * static_cast<std::size_t>(n_blk);
    for (std::int32_t b = 0; b < n_blk; ++b) {
        const float sc = oracle_bf16_to_f32(row_s[b]);
        const std::int32_t base = b * 128;
        for (std::int32_t j = 0; j < 128; ++j) {
            out[base + j] = static_cast<float>(row_c[base + j]) * sc;
        }
    }
}

std::uint32_t float_bits(float v) {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

bool test_embed_gather_0ulp_randomized_rows() {
    using namespace strata::hip_proto::gpu_autonomous_decode;

    // Non-multiple-of-32 block counts plus Wave32-aligned counts.
    constexpr std::array<std::int32_t, 9> kBlockCounts = {1, 3, 7, 15, 17, 31, 32, 33, 63};
    // Edge BF16 scales: +0, -0, min/max subnormals, min normal, +/-1, +/-0.5, max/min finite, etc.
    constexpr std::array<std::uint16_t, 14> kEdgeScales = {
        0x0000u,  // +0.0
        0x8000u,  // -0.0
        0x0001u,  // smallest +subnormal
        0x8001u,  // smallest -subnormal
        0x007Fu,  // largest +subnormal
        0x807Fu,  // largest -subnormal
        0x0080u,  // smallest +normal
        0x8080u,  // smallest -normal
        0x3F80u,  // +1.0
        0xBF80u,  // -1.0
        0x3F00u,  // +0.5
        0xBF00u,  // -0.5
        0x7F7Fu,  // max finite BF16
        0xFF7Fu,  // min finite BF16
    };
    constexpr std::array<std::int8_t, 7> kEdgeCodes = {-128, -127, -64, -1, 0, 1, 127};

    std::mt19937 rng(0x52343953u);
    std::uniform_int_distribution<int> code_dist(-128, 127);
    std::uniform_int_distribution<int> scale_exp_dist(0, 254);  // finite BF16 exponents only
    std::uniform_int_distribution<int> scale_mant_dist(0, 127);
    std::uniform_int_distribution<int> sign_dist(0, 1);

    int total_rows_verified = 0;

    for (std::int32_t n_blk : kBlockCounts) {
        const std::int32_t embed_dim = n_blk * 128;
        const std::int32_t vocab_size = 140;  // 9 * 140 = 1,260 total rows verified

        std::vector<std::int8_t> codes(static_cast<std::size_t>(vocab_size) * static_cast<std::size_t>(embed_dim));
        std::vector<std::uint16_t> scales(static_cast<std::size_t>(vocab_size) * static_cast<std::size_t>(n_blk));

        for (std::int32_t row = 0; row < vocab_size; ++row) {
            const std::size_t c_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(embed_dim);
            const std::size_t s_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blk);
            for (std::int32_t b = 0; b < n_blk; ++b) {
                if (row < 20) {
                    scales[s_base + static_cast<std::size_t>(b)] =
                        kEdgeScales[static_cast<std::size_t>((row + b) % static_cast<int>(kEdgeScales.size()))];
                } else {
                    const std::uint16_t sgn = static_cast<std::uint16_t>(sign_dist(rng) << 15);
                    const std::uint16_t exp = static_cast<std::uint16_t>(scale_exp_dist(rng) << 7);
                    const std::uint16_t mant = static_cast<std::uint16_t>(scale_mant_dist(rng));
                    scales[s_base + static_cast<std::size_t>(b)] = static_cast<std::uint16_t>(sgn | exp | mant);
                }
            }
            for (std::int32_t i = 0; i < embed_dim; ++i) {
                if (row < 10) {
                    codes[c_base + static_cast<std::size_t>(i)] =
                        kEdgeCodes[static_cast<std::size_t>((row + i) % static_cast<int>(kEdgeCodes.size()))];
                } else {
                    codes[c_base + static_cast<std::size_t>(i)] = static_cast<std::int8_t>(code_dist(rng));
                }
            }
        }

        std::vector<float> ref_out(static_cast<std::size_t>(embed_dim), 0.0f);
        std::vector<float> oracle_out(static_cast<std::size_t>(embed_dim), 0.0f);
        std::int32_t stopped = 0;

        for (std::int32_t tok = 0; tok < vocab_size; ++tok) {
            std::int32_t d_token_id = tok;
            std::fill(ref_out.begin(), ref_out.end(), -999.0f);
            std::fill(oracle_out.begin(), oracle_out.end(), 999.0f);

            const bool ok = ref_embed_gather_i8_bf16_f32(
                &d_token_id, &stopped, codes.data(), scales.data(), ref_out.data(), vocab_size, embed_dim);
            if (!ok) {
                return expect(false, "ref_embed_gather_i8_bf16_f32 unexpectedly returned false");
            }
            oracle_mix1_embed_row_f32(codes.data(), scales.data(), tok, embed_dim, oracle_out.data());

            for (std::int32_t i = 0; i < embed_dim; ++i) {
                if (float_bits(ref_out[static_cast<std::size_t>(i)]) !=
                    float_bits(oracle_out[static_cast<std::size_t>(i)])) {
                    std::fprintf(
                        stderr,
                        "0-ULP mismatch at n_blk=%d tok=%d idx=%d: ref=0x%08x oracle=0x%08x\n",
                        n_blk,
                        tok,
                        i,
                        float_bits(ref_out[static_cast<std::size_t>(i)]),
                        float_bits(oracle_out[static_cast<std::size_t>(i)]));
                    return expect(false, "embed gather 0-ULP bit-exact parity failed");
                }
            }
            ++total_rows_verified;
        }
    }

    if (!expect(total_rows_verified >= 1000, "must verify at least 1,000 randomized embedding rows")) {
        return false;
    }
    if (!expect(total_rows_verified == 1260, "expected 1,260 total verified rows (9 configs x 140 rows)")) {
        return false;
    }
    return true;
}

bool test_embed_gather_guards() {
    using namespace strata::hip_proto::gpu_autonomous_decode;

    constexpr std::int32_t kVocab = 8;
    constexpr std::int32_t kDim = 256;
    std::vector<std::int8_t> codes(static_cast<std::size_t>(kVocab * kDim), 42);
    std::vector<std::uint16_t> scales(static_cast<std::size_t>(kVocab * (kDim / 128)), 0x3F80u);
    std::vector<float> out(static_cast<std::size_t>(kDim), 123.5f);

    // 1. Stopped flag active -> clean no-op, output untouched
    std::int32_t tok = 3;
    std::int32_t stopped = 1;
    if (!expect(!ref_embed_gather_i8_bf16_f32(&tok, &stopped, codes.data(), scales.data(), out.data(), kVocab, kDim),
                "embed gather must no-op when *d_stopped != 0")) {
        return false;
    }
    for (float v : out) {
        if (float_bits(v) != float_bits(123.5f)) {
            return expect(false, "stopped embed gather modified output buffer");
        }
    }

    // 2. Out-of-bounds token id (negative and >= vocab) -> clean no-op
    stopped = 0;
    tok = -1;
    if (!expect(!ref_embed_gather_i8_bf16_f32(&tok, &stopped, codes.data(), scales.data(), out.data(), kVocab, kDim),
                "embed gather must reject negative token id")) {
        return false;
    }
    tok = kVocab;
    if (!expect(!ref_embed_gather_i8_bf16_f32(&tok, &stopped, codes.data(), scales.data(), out.data(), kVocab, kDim),
                "embed gather must reject token id >= vocab_size")) {
        return false;
    }
    for (float v : out) {
        if (float_bits(v) != float_bits(123.5f)) {
            return expect(false, "out-of-bounds embed gather modified output buffer");
        }
    }

    // 3. Invalid embed_dim < 128 or null pointers -> clean no-op
    tok = 0;
    if (!expect(!ref_embed_gather_i8_bf16_f32(&tok, &stopped, codes.data(), scales.data(), out.data(), kVocab, 64),
                "embed gather must reject embed_dim < 128")) {
        return false;
    }
    if (!expect(!ref_embed_gather_i8_bf16_f32(nullptr, &stopped, codes.data(), scales.data(), out.data(), kVocab, kDim),
                "embed gather must reject null d_token_id")) {
        return false;
    }

    // 4. Grid sizing helper check
    if (!expect(embed_gather_grid_blocks(128) == 1 && embed_gather_grid_blocks(4096) == 16 &&
                    embed_gather_grid_blocks(384) == 2 && embed_gather_grid_blocks(64) == 0,
                "embed_gather_grid_blocks Wave32 sizing")) {
        return false;
    }

    return true;
}

bool test_ring_commit_burst_and_early_eos() {
    using namespace strata::hip_proto::gpu_autonomous_decode;

    constexpr std::int32_t kEos1 = 151645;
    constexpr std::int32_t kEos2 = 151643;
    constexpr std::int32_t kSentinel = -7777;

    // Scenario A: Full 16-step burst without EOS
    {
        constexpr std::int32_t kSteps = 16;
        std::array<std::int32_t, kSteps> ring{};
        ring.fill(kSentinel);

        std::int32_t d_token_id = 100;
        std::int32_t d_pos = 50;
        std::int32_t d_stopped = 0;
        std::int32_t d_committed = 0;

        for (std::int32_t s = 0; s < kSteps; ++s) {
            std::int32_t d_argmax = 2000 + s * 7;
            const bool ran = ref_ring_commit_and_advance(
                &d_argmax, ring.data(), &d_token_id, &d_pos, &d_stopped,
                s, kSteps, kEos1, kEos2, &d_committed);
            if (!expect(ran, "non-EOS burst step must commit")) {
                return false;
            }
            if (!expect(d_token_id == d_argmax && d_pos == 50 + s + 1 && d_stopped == 0 && d_committed == s + 1,
                        "burst step state update mismatch")) {
                return false;
            }
            if (!expect(ring[static_cast<std::size_t>(s)] == d_argmax, "ring buffer slot mismatch")) {
                return false;
            }
        }
    }

    // Scenario B: Early EOS on eos_id at step 4 of a 12-step autonomous burst
    {
        constexpr std::int32_t kBurst = 12;
        std::array<std::int32_t, kBurst> ring{};
        ring.fill(kSentinel);

        std::int32_t d_token_id = 10;
        std::int32_t d_pos = 100;
        std::int32_t d_stopped = 0;
        std::int32_t d_committed = 0;

        constexpr std::array<std::int32_t, kBurst> kPreds = {
            11, 12, 13, 14, kEos1, 99, 100, 101, 102, 103, 104, 105};

        for (std::int32_t s = 0; s < kBurst; ++s) {
            std::int32_t d_argmax = kPreds[static_cast<std::size_t>(s)];
            const bool ran = ref_ring_commit_and_advance(
                &d_argmax, ring.data(), &d_token_id, &d_pos, &d_stopped,
                s, kBurst, kEos1, kEos2, &d_committed);
            if (s <= 4) {
                if (!expect(ran, "steps up to and including EOS must commit")) {
                    return false;
                }
            } else {
                if (!expect(!ran, "steps after EOS must be no-ops")) {
                    return false;
                }
            }
        }

        if (!expect(d_stopped == 1, "eos_id must latch *d_stopped = 1")) {
            return false;
        }
        if (!expect(d_committed == 5, "exact 5 tokens committed before stop")) {
            return false;
        }
        if (!expect(d_pos == 105, "*d_pos must stop advancing after EOS")) {
            return false;
        }
        if (!expect(d_token_id == kEos1, "*d_token_id must remain at EOS token")) {
            return false;
        }
        for (std::int32_t s = 0; s < 5; ++s) {
            if (!expect(ring[static_cast<std::size_t>(s)] == kPreds[static_cast<std::size_t>(s)],
                        "committed ring entry mismatch before EOS")) {
                return false;
            }
        }
        for (std::int32_t s = 5; s < kBurst; ++s) {
            if (!expect(ring[static_cast<std::size_t>(s)] == kSentinel,
                        "ring slots after EOS must remain untouched")) {
                return false;
            }
        }
    }

    // Scenario C: Early EOS on secondary eos_id2 at step 0 + chained embed gather no-op
    {
        constexpr std::int32_t kBurst = 6;
        std::array<std::int32_t, kBurst> ring{};
        ring.fill(kSentinel);

        std::int32_t d_token_id = 5;
        std::int32_t d_pos = 0;
        std::int32_t d_stopped = 0;
        std::int32_t d_committed = 0;

        std::vector<std::int8_t> codes(10 * 128, 3);
        std::vector<std::uint16_t> scales(10, 0x3F80u);
        std::vector<float> embed(128, 77.0f);

        // Step 0: gather succeeds, argmax produces eos_id2 -> commits & latches stopped=1
        if (!expect(ref_embed_gather_i8_bf16_f32(&d_token_id, &d_stopped, codes.data(), scales.data(), embed.data(), 10, 128),
                    "step 0 embed gather must succeed")) {
            return false;
        }
        if (!expect(float_bits(embed[0]) == float_bits(3.0f), "step 0 embed value must be 3.0f")) {
            return false;
        }

        std::int32_t argmax0 = kEos2;
        if (!expect(ref_ring_commit_and_advance(&argmax0, ring.data(), &d_token_id, &d_pos, &d_stopped,
                                                0, kBurst, kEos1, kEos2, &d_committed),
                    "step 0 EOS2 commit must run")) {
            return false;
        }
        if (!expect(d_stopped == 1 && d_pos == 1 && d_committed == 1 && ring[0] == kEos2,
                    "step 0 EOS2 state check")) {
            return false;
        }

        // Step 1..5: both embed gather and ring commit become clean no-ops
        std::fill(embed.begin(), embed.end(), -55.0f);
        for (std::int32_t s = 1; s < kBurst; ++s) {
            std::int32_t argmax_s = 7;
            if (!expect(!ref_embed_gather_i8_bf16_f32(&d_token_id, &d_stopped, codes.data(), scales.data(), embed.data(), 10, 128),
                        "post-EOS2 embed gather must no-op")) {
                return false;
            }
            if (!expect(!ref_ring_commit_and_advance(&argmax_s, ring.data(), &d_token_id, &d_pos, &d_stopped,
                                                     s, kBurst, kEos1, kEos2, &d_committed),
                        "post-EOS2 ring commit must no-op")) {
                return false;
            }
        }
        if (!expect(float_bits(embed[0]) == float_bits(-55.0f) && d_pos == 1 && d_committed == 1 && ring[1] == kSentinel,
                    "post-EOS2 buffers must remain untouched")) {
            return false;
        }
    }

    // Scenario D: Circular ring wrap-around when step_idx >= ring_capacity
    {
        std::array<std::int32_t, 4> ring{};
        ring.fill(kSentinel);
        std::int32_t d_token_id = 0;
        std::int32_t d_pos = 0;
        std::int32_t d_stopped = 0;
        for (std::int32_t s = 0; s < 10; ++s) {
            std::int32_t argmax_s = 500 + s;
            if (!expect(ref_ring_commit_and_advance(&argmax_s, ring.data(), &d_token_id, &d_pos, &d_stopped,
                                                    s, 4, kEos1, -1, nullptr),
                        "circular ring commit must succeed")) {
                return false;
            }
        }
        if (!expect(ring[0] == 508 && ring[1] == 509 && ring[2] == 506 && ring[3] == 507 && d_pos == 10,
                    "circular ring wrap-around contents mismatch")) {
            return false;
        }
    }

    return true;
}

bool test_optin_wiring_and_dynamic_env() {
    using namespace strata::kernels;

    // Default compile-time opt-in macros must be OFF
    if (!expect(STRATA_RX7800XT_GPU_AUTONOMOUS_DECODE == 0,
                "STRATA_RX7800XT_GPU_AUTONOMOUS_DECODE must default to 0")) {
        return false;
    }
    if (!expect(STRATA_GPU_AUTONOMOUS_DECODE == 0,
                "STRATA_GPU_AUTONOMOUS_DECODE must default to 0")) {
        return false;
    }
    if (!expect(!rx7800xt_gpu_autonomous_decode_compiled_in(),
                "rx7800xt_gpu_autonomous_decode_compiled_in() must default to false")) {
        return false;
    }

    // Direct parser truth table
    if (!expect(!rx7800xt_parse_optin_env_flag(nullptr, false) &&
                    !rx7800xt_parse_optin_env_flag("", false) &&
                    !rx7800xt_parse_optin_env_flag("   ", false) &&
                    !rx7800xt_parse_optin_env_flag("0", false) &&
                    !rx7800xt_parse_optin_env_flag("false", false) &&
                    !rx7800xt_parse_optin_env_flag("OFF", false) &&
                    !rx7800xt_parse_optin_env_flag("no", false) &&
                    !rx7800xt_parse_optin_env_flag("invalid_val", false) &&
                    rx7800xt_parse_optin_env_flag("1", false) &&
                    rx7800xt_parse_optin_env_flag(" 1 ", false) &&
                    rx7800xt_parse_optin_env_flag("true", false) &&
                    rx7800xt_parse_optin_env_flag("TRUE", false) &&
                    rx7800xt_parse_optin_env_flag("On", false) &&
                    rx7800xt_parse_optin_env_flag("YES", false),
                "rx7800xt_parse_optin_env_flag truth table")) {
        return false;
    }

    // Dynamic std::getenv toggling (verifies zero static caching)
    ::unsetenv("STRATA_GPU_AUTONOMOUS_DECODE");
    if (!expect(!rx7800xt_gpu_autonomous_decode_env_enabled() && !rx7800xt_gpu_autonomous_decode_enabled(),
                "unset STRATA_GPU_AUTONOMOUS_DECODE must evaluate to false")) {
        return false;
    }

    ::setenv("STRATA_GPU_AUTONOMOUS_DECODE", "1", 1);
    if (!expect(rx7800xt_gpu_autonomous_decode_env_enabled() && rx7800xt_gpu_autonomous_decode_enabled(),
                "STRATA_GPU_AUTONOMOUS_DECODE=1 must dynamically enable")) {
        return false;
    }

    ::setenv("STRATA_GPU_AUTONOMOUS_DECODE", "0", 1);
    if (!expect(!rx7800xt_gpu_autonomous_decode_env_enabled() && !rx7800xt_gpu_autonomous_decode_enabled(),
                "STRATA_GPU_AUTONOMOUS_DECODE=0 must dynamically disable")) {
        return false;
    }

    ::setenv("STRATA_GPU_AUTONOMOUS_DECODE", "true", 1);
    if (!expect(rx7800xt_gpu_autonomous_decode_env_enabled(),
                "STRATA_GPU_AUTONOMOUS_DECODE=true must dynamically enable")) {
        return false;
    }

    ::unsetenv("STRATA_GPU_AUTONOMOUS_DECODE");
    if (!expect(!rx7800xt_gpu_autonomous_decode_env_enabled(),
                "unset STRATA_GPU_AUTONOMOUS_DECODE after toggle must return false")) {
        return false;
    }

    return true;
}

}  // namespace

int main() {
    if (!test_embed_gather_0ulp_randomized_rows()) return 1;
    if (!test_embed_gather_guards()) return 1;
    if (!test_ring_commit_burst_and_early_eos()) return 1;
    if (!test_optin_wiring_and_dynamic_env()) return 1;

    std::printf("rx7800xt_gpu_autonomous_decode_test PASS (%d checks)\n", g_checks);
    return 0;
}
