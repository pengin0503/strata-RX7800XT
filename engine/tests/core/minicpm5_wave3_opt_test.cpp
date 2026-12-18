#include "strata/core/minicpm5_hotset_rebalancer.hpp"
#include "strata/core/minicpm5_runtime_flags.hpp"
#include "strata/kernels/minicpm5_dspark_rdna3.hpp"
#include "strata/kernels/minicpm5_octave_kv_rdna3.hpp"
#include "strata/kernels/minicpm5_rdna3.hpp"
#include "strata/kernels/minicpm5_zen5_cold_expert.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_failures = 0;

#define W3_CHECK(cond)                                                            \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

#define W3_NEAR(a, b, tol)                                                                  \
    do {                                                                                    \
        const double _va = static_cast<double>(a);                                          \
        const double _vb = static_cast<double>(b);                                          \
        if (!std::isfinite(_va) || !std::isfinite(_vb) || std::fabs(_va - _vb) > (tol)) {   \
            std::fprintf(stderr, "FAIL [%s:%d]: |%g - %g| > %g\n",                          \
                         __FILE__, __LINE__, _va, _vb, static_cast<double>(tol));           \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

void set_env_portable(const char* key, const char* val) {
#if defined(_WIN32)
    _putenv_s(key, val != nullptr ? val : "");
#else
    if (val == nullptr) {
        unsetenv(key);
    } else {
        setenv(key, val, 1);
    }
#endif
}

constexpr std::array<const char*, 12> kAll12Flags = {
    strata::minicpm5::kEnvRdna3Fa,
    strata::minicpm5::kEnvMoeRdna3,
    strata::minicpm5::kEnvDualStream,
    strata::minicpm5::kEnvNtMall,
    strata::minicpm5::kEnvPrefetchRoute,
    strata::minicpm5::kEnvDspark,
    strata::minicpm5::kEnvOctaveKv,
    strata::minicpm5::kEnvHotsetRebalance,
    strata::minicpm5::kEnvZen5ColdExpert,
    strata::minicpm5::kEnvTrustKlTopk,
    strata::minicpm5::kEnvMonomoe,
    strata::minicpm5::kEnvOsTune,
};

void clear_all_flags() {
    for (const char* key : kAll12Flags) {
        set_env_portable(key, nullptr);
    }
    set_env_portable(strata::minicpm5::kEnvDsparkQuantMode, nullptr);
    set_env_portable(strata::minicpm5::kEnvTrustKlKMin, nullptr);
}

// -----------------------------------------------------------------------------
// Suite 1: All 12 STRATA_MINICPM5_* flags default-OFF (Delta-KLD = 0.0)
// -----------------------------------------------------------------------------
void test_all_12_flags_default_off() {
    clear_all_flags();

    // First-access cached runtime flags must all be OFF.
    W3_CHECK(!strata::minicpm5::any_opt_enabled());
    W3_CHECK(!strata::minicpm5::rdna3_fa());
    W3_CHECK(!strata::minicpm5::moe_rdna3());
    W3_CHECK(!strata::minicpm5::dual_stream());
    W3_CHECK(!strata::minicpm5::nt_mall());
    W3_CHECK(!strata::minicpm5::prefetch_route());
    W3_CHECK(!strata::minicpm5::dspark());
    W3_CHECK(!strata::minicpm5::octave_kv());
    W3_CHECK(!strata::minicpm5::hotset_rebalance());
    W3_CHECK(!strata::minicpm5::zen5_cold_expert());
    W3_CHECK(!strata::minicpm5::trustkl_topk());
    W3_CHECK(!strata::minicpm5::monomoe());
    W3_CHECK(!strata::minicpm5::os_tune());
    W3_CHECK(strata::minicpm5::trustkl_k_min() == 12);
    W3_CHECK(std::strcmp(strata::minicpm5::dspark_quant_mode(), "bf16") == 0);

    // Header-level helpers must all default OFF.
    W3_CHECK(!strata::kernels::minicpm5_rdna3::RuntimeGuards::from_env().any_enabled());
    W3_CHECK(!strata::kernels::minicpm5_dspark::is_dspark_enabled());
    W3_CHECK(!strata::kernels::minicpm5_octave_kv::is_minicpm5_octave_kv_enabled());
    W3_CHECK(!strata::core::is_minicpm5_hotset_rebalance_enabled());
    W3_CHECK(!strata::kernels::minicpm5_zen5::is_zen5_cold_expert_enabled());

    // Non-"1" values must NOT enable any flag.
    for (const char* non_one : {"", "0", "true", "yes", "2"}) {
        for (const char* key : kAll12Flags) {
            set_env_portable(key, non_one);
            W3_CHECK(!strata::minicpm5::detail::parse_opt_in_flag(key));
        }
        W3_CHECK(!strata::kernels::minicpm5_rdna3::RuntimeGuards::from_env().any_enabled());
        W3_CHECK(!strata::kernels::minicpm5_dspark::is_dspark_enabled());
        W3_CHECK(!strata::kernels::minicpm5_octave_kv::is_minicpm5_octave_kv_enabled());
        W3_CHECK(!strata::core::is_minicpm5_hotset_rebalance_enabled());
        W3_CHECK(!strata::kernels::minicpm5_zen5::is_zen5_cold_expert_enabled());
    }

    // Exact "1" enables each flag via parser & header helpers.
    for (const char* key : kAll12Flags) {
        set_env_portable(key, "1");
        W3_CHECK(strata::minicpm5::detail::parse_opt_in_flag(key));
    }
    const auto guards_on = strata::kernels::minicpm5_rdna3::RuntimeGuards::from_env();
    W3_CHECK(guards_on.rdna3_fa && guards_on.moe_rdna3 && guards_on.dual_stream &&
             guards_on.nt_mall && guards_on.prefetch_route);
    W3_CHECK(strata::kernels::minicpm5_dspark::is_dspark_enabled());
    W3_CHECK(strata::kernels::minicpm5_octave_kv::is_minicpm5_octave_kv_enabled());
    W3_CHECK(strata::core::is_minicpm5_hotset_rebalance_enabled());
    W3_CHECK(strata::kernels::minicpm5_zen5::is_zen5_cold_expert_enabled());

    clear_all_flags();

    // Verify Delta-KLD = 0.0 invariant when disabled.
    W3_NEAR(strata::kernels::minicpm5_octave_kv::MiniCPM5OctaveSpec::kDeltaKldWhenDisabled, 0.0, 1e-12);
    const auto octave_off = strata::kernels::minicpm5_octave_kv::MiniCPM5OctaveKvConfig::disabled();
    W3_CHECK(!octave_off.enabled);
    W3_NEAR(octave_off.delta_kld_budget, 0.0, 1e-12);

    const strata::core::MiniCpm5ElasticRebalancer rebalancer(
        strata::core::MiniCpm5RebalanceConfig::for_platform(strata::core::MiniCpm5Platform::LinuxRocm102, false));
    const auto off_plan = rebalancer.plan_for_context(262144u, strata::core::MiniCpm5KvPrecision::Q4_0);
    W3_CHECK(!off_plan.enabled);
    W3_NEAR(off_plan.delta_kld, 0.0, 1e-12);
}

// -----------------------------------------------------------------------------
// Suite 2: Gated-Attention sigmoid gate math parity (<= 1e-5f) & 28L BW math
// -----------------------------------------------------------------------------
void test_gated_attention_and_28layer_bandwidth() {
    using namespace strata::kernels::minicpm5_rdna3;

    constexpr uint32_t Hq = MiniCpm5Spec::kNumQHeads;   // 32
    constexpr uint32_t Hkv = MiniCpm5Spec::kNumKvHeads; // 2
    constexpr uint32_t G = MiniCpm5Spec::kGqaGroupSize; // 16
    constexpr uint32_t D = MiniCpm5Spec::kHeadDim;      // 128
    constexpr uint32_t Sq = 3u;
    constexpr uint32_t Skv = 8u;
    constexpr uint32_t PosOff = 5u;

    WmmaFaGatedContract cfg{};
    cfg.seq_q = Sq;
    cfg.seq_kv = Skv;
    cfg.pos_offset = PosOff;
    cfg.causal = true;
    cfg.gate_mode = AttentionGateMode::kElementwise;

    std::vector<float> q(Sq * Hq * D, 0.0f);
    std::vector<float> k(Skv * Hkv * D, 0.0f);
    std::vector<float> v(Skv * Hkv * D, 0.0f);
    std::vector<float> gate_elem(Sq * Hq * D, 0.0f);
    std::vector<float> gate_head(Sq * Hq, 0.0f);
    std::vector<float> out_ref(Sq * Hq * D, 0.0f);

    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = 0.25f * std::sin(static_cast<float>(i) * 0.07f);
        gate_elem[i] = 1.5f * std::cos(static_cast<float>(i) * 0.05f);
    }
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = 0.30f * std::cos(static_cast<float>(i) * 0.11f);
        v[i] = 0.40f * std::sin(static_cast<float>(i) * 0.13f);
    }
    for (size_t i = 0; i < gate_head.size(); ++i) {
        gate_head[i] = 0.8f * std::sin(static_cast<float>(i) * 0.19f);
    }

    auto verify_mode = [&](AttentionGateMode mode, const float* g_ptr) {
        cfg.gate_mode = mode;
        W3_CHECK(flash_attention_gated_ref(q.data(), k.data(), v.data(), g_ptr, out_ref.data(), cfg));

        double max_abs_err = 0.0;
        for (uint32_t qi = 0u; qi < Sq; ++qi) {
            const uint32_t max_kv = std::min<uint32_t>(Skv, PosOff + qi + 1u);
            for (uint32_t h = 0u; h < Hq; ++h) {
                const uint32_t kv_h = h / G;
                const float* q_vec = q.data() + (static_cast<size_t>(qi) * Hq + h) * D;
                std::vector<double> scores(max_kv, 0.0);
                double max_s = -std::numeric_limits<double>::infinity();
                for (uint32_t ki = 0u; ki < max_kv; ++ki) {
                    const float* k_vec = k.data() + (static_cast<size_t>(ki) * Hkv + kv_h) * D;
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < D; ++d) {
                        dot += static_cast<double>(q_vec[d]) * static_cast<double>(k_vec[d]);
                    }
                    scores[ki] = dot * static_cast<double>(cfg.softmax_scale);
                    if (scores[ki] > max_s) max_s = scores[ki];
                }
                double sum_exp = 0.0;
                for (uint32_t ki = 0u; ki < max_kv; ++ki) {
                    scores[ki] = std::exp(scores[ki] - max_s);
                    sum_exp += scores[ki];
                }
                for (uint32_t d = 0u; d < D; ++d) {
                    double attn_d = 0.0;
                    for (uint32_t ki = 0u; ki < max_kv; ++ki) {
                        const float* v_vec = v.data() + (static_cast<size_t>(ki) * Hkv + kv_h) * D;
                        attn_d += (scores[ki] / sum_exp) * static_cast<double>(v_vec[d]);
                    }
                    double expected = attn_d;
                    if (mode == AttentionGateMode::kElementwise) {
                        const double gv = static_cast<double>(g_ptr[(static_cast<size_t>(qi) * Hq + h) * D + d]);
                        expected *= 1.0 / (1.0 + std::exp(-gv));
                    } else if (mode == AttentionGateMode::kPerHead) {
                        const double gv = static_cast<double>(g_ptr[static_cast<size_t>(qi) * Hq + h]);
                        expected *= 1.0 / (1.0 + std::exp(-gv));
                    }
                    const double got = static_cast<double>(out_ref[(static_cast<size_t>(qi) * Hq + h) * D + d]);
                    max_abs_err = std::max(max_abs_err, std::fabs(got - expected));
                }
            }
        }
        W3_CHECK(max_abs_err <= 1e-5);
    };

    verify_mode(AttentionGateMode::kElementwise, gate_elem.data());
    verify_mode(AttentionGateMode::kPerHead, gate_head.data());
    verify_mode(AttentionGateMode::kNone, nullptr);

    // 28-layer MiniCPM5-15B-A2.5B architecture & bandwidth math
    W3_CHECK(MiniCpm5Spec::kNumLayers == 28u);
    W3_CHECK(!MiniCpm5Spec::is_moe_layer(0u));
    W3_CHECK(MiniCpm5Spec::is_moe_layer(1u) && MiniCpm5Spec::is_moe_layer(27u));
    W3_CHECK(!MiniCpm5Spec::is_moe_layer(28u));

    using namespace strata::kernels::minicpm5_dspark;
    using namespace strata::core;
    W3_CHECK(kv_bytes_per_token_layers(28u, KvPrecision::F16)  == 28672ull);
    W3_CHECK(kv_bytes_per_token_layers(28u, KvPrecision::Q8_0) == 15232ull);
    W3_CHECK(kv_bytes_per_token_layers(28u, KvPrecision::K8V4) == 11648ull);
    W3_CHECK(kv_bytes_per_token_layers(28u, KvPrecision::Q4_0) == 8064ull);

    W3_CHECK(minicpm5_kv_bytes_per_token(28u, MiniCpm5KvPrecision::F16)  == 28672ull);
    W3_CHECK(minicpm5_kv_bytes_per_token(28u, MiniCpm5KvPrecision::Q8_0) == 15232ull);
    W3_CHECK(minicpm5_kv_bytes_per_token(28u, MiniCpm5KvPrecision::K8V4) == 11648ull);
    W3_CHECK(minicpm5_kv_bytes_per_token(28u, MiniCpm5KvPrecision::Q4_0) == 8064ull);

    // 28L target + 5L DSpark = 33L KV per token
    W3_CHECK(minicpm5_33l_kv_bytes(1u, MiniCpm5KvPrecision::F16)  == 33792ull);
    W3_CHECK(minicpm5_33l_kv_bytes(1u, MiniCpm5KvPrecision::Q4_0) == 9504ull);

    // 28L pinned weights sum & RDNA3 GDDR6 / MALL / DDR5 bandwidth specs
    W3_CHECK(MiniCpm5ArchSpec::kPinnedTargetBytes == 1527669632ull);
    W3_NEAR(MiniCpm5ArchSpec::kGddr6BandwidthGBps, 624.0, 1e-6);
    W3_NEAR(MiniCpm5ArchSpec::kMallBandwidthGBps, 2100.0, 1e-6);
    W3_NEAR(MiniCpm5ArchSpec::kDdr5EffBandwidthGBps, 53.75, 1e-6);
}

// -----------------------------------------------------------------------------
// Suite 3: FWHT 128-dim Hadamard orthogonality (||H^T H - I|| <= 1e-5f)
//          + OctaveKV 256K / 512K budgets
// -----------------------------------------------------------------------------
void test_fwht128_orthogonality_and_octave_budgets() {
    using namespace strata::kernels::minicpm5_octave_kv;

    constexpr size_t kN = MiniCPM5OctaveSpec::kHeadDim;  // 128
    std::vector<float> H(kN * kN, 0.0f);

    for (size_t col = 0; col < kN; ++col) {
        std::array<float, kN> vec{};
        vec[col] = 1.0f;
        fwht128_inplace(vec.data());
        for (size_t row = 0; row < kN; ++row) {
            H[row * kN + col] = vec[row];
        }
    }

    double max_ortho_err = 0.0;
    double frob_sq_err = 0.0;
    for (size_t i = 0; i < kN; ++i) {
        for (size_t j = 0; j < kN; ++j) {
            double dot = 0.0;
            for (size_t r = 0; r < kN; ++r) {
                dot += static_cast<double>(H[r * kN + i]) * static_cast<double>(H[r * kN + j]);
            }
            const double expected = (i == j) ? 1.0 : 0.0;
            const double diff = std::fabs(dot - expected);
            max_ortho_err = std::max(max_ortho_err, diff);
            frob_sq_err += diff * diff;
        }
    }
    W3_CHECK(max_ortho_err <= 1e-5);
    W3_CHECK(std::sqrt(frob_sq_err) <= 1e-5);

    // RWHT forward + inverse roundtrip & norm preservation
    std::array<float, kN> x{};
    std::array<float, kN> x_rot{};
    std::array<float, kN> x_rec{};
    double norm2_in = 0.0;
    double norm2_rot = 0.0;
    for (size_t i = 0; i < kN; ++i) {
        x[i] = std::sin(static_cast<float>(i) * 0.21f) * 3.0f;
        norm2_in += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    rwht128_forward(x.data(), x_rot.data());
    rwht128_inverse(x_rot.data(), x_rec.data());
    for (size_t i = 0; i < kN; ++i) {
        norm2_rot += static_cast<double>(x_rot[i]) * static_cast<double>(x_rot[i]);
        W3_NEAR(x_rec[i], x[i], 1e-5);
    }
    W3_NEAR(norm2_rot, norm2_in, 1e-4);

    // OctaveKV 256K & 512K VRAM budgets (33L = 28L target + 5L DSpark)
    const auto b256_q5_p35 = evaluate_vram_budget(
        MiniCPM5OctaveSpec::kCtx256K,
        TargetWeightQuant::Q5_K_M,
        KvCompressionMode::OctavePolar3_5,
        ProtectedWindowFormat::F16,
        true);
    W3_CHECK(b256_q5_p35.protected_tokens == 2176ull);
    W3_CHECK(b256_q5_p35.compressed_tokens == MiniCPM5OctaveSpec::kCtx256K - 2176ull);
    W3_CHECK(b256_q5_p35.fits_linux_1550gib);
    W3_CHECK(b256_q5_p35.fits_win11_1450gib);
    W3_CHECK(b256_q5_p35.savings_vs_f16_bytes > 0);
    W3_CHECK(b256_q5_p35.savings_vs_q8_bytes > 0);

    const auto b512_q4_p30 = evaluate_vram_budget(
        MiniCPM5OctaveSpec::kCtx512K,
        TargetWeightQuant::Q4_K_M_IQ4_NL,
        KvCompressionMode::OctavePolar3_0,
        ProtectedWindowFormat::Q8_0,
        true);
    W3_CHECK(b512_q4_p30.protected_tokens == 2176ull);
    W3_CHECK(b512_q4_p30.compressed_tokens == MiniCPM5OctaveSpec::kCtx512K - 2176ull);
    W3_CHECK(b512_q4_p30.fits_linux_1550gib);
    W3_CHECK(b512_q4_p30.fits_win11_1450gib);
    W3_CHECK(b512_q4_p30.total_kv_bytes < b512_q4_p30.baseline_q8_kv_bytes);
}

// -----------------------------------------------------------------------------
// Suite 4: Zen5 64-byte alignment + n_ff_exp=512 dot-product parity
// -----------------------------------------------------------------------------
void test_zen5_alignment_and_dot_parity() {
    using namespace strata::kernels::minicpm5_zen5;

    static_assert(alignof(MiniCpm5ZeroCopyMoeMailboxSlot) == 64u, "64B mailbox align");
    static_assert(sizeof(MiniCpm5ZeroCopyMoeMailboxSlot) % 64u == 0u, "64B mailbox size");
    static_assert(offsetof(MiniCpm5ZeroCopyMoeMailboxSlot, gpu_req_seq) % 64u == 0u, "64B gpu_req_seq");
    static_assert(offsetof(MiniCpm5ZeroCopyMoeMailboxSlot, cpu_done_seq) % 64u == 0u, "64B cpu_done_seq");
    static_assert(offsetof(MiniCpm5ZeroCopyMoeMailboxSlot, layer_id) % 64u == 0u, "64B layer_id");
    static_assert(offsetof(MiniCpm5ZeroCopyMoeMailboxSlot, cold_expert_ids) % 64u == 0u, "64B ids");
    static_assert(offsetof(MiniCpm5ZeroCopyMoeMailboxSlot, cold_expert_weights) % 64u == 0u, "64B weights");
    static_assert(offsetof(MiniCpm5ZeroCopyMoeMailboxSlot, hidden_in) % 64u == 0u, "64B hidden_in");
    static_assert(offsetof(MiniCpm5ZeroCopyMoeMailboxSlot, cold_out) % 64u == 0u, "64B cold_out");
    static_assert(alignof(CacheLinePadded<uint64_t>) == 64u, "64B CacheLinePadded align");

    W3_CHECK(Avx512TileContract::kSimdWidthBytes == 64u);
    W3_CHECK(Avx512TileContract::kSimdLanesF32 == 16u);
    W3_CHECK(Avx512TileContract::kExpertFfDim == 512u);
    W3_CHECK(Avx512TileContract::kExpertFfSimdTiles == 32u);
    W3_CHECK(Avx512TileContract::kTailFree);

    // Verify 512-dim dot_f32_avx512_tiled parity vs scalar double reference
    constexpr size_t D = MiniCpm5ColdSpec::kHiddenDim;    // 2048
    constexpr size_t FF = MiniCpm5ColdSpec::kExpertFfDim; // 512
    alignas(64) std::array<float, FF> a512{};
    alignas(64) std::array<float, FF> b512{};
    double ref_dot512 = 0.0;
    for (size_t i = 0; i < FF; ++i) {
        a512[i] = 0.25f * std::sin(static_cast<float>(i) * 0.13f);
        b512[i] = 0.35f * std::cos(static_cast<float>(i) * 0.09f);
        ref_dot512 += static_cast<double>(a512[i]) * static_cast<double>(b512[i]);
    }
    const float got_dot512 = detail::dot_f32_avx512_tiled(a512.data(), b512.data(), FF);
    W3_NEAR(got_dot512, ref_dot512, 1e-4);

    // Verify full 2048 -> 512 -> 2048 SiLU-GLU expert parity
    std::vector<float> w_gate(FF * D);
    std::vector<float> w_up(FF * D);
    std::vector<float> w_down(D * FF);
    std::vector<float> x(D);
    std::vector<float> out_fast(D, 0.0f);

    for (size_t i = 0; i < D; ++i) {
        x[i] = 0.1f * std::sin(static_cast<float>(i) * 0.031f);
    }
    for (size_t j = 0; j < FF; ++j) {
        for (size_t d = 0; d < D; ++d) {
            const size_t idx = j * D + d;
            w_gate[idx] = 0.02f * std::cos(static_cast<float>(idx % 997u) * 0.017f);
            w_up[idx]   = 0.02f * std::sin(static_cast<float>(idx % 991u) * 0.019f);
        }
    }
    for (size_t d = 0; d < D; ++d) {
        for (size_t j = 0; j < FF; ++j) {
            const size_t idx = d * FF + j;
            w_down[idx] = 0.03f * std::sin(static_cast<float>(idx % 983u) * 0.023f);
        }
    }

    constexpr float kScale = 0.45f;
    W3_CHECK(eval_expert_silu_glu_f32(
        w_gate.data(), w_up.data(), w_down.data(), x.data(), out_fast.data(), kScale, false, false));

    std::vector<double> hidden_ref(FF, 0.0);
    for (size_t j = 0; j < FF; ++j) {
        double g = 0.0;
        double u = 0.0;
        for (size_t d = 0; d < D; ++d) {
            g += static_cast<double>(w_gate[j * D + d]) * static_cast<double>(x[d]);
            u += static_cast<double>(w_up[j * D + d]) * static_cast<double>(x[d]);
        }
        const double sig = 1.0 / (1.0 + std::exp(-g));
        hidden_ref[j] = (g * sig) * u;
    }

    double max_expert_err = 0.0;
    for (size_t d = 0; d < D; ++d) {
        double y = 0.0;
        for (size_t j = 0; j < FF; ++j) {
            y += static_cast<double>(w_down[d * FF + j]) * hidden_ref[j];
        }
        const double expected = static_cast<double>(kScale) * y;
        max_expert_err = std::max(max_expert_err, std::fabs(static_cast<double>(out_fast[d]) - expected));
    }
    W3_CHECK(max_expert_err <= 1e-4);

    // Mailbox slot alignment & single-threaded publish/eval/merge check
    MiniCpm5ZeroCopyMoeMailboxSlot slot{};
    slot.reset();
    W3_CHECK(reinterpret_cast<std::uintptr_t>(&slot) % 64u == 0u);
    const std::array<int32_t, 1> cold_ids = {0};
    const std::array<float, 1> cold_weights = {kScale};
    const uint64_t req = slot.publish_request(3u, 1u, cold_ids.data(), cold_weights.data(), x.data(), D);
    W3_CHECK(req == 1ull);

    const ColdExpertF32Ptrs table[1] = {{w_gate.data(), w_up.data(), w_down.data()}};
    W3_CHECK(eval_mailbox_cold_experts_f32(slot, table, 1u, false));
    slot.publish_completion(req);
    W3_CHECK(slot.poll_completion(req));
    for (size_t d = 0; d < D; ++d) {
        W_NEAR(slot.cold_out[d], out_fast[d], 1e-6);
    }
}

// -----------------------------------------------------------------------------
// Suite 5: LES 1.0 L+1 prefetch staging bounds (<= 64 MiB MALL, SwapUsed == 0)
// -----------------------------------------------------------------------------
void test_les_prefetch_mall_and_zero_swap() {
    using namespace strata::kernels::minicpm5_rdna3;
    using namespace strata::core;

    // 5a. LES 1.0 L+1 lookahead staging bounds
    W3_CHECK(MiniCpm5Spec::kLesLookaheadLayers == 1u);
    std::array<float, MiniCpm5Spec::kNumRoutedExperts> pred_logits{};
    for (size_t i = 0; i < pred_logits.size(); ++i) {
        pred_logits[i] = std::cos(static_cast<float>(i) * 0.17f);
    }

    // Disabled when prefetch_route is OFF
    const auto les_off = build_les_prefetch_plan(1u, pred_logits.data(), RuntimeGuards::all_disabled());
    W3_CHECK(!les_off.enabled);
    W3_CHECK(les_off.prefetch_count == 0u);

    // Enabled for L=1 -> L+1=2, bounded to top-16 experts
    RuntimeGuards les_guards{};
    les_guards.prefetch_route = true;
    les_guards.nt_mall = true;
    const auto les_on = build_les_prefetch_plan(1u, pred_logits.data(), les_guards);
    W3_CHECK(les_on.enabled);
    W3_CHECK(les_on.current_layer == 1u);
    W3_CHECK(les_on.target_prefetch_layer == 2u);
    W3_CHECK(les_on.prefetch_count == MiniCpm5Spec::kTopKExperts);  // 16
    for (uint32_t i = 0u; i < les_on.prefetch_count; ++i) {
        W3_CHECK(les_on.predicted_experts[i] < MiniCpm5Spec::kNumRoutedExperts);
    }

    // Final MoE layer L=27 has no L+1 MoE layer (28 is out of range)
    const auto les_last = build_les_prefetch_plan(27u, pred_logits.data(), les_guards);
    W3_CHECK(!les_last.enabled);

    // L+1 MALL staging budget <= 64 MiB (hot budget <= 48 MiB)
    constexpr uint64_t kMallTotalBytes = Gfx1101Spec::kMallBytes;  // 64 MiB
    MallWorkingSetInput mall_in{};
    mall_in.active_seq_len = 131072u;
    const auto mall_dec = evaluate_gfx11_mall_policy(mall_in, les_guards);
    W3_CHECK(mall_dec.mall_hot_budget_bytes <= kMallTotalBytes);
    W3_CHECK(mall_dec.shared_expert_weights == MallCacheHint::kPinHot);
    W3_CHECK(mall_dec.router_weights == MallCacheHint::kPinHot);
    W3_CHECK(mall_dec.routed_expert_weights == MallCacheHint::kNonTemporal);

    // Verify L+1 16-expert Q5_K_M staging footprint + hot MALL working set fits <= 64 MiB
    const uint64_t l1_prefetch_bytes =
        static_cast<uint64_t>(les_on.prefetch_count) * MiniCpm5ArchSpec::kQ5KMPerExpertBytes;
    W3_CHECK(l1_prefetch_bytes <= kMallTotalBytes);

    std::vector<MiniCpm5MallTensorDesc> tensors;
    tensors.push_back({0u, 1u, MiniCpm5TensorRole::SharedExpert, 3342336ull, 1.0});
    tensors.push_back({1u, 1u, MiniCpm5TensorRole::RouterWeights, 1311360ull, 1.0});
    tensors.push_back({2u, 0u, MiniCpm5TensorRole::DSparkDraft, 16ull * 1024ull * 1024ull, 0.95});
    tensors.push_back({3u, 2u, MiniCpm5TensorRole::HotRoutedExpert, 8ull * 1024ull * 1024ull, 0.80});
    tensors.push_back({4u, 2u, MiniCpm5TensorRole::ColdRoutedExpert, 32ull * 1024ull * 1024ull, 0.05});
    const auto mall_plan = plan_minicpm5_rdna3_mall(tensors, true);
    W3_CHECK(mall_plan.enabled);
    W3_CHECK(mall_plan.pinned_working_set_bytes <= MiniCpm5ArchSpec::kRdna3MallPinBudgetBytes);
    W3_CHECK(mall_plan.pinned_working_set_bytes <= kMallTotalBytes);
    W3_NEAR(mall_plan.delta_kld, 0.0, 1e-12);
    W3_CHECK(mall_plan.policies[4] == MiniCpm5MallPolicy::NonTemporalBypass);

    // 5b. Strict SwapUsed == 0 & 0-SSD invariant across 128K / 256K / 512K on Linux & Win11
    for (MiniCpm5Platform plat : {MiniCpm5Platform::LinuxRocm102, MiniCpm5Platform::Win11Wddm}) {
        const MiniCpm5ElasticRebalancer rebalancer(MiniCpm5RebalanceConfig::for_platform(plat, true));
        for (uint32_t ctx : {131072u, 262144u, 524288u}) {
            const auto plan = rebalancer.plan_for_context(ctx, MiniCpm5KvPrecision::Q4_0);
            W3_CHECK(plan.enabled);
            W3_CHECK(plan.valid);
            W3_CHECK(plan.vram_cap_ok);
            W3_CHECK(plan.zero_ssd_ok);
            W3_CHECK(plan.swap_used_bytes == 0ull);
            W3_CHECK(plan.ram_spill_bytes <= minicpm5_ram_spill_cap_bytes(plat));
            W3_NEAR(plan.delta_kld, 0.0, 1e-12);
        }
    }

    // Online hotset tracker maintains VRAM cap & zero KLD delta during token steps
    const MiniCpm5ElasticRebalancer linux_reb(
        MiniCpm5RebalanceConfig::for_platform(MiniCpm5Platform::LinuxRocm102, true));
    const auto linux_256k = linux_reb.plan_for_context(262144u, MiniCpm5KvPrecision::Q4_0);
    MiniCpm5OnlineHotsetTracker tracker(MiniCpm5HotsetTrackerConfig::from_plan(linux_256k), true);
    std::vector<std::vector<uint32_t>> active(MiniCpm5ArchSpec::kNumMoeLayers);
    for (uint32_t l = 0u; l < MiniCpm5ArchSpec::kNumMoeLayers; ++l) {
        active[l] = {0u, 1u, 2u, 150u, 151u, 152u};
    }
    for (int step = 0; step < 12; ++step) {
        const auto step_plan = tracker.step_token(active);
        W3_CHECK(!step_plan.decode_stalled);
        W3_CHECK(step_plan.current_vram_bytes <= tracker.config().vram_cap_bytes);
        W3_NEAR(step_plan.delta_kld, 0.0, 1e-12);
    }
    W3_CHECK(tracker.peak_vram_bytes() <= tracker.config().vram_cap_bytes);
}

}  // namespace

int main() {
    test_all_12_flags_default_off();
    test_gated_attention_and_28layer_bandwidth();
    test_fwht128_orthogonality_and_octave_budgets();
    test_zen5_alignment_and_dot_parity();
    test_les_prefetch_mall_and_zero_swap();

    if (g_failures > 0) {
        std::fprintf(stderr, "minicpm5_wave3_opt_test: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("minicpm5_wave3_opt_test: ALL 5 SUITES PASSED\n");
    return 0;
}
