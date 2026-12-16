#include "strata/kernels/r22_qsa_flash_decode_splitkv.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace strata::kernels::r22;

struct XorShift64 {
    uint64_t state;
    explicit constexpr XorShift64(uint64_t seed) noexcept : state(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next_u64() noexcept {
        uint64_t x = state;
        x ^= x << 13u;
        x ^= x >> 7u;
        x ^= x << 17u;
        state = x;
        return x;
    }
    // Uniform in [-bound, +bound]
    float next_uniform(float bound) noexcept {
        const double u = static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0);
        return static_cast<float>((2.0 * u - 1.0) * static_cast<double>(bound));
    }
};

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

void verify_partition_invariants(const SplitKvSchedulePlan& plan,
                                 uint32_t seq_len,
                                 uint32_t kv_tile_tokens) {
    require(plan.num_splits >= 1u, "num_splits must be >= 1");
    require(plan.ranges.size() == plan.num_splits, "ranges size must equal num_splits");
    require(plan.ranges.front().start_tok == 0u, "first split must start at 0");
    require(plan.ranges.back().end_tok == seq_len, "last split must end at seq_len");

    uint32_t covered = 0u;
    const bool expect_tile_aligned = (ceil_div_u32(seq_len, kv_tile_tokens) >= plan.num_splits);
    for (uint32_t s = 0u; s < plan.num_splits; ++s) {
        const auto& r = plan.ranges[s];
        require(r.split_idx == s, "split_idx must be contiguous");
        require(r.end_tok > r.start_tok, "each split must be non-empty");
        if (s > 0u) {
            require(r.start_tok == plan.ranges[s - 1u].end_tok, "splits must be contiguous");
            if (expect_tile_aligned) {
                require(r.start_tok % kv_tile_tokens == 0u, "interior split boundary must align to kv_tile_tokens");
            }
        }
        covered += r.count();
    }
    require(covered == seq_len, "total covered tokens must equal seq_len");
}

struct ParityMetrics {
    float max_abs_err = 0.0f;
    double rmse = 0.0;
    uint32_t argmax_mismatches = 0u;
    double max_kld = 0.0;
    bool bit_exact_repeat = false;
};

ParityMetrics evaluate_parity(const QsaSplitKvConfig& cfg,
                              uint32_t seq_len,
                              uint64_t seed,
                              float qk_scale_amp,
                              SplitKvSchedulePlan* plan_out,
                              uint64_t* ws_bytes_out) {
    XorShift64 rng(seed);
    const size_t q_elems =
        static_cast<size_t>(cfg.batch_size) * cfg.num_q_heads * cfg.head_dim;
    const size_t kv_elems =
        static_cast<size_t>(cfg.batch_size) * cfg.num_kv_heads * seq_len * cfg.head_dim;

    std::vector<float> q(q_elems);
    std::vector<float> k(kv_elems);
    std::vector<float> v(kv_elems);
    for (float& x : q) x = rng.next_uniform(qk_scale_amp);
    for (float& x : k) x = rng.next_uniform(qk_scale_amp);
    for (float& x : v) x = rng.next_uniform(1.0f);

    std::vector<float> out_ref(q_elems, 0.0f);
    std::vector<float> out_split_a(q_elems, 0.0f);
    std::vector<float> out_split_b(q_elems, 0.0f);

    flash_decode_single_pass_reference(cfg, seq_len, q.data(), k.data(), v.data(), out_ref.data());

    SplitKvPartialWorkspace ws{};
    const SplitKvSchedulePlan plan =
        execute_qsa_flash_decode(cfg, seq_len, q.data(), k.data(), v.data(), out_split_a.data(), &ws);
    (void)execute_qsa_flash_decode(cfg, seq_len, q.data(), k.data(), v.data(), out_split_b.data(), nullptr);

    verify_partition_invariants(plan, seq_len, cfg.kv_tile_tokens);
    if (plan_out != nullptr) {
        *plan_out = plan;
    }
    if (ws_bytes_out != nullptr) {
        *ws_bytes_out = ws.footprint_bytes();
    }

    ParityMetrics pm{};
    pm.bit_exact_repeat = true;
    double sq_err_sum = 0.0;
    for (size_t i = 0u; i < q_elems; ++i) {
        require(std::isfinite(out_split_a[i]), "split output must be finite");
        const float err = std::fabs(out_ref[i] - out_split_a[i]);
        if (err > pm.max_abs_err) {
            pm.max_abs_err = err;
        }
        sq_err_sum += static_cast<double>(err) * static_cast<double>(err);
        if (std::bit_cast<uint32_t>(out_split_a[i]) != std::bit_cast<uint32_t>(out_split_b[i])) {
            pm.bit_exact_repeat = false;
        }
    }
    pm.rmse = std::sqrt(sq_err_sum / static_cast<double>(q_elems));

    // Synthetic vocabulary projection (V = 256) to verify zero argmax drift & Delta-KLD = 0.0.
    constexpr uint32_t kVocab = 256u;
    const uint32_t model_dim = cfg.num_q_heads * cfg.head_dim;
    std::vector<float> lm_head(static_cast<size_t>(kVocab) * model_dim);
    for (float& w : lm_head) {
        w = rng.next_uniform(0.25f);
    }

    for (uint32_t b = 0u; b < cfg.batch_size; ++b) {
        const float* ref_h = out_ref.data() + static_cast<size_t>(b) * model_dim;
        const float* spl_h = out_split_a.data() + static_cast<size_t>(b) * model_dim;

        std::vector<double> logits_ref(kVocab, 0.0);
        std::vector<double> logits_spl(kVocab, 0.0);
        double max_r = -std::numeric_limits<double>::infinity();
        double max_s = -std::numeric_limits<double>::infinity();
        uint32_t argmax_r = 0u;
        uint32_t argmax_s = 0u;

        for (uint32_t vocab_idx = 0u; vocab_idx < kVocab; ++vocab_idx) {
            const float* w_row = lm_head.data() + static_cast<size_t>(vocab_idx) * model_dim;
            double acc_r = 0.0;
            double acc_s = 0.0;
            for (uint32_t j = 0u; j < model_dim; ++j) {
                acc_r += static_cast<double>(ref_h[j]) * static_cast<double>(w_row[j]);
                acc_s += static_cast<double>(spl_h[j]) * static_cast<double>(w_row[j]);
            }
            logits_ref[vocab_idx] = acc_r;
            logits_spl[vocab_idx] = acc_s;
            if (acc_r > max_r) {
                max_r = acc_r;
                argmax_r = vocab_idx;
            }
            if (acc_s > max_s) {
                max_s = acc_s;
                argmax_s = vocab_idx;
            }
        }
        if (argmax_r != argmax_s) {
            ++pm.argmax_mismatches;
        }

        double z_r = 0.0;
        double z_s = 0.0;
        for (uint32_t i = 0u; i < kVocab; ++i) {
            z_r += std::exp(logits_ref[i] - max_r);
            z_s += std::exp(logits_spl[i] - max_s);
        }
        double kld = 0.0;
        for (uint32_t i = 0u; i < kVocab; ++i) {
            const double p_r = std::exp(logits_ref[i] - max_r) / z_r;
            const double p_s = std::exp(logits_spl[i] - max_s) / z_s;
            if (p_r > 0.0 && p_s > 0.0) {
                kld += p_r * std::log(p_r / p_s);
            }
        }
        if (kld < 0.0 && kld > -1e-15) {
            kld = 0.0;
        }
        if (kld > pm.max_kld) {
            pm.max_kld = kld;
        }
    }

    return pm;
}

void test_default_off_and_env_parsing() {
    const QsaSplitKvConfig default_cfg{};
    require(!default_cfg.enabled, "default config must be disabled");
    require(default_cfg.is_valid(), "default config must be valid");

    require(!parse_splitkv_optin_flag(nullptr), "nullptr must parse false");
    require(!parse_splitkv_optin_flag(""), "empty must parse false");
    require(!parse_splitkv_optin_flag("0"), "0 must parse false");
    require(!parse_splitkv_optin_flag("false"), "false must parse false");
    require(!parse_splitkv_optin_flag("off"), "off must parse false");
    require(parse_splitkv_optin_flag("1"), "1 must parse true");
    require(parse_splitkv_optin_flag("true"), "true must parse true");
    require(parse_splitkv_optin_flag("ON"), "ON must parse true");

    unsetenv(kSplitKvOptInEnvName);
    require(!read_splitkv_optin_env(), "unset env must default OFF");
    setenv(kSplitKvOptInEnvName, "0", 1);
    require(!read_splitkv_optin_env(), "env=0 must be OFF");
    setenv(kSplitKvOptInEnvName, "1", 1);
    require(read_splitkv_optin_env(), "env=1 must be ON");
    unsetenv(kSplitKvOptInEnvName);

    // Verify default-OFF executes UnsplitFallback with 0 partial buffer bytes.
    const SplitKvSchedulePlan off_plan = plan_split_kv(default_cfg, 8192u);
    require(off_plan.path == ExecutionPath::UnsplitFallback, "OFF config must use UnsplitFallback");
    require(off_plan.num_splits == 1u, "OFF config must use 1 split");
    require(off_plan.partial_buffer_bytes == 0u, "OFF config must allocate 0 partial bytes");
}

void test_edge_cases_and_stability() {
    // Edge sequence lengths (short, unaligned, boundary)
    const uint32_t edge_lens[] = {1u, 17u, 32u, 127u, 255u, 256u, 513u, 1025u};
    for (uint32_t len : edge_lens) {
        QsaSplitKvConfig cfg{};
        cfg.enabled = true;
        cfg.num_q_heads = 16u;
        cfg.num_kv_heads = 4u;
        cfg.head_dim = 64u;
        cfg.min_tokens_per_split = 64u;
        SplitKvSchedulePlan plan{};
        const ParityMetrics pm = evaluate_parity(cfg, len, 1000ull + len, 1.0f, &plan, nullptr);
        require(pm.max_abs_err < 1e-6f, "edge seq_len parity must be < 1e-6");
        require(pm.bit_exact_repeat, "edge seq_len must be 0-ULP deterministic");
        require(pm.argmax_mismatches == 0u, "edge seq_len must have 0 argmax drift");
    }

    // Unit-RMSNorm high-sharpness logit test (amplitude = 2.0 -> logits ~ +/-12)
    {
        QsaSplitKvConfig cfg{};
        cfg.enabled = true;
        cfg.num_q_heads = 32u;
        cfg.num_kv_heads = 4u;
        cfg.head_dim = 128u;
        SplitKvSchedulePlan plan{};
        const ParityMetrics pm = evaluate_parity(cfg, 4096u, 77777ull, 2.0f, &plan, nullptr);
        require(plan.path == ExecutionPath::SplitKv60Cu, "sharp logit test must run SplitKv60Cu");
        require(pm.max_abs_err < 1e-6f, "sharp logit parity must be < 1e-6");
        require(pm.bit_exact_repeat, "sharp logit must be 0-ULP deterministic");
        require(pm.argmax_mismatches == 0u, "sharp logit must have 0 argmax drift");
    }

    // Extreme logit overflow-immunity stress test (amplitude = 5.0 -> logits ~ +/-80)
    {
        QsaSplitKvConfig cfg{};
        cfg.enabled = true;
        cfg.num_q_heads = 32u;
        cfg.num_kv_heads = 4u;
        cfg.head_dim = 128u;
        SplitKvSchedulePlan plan{};
        const ParityMetrics pm = evaluate_parity(cfg, 4096u, 99999ull, 5.0f, &plan, nullptr);
        require(plan.path == ExecutionPath::SplitKv60Cu, "extreme logit test must run SplitKv60Cu");
        require(pm.max_abs_err < 1e-5f, "extreme logit overflow-immunity parity must be < 1e-5");
        require(pm.max_kld < 1e-10, "extreme logit Delta-KLD must remain < 1e-10");
        require(pm.bit_exact_repeat, "extreme logit must be 0-ULP deterministic");
        require(pm.argmax_mismatches == 0u, "extreme logit must have 0 argmax drift");
    }

    // Batch=2 multi-batch test
    {
        QsaSplitKvConfig cfg{};
        cfg.enabled = true;
        cfg.batch_size = 2u;
        cfg.num_q_heads = 32u;
        cfg.num_kv_heads = 4u;
        cfg.head_dim = 64u;
        SplitKvSchedulePlan plan{};
        const ParityMetrics pm = evaluate_parity(cfg, 4096u, 54321ull, 1.2f, &plan, nullptr);
        require(plan.num_splits == 8u, "batch=2, Hk=4 -> ceil(60/8)=8 splits");
        require(pm.max_abs_err < 1e-6f, "batch=2 parity must be < 1e-6");
        require(pm.bit_exact_repeat, "batch=2 must be 0-ULP deterministic");
        require(pm.argmax_mismatches == 0u, "batch=2 must have 0 argmax drift");
    }
}

std::string fmt_fixed(double val, int prec) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << val;
    return oss.str();
}

}  // namespace

int main() {
    test_default_off_and_env_parsing();
    test_edge_cases_and_stability();

    std::cout << "=== R22 Lane 04: QSA Flash-Decode Split-KV 60-CU Verification ===\n";
    std::cout << "LDS Phase1 Block: " << sizeof(SplitKvPhase1LdsBlock)
              << " B (align=" << alignof(SplitKvPhase1LdsBlock) << ")\n";
    std::cout << "LDS Merge  Block: " << sizeof(SplitKvMergeLdsBlock)
              << " B (align=" << alignof(SplitKvMergeLdsBlock) << ")\n";
    std::cout << "Partial Header  : " << sizeof(SplitKvPartialHeader)
              << " B (align=" << alignof(SplitKvPartialHeader) << ")\n\n";

    std::cout << std::left
              << std::setw(5) << "Hk"
              << std::setw(8) << "SeqLen"
              << std::setw(8) << "Splits"
              << std::setw(13) << "WGs(U->S)"
              << std::setw(16) << "CU Occ(U->S)"
              << std::setw(8) << "Gain"
              << std::setw(13) << "PartialBuf"
              << std::setw(9) << "MALL%"
              << std::setw(13) << "MaxAbsErr"
              << std::setw(12) << "MaxKLD"
              << "ArgmaxDrift\n";

    const uint32_t kv_heads_list[] = {4u, 8u};
    const uint32_t seq_lens[] = {4096u, 8192u, 16384u, 32768u};

    float global_worst_abs_err = 0.0f;
    double global_worst_kld = 0.0;
    uint32_t total_cases = 0u;

    for (uint32_t hk : kv_heads_list) {
        for (uint32_t seq_len : seq_lens) {
            QsaSplitKvConfig cfg{};
            cfg.enabled = true;
            cfg.batch_size = 1u;
            cfg.num_q_heads = 32u;
            cfg.num_kv_heads = hk;
            cfg.head_dim = 128u;
            cfg.target_cus = kRx7800XtNumCUs;

            SplitKvSchedulePlan plan{};
            uint64_t actual_ws_bytes = 0u;
            const uint64_t seed = 20261216ull ^ (static_cast<uint64_t>(hk) << 20u) ^ seq_len;
            const ParityMetrics pm =
                evaluate_parity(cfg, seq_len, seed, 1.0f, &plan, &actual_ws_bytes);

            require(plan.path == ExecutionPath::SplitKv60Cu, "long-context must use SplitKv60Cu");
            require(plan.split_active_cus == 60u, "RX 7800 XT 60 CUs must be fully saturated");
            require(plan.partial_buffer_bytes == actual_ws_bytes, "planned vs actual workspace bytes must match");
            require(plan.partial_buffer_bytes < kRx7800XtMallBytes / 100u, "partial buffer must be < 1% of MALL");
            require(pm.max_abs_err < 1e-6f, "long-context parity must be < 1e-6");
            require(pm.argmax_mismatches == 0u, "long-context must have 0 argmax drift");
            require(pm.max_kld < 1e-12, "Delta-KLD must be ~0.0 (< 1e-12)");
            require(pm.bit_exact_repeat, "deterministic merge must be 0-ULP repeatable");

            if (pm.max_abs_err > global_worst_abs_err) {
                global_worst_abs_err = pm.max_abs_err;
            }
            if (pm.max_kld > global_worst_kld) {
                global_worst_kld = pm.max_kld;
            }
            ++total_cases;

            const std::string wgs_str =
                std::to_string(plan.unsplit_workgroups) + "->" + std::to_string(plan.split_workgroups);
            const std::string occ_str =
                fmt_fixed(plan.unsplit_cu_occupancy * 100.0, 1) + "%->" +
                fmt_fixed(plan.split_cu_occupancy * 100.0, 1) + "%";
            const std::string gain_str = fmt_fixed(plan.cu_occupancy_gain, 1) + "x";
            const std::string buf_str =
                fmt_fixed(static_cast<double>(plan.partial_buffer_bytes) / 1024.0, 1) + " KiB";
            const std::string mall_str = fmt_fixed(plan.mall_footprint_percent, 3) + "%";

            std::cout << std::left
                      << std::setw(5) << hk
                      << std::setw(8) << seq_len
                      << std::setw(8) << plan.num_splits
                      << std::setw(13) << wgs_str
                      << std::setw(16) << occ_str
                      << std::setw(8) << gain_str
                      << std::setw(13) << buf_str
                      << std::setw(9) << mall_str
                      << std::scientific << std::setprecision(2)
                      << std::setw(13) << pm.max_abs_err
                      << std::setw(12) << pm.max_kld
                      << pm.argmax_mismatches << "\n";
        }
    }

    std::cout << "\nALL PASS (" << total_cases << " long-context matrix cases + 11 edge/stress/default-OFF tests)\n";
    std::cout << "Worst-case MaxAbsErr : " << std::scientific << std::setprecision(3)
              << global_worst_abs_err << " (limit < 1.000e-06)\n";
    std::cout << "Worst-case Delta-KLD : " << global_worst_kld << " (0 argmax drift)\n";
    return 0;
}
