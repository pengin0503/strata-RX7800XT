// engine/tests/pr19_w2_moe_kernels_test.cpp
//
// PR #19 Wave 2 Lane W2-05 Verification Suite:
//   1. Deterministic top-K routing reference parity (router_top10, decoupled k1/k2, route_prior)
//   2. NaN-safe / Inf-safe routing weight normalization and 2**-14 lower-clamp invariants
//   3. Source contract checks across all 4 owned gfx1101 MoE kernel files:
//      - ROCm 10.2 64-bit kWarpFullMask (0 hardcoded 32-bit masks in warp-sync builtins)
//      - Wave32 __launch_bounds__ on every __global__ kernel
//      - <= 65536 B/CU LDS static_assert checks
//      - 128-bit uint4/float4 coalesced access hints in shared_expert.cu & s2_expert_grouped.cu
//
// Windows 11 (MSVC / Clang-CL) + Linux (GCC / Clang) portable C++17 test, 0 GPU required.

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr double kRouterRenormFloor = 6.103515625e-05;  // 2**-14

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

// Reference CPU transcription of router_top10.cu (Delta-KLD = 0, deterministic tie-breaking, NaN-safe).
void ref_router_topk(const std::vector<float>& logits, int k, std::vector<int>& out_ids,
                     std::vector<float>& out_weights, int k1_opt = 0, int k2_opt = 0) {
    const int n_expert = static_cast<int>(logits.size());
    out_ids.assign(static_cast<std::size_t>(k), -1);
    out_weights.assign(static_cast<std::size_t>(k), 0.0f);

    float mx = -std::numeric_limits<float>::infinity();
    for (int e = 0; e < n_expert; ++e) {
        if (std::isfinite(logits[static_cast<std::size_t>(e)])) {
            mx = std::fmax(mx, logits[static_cast<std::size_t>(e)]);
        }
    }
    const bool finite_mx = std::isfinite(mx);

    std::vector<double> ex(static_cast<std::size_t>(n_expert), 0.0);
    double sum = 0.0;
    for (int e = 0; e < n_expert; ++e) {
        const float v = logits[static_cast<std::size_t>(e)];
        const double x = (std::isfinite(v) && finite_mx) ? std::exp(static_cast<double>(v) - static_cast<double>(mx))
                                                         : 0.0;
        ex[static_cast<std::size_t>(e)] = x;
        sum += x;
    }
    const float inv = (std::isfinite(sum) && sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;

    std::vector<float> p(static_cast<std::size_t>(n_expert), 0.0f);
    for (int e = 0; e < n_expert; ++e) {
        p[static_cast<std::size_t>(e)] = static_cast<float>(ex[static_cast<std::size_t>(e)] * inv);
    }

    const int k1 = (k1_opt > 0 && k1_opt <= k) ? k1_opt : k;
    int k2 = (k2_opt > 0) ? k2_opt : k;
    if (k2 < k1) k2 = k1;
    if (k2 > n_expert) k2 = n_expert;
    const int k_scan = std::max(k, k2);

    std::vector<uint8_t> taken(static_cast<std::size_t>(n_expert), 0u);
    double ref_sum = 0.0;
    for (int i = 0; i < k_scan; ++i) {
        float bv = -std::numeric_limits<float>::infinity();
        int bi = n_expert;
        for (int e = 0; e < n_expert; ++e) {
            if (taken[static_cast<std::size_t>(e)]) continue;
            const float pe = p[static_cast<std::size_t>(e)];
            if (pe > bv || (pe == bv && e < bi)) {
                bv = pe;
                bi = e;
            }
        }
        if (bi < n_expert) {
            taken[static_cast<std::size_t>(bi)] = 1u;
            if (i < k) {
                out_ids[static_cast<std::size_t>(i)] = bi;
                out_weights[static_cast<std::size_t>(i)] = (i < k1) ? bv : 0.0f;
            }
            if (i < k2 && std::isfinite(bv)) {
                ref_sum += static_cast<double>(bv);
            }
        }
    }

    const double sc = (std::isfinite(ref_sum) && ref_sum > kRouterRenormFloor) ? ref_sum : kRouterRenormFloor;
    for (int i = 0; i < k1; ++i) {
        const float wi = out_weights[static_cast<std::size_t>(i)];
        out_weights[static_cast<std::size_t>(i)] = std::isfinite(wi) ? static_cast<float>(static_cast<double>(wi) / sc)
                                                                     : 0.0f;
    }
    for (int i = k1; i < k; ++i) {
        out_weights[static_cast<std::size_t>(i)] = 0.0f;
    }
}

// Reference CPU transcription of route_prior.cu (cache-conditioned top-10, NaN-safe, atomic row commit).
bool ref_route_prior_top10(const std::vector<float>& logits, const std::vector<int32_t>& res, float lambda,
                           std::vector<int32_t>& ids, std::vector<float>& weights) {
    constexpr int kN = 512;
    constexpr int kK = 10;
    if (logits.size() != kN || res.size() != kN || ids.size() != kK || weights.size() != kK) return false;

    float mx = -std::numeric_limits<float>::infinity();
    for (int e = 0; e < kN; ++e) {
        if (std::isfinite(logits[static_cast<std::size_t>(e)])) {
            mx = std::fmax(mx, logits[static_cast<std::size_t>(e)]);
        }
    }
    const bool finite_mx = std::isfinite(mx);
    const bool finite_lambda = std::isfinite(lambda);

    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::vector<float> s(kN, neg_inf);
    std::vector<float> p(kN, 0.0f);
    for (int e = 0; e < kN; ++e) {
        const float raw = logits[static_cast<std::size_t>(e)];
        const float score = (std::isfinite(raw) && finite_lambda)
                                ? (raw + (res[static_cast<std::size_t>(e)] >= 0 ? lambda : 0.0f))
                                : neg_inf;
        s[static_cast<std::size_t>(e)] = std::isfinite(score) ? score : neg_inf;
        p[static_cast<std::size_t>(e)] = (std::isfinite(raw) && finite_mx) ? std::exp(raw - mx) : 0.0f;
    }

    int32_t sel_ids[kK];
    float sel_ps[kK];
    float sel_sum = 0.0f;
    int sel_n = 0;
    for (int rank = 0; rank < kK; ++rank) {
        float best = neg_inf;
        float bp = 0.0f;
        int be = 1 << 30;
        for (int e = 0; e < kN; ++e) {
            const float se = s[static_cast<std::size_t>(e)];
            if (se > neg_inf && (se > best || (se == best && e < be))) {
                best = se;
                be = e;
                bp = p[static_cast<std::size_t>(e)];
            }
        }
        if (be < kN) s[static_cast<std::size_t>(be)] = neg_inf;
        sel_ids[rank] = be;
        sel_ps[rank] = bp;
        sel_sum += bp;
        sel_n += (be < kN) ? 1 : 0;
    }

    if (sel_n == kK && std::isfinite(sel_sum) && sel_sum > 0.0f) {
        for (int i = 0; i < kK; ++i) {
            ids[static_cast<std::size_t>(i)] = sel_ids[i];
            weights[static_cast<std::size_t>(i)] = std::isfinite(sel_ps[i]) ? (sel_ps[i] / sel_sum) : 0.0f;
        }
        return true;
    }
    return false;
}

void test_deterministic_topk_parity() {
    // 1. All-equal logits: ties must break strictly by ascending index 0..9 with equal weights 0.1.
    {
        std::vector<float> logits(512, 0.25f);
        std::vector<int> ids;
        std::vector<float> weights;
        ref_router_topk(logits, 10, ids, weights);
        double wsum = 0.0;
        for (int i = 0; i < 10; ++i) {
            CHECK(ids[static_cast<std::size_t>(i)] == i);
            CHECK(std::fabs(weights[static_cast<std::size_t>(i)] - 0.1f) < 1e-6f);
            wsum += weights[static_cast<std::size_t>(i)];
        }
        CHECK(std::fabs(wsum - 1.0) < 1e-6);
    }

    // 2. Partial ties at non-contiguous indices: verify strict descending prob, ascending index on ties.
    {
        std::vector<float> logits(512, -5.0f);
        logits[400] = 3.0f;
        logits[17] = 3.0f;
        logits[255] = 3.0f;
        logits[99] = 2.0f;
        logits[12] = 2.0f;
        logits[511] = 1.0f;
        logits[3] = 1.0f;
        logits[200] = 0.5f;
        logits[100] = 0.5f;
        logits[50] = 0.5f;

        std::vector<int> ids;
        std::vector<float> weights;
        ref_router_topk(logits, 10, ids, weights);
        const int expected[10] = {17, 255, 400, 12, 99, 3, 511, 50, 100, 200};
        double wsum = 0.0;
        for (int i = 0; i < 10; ++i) {
            CHECK(ids[static_cast<std::size_t>(i)] == expected[i]);
            CHECK(std::isfinite(weights[static_cast<std::size_t>(i)]));
            CHECK(weights[static_cast<std::size_t>(i)] > 0.0f);
            if (i > 0) CHECK(weights[static_cast<std::size_t>(i - 1)] >= weights[static_cast<std::size_t>(i)]);
            wsum += weights[static_cast<std::size_t>(i)];
        }
        CHECK(std::fabs(wsum - 1.0) < 1e-5);
    }

    // 3. Decoupled k1=4, k2=10: trailing 6 weights must be 0.0f and top-4 sum < 1.0.
    {
        std::vector<float> logits(512, 0.0f);
        for (int e = 0; e < 10; ++e) logits[static_cast<std::size_t>(e)] = 2.0f;
        std::vector<int> ids;
        std::vector<float> weights;
        ref_router_topk(logits, 10, ids, weights, 4, 10);
        for (int i = 0; i < 4; ++i) {
            CHECK(ids[static_cast<std::size_t>(i)] == i);
            CHECK(std::fabs(weights[static_cast<std::size_t>(i)] - 0.1f) < 1e-6f);
        }
        for (int i = 4; i < 10; ++i) {
            CHECK(weights[static_cast<std::size_t>(i)] == 0.0f);
        }
    }

    // 4. Cache-conditioned route_prior: resident expert promoted by lambda, weights remain unbiased softmax.
    {
        std::vector<float> logits(512, 0.0f);
        std::vector<int32_t> res(512, -1);
        for (int e = 0; e < 10; ++e) logits[static_cast<std::size_t>(e)] = 2.0f;
        logits[500] = 1.5f;
        res[500] = 0;  // resident -> score = 1.5 + 1.0 = 2.5 > 2.0
        std::vector<int32_t> ids(10, -1);
        std::vector<float> weights(10, 0.0f);
        const bool committed = ref_route_prior_top10(logits, res, 1.0f, ids, weights);
        CHECK(committed);
        CHECK(ids[0] == 500);
        // Expert 500 had lower unbiased logit (1.5) than experts 0..8 (2.0), so its weight must be smaller.
        CHECK(weights[0] < weights[1]);
        double wsum = 0.0;
        for (int i = 0; i < 10; ++i) {
            CHECK(std::isfinite(weights[static_cast<std::size_t>(i)]));
            wsum += weights[static_cast<std::size_t>(i)];
        }
        CHECK(std::fabs(wsum - 1.0) < 1e-5);
    }
}

void test_nan_safe_normalization() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    // 1. Mixed NaN / +Inf / -Inf with finite logits: finite experts win, weights finite & normalized.
    {
        std::vector<float> logits(512, -4.0f);
        logits[0] = qnan;
        logits[1] = pinf;
        logits[2] = ninf;
        for (int e = 10; e < 20; ++e) logits[static_cast<std::size_t>(e)] = 1.0f;

        std::vector<int> ids;
        std::vector<float> weights;
        ref_router_topk(logits, 10, ids, weights);
        double wsum = 0.0;
        for (int i = 0; i < 10; ++i) {
            CHECK(ids[static_cast<std::size_t>(i)] == 10 + i);
            CHECK(std::isfinite(weights[static_cast<std::size_t>(i)]));
            CHECK(weights[static_cast<std::size_t>(i)] >= 0.0f);
            wsum += weights[static_cast<std::size_t>(i)];
        }
        CHECK(std::fabs(wsum - 1.0) < 1e-5);
    }

    // 2. All-NaN degenerate row in router_top10: must emit finite 0.0f weights (never NaN or Inf).
    {
        std::vector<float> logits(512, qnan);
        std::vector<int> ids;
        std::vector<float> weights;
        ref_router_topk(logits, 10, ids, weights);
        for (int i = 0; i < 10; ++i) {
            CHECK(std::isfinite(weights[static_cast<std::size_t>(i)]));
            CHECK(weights[static_cast<std::size_t>(i)] == 0.0f);
        }
    }

    // 3. All-NaN or NaN-lambda in route_prior: must NOT commit partial/garbage row.
    {
        std::vector<float> logits(512, qnan);
        std::vector<int32_t> res(512, 0);
        std::vector<int32_t> ids(10, 42);
        std::vector<float> weights(10, 0.1f);
        CHECK(!ref_route_prior_top10(logits, res, 0.5f, ids, weights));
        CHECK(ids[0] == 42);
        CHECK(weights[0] == 0.1f);

        std::vector<float> finite_logits(512, 1.0f);
        CHECK(!ref_route_prior_top10(finite_logits, res, qnan, ids, weights));
        CHECK(ids[0] == 42);
    }

    // 4. Lower-clamp 2**-14 protection: extreme logit gap keeps denominator >= 2**-14.
    {
        std::vector<float> logits(512, -1000.0f);
        logits[5] = 0.0f;
        std::vector<int> ids;
        std::vector<float> weights;
        ref_router_topk(logits, 10, ids, weights);
        CHECK(ids[0] == 5);
        CHECK(std::fabs(weights[0] - 1.0f) < 1e-6f);
        for (int i = 1; i < 10; ++i) {
            CHECK(std::isfinite(weights[static_cast<std::size_t>(i)]));
            CHECK(weights[static_cast<std::size_t>(i)] == 0.0f);
        }
    }
}

std::string read_kernel_source(const std::string& filename) {
    const std::string candidates[] = {
        "engine/src/kernels/cuda/" + filename,
        "../src/kernels/cuda/" + filename,
        "src/kernels/cuda/" + filename,
        "../../engine/src/kernels/cuda/" + filename,
    };
    for (const std::string& path : candidates) {
        std::ifstream ifs(path);
        if (ifs.good()) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            return oss.str();
        }
    }
    return {};
}

bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

void check_every_global_has_launch_bounds(const std::string& src, const char* filename) {
    std::size_t pos = 0;
    int global_count = 0;
    while ((pos = src.find("__global__", pos)) != std::string::npos) {
        ++global_count;
        const std::size_t line_end = src.find('\n', pos);
        const std::string snippet = src.substr(pos, (line_end == std::string::npos ? src.size() : line_end) - pos);
        const bool has_lb = contains(snippet, "__launch_bounds__") ||
            (contains(snippet, "STRATA_ROUTE_PRIOR_LB") &&
             contains(src, "#define STRATA_ROUTE_PRIOR_LB __launch_bounds__("));
        if (!has_lb) {
            std::fprintf(stderr, "[FAIL] %s: __global__ missing __launch_bounds__: %s\n", filename, snippet.c_str());
        }
        CHECK(has_lb);
        pos += 10;
    }
    CHECK(global_count > 0);
}

void check_no_hardcoded_32bit_warp_mask(const std::string& src, const char* filename) {
    const char* builtins[] = {"__shfl_down_sync(", "__shfl_xor_sync(", "__shfl_sync(", "__ballot_sync("};
    for (const char* b : builtins) {
        std::size_t pos = 0;
        while ((pos = src.find(b, pos)) != std::string::npos) {
            const std::size_t end = src.find(',', pos);
            const std::string arg = src.substr(pos, (end == std::string::npos ? src.size() : end) - pos);
            const bool uses_64bit_const = contains(arg, "kWarpFullMask");
            if (!uses_64bit_const) {
                std::fprintf(stderr, "[FAIL] %s: warp-sync builtin not using kWarpFullMask: %s\n", filename, arg.c_str());
            }
            CHECK(uses_64bit_const);
            pos += 8;
        }
    }
}

void test_source_contracts() {
    const char* files[4] = {"router_top10.cu", "shared_expert.cu", "s2_expert_grouped.cu", "route_prior.cu"};
    for (const char* f : files) {
        std::string src = read_kernel_source(f);
        if (contains(src, "#include \"s2_expert_grouped_kernels.cuh\""))
            src += read_kernel_source("s2_expert_grouped_kernels.cuh");
        CHECK(!src.empty());
        if (src.empty()) continue;

        // 1. ROCm 10.2 64-bit kWarpFullMask contract.
        CHECK(contains(src, "constexpr unsigned long long kWarpFullMask = 0xffffffffull;"));
        check_no_hardcoded_32bit_warp_mask(src, f);

        // 2. Wave32 __launch_bounds__ on every __global__ kernel.
        check_every_global_has_launch_bounds(src, f);

        // 3. <= 65536 B/CU gfx1101 LDS static_assert check.
        CHECK(contains(src, "kGfx1101MaxLdsBytes = 65536u"));
        CHECK(contains(src, "static_assert("));
        CHECK(contains(src, "<= kGfx1101MaxLdsBytes"));

        // 4. Invariants: never set GPU_MAX_HW_QUEUES or force STRATA_HIP_GRAPH=1.
        CHECK(!contains(src, "GPU_MAX_HW_QUEUES"));
        CHECK(!contains(src, "STRATA_HIP_GRAPH=1"));
    }

    // 5. 128-bit uint4/float4 coalesced access hints in shared_expert.cu & s2_expert_grouped.cu.
    {
        const std::string se = read_kernel_source("shared_expert.cu");
        CHECK(contains(se, "reinterpret_cast<const uint4*>"));
        CHECK(contains(se, "reinterpret_cast<float4*>"));

        const std::string sg = read_kernel_source("s2_expert_grouped.cu");
        const std::string sg_kernels = read_kernel_source("s2_expert_grouped_kernels.cuh");
        CHECK(contains(sg, "#include \"s2_expert_grouped_kernels.cuh\"") &&
              contains(sg_kernels, "reinterpret_cast<const uint4*>"));
        CHECK(contains(sg, "reinterpret_cast<float4*>"));
    }

    // 6. NaN-safe softmax & deterministic tie-breaking in router_top10.cu & route_prior.cu.
    {
        const std::string rt = read_kernel_source("router_top10.cu");
        CHECK(contains(rt, "safe_exp_shifted"));
        CHECK(contains(rt, "safe_renorm_denom"));
        CHECK(contains(rt, "oi < bi"));

        const std::string rp = read_kernel_source("route_prior.cu");
        CHECK(contains(rp, "isfinite(raw)"));
        CHECK(contains(rp, "oe < be"));
    }
}

}  // namespace

int main() {
    test_deterministic_topk_parity();
    test_nan_safe_normalization();
    test_source_contracts();

    if (g_failures == 0) {
        std::printf("[PASS] pr19_w2_moe_kernels_test: %d/%d checks passed\n", g_checks, g_checks);
        return 0;
    }
    std::fprintf(stderr, "[FAIL] pr19_w2_moe_kernels_test: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
}
