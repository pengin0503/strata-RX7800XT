// engine/tests/pr19_w2_qsa_flash_test.cpp
// PR #19 Wave 2 Lane W2-03: QSA Sparse Attention, Flash Attention Decode & INT8 Two-Pass Indexer tests.
// Win11 + Linux portable C++17 standalone test suite (zero external dependencies).

#include "strata/kernels/qsa_indexer_int8.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace strata::kernels::qsa_idx8;

int g_failures = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

bool same_f32_bits_or_nan(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    uint32_t ba = 0, bb = 0;
    std::memcpy(&ba, &a, sizeof(uint32_t));
    std::memcpy(&bb, &b, sizeof(uint32_t));
    return ba == bb;
}

void test_footprint_and_default_off() {
    CHECK(sizeof(QsaIdxBlockInt8Fp16) == 130u, "QsaIdxBlockInt8Fp16 must be 130 bytes");
    CHECK(sizeof(QsaIdxBlockInt8Fp32) == 132u, "QsaIdxBlockInt8Fp32 must be 132 bytes");

    const int64_t blocks_1m = idx_pooled_blocks_for_ctx(1048576, 4);
    CHECK(blocks_1m == 262144, "1M ctx with idx_block=4 must be 262144 blocks");
    const uint64_t fp32_10l = idx_pooled_fp32_bytes(10, blocks_1m);
    const uint64_t i8_fp16_10l = idx_pooled_int8_bytes(10, blocks_1m, true);
    const uint64_t i8_fp32_10l = idx_pooled_int8_bytes(10, blocks_1m, false);
    CHECK(fp32_10l == 1342177280ull, "10L 1M FP32 idx_pooled must be 1280 MiB");
    CHECK(i8_fp16_10l == 340787200ull, "10L 1M INT8+FP16 idx_pooled must be 325 MiB");
    CHECK(i8_fp32_10l == 346030080ull, "10L 1M INT8+FP32 idx_pooled must be 330 MiB");

    // Opt-in default OFF check (when env var is not explicitly set to "1")
    const char* env = std::getenv("STRATA_QSA_INDEXER_INT8");
    if (env == nullptr || std::strcmp(env, "1") != 0) {
        CHECK(!qsa_indexer_int8_enabled(), "STRATA_QSA_INDEXER_INT8 must default OFF");
    }
    std::printf("[PASS] test_footprint_and_default_off\n");
}

void test_two_pass_parity_4096_blocks() {
    constexpr int64_t kBlocks = 4096;
    std::mt19937 rng(0x57A7A19u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> pooled(static_cast<size_t>(kBlocks) * kIdxDim);
    for (float& v : pooled) v = dist(rng);

    // Inject clustered high-scoring blocks and exact tie pairs to stress tie-breaking
    for (int d = 0; d < kIdxDim; ++d) {
        pooled[static_cast<size_t>(17) * kIdxDim + d] = pooled[static_cast<size_t>(1024) * kIdxDim + d];
        pooled[static_cast<size_t>(2049) * kIdxDim + d] = pooled[static_cast<size_t>(1024) * kIdxDim + d];
    }

    std::vector<QsaIdxBlockInt8Fp16> q_fp16(static_cast<size_t>(kBlocks));
    std::vector<QsaIdxBlockInt8Fp32> q_fp32(static_cast<size_t>(kBlocks));
    quantize_idx_pooled_int8_fp16(pooled.data(), kBlocks, q_fp16.data());
    quantize_idx_pooled_int8_fp32(pooled.data(), kBlocks, q_fp32.data());

    const int64_t ks[] = {1, 16, 64, 256, 512};
    for (int trial = 0; trial < 3; ++trial) {
        std::vector<float> q_idx(static_cast<size_t>(kIdxHeads) * kIdxDim);
        for (float& v : q_idx) v = dist(rng);

        for (int64_t k : ks) {
            std::vector<int32_t> ref_ids;
            std::vector<float> ref_scores;
            select_topk_blocks_fp32_ref(pooled.data(), q_idx.data(), kBlocks, k, ref_ids, &ref_scores);

            const auto r16 = select_topk_blocks_two_pass_int8(
                q_fp16.data(), pooled.data(), q_idx.data(), kBlocks, k, 128, true);
            const auto r32 = select_topk_blocks_two_pass_int8(
                q_fp32.data(), pooled.data(), q_idx.data(), kBlocks, k, 128, true);

            CHECK(r16.block_ids == ref_ids, "FP16-scale Two-Pass Top-K IDs must 100% match FP32 ref");
            CHECK(r32.block_ids == ref_ids, "FP32-scale Two-Pass Top-K IDs must 100% match FP32 ref");
            CHECK(r16.scores.size() == ref_scores.size(), "FP16-scale scores size mismatch");
            CHECK(r32.scores.size() == ref_scores.size(), "FP32-scale scores size mismatch");
            for (size_t i = 0; i < ref_scores.size(); ++i) {
                CHECK(same_f32_bits_or_nan(r16.scores[i], ref_scores[i]), "FP16-scale score bit mismatch");
                CHECK(same_f32_bits_or_nan(r32.scores[i], ref_scores[i]), "FP32-scale score bit mismatch");
            }
            if (k == 256 && trial == 0) {
                CHECK(r16.stats.candidates_rescored < kBlocks, "Two-Pass must prune candidates on 4096 blocks");
                CHECK(r32.stats.candidates_rescored < kBlocks, "Two-Pass FP32-scale must prune candidates on 4096 blocks");
            }
        }
    }
    std::printf("[PASS] test_two_pass_parity_4096_blocks\n");
}

void test_edge_cases_empty_zero_small_k_nan_inf() {
    std::vector<float> dummy_q(static_cast<size_t>(kIdxHeads) * kIdxDim, 1.0f);
    std::vector<float> dummy_k(static_cast<size_t>(8) * kIdxDim, 0.5f);
    std::vector<QsaIdxBlockInt8Fp16> dummy_i8(8);
    quantize_idx_pooled_int8_fp16(dummy_k.data(), 8, dummy_i8.data());

    // 1. Empty / zero / negative / null inputs
    {
        const auto r0 = select_topk_blocks_two_pass_int8(dummy_i8.data(), dummy_k.data(), dummy_q.data(), 0, 16);
        CHECK(r0.block_ids.empty() && r0.stats.top_k == 0, "n_blocks=0 must return empty");

        const auto r1 = select_topk_blocks_two_pass_int8(dummy_i8.data(), dummy_k.data(), dummy_q.data(), 8, 0);
        CHECK(r1.block_ids.empty() && r1.stats.top_k == 0, "top_k=0 must return empty");

        const auto r2 = select_topk_blocks_two_pass_int8(dummy_i8.data(), dummy_k.data(), dummy_q.data(), -4, -2);
        CHECK(r2.block_ids.empty() && r2.stats.n_blocks == 0 && r2.stats.top_k == 0, "negative args must return empty");

        const auto r3 = select_topk_blocks_two_pass_int8<QsaIdxBlockInt8Fp16>(nullptr, dummy_k.data(), dummy_q.data(), 8, 4);
        CHECK(r3.block_ids.empty(), "nullptr pooled_int8 must return empty");
    }

    // 2. Small-K / small-N fast path (n_blocks <= top_k + margin and top_k > n_blocks)
    {
        std::vector<int32_t> ref_ids;
        std::vector<float> ref_scores;
        select_topk_blocks_fp32_ref(dummy_k.data(), dummy_q.data(), 8, 32, ref_ids, &ref_scores);
        const auto r = select_topk_blocks_two_pass_int8(dummy_i8.data(), dummy_k.data(), dummy_q.data(), 8, 32, 128, true);
        CHECK(r.block_ids == ref_ids && r.block_ids.size() == 8, "top_k > n_blocks must clamp to n_blocks with exact parity");
        CHECK(r.stats.rescore_ratio == 1.0, "small-N fast path should report rescore_ratio == 1.0");
    }

    // 3. All-zero keys & all-zero query -> lowest block IDs 0..K-1
    {
        constexpr int64_t kN = 512;
        constexpr int64_t kK = 32;
        std::vector<float> zero_k(static_cast<size_t>(kN) * kIdxDim, 0.0f);
        std::vector<float> zero_q(static_cast<size_t>(kIdxHeads) * kIdxDim, 0.0f);
        std::vector<QsaIdxBlockInt8Fp16> zero_i8(static_cast<size_t>(kN));
        quantize_idx_pooled_int8_fp16(zero_k.data(), kN, zero_i8.data());

        const auto r = select_topk_blocks_two_pass_int8(zero_i8.data(), zero_k.data(), zero_q.data(), kN, kK, 32, true);
        CHECK(r.block_ids.size() == static_cast<size_t>(kK), "zero-key top_k size mismatch");
        for (int64_t i = 0; i < kK; ++i) {
            CHECK(r.block_ids[static_cast<size_t>(i)] == static_cast<int32_t>(i), "zero-key tie-break must be 0..K-1");
            CHECK(r.scores[static_cast<size_t>(i)] == 0.0f, "zero-key score must be 0.0f");
        }
    }

    // 4. NaN, +Inf, -Inf, and FP16-overflow (>65504*127) keys + NaN query
    {
        constexpr int64_t kN = 512;
        constexpr int64_t kK = 32;
        std::mt19937 rng(0xBEEFu);
        std::normal_distribution<float> dist(0.0f, 1.0f);

        std::vector<float> k_data(static_cast<size_t>(kN) * kIdxDim);
        std::vector<float> q_data(static_cast<size_t>(kIdxHeads) * kIdxDim);
        for (float& v : k_data) v = dist(rng);
        for (float& v : q_data) v = std::fabs(dist(rng)) + 0.1f;

        k_data[static_cast<size_t>(11) * kIdxDim + 3] = std::numeric_limits<float>::quiet_NaN();
        k_data[static_cast<size_t>(77) * kIdxDim + 5] = std::numeric_limits<float>::infinity();
        k_data[static_cast<size_t>(133) * kIdxDim + 7] = -std::numeric_limits<float>::infinity();
        k_data[static_cast<size_t>(255) * kIdxDim + 9] = 1.0e8f;  // exceeds FP16 max scale (65504 * 127)

        std::vector<QsaIdxBlockInt8Fp16> k_i8_16(static_cast<size_t>(kN));
        std::vector<QsaIdxBlockInt8Fp32> k_i8_32(static_cast<size_t>(kN));
        quantize_idx_pooled_int8_fp16(k_data.data(), kN, k_i8_16.data());
        quantize_idx_pooled_int8_fp32(k_data.data(), kN, k_i8_32.data());

        std::vector<int32_t> ref_ids;
        std::vector<float> ref_scores;
        select_topk_blocks_fp32_ref(k_data.data(), q_data.data(), kN, kK, ref_ids, &ref_scores);

        const auto r16 = select_topk_blocks_two_pass_int8(k_i8_16.data(), k_data.data(), q_data.data(), kN, kK, 32, true);
        const auto r32 = select_topk_blocks_two_pass_int8(k_i8_32.data(), k_data.data(), q_data.data(), kN, kK, 32, true);
        CHECK(r16.block_ids == ref_ids, "FP16-scale NaN/Inf/overflow keys must 100% match FP32 ref");
        CHECK(r32.block_ids == ref_ids, "FP32-scale NaN/Inf/overflow keys must 100% match FP32 ref");

        // NaN in query vector
        q_data[17] = std::numeric_limits<float>::quiet_NaN();
        select_topk_blocks_fp32_ref(k_data.data(), q_data.data(), kN, kK, ref_ids, &ref_scores);
        const auto rq = select_topk_blocks_two_pass_int8(k_i8_16.data(), k_data.data(), q_data.data(), kN, kK, 32, true);
        CHECK(rq.block_ids == ref_ids, "NaN query must fall back cleanly and 100% match FP32 ref");
    }
    std::printf("[PASS] test_edge_cases_empty_zero_small_k_nan_inf\n");
}

std::string read_file_text(const std::string& path) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::string repo_root_from_this_file() {
    std::string f = __FILE__;
    for (char& c : f) {
        if (c == '\\') c = '/';
    }
    const std::string marker = "/engine/tests/pr19_w2_qsa_flash_test.cpp";
    const size_t pos = f.rfind(marker);
    if (pos != std::string::npos) return f.substr(0, pos);
    return ".";
}

void test_kernel_gfx1101_contracts() {
    const std::string root = repo_root_from_this_file();
    const char* files[] = {
        "engine/src/kernels/cuda/qsa_decode_attn.cu",
        "engine/src/kernels/cuda/native_flash_attn.cu",
    };
    const char* forbidden_masks[] = {
        "__shfl_xor_sync(0xffffffffu",
        "__shfl_up_sync(0xffffffffu",
        "__shfl_down_sync(0xffffffffu",
        "__shfl_sync(0xffffffffu",
        "__ballot_sync(0xffffffffu",
        "__match_any_sync(0xffffffffu",
    };

    for (const char* rel : files) {
        const std::string full = root + "/" + rel;
        std::string src = read_file_text(full);
        if (src.find("#include \"qsa_decode_attn_kernels.cuh\"") != std::string::npos) {
            src += read_file_text(root + "/engine/src/kernels/cuda/qsa_decode_attn_kernels.cuh");
        }
        CHECK(!src.empty(), (std::string("Unable to open ") + full).c_str());
        if (src.empty()) continue;

        if (std::string(rel) == "engine/src/kernels/cuda/qsa_decode_attn.cu") {
            // QSA delegates lane exchange to the shared Wave32 primitive.
            // A local mask would be unused. Reject new direct sync shuffles.
            CHECK(src.find("#include \"strata/core/hip_wave32_primitives.cuh\"") != std::string::npos &&
                  src.find("strata::core::wave32_shfl_xor_f32<M>(v)") != std::string::npos,
                  "QSA must use the shared Wave32 XOR implementation");
            for (const char* op : {"__shfl_xor_sync(", "__shfl_up_sync(", "__shfl_down_sync(", "__shfl_sync("})
                CHECK(src.find(op) == std::string::npos, "QSA must not bypass Wave32 shuffle helpers");
        } else {
            CHECK(src.find("constexpr unsigned long long kWarpFullMask = 0xffffffffull;") != std::string::npos,
                  (std::string(rel) + " must define 64-bit kWarpFullMask for HIP/ROCm").c_str());
        }
        CHECK(src.find("constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;") != std::string::npos,
              (std::string(rel) + " must define kGfx1101MaxLdsBytes = 65536u").c_str());
        CHECK(src.find("defined(__gfx1101__)") != std::string::npos,
              (std::string(rel) + " must define gfx1101 __launch_bounds__").c_str());
        CHECK(src.find("<= kGfx1101MaxLdsBytes") != std::string::npos,
              (std::string(rel) + " must have <= 65536 B/CU LDS static_assert").c_str());

        for (const char* bad : forbidden_masks) {
            CHECK(src.find(bad) == std::string::npos,
                  (std::string(rel) + " still contains hardcoded 32-bit warp mask: " + bad).c_str());
        }
    }

    // Softmax safety guards in attention decode kernels
    const std::string qsa_attn = read_file_text(root + "/engine/src/kernels/cuda/qsa_decode_attn.cu");
    CHECK(qsa_attn.find("safe_expf_fast") != std::string::npos, "qsa_decode_attn.cu must guard expf against NaN/Inf");
    CHECK(qsa_attn.find("isfinite(L)") != std::string::npos, "qsa_decode_attn.cu must guard merge denom against NaN/Inf/zero");
    CHECK(qsa_attn.find("float reduce12_gfx906(") == std::string::npos, "qsa_decode_attn.cu must deduplicate reduce12_gfx906");

    const std::string flash_attn = read_file_text(root + "/engine/src/kernels/cuda/native_flash_attn.cu");
    CHECK(flash_attn.find("safe_expf") != std::string::npos, "native_flash_attn.cu must guard expf against NaN/Inf");
    CHECK(flash_attn.find("isfinite(sum)") != std::string::npos, "native_flash_attn.cu must guard softmax denom against NaN/Inf/zero");
    CHECK(flash_attn.find("if (warp == 0 && lane >= 4)") != std::string::npos, "native_flash_attn.cu must eliminate redundant barrier");

    std::printf("[PASS] test_kernel_gfx1101_contracts\n");
}

}  // namespace

int main() {
    test_footprint_and_default_off();
    test_two_pass_parity_4096_blocks();
    test_edge_cases_empty_zero_small_k_nan_inf();
    test_kernel_gfx1101_contracts();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL PR19 W2-03 TESTS PASSED (0 failures)\n");
    return 0;
}
