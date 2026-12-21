// tests/test_kv_disk_quality_s11p32.cpp
// Host-side C++20 verification for Wave s11p32 quality-first NVMe KV upgrades:
//   - Castagnoli CRC32C bit-flip detection (fail-closed)
//   - Attention-Sink lossless INT8 protection ([0..3])
//   - 100% bit-exact Keys (K) in K8V4-WHT-Asym mode
//   - WHT-16 + Group-32 Asymmetric V4 strictly beats plain symmetric Q4 on outlier KV distributions
//   - Lazy Spill 0-byte write deferral below threshold
//   - FP16 scale NaN/Inf/subnormal sanitizer
//   - Exact -25% superpage SSD byte accounting at 128k / 1M.

#include "core/kv_disk_backing.hpp"
#include "core/kv_disk_quality.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

namespace fs = std::filesystem;
namespace k = strata::kernels;

namespace {

int g_failures = 0;

void check(bool ok, const char* label) {
    std::printf("kv_disk_quality %-56s -> %s\n", label, ok ? "ok" : "FAIL");
    if (!ok) ++g_failures;
}

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(const std::string& name) : path(fs::temp_directory_path() / name) {
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

// Baseline unrotated symmetric Q4 (group-64) for direct RMSE comparison against WHT-16 Group-32 Asym V4.
double rmse_plain_sym_q4(const int8_t v_in[2048]) {
    double se = 0.0;
    for (int g = 0; g < 32; ++g) {
        int amax = 1;
        for (int i = 0; i < 64; ++i) {
            int a = std::abs(static_cast<int>(v_in[g * 64 + i]));
            if (a > amax) amax = a;
        }
        const float scale = static_cast<float>(amax) / 7.0f;
        for (int i = 0; i < 64; ++i) {
            const float x = static_cast<float>(v_in[g * 64 + i]);
            int q = std::clamp(static_cast<int>(std::lrintf(x / scale)), -7, 7);
            const float rec = static_cast<float>(q) * scale;
            const double d = static_cast<double>(x) - static_cast<double>(rec);
            se += d * d;
        }
    }
    return std::sqrt(se / 2048.0);
}

double rmse_int8_pair(const int8_t a[2048], const int8_t b[2048]) {
    double se = 0.0;
    for (int i = 0; i < 2048; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        se += d * d;
    }
    return std::sqrt(se / 2048.0);
}

}  // namespace

int main() {
    // 1. WHT-16 exact involution check.
    {
        float x[16];
        float orig[16];
        for (int i = 0; i < 16; ++i) {
            x[i] = static_cast<float>((i * 17) % 113 - 56);
            orig[i] = x[i];
        }
        k::kv_disk_wht16_inplace(x);
        k::kv_disk_wht16_inplace(x);
        float max_err = 0.0f;
        for (int i = 0; i < 16; ++i) max_err = std::max(max_err, std::fabs(x[i] - orig[i]));
        check(max_err < 1e-4f, "WHT-16 is an exact orthogonal involution");
    }

    // 2. WHT-16 Group-32 Asym V4 vs plain symmetric Q4 on heavy-tailed outlier KV distribution.
    {
        int8_t v_in[2048];
        for (int i = 0; i < 2048; ++i) {
            // Realistic LLM KV: mostly small values in [-12, +12] plus sparse channel outliers (+120 / -115).
            if (i % 64 == 3) {
                v_in[i] = 120;
            } else if (i % 64 == 19) {
                v_in[i] = -115;
            } else {
                v_in[i] = static_cast<int8_t>(((i * 29 + 7) % 25) - 12);
            }
        }
        uint8_t packed[k::kKvDiskV4CodeBytes];
        k::KvDiskV4GroupMeta metas[k::kKvDiskV4GroupsPerBlock];
        int8_t v_rec[2048];
        k::kv_disk_encode_v4_wht_asym(v_in, packed, metas);
        k::kv_disk_decode_v4_wht_asym(packed, metas, v_rec);

        const double rmse_plain = rmse_plain_sym_q4(v_in);
        const double rmse_wht = rmse_int8_pair(v_in, v_rec);
        std::printf("  outlier V RMSE: plain_sym_q4=%.3f vs k8v4_wht_asym=%.3f (%.2fx better)\n",
                    rmse_plain, rmse_wht, rmse_plain / std::max(1e-9, rmse_wht));
        check(rmse_wht < rmse_plain * 0.70, "WHT-16 Asym V4 achieves >30% lower RMSE than plain Q4 on outliers");
    }

    // 3. Superpage exact -25% SSD byte accounting.
    {
        const uint64_t raw_128k = k::kv_disk_codec_disk_bytes(32768, k::KvDiskCodec::Int8Lossless);
        const uint64_t k8v4_128k = k::kv_disk_codec_disk_bytes(32768, k::KvDiskCodec::K8V4WhtAsym);
        const uint64_t raw_1m = k::kv_disk_codec_disk_bytes(262144, k::KvDiskCodec::Int8Lossless);
        const uint64_t k8v4_1m = k::kv_disk_codec_disk_bytes(262144, k::KvDiskCodec::K8V4WhtAsym);
        check(k8v4_128k * 4 == raw_128k * 3 && (k8v4_128k % 4096u) == 0, "128k K8V4-WHT is exact -25% & 4096B aligned");
        check(k8v4_1m * 4 == raw_1m * 3 && (k8v4_1m % 4096u) == 0, "1M K8V4-WHT is exact -25% & 4096B aligned");
    }

    // 4. FP16 scale sanitizer guards against zero, negative, NaN, Inf, and > 515.5.
    {
        uint16_t scales[6] = {0x0000u, 0xBC00u, 0x7E00u, 0x7C00u, 0x7BFFu, 0x3C00u};
        const size_t fixed = k::kv_disk_sanitize_fp16_scales(scales, 6);
        check(fixed == 5, "FP16 scale sanitizer fixes exactly 5 invalid scales");
        check(scales[0] == 0x068Eu && scales[1] == 0x068Eu && scales[2] == 0x6006u &&
                  scales[3] == 0x6006u && scales[4] == 0x6006u && scales[5] == 0x3C00u,
              "FP16 scale sanitizer preserves valid 1.0 (0x3C00) and clamps bad values");
    }

    // 5. End-to-end KvDiskBacking with K8V4-WHT + Sink Protection + Lazy Spill + CRC32C bit-flip catch.
    TempDirGuard tmp("strata_kv_disk_quality_s11p32_" + std::to_string(static_cast<long long>(::getpid())));
    k::KvDiskBacking disk;
    std::string err;
    check(disk.init(tmp.path.string(), /*n_layers=*/1, /*max_blocks=*/128, /*ring_blocks=*/64, err),
          "KvDiskBacking::init succeeds");

    k::KvDiskQualityConfig qcfg;
    qcfg.codec = k::KvDiskCodec::K8V4WhtAsym;
    qcfg.crc32c_enabled = true;
    qcfg.lazy_spill_enabled = true;
    qcfg.sink_protect_blocks = k::kKvDiskSinkBlocks;  // blocks 0..3 lossless INT8
    qcfg.lazy_spill_threshold_blocks = 16;
    disk.set_quality_config(qcfg);

    std::vector<int8_t> ring_k(64 * 2048, 0);
    std::vector<int8_t> ring_v(64 * 2048, 0);
    check(disk.register_layer(0, ring_k.data(), ring_v.data(), err), "register_layer(0) succeeds");

    // Populate 32 blocks (0..31)
    for (int64_t b = 0; b < 32; ++b) {
        const size_t off = static_cast<size_t>(b % 64) * 2048;
        for (size_t i = 0; i < 2048; ++i) {
            ring_k[off + i] = static_cast<int8_t>(((b * 13 + static_cast<int64_t>(i) * 5) % 200) - 100);
            ring_v[off + i] = static_cast<int8_t>(((b * 7 + static_cast<int64_t>(i) * 3) % 100) - 50);
        }
    }

    // 5a. Lazy spill defers all writes while committed_blocks <= 16.
    check(disk.flush_all_layers(12, /*min_batch=*/1, err), "lazy spill below threshold succeeds");
    check(disk.flushed_blocks(0) == 0 && disk.counters().disk_write_blocks == 0 && disk.counters().lazy_spill_skips >= 1,
          "lazy spill writes 0 B below threshold");

    // 5b. Above threshold (32 > 16) flushes blocks [0, 16), protecting sinks [0..3] as lossless INT8
    //     and encoding [4..15] as K8V4-WHT-Asym.
    check(disk.flush_all_layers(32, /*min_batch=*/1, err) && disk.flushed_blocks(0) == 16,
          "lazy spill flushes overflow blocks [0..16)");
    check(disk.counters().sink_protected_blocks == 4 && disk.counters().k8v4_encoded_blocks == 12,
          "counters confirm 4 sink-protected INT8 blocks and 12 K8V4-WHT blocks");

    // 5c. Reload via stage_to_device: Attention Sinks [0..3] must be 100% bit-exact (K and V),
    //     and K must be 100% bit-exact for ALL 16 blocks!
    std::vector<int8_t> out_k(16 * 2048, 0);
    std::vector<int8_t> out_v(16 * 2048, 0);
    err.clear();
    check(disk.stage_to_device(0, 0, 16, out_k.data(), out_v.data(), err), "stage_to_device reloads 16 blocks with CRC32C");
    check(disk.counters().crc_checks == 16 && disk.counters().crc_mismatches == 0, "all 16 CRC32C checks passed");
    bool k_exact = (std::memcmp(out_k.data(), ring_k.data(), 16 * 2048) == 0);
    bool sink_v_exact = (std::memcmp(out_v.data(), ring_v.data(), 4 * 2048) == 0);
    check(k_exact, "Key (K) is 100% bit-exact INT8 across all 16 blocks");
    check(sink_v_exact, "Attention-Sink blocks [0..3] Value (V) is 100% bit-exact INT8");

    // 5d. Inject silent 1-bit disk corruption on block 6 -> CRC32C must catch it fail-closed on async read!
    check(disk.corrupt_block_for_test(0, 6), "corrupt_block_for_test flips 1 bit on disk");
    auto* db = disk.doorbell();
    disk.disk_blocks_buf()[0] = 6;
    db->layer = 0;
    db->miss_count = 1;
    db->ring_count = 0;
    const uint64_t req = db->req_seq + 1;
    std::atomic_thread_fence(std::memory_order_release);
    db->req_seq = req;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (db->done_seq < req && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    check(db->done_seq == req && disk.has_error() && db->failed == 1u && db->wait_abort == 1u &&
              disk.counters().crc_mismatches == 1,
          "CRC32C detects 1-bit disk corruption and fails closed");

    disk.release();
    std::printf("test_kv_disk_quality_s11p32: %s\n", g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}
