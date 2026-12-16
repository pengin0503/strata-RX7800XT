#include "strata/kernels/r21_qsa_qknorm_rope_quant_fuse.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <span>
#include <vector>

using namespace strata::kernels::r21;

namespace {

bool fail(const char* msg) {
    std::cerr << "[FAIL] " << msg << "\n";
    return false;
}

bool test_default_off_and_alignment() {
    QsaQkNormRopeQuantConfig default_cfg{};
    if (default_cfg.enabled) {
        return fail("Default config must be OFF (enabled == false)");
    }
    if (!default_cfg.is_valid()) {
        return fail("Default config must be valid");
    }
    if (alignof(QsaFuseLdsBlock) < 16u || (sizeof(QsaFuseLdsBlock) % 16u) != 0u) {
        return fail("QsaFuseLdsBlock alignment invariant violated");
    }

    // Verify execute() routes to UnfusedFallback when default-OFF.
    QsaQkNormRopeQuantFuser fuser(default_cfg);
    const size_t q_len = static_cast<size_t>(default_cfg.num_q_heads) * default_cfg.head_dim;
    const size_t k_len = static_cast<size_t>(default_cfg.num_kv_heads) * default_cfg.head_dim;
    std::vector<float> q_in(q_len, 0.25f);
    std::vector<float> k_in(k_len, -0.5f);
    std::vector<float> qw(default_cfg.head_dim, 1.0f);
    std::vector<float> kw(default_cfg.head_dim, 1.0f);
    std::vector<float> q_out(q_len, 0.0f);
    std::vector<int8_t> k_i8(k_len, 0);
    std::vector<float> k_s32(default_cfg.num_kv_heads, 0.0f);
    std::vector<uint16_t> k_s16(default_cfg.num_kv_heads, 0u);

    QsaTokenBuffers io{};
    io.q_in = q_in.data();
    io.k_in = k_in.data();
    io.q_norm_w = qw.data();
    io.k_norm_w = kw.data();
    io.q_out = q_out.data();
    io.k_int8_out = k_i8.data();
    io.k_scale_fp32_out = k_s32.data();
    io.k_scale_fp16_out = k_s16.data();

    if (fuser.execute(42u, io) != ExecutionPath::UnfusedFallback) {
        return fail("Default-OFF config did not route to UnfusedFallback");
    }
    return true;
}

bool test_accounting_10_qsa_layers() {
    QsaQkNormRopeQuantConfig cfg{};
    cfg.enabled = true;
    cfg.num_qsa_layers = 10u;
    cfg.num_q_heads = 32u;
    cfg.num_kv_heads = 8u;
    cfg.head_dim = 128u;
    cfg.emit_fp16_scale = true;

    const QsaFusionAccounting acc = QsaFusionAccounting::compute(cfg);
    if (acc.unfused_launches_per_token != 30u || acc.fused_launches_per_token != 10u ||
        acc.eliminated_launches_per_token != 20u) {
        return fail("Launch reduction accounting mismatch for 10 QSA layers (expected 30 -> 10)");
    }

    // Per layer eliminated intermediate bytes = (2*Hq + 4*Hk) * D * elem_bytes
    // Hq=32, Hk=8, D=128 => (64 + 32) * 128 = 12,288 elements/layer
    // FP32: 12,288 * 4 * 10 = 491,520 bytes/token
    // FP16: 12,288 * 2 * 10 = 245,760 bytes/token
    if (acc.eliminated_fp32_bytes_per_token != 491520u) {
        return fail("FP32 eliminated byte accounting mismatch");
    }
    if (acc.eliminated_fp16_bytes_per_token != 245760u) {
        return fail("FP16 eliminated byte accounting mismatch");
    }

    // Shared per-position RoPE sin/cos pairs:
    // Unfused: 10 * (32 + 8) * 64 = 25,600 pairs/token
    // Fused:   10 * 1 * 64        = 640 pairs/token (40x reduction)
    if (acc.unfused_sincos_pairs_per_token != 25600u || acc.fused_sincos_pairs_per_token != 640u ||
        acc.eliminated_sincos_pairs_per_token != 24960u) {
        return fail("RoPE sin/cos reduction accounting mismatch");
    }

    std::cout << "[INFO] 10-QSA-layer accounting (Hq=32, Hk=8, D=128): "
              << "launches " << acc.unfused_launches_per_token << " -> " << acc.fused_launches_per_token
              << " (-" << acc.eliminated_launches_per_token << "/tok), "
              << "FP32 global traffic -" << acc.eliminated_fp32_bytes_per_token << " B/tok, "
              << "FP16 global traffic -" << acc.eliminated_fp16_bytes_per_token << " B/tok, "
              << "RoPE sin/cos " << acc.unfused_sincos_pairs_per_token << " -> "
              << acc.fused_sincos_pairs_per_token << " pairs/tok\n";
    return true;
}

// Independent unfused-FP32 oracle: each product is rounded before its
// following addition/subtraction, even under -ffp-contract=fast.
bool check_strict_rope(std::span<const float> src, std::span<const float> weight,
                       std::span<const float> got, uint32_t heads,
                       const QsaQkNormRopeQuantConfig& cfg, uint64_t pos) {
    const uint32_t d = cfg.head_dim;
    for (uint32_t h = 0; h < heads; ++h) {
        const float* in = src.data() + size_t(h) * d;
        const float* out = got.data() + size_t(h) * d;
        std::array<float, 32> sum{};
        for (uint32_t i = 0; i < d; ++i) {
            const volatile float square = in[i] * in[i];
            sum[i % 32] += square;
        }
        for (uint32_t width = 16; width != 0; width /= 2) {
            for (uint32_t i = 0; i < width; ++i) sum[i] += sum[i + width];
        }
        const volatile float mean = sum[0] / float(d);
        const float inv_rms = 1.0f / std::sqrt(mean + cfg.rms_eps);
        for (uint32_t p = 0; p < d / 2; ++p) {
            const uint32_t a = cfg.rope_neox_half_split ? p : 2 * p;
            const uint32_t b = cfg.rope_neox_half_split ? p + d / 2 : 2 * p + 1;
            const float x = (in[a] * inv_rms) * weight[a];
            const float y = (in[b] * inv_rms) * weight[b];
            const double angle = double(pos) * (1.0 / std::pow(cfg.rope_theta, 2.0 * p / d));
            const float c = float(std::cos(angle)), s = float(std::sin(angle));
            const volatile float xc = x * c, xs = x * s, yc = y * c, ys = y * s;
            if (std::bit_cast<uint32_t>(out[a]) != std::bit_cast<uint32_t>(xc - ys) ||
                std::bit_cast<uint32_t>(out[b]) != std::bit_cast<uint32_t>(xs + yc)) {
                std::cerr << "[FAIL] strict unfused-FP32 oracle at dim=" << d << " pos=" << pos
                          << " head=" << h << " pair=" << p << "\n";
                return false;
            }
        }
    }
    return true;
}

bool test_parity_case(uint32_t head_dim,
                      uint32_t num_q_heads,
                      uint32_t num_kv_heads,
                      bool neox_half_split,
                      uint64_t position,
                      uint32_t seed) {
    QsaQkNormRopeQuantConfig cfg{};
    cfg.enabled = true;
    cfg.num_qsa_layers = 10u;
    cfg.num_q_heads = num_q_heads;
    cfg.num_kv_heads = num_kv_heads;
    cfg.head_dim = head_dim;
    cfg.rms_eps = 1e-6f;
    cfg.rope_theta = 1000000.0;
    cfg.rope_neox_half_split = neox_half_split;
    cfg.emit_fp16_scale = true;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist_act(-3.5f, 3.5f);
    std::uniform_real_distribution<float> dist_w(0.5f, 1.5f);

    const size_t q_len = static_cast<size_t>(num_q_heads) * head_dim;
    const size_t k_len = static_cast<size_t>(num_kv_heads) * head_dim;

    std::vector<float> q_in(q_len);
    std::vector<float> k_in(k_len);
    std::vector<float> q_w(head_dim);
    std::vector<float> k_w(head_dim);

    for (float& v : q_in) v = dist_act(rng);
    for (float& v : k_in) v = dist_act(rng);
    for (float& v : q_w) v = dist_w(rng);
    for (float& v : k_w) v = dist_w(rng);

    // Inject an all-zero K head on the last head when num_kv_heads >= 2 to test zero-scale edge case.
    if (num_kv_heads >= 2u && (position == 0u || position == 524288u)) {
        const size_t base = static_cast<size_t>(num_kv_heads - 1u) * head_dim;
        for (uint32_t i = 0u; i < head_dim; ++i) {
            k_in[base + i] = 0.0f;
        }
    }

    // Fused outputs
    std::vector<float> q_fused(q_len, 0.0f);
    std::vector<float> k_fp32_fused(k_len, 0.0f);
    std::vector<int8_t> k_i8_fused(k_len, 0);
    std::vector<float> k_s32_fused(num_kv_heads, 0.0f);
    std::vector<uint16_t> k_s16_fused(num_kv_heads, 0u);

    // Unfused 3-pass reference outputs
    std::vector<float> q_ref(q_len, 0.0f);
    std::vector<float> k_fp32_ref(k_len, 0.0f);
    std::vector<int8_t> k_i8_ref(k_len, 0);
    std::vector<float> k_s32_ref(num_kv_heads, 0.0f);
    std::vector<uint16_t> k_s16_ref(num_kv_heads, 0u);

    QsaTokenBuffers io_fused{
        q_in.data(), k_in.data(), q_w.data(), k_w.data(),
        q_fused.data(), k_i8_fused.data(), k_s32_fused.data(), k_s16_fused.data(), k_fp32_fused.data()
    };
    QsaTokenBuffers io_ref{
        q_in.data(), k_in.data(), q_w.data(), k_w.data(),
        q_ref.data(), k_i8_ref.data(), k_s32_ref.data(), k_s16_ref.data(), k_fp32_ref.data()
    };

    QsaQkNormRopeQuantFuser fuser(cfg);
    if (fuser.execute(position, io_fused) != ExecutionPath::FusedSinglePass) {
        return fail("Enabled config did not route to FusedSinglePass");
    }
    fuser.run_unfused_3pass_reference(position, io_ref);

    if (!check_strict_rope(q_in, q_w, q_fused, num_q_heads, cfg, position) ||
        !check_strict_rope(k_in, k_w, k_fp32_fused, num_kv_heads, cfg, position)) return false;

    // 1. Bit-exact FP32 Q parity
    for (size_t i = 0u; i < q_len; ++i) {
        if (std::bit_cast<uint32_t>(q_fused[i]) != std::bit_cast<uint32_t>(q_ref[i])) {
            std::cerr << "[FAIL] Q FP32 bit mismatch at dim=" << head_dim << " pos=" << position
                      << " idx=" << i << "\n";
            return false;
        }
    }

    // 2. Bit-exact FP32 K parity
    for (size_t i = 0u; i < k_len; ++i) {
        if (std::bit_cast<uint32_t>(k_fp32_fused[i]) != std::bit_cast<uint32_t>(k_fp32_ref[i])) {
            std::cerr << "[FAIL] K FP32 bit mismatch at dim=" << head_dim << " pos=" << position
                      << " idx=" << i << "\n";
            return false;
        }
    }

    // 3. Exact INT8 K parity
    for (size_t i = 0u; i < k_len; ++i) {
        if (k_i8_fused[i] != k_i8_ref[i]) {
            std::cerr << "[FAIL] K INT8 mismatch at dim=" << head_dim << " pos=" << position
                      << " idx=" << i << "\n";
            return false;
        }
    }

    // 4. Bit-exact FP32 & FP16 K scale parity + sanity check on FP16 roundtrip
    for (uint32_t h = 0u; h < num_kv_heads; ++h) {
        if (std::bit_cast<uint32_t>(k_s32_fused[h]) != std::bit_cast<uint32_t>(k_s32_ref[h])) {
            return fail("K FP32 scale bit mismatch");
        }
        if (k_s16_fused[h] != k_s16_ref[h]) {
            return fail("K FP16 scale bit mismatch");
        }
        const float decoded_s16 = fp16_bits_to_float(k_s16_fused[h]);
        if (k_s32_fused[h] > 0.0f) {
            const float rel_err = std::fabs(decoded_s16 - k_s32_fused[h]) / k_s32_fused[h];
            if (rel_err > 1e-3f) {
                return fail("FP16 scale roundtrip error exceeded binary16 tolerance");
            }
        } else if (decoded_s16 != 0.0f) {
            return fail("Zero scale did not roundtrip to 0.0f in FP16");
        }
    }

    return true;
}

} // namespace

int main() {
    if (!test_default_off_and_alignment()) {
        return 1;
    }
    if (!test_accounting_10_qsa_layers()) {
        return 1;
    }

    const std::array<uint32_t, 4> head_dims = {64u, 96u, 128u, 256u};
    const std::array<uint64_t, 10> positions = {
        0u, 1u, 31u, 127u, 1024u, 4096u, 65535u, 131072u, 262144u, 524288u
    };

    uint32_t cases_passed = 0u;
    uint32_t seed = 20261216u;
    for (uint32_t d : head_dims) {
        for (bool neox : {true, false}) {
            for (uint64_t pos : positions) {
                if (!test_parity_case(d, 16u, 4u, neox, pos, seed++)) {
                    return 1;
                }
                ++cases_passed;
            }
        }
    }

    // Full QSA decode shape check (Hq=32, Hk=8, D=128) at boundary positions 0 and 524,288.
    for (uint64_t pos : {uint64_t{0u}, uint64_t{524288u}}) {
        if (!test_parity_case(128u, 32u, 8u, true, pos, seed++)) {
            return 1;
        }
        ++cases_passed;
    }

    std::cout << "[PASS] r21_qsa_qknorm_rope_quant_fuse_test: " << cases_passed
              << " parity cases bit-exact (FP32 Q/K 0-ULP, INT8 K exact, FP16/FP32 scales bit-exact, "
              << "positions 0..524288, head_dims {64,96,128,256})\n";
    return 0;
}
