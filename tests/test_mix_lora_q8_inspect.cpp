// Standalone C++17 unit tests for Phase-2 mix_gguf_lora.hpp features:
//   1. GGML_TYPE_Q8_0 LoRA tensor loading and FP16 conversion accuracy
//   2. Per-tensor .alpha overrides vs global adapter.lora.alpha precedence
//   3. GgufLoraHost::inspect_file() target counts, fused attn_qkv_gate detection,
//      mixed dtypes (F16, Q8_0, F32, BF16), rank bounds, and VRAM estimation
//   4. GgufLoraHost::inspect_file() error handling (nonexistent, truncated, bad magic, etc.)

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "mix_gguf_lora.hpp"

namespace {

struct SynthKv {
    std::string key;
    uint32_t vtype;  // 4=U32, 5=I32, 6=F32, 12=F64
    double num_val;
};

struct SynthTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ttype;  // 0=F32, 1=F16, 8=Q8_0, 30=BF16
    std::vector<uint8_t> raw;
};

void write_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_i32(std::ofstream& f, int32_t v)  { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_f32(std::ofstream& f, float v)    { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_f64(std::ofstream& f, double v)   { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_str(std::ofstream& f, const std::string& s) {
    write_u64(f, s.size());
    if (!s.empty()) f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void write_synth_gguf(const std::string& path,
                      const std::vector<SynthKv>& kvs,
                      const std::vector<SynthTensor>& tensors) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    assert(f.good());
    f.write("GGUF", 4);
    write_u32(f, 3);
    write_u64(f, tensors.size());
    write_u64(f, 1 + kvs.size());

    // KV 0: general.alignment = 32
    write_str(f, "general.alignment");
    write_u32(f, 4);
    write_u32(f, 32);

    for (const auto& kv : kvs) {
        write_str(f, kv.key);
        write_u32(f, kv.vtype);
        if (kv.vtype == 4) {
            write_u32(f, static_cast<uint32_t>(kv.num_val));
        } else if (kv.vtype == 5) {
            write_i32(f, static_cast<int32_t>(kv.num_val));
        } else if (kv.vtype == 6) {
            write_f32(f, static_cast<float>(kv.num_val));
        } else if (kv.vtype == 12) {
            write_f64(f, kv.num_val);
        } else {
            assert(false && "unsupported KV type in test helper");
        }
    }

    uint64_t offset = 0;
    std::vector<uint64_t> offsets;
    offsets.reserve(tensors.size());
    for (const auto& t : tensors) {
        offsets.push_back(offset);
        write_str(f, t.name);
        write_u32(f, static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) write_u64(f, d);
        write_u32(f, t.ttype);
        write_u64(f, offset);
        offset = ((offset + t.raw.size() + 31) / 32) * 32;
    }

    uint64_t cur = static_cast<uint64_t>(f.tellp());
    uint64_t pad = (((cur + 31) / 32) * 32) - cur;
    for (uint64_t i = 0; i < pad; ++i) f.put('\0');

    uint64_t written = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        while (written < offsets[i]) { f.put('\0'); ++written; }
        if (!tensors[i].raw.empty()) {
            f.write(reinterpret_cast<const char*>(tensors[i].raw.data()),
                    static_cast<std::streamsize>(tensors[i].raw.size()));
            written += tensors[i].raw.size();
        }
    }
    f.flush();
    assert(f.good());
}

uint16_t bf16_bits_from_f32(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(float));
    return static_cast<uint16_t>(bits >> 16);
}

std::vector<uint8_t> pack_f32(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 4);
    if (!vals.empty()) std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

std::vector<uint8_t> pack_f16(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 2);
    for (size_t i = 0; i < vals.size(); ++i) {
        uint16_t h = strata::kernels::lm_head_lora::f16_bits_from_f32(vals[i]);
        std::memcpy(out.data() + i * 2, &h, 2);
    }
    return out;
}

std::vector<uint8_t> pack_bf16(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 2);
    for (size_t i = 0; i < vals.size(); ++i) {
        uint16_t h = bf16_bits_from_f32(vals[i]);
        std::memcpy(out.data() + i * 2, &h, 2);
    }
    return out;
}

// Pack FP32 values into GGML_TYPE_Q8_0 (32-element blocks: uint16_t d_f16 + int8_t qs[32], 34 bytes/block).
std::vector<uint8_t> pack_q8_0(const std::vector<float>& vals,
                               std::vector<uint16_t>* expected_f16 = nullptr) {
    assert((vals.size() % 32) == 0);
    const size_t n_blocks = vals.size() / 32;
    std::vector<uint8_t> out(n_blocks * 34, 0);
    if (expected_f16) expected_f16->resize(vals.size());

    for (size_t b = 0; b < n_blocks; ++b) {
        float amax = 0.0f;
        for (size_t k = 0; k < 32; ++k) {
            amax = std::max(amax, std::fabs(vals[b * 32 + k]));
        }
        const float d_ideal = amax / 127.0f;
        const uint16_t d_f16 = strata::kernels::lm_head_lora::f16_bits_from_f32(d_ideal);
        const float d_rec = strata::kernels::lm_head_lora::f32_from_f16_bits(d_f16);

        uint8_t* blk = out.data() + b * 34;
        std::memcpy(blk, &d_f16, sizeof(uint16_t));
        int8_t* qs = reinterpret_cast<int8_t*>(blk + 2);

        for (size_t k = 0; k < 32; ++k) {
            int q = 0;
            if (d_rec > 0.0f) {
                float scaled = vals[b * 32 + k] / d_rec;
                long rq = std::lround(scaled);
                if (rq > 127L) rq = 127L;
                if (rq < -127L) rq = -127L;
                q = static_cast<int>(rq);
            }
            qs[k] = static_cast<int8_t>(q);
            if (expected_f16) {
                (*expected_f16)[b * 32 + k] =
                    strata::kernels::lm_head_lora::f16_bits_from_f32(d_rec * static_cast<float>(qs[k]));
            }
        }
    }
    return out;
}

// ============================================================================
// Test 1: GGML_TYPE_Q8_0 LoRA tensor loading and FP16 conversion accuracy
// ============================================================================
void test_q8_0_loading_and_accuracy(const std::string& dir) {
    using strata::kernels::lm_head_lora::f32_from_f16_bits;
    using strata::mix::GgufLoraHost;

    constexpr int K = 64;
    constexpr int R = 4;
    constexpr int N = 32;
    // A: 64 * 4 = 256 elements (8 Q8_0 blocks)
    // B: 4 * 32 = 128 elements (4 Q8_0 blocks)
    std::vector<float> a_ref(static_cast<size_t>(K) * R, 0.0f);
    std::vector<float> b_ref(static_cast<size_t>(R) * N, 0.0f);

    // Block 0 of A: positive and negative ramp values
    for (int k = 0; k < 32; ++k) {
        a_ref[static_cast<size_t>(k)] = (static_cast<float>(k) - 16.0f) * 0.125f;
    }
    // Block 1 of A: exact all-zeros block (tests d_f16 == 0)
    for (int k = 0; k < 32; ++k) {
        a_ref[static_cast<size_t>(32 + k)] = 0.0f;
    }
    // Blocks 2..7 of A: varied scales, alternating signs, and interspersed zeros
    for (int blk = 2; blk < 8; ++blk) {
        const float blk_scale = 0.05f * static_cast<float>(blk);
        for (int k = 0; k < 32; ++k) {
            if ((k % 7) == 0) {
                a_ref[static_cast<size_t>(blk * 32 + k)] = 0.0f;
            } else {
                const float sign = ((k + blk) % 2 == 0) ? 1.0f : -1.0f;
                a_ref[static_cast<size_t>(blk * 32 + k)] = sign * blk_scale * static_cast<float>((k % 15) + 1);
            }
        }
    }

    // Blocks 0..3 of B: negative-dominant, positive-dominant, mixed, and near-zero
    for (int blk = 0; blk < 4; ++blk) {
        for (int k = 0; k < 32; ++k) {
            const size_t idx = static_cast<size_t>(blk * 32 + k);
            if (blk == 0) {
                b_ref[idx] = -0.02f * static_cast<float>(k);
            } else if (blk == 1) {
                b_ref[idx] = 0.03f * static_cast<float>(k);
            } else if (blk == 2) {
                b_ref[idx] = (k == 15 || k == 31) ? 0.0f : ((k % 2 == 0 ? 1.0f : -1.0f) * (0.1f + 0.01f * static_cast<float>(k)));
            } else {
                b_ref[idx] = 0.0f;
            }
        }
    }

    std::vector<uint16_t> a_expected_f16;
    std::vector<uint16_t> b_expected_f16;
    std::vector<uint8_t> a_q8 = pack_q8_0(a_ref, &a_expected_f16);
    std::vector<uint8_t> b_q8 = pack_q8_0(b_ref, &b_expected_f16);

    const std::string path = dir + "/q8_0_accuracy.gguf";
    write_synth_gguf(
        path,
        {{"adapter.lora.alpha", 6, 8.0}},
        {
            {"blk.0.attn_q.weight.lora_a", {K, R}, 8, a_q8},
            {"blk.0.attn_q.weight.lora_b", {R, N}, 8, b_q8},
        });

    // 1a. Native Q8_0 retention (default preserve_q8_0=true): verifies raw Q8_0 storage,
    //     exact byte sizing (elems/32)*34, ~47% VRAM savings, and dequant_q8_0_to_f16 parity.
    {
        GgufLoraHost host_q8;
        std::string err_q8;
        assert(host_q8.load_from_file(path, 40, err_q8, 1.0f, true) && err_q8.empty());
        assert(host_q8.loaded_pair_count == 1);

        const auto& pair_q8 = host_q8.layers[0].attn_q;
        assert(pair_q8.valid());
        assert(pair_q8.is_active());
        assert(pair_q8.is_q8_0);
        assert(pair_q8.k_in == K && pair_q8.rank == R && pair_q8.n_out == N);
        assert(pair_q8.a_f16.empty() && pair_q8.b_f16.empty());
        assert(pair_q8.a_q8.size() == (a_ref.size() / size_t{32}) * size_t{34});
        assert(pair_q8.b_q8.size() == (b_ref.size() / size_t{32}) * size_t{34});
        assert(pair_q8.a_q8 == a_q8);
        assert(pair_q8.b_q8 == b_q8);

        // Verify ~47% VRAM savings vs FP16 (34 bytes vs 64 bytes per 32-element block => 46.875%)
        const size_t q8_bytes = pair_q8.a_q8.size() + pair_q8.b_q8.size();
        const size_t fp16_bytes = (a_ref.size() + b_ref.size()) * sizeof(uint16_t);
        const double savings = 1.0 - (static_cast<double>(q8_bytes) / static_cast<double>(fp16_bytes));
        assert(std::fabs(savings - (30.0 / 64.0)) < 1e-9);

        // Verify both GgufLoraPairHost::dequant_q8_0_to_f16 and GgufLoraHost::dequant_q8_0_to_f16
        std::vector<uint16_t> deq_a;
        std::vector<uint16_t> deq_b;
        strata::mix::GgufLoraPairHost::dequant_q8_0_to_f16(pair_q8.a_q8, a_ref.size(), deq_a);
        GgufLoraHost::dequant_q8_0_to_f16(pair_q8.b_q8, b_ref.size(), deq_b);
        assert(deq_a == a_expected_f16);
        assert(deq_b == b_expected_f16);

        // Edge cases of dequant_q8_0_to_f16: zero elements and short buffer zero-fill
        std::vector<uint16_t> empty_out;
        strata::mix::GgufLoraPairHost::dequant_q8_0_to_f16(pair_q8.a_q8, 0, empty_out);
        assert(empty_out.empty());
        std::vector<uint16_t> padded_out;
        std::vector<uint8_t> one_blk(pair_q8.a_q8.begin(), pair_q8.a_q8.begin() + 34);
        strata::mix::GgufLoraPairHost::dequant_q8_0_to_f16(one_blk, 64, padded_out);
        assert(padded_out.size() == 64);
        for (size_t i = 0; i < 32; ++i) assert(padded_out[i] == a_expected_f16[i]);
        for (size_t i = 32; i < 64; ++i) assert(padded_out[i] == uint16_t{0});

        // Default 5th argument must also preserve Q8_0
        GgufLoraHost host_def;
        assert(host_def.load_from_file(path, 40, err_q8, 1.0f) && err_q8.empty());
        assert(host_def.layers[0].attn_q.is_q8_0);
        assert(host_def.layers[0].attn_q.a_q8 == a_q8);
        assert(host_def.layers[0].attn_q.b_q8 == b_q8);
    }

    // 1b. FP16 fallback (preserve_q8_0=false): dequantizes into a_f16/b_f16 and clears a_q8/b_q8
    GgufLoraHost host;
    std::string err;
    assert(host.load_from_file(path, 40, err, 1.0f, false) && err.empty());
    assert(host.loaded_pair_count == 1);

    const auto& pair = host.layers[0].attn_q;
    assert(pair.valid());
    assert(!pair.is_q8_0);
    assert(pair.a_q8.empty() && pair.b_q8.empty());
    assert(pair.k_in == K && pair.rank == R && pair.n_out == N);
    assert(pair.a_f16.size() == a_ref.size());
    assert(pair.b_f16.size() == b_ref.size());

    // Exact bit-for-bit match with reference Q8_0 -> FP16 dequantization
    assert(pair.a_f16 == a_expected_f16);
    assert(pair.b_f16 == b_expected_f16);

    // Check numerical accuracy against original FP32 reference values
    float max_a_err = 0.0f;
    for (size_t i = 0; i < a_ref.size(); ++i) {
        const float got = f32_from_f16_bits(pair.a_f16[i]);
        if (a_ref[i] == 0.0f) {
            assert(got == 0.0f);
        } else {
            const float abs_err = std::fabs(got - a_ref[i]);
            max_a_err = std::max(max_a_err, abs_err);
            // Block max is at most ~5.25 -> Q8_0 step <= 5.25/127 ~= 0.0413, half-step <= 0.022
            assert(abs_err <= 0.025f);
        }
    }

    float max_b_err = 0.0f;
    for (size_t i = 0; i < b_ref.size(); ++i) {
        const float got = f32_from_f16_bits(pair.b_f16[i]);
        if (b_ref[i] == 0.0f) {
            assert(got == 0.0f);
        } else {
            const float abs_err = std::fabs(got - b_ref[i]);
            max_b_err = std::max(max_b_err, abs_err);
            assert(abs_err <= 0.01f);
        }
    }

    // Error check: Q8_0 element count not divisible by 32 must fail gracefully
    {
        const std::string bad_q8_len = dir + "/q8_0_bad_len.gguf";
        write_synth_gguf(
            bad_q8_len,
            {{"adapter.lora.alpha", 6, 8.0}},
            {
                {"blk.0.attn_q.weight.lora_a", {10, 3}, 8, std::vector<uint8_t>(34, 0)},  // 30 elems (% 32 != 0)
                {"blk.0.attn_q.weight.lora_b", {3, 10}, 8, std::vector<uint8_t>(34, 0)},
            });
        GgufLoraHost bad_host;
        std::string bad_err;
        assert(!bad_host.load_from_file(bad_q8_len, 40, bad_err, 1.0f));
        assert(!bad_err.empty());
    }

    // Error check: Truncated Q8_0 payload must fail gracefully
    {
        const std::string trunc_q8 = dir + "/q8_0_trunc.gguf";
        std::vector<uint8_t> short_raw(10, 0);  // needs 34 bytes for 1 block of 32 elements
        write_synth_gguf(
            trunc_q8,
            {{"adapter.lora.alpha", 6, 8.0}},
            {
                {"blk.0.attn_q.weight.lora_a", {16, 2}, 8, short_raw},
            });
        GgufLoraHost bad_host;
        std::string bad_err;
        assert(!bad_host.load_from_file(trunc_q8, 40, bad_err, 1.0f));
        assert(!bad_err.empty());
    }

    // Mixed Q8_0 + F16 pair under preserve_q8_0=true must normalize to FP16
    {
        const std::string mixed_path = dir + "/q8_0_mixed_pair.gguf";
        write_synth_gguf(
            mixed_path,
            {{"adapter.lora.alpha", 6, 8.0}},
            {
                {"blk.0.attn_q.weight.lora_a", {K, R}, 8, a_q8},
                {"blk.0.attn_q.weight.lora_b", {R, N}, 1, pack_f16(b_ref)},
                {"blk.0.attn_k.weight.lora_a", {K, R}, 1, pack_f16(a_ref)},
                {"blk.0.attn_k.weight.lora_b", {R, N}, 8, b_q8},
            });
        GgufLoraHost mixed_host;
        std::string mixed_err;
        assert(mixed_host.load_from_file(mixed_path, 40, mixed_err, 1.0f, true) && mixed_err.empty());
        assert(mixed_host.layers[0].attn_q.valid() && !mixed_host.layers[0].attn_q.is_q8_0);
        assert(mixed_host.layers[0].attn_q.a_q8.empty() && mixed_host.layers[0].attn_q.b_q8.empty());
        assert(mixed_host.layers[0].attn_q.a_f16 == a_expected_f16);
        assert(mixed_host.layers[0].attn_k.valid() && !mixed_host.layers[0].attn_k.is_q8_0);
        assert(mixed_host.layers[0].attn_k.a_q8.empty() && mixed_host.layers[0].attn_k.b_q8.empty());
        assert(mixed_host.layers[0].attn_k.b_f16 == b_expected_f16);
    }

    // Fused blk.0.attn_qkv_gate Q8_0 split preserves native Q8_0 in gdn_qkv and gdn_z
    {
        constexpr int kFusedR = 4;
        constexpr int kFusedK = 32;
        constexpr int kFusedOut = GgufLoraHost::kQwen4GdnQkvGateRows;  // 12288
        std::vector<float> fa(static_cast<size_t>(kFusedK) * kFusedR, 0.25f);
        std::vector<float> fb(static_cast<size_t>(kFusedOut) * kFusedR, -0.125f);
        fb[0] = 1.0f;
        fb[static_cast<size_t>(GgufLoraHost::kQwen4GdnQkvRows) * kFusedR] = 0.5f;

        const std::string fused_q8_path = dir + "/q8_0_fused_qkv_gate.gguf";
        write_synth_gguf(
            fused_q8_path,
            {{"adapter.lora.alpha", 6, 8.0}},
            {
                {"blk.0.attn_qkv_gate.weight.lora_a", {kFusedK, kFusedR}, 8, pack_q8_0(fa)},
                {"blk.0.attn_qkv_gate.weight.lora_b", {kFusedR, static_cast<uint64_t>(kFusedOut)}, 8, pack_q8_0(fb)},
            });
        GgufLoraHost fq8, ff16;
        std::string ferr;
        assert(fq8.load_from_file(fused_q8_path, 40, ferr, 1.0f, true) && ferr.empty());
        assert(ff16.load_from_file(fused_q8_path, 40, ferr, 1.0f, false) && ferr.empty());
        assert(fq8.split_fused_count == 1);
        assert(fq8.layers[0].gdn_qkv.is_q8_0 && fq8.layers[0].gdn_z.is_q8_0);
        assert(fq8.layers[0].gdn_qkv.a_f16.empty() && fq8.layers[0].gdn_z.a_f16.empty());
        const size_t qkv_elems = static_cast<size_t>(GgufLoraHost::kQwen4GdnQkvRows) * kFusedR;
        const size_t z_elems = static_cast<size_t>(GgufLoraHost::kQwen4GdnZRows) * kFusedR;
        assert(fq8.layers[0].gdn_qkv.b_q8.size() == (qkv_elems / size_t{32}) * size_t{34});
        assert(fq8.layers[0].gdn_z.b_q8.size() == (z_elems / size_t{32}) * size_t{34});

        std::vector<uint16_t> deq_qkv_b, deq_z_b;
        strata::mix::GgufLoraPairHost::dequant_q8_0_to_f16(fq8.layers[0].gdn_qkv.b_q8, qkv_elems, deq_qkv_b);
        strata::mix::GgufLoraPairHost::dequant_q8_0_to_f16(fq8.layers[0].gdn_z.b_q8, z_elems, deq_z_b);
        assert(deq_qkv_b == ff16.layers[0].gdn_qkv.b_f16);
        assert(deq_z_b == ff16.layers[0].gdn_z.b_f16);
    }

    // Error check under preserve_q8_0=false as well
    {
        const std::string bad_q8_len = dir + "/q8_0_bad_len.gguf";
        GgufLoraHost bad_host;
        std::string bad_err;
        assert(!bad_host.load_from_file(bad_q8_len, 40, bad_err, 1.0f, false));
        assert(!bad_err.empty());
    }

    std::printf("[PASS] test_q8_0_loading_and_accuracy (max_a_err=%.5f, max_b_err=%.5f)\n",
                static_cast<double>(max_a_err), static_cast<double>(max_b_err));
}

// ============================================================================
// Test 2: Per-tensor .alpha override vs global adapter.lora.alpha precedence
// ============================================================================
void test_per_tensor_alpha_overrides(const std::string& dir) {
    using strata::mix::GgufLoraHost;

    constexpr float kGlobalAlpha = 16.0f;
    constexpr float kUserScale = 0.75f;
    constexpr int kFusedRows = GgufLoraHost::kQwen4GdnQkvGateRows;  // 12288

    const std::string path = dir + "/per_tensor_alpha.gguf";
    write_synth_gguf(
        path,
        {
            {"adapter.lora.alpha", 6, kGlobalAlpha},            // global F32 = 16.0
            // Exact-name priority and repeated metadata use the same semantics
            // with transparent hash (C++20+) and ordered lookup (C++17).
            {"blk.0.attn_q.weight.alpha", 6, 20.0},
            {"blk.0.attn_q.weight.alpha", 6, 32.0},             // last identical key wins
            {"blk.0.attn_q.alpha", 6, 2.0},                     // lower priority
            {"adapter.lora.alpha.blk.0.attn_q.weight", 6, 4.0}, // lower priority
            {"adapter.lora.alpha.blk.0.attn_q", 6, 8.0},        // lower priority
            {"adapter.lora.alpha.attn_q", 6, 12.0},             // suffix fallback
            {"adapter.lora.alpha.attn_v", 12, 6.0},             // suffix-only F64 override
            {"adapter.lora.alpha.attn_out", 6, 2.0},            // unknown suffix, no false match
            {"output.weight.alpha", 4, 48.0},                   // per-tensor U32 override = 48.0
            {"blk.2.attn_qkv.weight.alpha", 6, 24.0},           // split GDN QKV override = 24.0 (gdn_z uses global 16.0)
        },
        {
            // blk.0.attn_q (override alpha=32, rank=8 -> eff = (32/8)*0.75 = 3.0)
            {"blk.0.attn_q.weight.lora_a", {16, 8}, 1, pack_f16(std::vector<float>(16 * 8, 0.1f))},
            {"blk.0.attn_q.weight.lora_b", {8, 16}, 1, pack_f16(std::vector<float>(8 * 16, 0.1f))},

            // blk.0.attn_k (no override -> global alpha=16, rank=8 -> eff = (16/8)*0.75 = 1.5)
            {"blk.0.attn_k.weight.lora_a", {16, 8}, 1, pack_f16(std::vector<float>(16 * 8, 0.1f))},
            {"blk.0.attn_k.weight.lora_b", {8, 16}, 1, pack_f16(std::vector<float>(8 * 16, 0.1f))},

            // blk.1.attn_v (override alpha=6, rank=4 -> eff = (6/4)*0.75 = 1.125)
            {"blk.1.attn_v.weight.lora_a", {16, 4}, 1, pack_f16(std::vector<float>(16 * 4, 0.1f))},
            {"blk.1.attn_v.weight.lora_b", {4, 16}, 1, pack_f16(std::vector<float>(4 * 16, 0.1f))},

            // output.weight (override alpha=48, rank=16 -> eff = (48/16)*0.75 = 2.25)
            {"output.weight.lora_a", {16, 16}, 1, pack_f16(std::vector<float>(16 * 16, 0.1f))},
            {"output.weight.lora_b", {16, 16}, 1, pack_f16(std::vector<float>(16 * 16, 0.1f))},

            // blk.2.attn_qkv_gate (fused rank=8 -> gdn_qkv override 24 => eff=2.25; gdn_z global 16 => eff=1.5)
            {"blk.2.attn_qkv_gate.weight.lora_a", {16, 8}, 1, pack_f16(std::vector<float>(16 * 8, 0.1f))},
            {"blk.2.attn_qkv_gate.weight.lora_b", {8, static_cast<uint64_t>(kFusedRows)}, 1,
             pack_f16(std::vector<float>(static_cast<size_t>(8) * kFusedRows, 0.05f))},
        });

    GgufLoraHost host;
    std::string err;
    assert(host.load_from_file(path, 40, err, kUserScale) && err.empty());
    assert(std::fabs(host.alpha_default - kGlobalAlpha) < 1e-6f);
    assert(host.loaded_pair_count == 6);
    assert(host.split_fused_count == 1);

    // 1. Overridden blk.0.attn_q
    const auto& q0 = host.layers[0].attn_q;
    assert(q0.valid());
    assert(std::fabs(q0.alpha - 32.0f) < 1e-6f);
    assert(std::fabs(q0.eff_scale - ((32.0f / 8.0f) * kUserScale)) < 1e-6f);

    // 2. Non-overridden blk.0.attn_k uses global adapter.lora.alpha
    const auto& k0 = host.layers[0].attn_k;
    assert(k0.valid());
    assert(std::fabs(k0.alpha - kGlobalAlpha) < 1e-6f);
    assert(std::fabs(k0.eff_scale - ((kGlobalAlpha / 8.0f) * kUserScale)) < 1e-6f);

    // 3. Overridden blk.1.attn_v (F64 override)
    const auto& v1 = host.layers[1].attn_v;
    assert(v1.valid());
    assert(std::fabs(v1.alpha - 6.0f) < 1e-6f);
    assert(std::fabs(v1.eff_scale - ((6.0f / 4.0f) * kUserScale)) < 1e-6f);

    // 4. Overridden output.weight (U32 override)
    const auto& lm = host.lm_head;
    assert(lm.valid());
    assert(std::fabs(lm.alpha - 48.0f) < 1e-6f);
    assert(std::fabs(lm.eff_scale - ((48.0f / 16.0f) * kUserScale)) < 1e-6f);

    // 5. Split fused attn_qkv_gate: qkv overridden to 24.0, z falls back to global 16.0
    const auto& gdn_qkv2 = host.layers[2].gdn_qkv;
    const auto& gdn_z2 = host.layers[2].gdn_z;
    assert(gdn_qkv2.valid() && gdn_z2.valid());
    assert(std::fabs(gdn_qkv2.alpha - 24.0f) < 1e-6f);
    assert(std::fabs(gdn_qkv2.eff_scale - ((24.0f / 8.0f) * kUserScale)) < 1e-6f);
    assert(std::fabs(gdn_z2.alpha - kGlobalAlpha) < 1e-6f);
    assert(std::fabs(gdn_z2.eff_scale - ((kGlobalAlpha / 8.0f) * kUserScale)) < 1e-6f);

    // 6. Non-finite per-tensor alpha override must fail
    {
        const std::string bad_override = dir + "/bad_override_alpha.gguf";
        write_synth_gguf(
            bad_override,
            {
                {"adapter.lora.alpha", 6, 16.0},
                {"blk.0.attn_q.weight.alpha", 6, std::numeric_limits<double>::quiet_NaN()},
            },
            {
                {"blk.0.attn_q.weight.lora_a", {16, 8}, 1, pack_f16(std::vector<float>(16 * 8, 0.1f))},
                {"blk.0.attn_q.weight.lora_b", {8, 16}, 1, pack_f16(std::vector<float>(8 * 16, 0.1f))},
            });
        GgufLoraHost bad_host;
        std::string bad_err;
        assert(!bad_host.load_from_file(bad_override, 40, bad_err, 1.0f));
        assert(!bad_err.empty());
    }

    std::printf("[PASS] test_per_tensor_alpha_overrides\n");
}

// ============================================================================
// Test 3: GgufLoraHost::inspect_file() full target/dtype/rank/VRAM verification
// ============================================================================
void test_inspect_file_comprehensive(const std::string& dir) {
    using strata::mix::GgufLoraHost;
    using strata::mix::GgufLoraInspectReport;

    constexpr int kFusedRows = GgufLoraHost::kQwen4GdnQkvGateRows;  // 12288

    auto add_pair_2d = [](std::vector<SynthTensor>& out,
                          const std::string& base,
                          uint64_t k_in, uint64_t rank, uint64_t n_out,
                          uint32_t ttype,
                          uint64_t& expected_vram) {
        std::vector<float> a_vals(static_cast<size_t>(k_in * rank), 0.05f);
        std::vector<float> b_vals(static_cast<size_t>(rank * n_out), -0.05f);
        auto pack = [&](const std::vector<float>& v) -> std::vector<uint8_t> {
            if (ttype == 0) return pack_f32(v);
            if (ttype == 1) return pack_f16(v);
            if (ttype == 8) return pack_q8_0(v);
            if (ttype == 30) return pack_bf16(v);
            assert(false);
            return {};
        };
        out.push_back({base + ".lora_a", {k_in, rank}, ttype, pack(a_vals)});
        out.push_back({base + ".lora_b", {rank, n_out}, ttype, pack(b_vals)});
        expected_vram += (k_in * rank + n_out * rank) * 2ULL;
    };

    std::vector<SynthTensor> tensors;
    uint64_t expected_vram = 0;

    // QSA targets (layer 3): mixed F16, Q8_0, F32, ranks 4 and 8
    add_pair_2d(tensors, "blk.3.attn_q.weight",      64,  8, 128, 1, expected_vram);  // F16, r=8
    add_pair_2d(tensors, "blk.3.attn_k.weight",      64,  4,  32, 8, expected_vram);  // Q8_0, r=4 (min rank)
    add_pair_2d(tensors, "blk.3.attn_v.weight",      64,  4,  32, 0, expected_vram);  // F32, r=4
    add_pair_2d(tensors, "blk.3.attn_output.weight", 128, 8,  64, 1, expected_vram);  // F16, r=8

    // GDN unfused targets (layer 0): Q8_0, F16, BF16, rank 16
    add_pair_2d(tensors, "blk.0.attn_qkv.weight",    64, 16, 128,  8, expected_vram); // Q8_0, r=16
    add_pair_2d(tensors, "blk.0.attn_gate.weight",   64, 16,  64,  1, expected_vram); // F16, r=16
    add_pair_2d(tensors, "blk.0.ssm_out.weight",     64, 16,  64, 30, expected_vram); // BF16, r=16

    // GDN fused attn_qkv_gate target (layer 1): F16, rank 16, n_out=12288 -> splits into gdn_qkv + gdn_z
    add_pair_2d(tensors, "blk.1.attn_qkv_gate.weight", 32, 16, static_cast<uint64_t>(kFusedRows), 1, expected_vram);

    // Shared expert targets (layer 2): F16, F32, Q8_0, rank 8
    add_pair_2d(tensors, "blk.2.ffn_gate_shexp.weight", 64, 8, 32, 1, expected_vram); // F16, r=8
    add_pair_2d(tensors, "blk.2.ffn_up_shexp.weight",   64, 8, 32, 0, expected_vram); // F32, r=8
    add_pair_2d(tensors, "blk.2.ffn_down_shexp.weight", 32, 8, 64, 8, expected_vram); // Q8_0, r=8

    // MoE 3D target (layer 4): F16, k_in=32, rank=32 (max rank), n_out=64, n_exp=4
    {
        constexpr uint64_t k_in = 32, rank = 32, n_out = 64, n_exp = 4;
        tensors.push_back({"blk.4.ffn_down_exps.weight.lora_a",
                           {k_in, rank, n_exp},
                           1,
                           pack_f16(std::vector<float>(static_cast<size_t>(k_in * rank * n_exp), 0.02f))});
        tensors.push_back({"blk.4.ffn_down_exps.weight.lora_b",
                           {rank, n_out, n_exp},
                           1,
                           pack_f16(std::vector<float>(static_cast<size_t>(rank * n_out * n_exp), -0.02f))});
        expected_vram += (k_in * rank * n_exp + n_out * rank * n_exp) * 2ULL;
    }

    // LM-head target: F32, rank 16
    add_pair_2d(tensors, "output.weight", 64, 16, 128, 0, expected_vram);

    // Skipped tensors (3 total): unknown projection, out-of-range layer 40, non-LoRA tensor name
    tensors.push_back({"blk.0.unknown_proj.weight.lora_a", {16, 4}, 1, pack_f16(std::vector<float>(64, 0.0f))});
    tensors.push_back({"blk.40.attn_q.weight.lora_a",      {16, 4}, 1, pack_f16(std::vector<float>(64, 0.0f))});
    tensors.push_back({"blk.0.attn_q.weight",              {16, 4}, 1, pack_f16(std::vector<float>(64, 0.0f))});

    const std::string path = dir + "/inspect_full.gguf";
    write_synth_gguf(path, {{"adapter.lora.alpha", 6, 32.0}}, tensors);

    GgufLoraInspectReport report;
    std::string err;
    assert(GgufLoraHost::inspect_file(path, 40, report, err) && err.empty());

    assert(std::fabs(report.alpha_default - 32.0f) < 1e-6f);
    assert(report.total_tensors == static_cast<int>(tensors.size()));
    assert(report.skipped_tensors == 3);
    assert(report.split_qkv_gate_pairs == 1);

    // Per-target counts
    assert(report.lm_head == 1);
    assert(report.attn_q == 1);
    assert(report.attn_k == 1);
    assert(report.attn_v == 1);
    assert(report.gdn_qkv == 2);   // 1 unfused + 1 split from attn_qkv_gate
    assert(report.gdn_z == 2);     // 1 unfused + 1 split from attn_qkv_gate
    assert(report.attn_out == 2);  // 1 attn_output + 1 ssm_out
    assert(report.sh_gate == 1);
    assert(report.sh_up == 1);
    assert(report.sh_down == 1);
    assert(report.moe_gate == 0);
    assert(report.moe_up == 0);
    assert(report.moe_down == 1);

    const int sum_targets = report.lm_head + report.attn_q + report.attn_k + report.attn_v +
                            report.gdn_qkv + report.gdn_z + report.attn_out +
                            report.sh_gate + report.sh_up + report.sh_down + report.moe_down;
    assert(sum_targets == 14);
    assert(report.matched_pairs == 14);
    assert(report.max_rank == 32);
    assert(report.estimated_vram_bytes == expected_vram);

    // Cross-check with actual load_from_file() on the same multi-dtype file (F16, Q8_0, F32, BF16)
    GgufLoraHost host;
    assert(host.load_from_file(path, 40, err, 1.0f) && err.empty());
    assert(host.loaded_pair_count == report.matched_pairs);
    assert(host.split_fused_count == report.split_qkv_gate_pairs);
    assert(static_cast<int>(host.skipped_tensors.size()) == report.skipped_tensors);

    // Verify rank min/max across loaded pairs (min=4, max=32)
    int min_rank = std::numeric_limits<int>::max();
    int max_rank = 0;
    auto check_rank = [&](const strata::mix::GgufLoraPairHost& p) {
        if (!p.valid()) return;
        min_rank = std::min(min_rank, p.rank);
        max_rank = std::max(max_rank, p.rank);
    };
    check_rank(host.lm_head);
    for (const auto& L : host.layers) {
        check_rank(L.attn_q);
        check_rank(L.attn_k);
        check_rank(L.attn_v);
        check_rank(L.gdn_qkv);
        check_rank(L.gdn_z);
        check_rank(L.attn_out);
        check_rank(L.sh_gate);
        check_rank(L.sh_up);
        check_rank(L.sh_down);
        check_rank(L.moe_down);
    }
    assert(min_rank == 4);
    assert(max_rank == 32);
    assert(max_rank == report.max_rank);

    std::printf("[PASS] test_inspect_file_comprehensive (pairs=%d, split=%d, rank=[%d..%d], vram=%llu B)\n",
                report.matched_pairs, report.split_qkv_gate_pairs, min_rank, max_rank,
                static_cast<unsigned long long>(report.estimated_vram_bytes));
}

// ============================================================================
// Test 4: GgufLoraHost::inspect_file() error handling
// ============================================================================
void test_inspect_file_error_handling(const std::string& dir) {
    using strata::mix::GgufLoraHost;
    using strata::mix::GgufLoraInspectReport;

    // 4a. Nonexistent path
    {
        GgufLoraInspectReport report;
        std::string err;
        assert(!GgufLoraHost::inspect_file(dir + "/nonexistent_lora_999.gguf", 40, report, err));
        assert(!err.empty());
        assert(report.matched_pairs == 0 && report.total_tensors == 0);
    }

    // 4b. Invalid magic bytes (wrong 4-byte magic)
    {
        const std::string bad_magic = dir + "/inspect_bad_magic.gguf";
        {
            std::ofstream f(bad_magic, std::ios::binary | std::ios::trunc);
            f.write("NOPE\x03\x00\x00\x00", 8);
        }
        GgufLoraInspectReport report;
        std::string err;
        assert(!GgufLoraHost::inspect_file(bad_magic, 40, report, err));
        assert(!err.empty());
    }

    // 4c. Truncated file (2-byte short file & truncated mid-header)
    {
        const std::string tiny = dir + "/inspect_tiny.gguf";
        {
            std::ofstream f(tiny, std::ios::binary | std::ios::trunc);
            f.write("GG", 2);
        }
        GgufLoraInspectReport report;
        std::string err;
        assert(!GgufLoraHost::inspect_file(tiny, 40, report, err));
        assert(!err.empty());

        const std::string trunc_hdr = dir + "/inspect_trunc_hdr.gguf";
        {
            std::ofstream f(trunc_hdr, std::ios::binary | std::ios::trunc);
            f.write("GGUF", 4);
            write_u32(f, 3);
            write_u64(f, 2);  // claims 2 tensors
            write_u64(f, 0);  // 0 KVs
            write_u64(f, 24); // partial string length
            f.write("blk.0.attn_q", 12);
        }
        err.clear();
        assert(!GgufLoraHost::inspect_file(trunc_hdr, 40, report, err));
        assert(!err.empty());
    }

    // 4d. Unsupported GGUF version, unsupported tensor dtype, and rank mismatch in inspect_file
    {
        const std::string bad_ver = dir + "/inspect_bad_ver.gguf";
        {
            std::ofstream f(bad_ver, std::ios::binary | std::ios::trunc);
            f.write("GGUF", 4);
            write_u32(f, 1);
            write_u64(f, 0);
            write_u64(f, 0);
        }
        GgufLoraInspectReport report;
        std::string err;
        assert(!GgufLoraHost::inspect_file(bad_ver, 40, report, err));
        assert(!err.empty());

        const std::string bad_dtype = dir + "/inspect_bad_dtype.gguf";
        write_synth_gguf(
            bad_dtype,
            {{"adapter.lora.alpha", 6, 8.0}},
            {{"blk.0.attn_q.weight.lora_a", {16, 4}, 2, std::vector<uint8_t>(64, 0)}});
        err.clear();
        assert(!GgufLoraHost::inspect_file(bad_dtype, 40, report, err));
        assert(!err.empty());

        const std::string bad_rank = dir + "/inspect_bad_rank.gguf";
        write_synth_gguf(
            bad_rank,
            {{"adapter.lora.alpha", 6, 8.0}},
            {
                {"blk.0.attn_q.weight.lora_a", {16, 4}, 1, pack_f16(std::vector<float>(64, 0.1f))},
                {"blk.0.attn_q.weight.lora_b", {8, 16}, 1, pack_f16(std::vector<float>(128, 0.1f))},
            });
        err.clear();
        assert(!GgufLoraHost::inspect_file(bad_rank, 40, report, err));
        assert(!err.empty());

        const std::string bad_fused = dir + "/inspect_bad_fused.gguf";
        write_synth_gguf(
            bad_fused,
            {{"adapter.lora.alpha", 6, 8.0}},
            {
                {"blk.0.attn_qkv_gate.weight.lora_a", {16, 8}, 1, pack_f16(std::vector<float>(128, 0.1f))},
                {"blk.0.attn_qkv_gate.weight.lora_b", {8, 4096}, 1, pack_f16(std::vector<float>(8 * 4096, 0.1f))},
            });
        err.clear();
        assert(!GgufLoraHost::inspect_file(bad_fused, 40, report, err));
        assert(!err.empty());
    }

    std::printf("[PASS] test_inspect_file_error_handling\n");
}


// ============================================================================
// CPU reference helpers for 2D and 3D MoE LoRA additive stacking checks
// ============================================================================
void apply_pair_2d_cpu(const strata::mix::GgufLoraPairHost& p,
                       const std::vector<float>& x,
                       std::vector<float>& y) {
    using strata::kernels::lm_head_lora::f32_from_f16_bits;
    assert(p.valid() && p.n_exp == 0);
    assert(static_cast<int>(x.size()) == p.k_in);
    assert(static_cast<int>(y.size()) == p.n_out);
    std::vector<double> z(static_cast<size_t>(p.rank), 0.0);
    for (int r = 0; r < p.rank; ++r) {
        double acc = 0.0;
        for (int k = 0; k < p.k_in; ++k) {
            acc += static_cast<double>(f32_from_f16_bits(p.a_f16[static_cast<size_t>(r) * p.k_in + k])) *
                   static_cast<double>(x[static_cast<size_t>(k)]);
        }
        z[static_cast<size_t>(r)] = acc;
    }
    for (int o = 0; o < p.n_out; ++o) {
        double acc = 0.0;
        for (int r = 0; r < p.rank; ++r) {
            acc += static_cast<double>(f32_from_f16_bits(p.b_f16[static_cast<size_t>(o) * p.rank + r])) *
                   z[static_cast<size_t>(r)];
        }
        y[static_cast<size_t>(o)] += static_cast<float>(static_cast<double>(p.eff_scale) * acc);
    }
}

void apply_pair_3d_expert_cpu(const strata::mix::GgufLoraPairHost& p,
                              int exp_idx,
                              const std::vector<float>& x,
                              std::vector<float>& y) {
    using strata::kernels::lm_head_lora::f32_from_f16_bits;
    assert(p.valid() && p.n_exp > 0 && exp_idx >= 0 && exp_idx < p.n_exp);
    assert(static_cast<int>(x.size()) == p.k_in);
    assert(static_cast<int>(y.size()) == p.n_out);
    const size_t a_base = static_cast<size_t>(exp_idx) * static_cast<size_t>(p.rank) * static_cast<size_t>(p.k_in);
    const size_t b_base = static_cast<size_t>(exp_idx) * static_cast<size_t>(p.n_out) * static_cast<size_t>(p.rank);
    std::vector<double> z(static_cast<size_t>(p.rank), 0.0);
    for (int r = 0; r < p.rank; ++r) {
        double acc = 0.0;
        for (int k = 0; k < p.k_in; ++k) {
            acc += static_cast<double>(f32_from_f16_bits(p.a_f16[a_base + static_cast<size_t>(r) * p.k_in + k])) *
                   static_cast<double>(x[static_cast<size_t>(k)]);
        }
        z[static_cast<size_t>(r)] = acc;
    }
    for (int o = 0; o < p.n_out; ++o) {
        double acc = 0.0;
        for (int r = 0; r < p.rank; ++r) {
            acc += static_cast<double>(f32_from_f16_bits(p.b_f16[b_base + static_cast<size_t>(o) * p.rank + r])) *
                   z[static_cast<size_t>(r)];
        }
        y[static_cast<size_t>(o)] += static_cast<float>(static_cast<double>(p.eff_scale) * acc);
    }
}

bool layer_has_any_pair(const strata::mix::GgufLoraLayerHost& L) {
    return L.attn_q.valid() || L.attn_k.valid() || L.attn_v.valid() ||
           L.gdn_qkv.valid() || L.gdn_z.valid() || L.attn_out.valid() ||
           L.sh_gate.valid() || L.sh_up.valid() || L.sh_down.valid() ||
           L.moe_gate.valid() || L.moe_up.valid() || L.moe_down.valid();
}

// ============================================================================
// Test 5: Sparse-layer GGUF LoRA (blk.11/15/19 attn_q/k/v/output + blk.3/7/11)
//         loading, inspect_file(), and stacking with a dense-trunk omp-v3 LoRA
// ============================================================================
void test_sparse_layer_rft_and_omp_v3_stacking(const std::string& dir) {
    using strata::mix::GgufLoraHost;
    using strata::mix::GgufLoraInspectReport;

    constexpr int kLayers = 40;
    constexpr int K = 32;
    constexpr int N = 32;
    constexpr int R_STEM = 8;
    constexpr int R_OMP = 16;
    constexpr int kFusedRows = GgufLoraHost::kQwen4GdnQkvGateRows;  // 12288

    // 5a. Build sparse qwen4_stem_rft_v4-style GGUF: ONLY blk.11, blk.15, blk.19 attn_q/k/v/output
    const std::vector<int> stem_layers = {11, 15, 19};
    std::vector<SynthTensor> stem_tensors;
    uint64_t expected_stem_bytes = 0;

    auto add_diag_pair = [](std::vector<SynthTensor>& out,
                            const std::string& base,
                            int k_in, int rank, int n_out,
                            float a_val, float b_val,
                            uint64_t& vram_bytes) {
        std::vector<float> a(static_cast<size_t>(rank) * k_in, 0.0f);
        std::vector<float> b(static_cast<size_t>(n_out) * rank, 0.0f);
        a[0 * k_in + 0] = a_val;
        b[0 * rank + 0] = b_val;
        out.push_back({base + ".lora_a", {static_cast<uint64_t>(k_in), static_cast<uint64_t>(rank)}, 1, pack_f16(a)});
        out.push_back({base + ".lora_b", {static_cast<uint64_t>(rank), static_cast<uint64_t>(n_out)}, 1, pack_f16(b)});
        vram_bytes += (static_cast<uint64_t>(k_in) * rank + static_cast<uint64_t>(n_out) * rank) * 2ULL;
    };

    for (int il : stem_layers) {
        const std::string pfx = "blk." + std::to_string(il) + ".";
        add_diag_pair(stem_tensors, pfx + "attn_q.weight",      K, R_STEM, N, 1.0f, 2.0f, expected_stem_bytes);
        add_diag_pair(stem_tensors, pfx + "attn_k.weight",      K, R_STEM, N, 1.0f, 1.5f, expected_stem_bytes);
        add_diag_pair(stem_tensors, pfx + "attn_v.weight",      K, R_STEM, N, 1.0f, 1.25f, expected_stem_bytes);
        add_diag_pair(stem_tensors, pfx + "attn_output.weight", K, R_STEM, N, 1.0f, 3.0f, expected_stem_bytes);
    }
    // Also add malformed blk names to verify strict numeric parsing skips them instead of colliding with blk.0
    stem_tensors.push_back({"blk.foo.attn_q.weight.lora_a", {K, R_STEM}, 1, pack_f16(std::vector<float>(K * R_STEM, 0.0f))});
    stem_tensors.push_back({"blk..attn_q.weight.lora_a",    {K, R_STEM}, 1, pack_f16(std::vector<float>(K * R_STEM, 0.0f))});

    const std::string stem_path = dir + "/qwen4_stem_rft_v4_synth.gguf";
    write_synth_gguf(stem_path, {{"adapter.lora.alpha", 6, 16.0}}, stem_tensors);

    // Inspect sparse STEM RFT file
    GgufLoraInspectReport stem_rep;
    std::string err;
    assert(GgufLoraHost::inspect_file(stem_path, kLayers, stem_rep, err) && err.empty());
    assert(stem_rep.active_layers == 3);
    assert(stem_rep.matched_pairs == 12);
    assert(stem_rep.attn_q == 3 && stem_rep.attn_k == 3 && stem_rep.attn_v == 3 && stem_rep.attn_out == 3);
    assert(stem_rep.gdn_qkv == 0 && stem_rep.gdn_z == 0 && stem_rep.sh_gate == 0 &&
           stem_rep.sh_up == 0 && stem_rep.sh_down == 0 && stem_rep.moe_down == 0 && stem_rep.lm_head == 0);
    assert(stem_rep.skipped_tensors == 2);
    assert(stem_rep.max_rank == R_STEM);
    assert(stem_rep.estimated_vram_bytes == expected_stem_bytes);
    assert(stem_rep.total_bytes() == expected_stem_bytes);
    assert(std::fabs(stem_rep.estimated_vram_mib() - (static_cast<double>(expected_stem_bytes) / 1048576.0)) < 1e-12);

    // Load sparse STEM RFT file with scale=0.5 (alpha=16, rank=8 -> eff_scale = 0.5 * 16 / 8 = 1.0)
    GgufLoraHost stem_host;
    assert(stem_host.load_from_file(stem_path, kLayers, err, 0.5f) && err.empty());
    assert(stem_host.loaded_pair_count == 12);
    assert(stem_host.skipped_tensors.size() == 2);
    assert(static_cast<int>(stem_host.layers.size()) == kLayers);
    for (int il = 0; il < kLayers; ++il) {
        const bool is_target = (il == 11 || il == 15 || il == 19);
        assert(layer_has_any_pair(stem_host.layers[static_cast<size_t>(il)]) == is_target);
        if (is_target) {
            const auto& L = stem_host.layers[static_cast<size_t>(il)];
            assert(L.attn_q.valid() && L.attn_k.valid() && L.attn_v.valid() && L.attn_out.valid());
            assert(std::fabs(L.attn_q.eff_scale - 1.0f) < 1e-6f);
        }
    }

    // 5b. Verify qwen4_cot_compress_rft-style sparse GGUF (ONLY blk.3, blk.7, blk.11)
    const std::string cot_path = dir + "/qwen4_cot_compress_rft_synth.gguf";
    std::vector<SynthTensor> cot_tensors;
    uint64_t expected_cot_bytes = 0;
    for (int il : {3, 7, 11}) {
        const std::string pfx = "blk." + std::to_string(il) + ".";
        add_diag_pair(cot_tensors, pfx + "attn_q.weight",      K, 4, N, 1.0f, 0.5f, expected_cot_bytes);
        add_diag_pair(cot_tensors, pfx + "attn_output.weight", K, 4, N, 1.0f, 0.5f, expected_cot_bytes);
    }
    write_synth_gguf(cot_path, {{"adapter.lora.alpha", 6, 8.0}}, cot_tensors);
    GgufLoraInspectReport cot_rep;
    assert(GgufLoraHost::inspect_file(cot_path, kLayers, cot_rep, err) && err.empty());
    assert(cot_rep.active_layers == 3 && cot_rep.matched_pairs == 6);
    assert(cot_rep.estimated_vram_bytes == expected_cot_bytes);
    GgufLoraHost cot_host;
    assert(cot_host.load_from_file(cot_path, kLayers, err, 1.0f) && err.empty());
    assert(cot_host.loaded_pair_count == 6);
    assert(layer_has_any_pair(cot_host.layers[3]) && layer_has_any_pair(cot_host.layers[7]) && layer_has_any_pair(cot_host.layers[11]));
    assert(!layer_has_any_pair(cot_host.layers[0]) && !layer_has_any_pair(cot_host.layers[15]));

    // 5c. Build dense-trunk omp-v3-style GGUF across all 40 layers (GDN fused attn_qkv_gate + ssm_out, QSA attn_q/k/v/output)
    std::vector<SynthTensor> omp_tensors;
    uint64_t expected_omp_bytes = 0;
    for (int il = 0; il < kLayers; ++il) {
        const std::string pfx = "blk." + std::to_string(il) + ".";
        const bool is_qsa = ((il + 1) % 4 == 0);  // 3, 7, 11, 15, 19, 23, 27, 31, 35, 39
        if (is_qsa) {
            add_diag_pair(omp_tensors, pfx + "attn_q.weight",      K, R_OMP, N, 1.0f, 0.5f, expected_omp_bytes);
            add_diag_pair(omp_tensors, pfx + "attn_k.weight",      K, R_OMP, N, 1.0f, 0.5f, expected_omp_bytes);
            add_diag_pair(omp_tensors, pfx + "attn_v.weight",      K, R_OMP, N, 1.0f, 0.5f, expected_omp_bytes);
            add_diag_pair(omp_tensors, pfx + "attn_output.weight", K, R_OMP, N, 1.0f, 1.0f, expected_omp_bytes);
        } else {
            if (il == 0) {
                // Include fused attn_qkv_gate on blk.0 to verify split + stacking alongside sparse QSA LoRA
                std::vector<float> a_f(static_cast<size_t>(R_OMP) * K, 0.0f);
                std::vector<float> b_f(static_cast<size_t>(kFusedRows) * R_OMP, 0.0f);
                a_f[0 * K + 0] = 1.0f;
                b_f[0 * R_OMP + 0] = 0.5f;
                b_f[static_cast<size_t>(GgufLoraHost::kQwen4GdnQkvRows) * R_OMP + 0] = -0.25f;
                omp_tensors.push_back({pfx + "attn_qkv_gate.weight.lora_a", {K, R_OMP}, 1, pack_f16(a_f)});
                omp_tensors.push_back({pfx + "attn_qkv_gate.weight.lora_b",
                                       {R_OMP, static_cast<uint64_t>(kFusedRows)}, 1, pack_f16(b_f)});
                expected_omp_bytes += (static_cast<uint64_t>(K) * R_OMP +
                                       static_cast<uint64_t>(kFusedRows) * R_OMP) * 2ULL;
            }
            add_diag_pair(omp_tensors, pfx + "ssm_out.weight", K, R_OMP, N, 1.0f, 0.75f, expected_omp_bytes);
        }
    }
    const std::string omp_path = dir + "/omp_v3_dense_trunk_synth.gguf";
    write_synth_gguf(omp_path, {{"adapter.lora.alpha", 6, 32.0}}, omp_tensors);

    GgufLoraInspectReport omp_rep;
    assert(GgufLoraHost::inspect_file(omp_path, kLayers, omp_rep, err) && err.empty());
    assert(omp_rep.active_layers == 40);
    assert(omp_rep.split_qkv_gate_pairs == 1);
    assert(omp_rep.estimated_vram_bytes == expected_omp_bytes);

    // Load dense omp-v3 with scale=0.8 (alpha=32, rank=16 -> eff_scale = 0.8 * 32 / 16 = 1.6)
    GgufLoraHost omp_host;
    assert(omp_host.load_from_file(omp_path, kLayers, err, 0.8f) && err.empty());
    assert(omp_host.loaded_pair_count == omp_rep.matched_pairs);

    // 5d. Verify additive stacking on overlapping sparse layers (blk.11/15/19) and non-overlapping layers (blk.3, blk.0)
    std::vector<float> x(K, 0.0f);
    x[0] = 2.0f;
    for (int il : stem_layers) {
        std::vector<float> y_q(N, 5.0f);
        apply_pair_2d_cpu(omp_host.layers[static_cast<size_t>(il)].attn_q, x, y_q);   // + 1.6 * (0.5 * 2.0) = +1.6
        apply_pair_2d_cpu(stem_host.layers[static_cast<size_t>(il)].attn_q, x, y_q);  // + 1.0 * (2.0 * 2.0) = +4.0
        assert(std::fabs(y_q[0] - 10.6f) < 1e-3f);

        std::vector<float> y_out(N, 1.0f);
        apply_pair_2d_cpu(omp_host.layers[static_cast<size_t>(il)].attn_out, x, y_out);   // + 1.6 * (1.0 * 2.0) = +3.2
        apply_pair_2d_cpu(stem_host.layers[static_cast<size_t>(il)].attn_out, x, y_out);  // + 1.0 * (3.0 * 2.0) = +6.0
        assert(std::fabs(y_out[0] - 10.2f) < 1e-3f);
    }
    // Non-overlapping QSA layer blk.3: only omp-v3 contributes
    {
        assert(!stem_host.layers[3].attn_q.valid());
        std::vector<float> y_q3(N, 5.0f);
        apply_pair_2d_cpu(omp_host.layers[3].attn_q, x, y_q3);  // + 1.6 * (0.5 * 2.0) = +1.6
        assert(std::fabs(y_q3[0] - 6.6f) < 1e-3f);
    }
    // Non-overlapping GDN layer blk.0: only omp-v3 fused split contributes
    {
        assert(!stem_host.layers[0].gdn_qkv.valid());
        std::vector<float> y_qkv(GgufLoraHost::kQwen4GdnQkvRows, 0.0f);
        apply_pair_2d_cpu(omp_host.layers[0].gdn_qkv, x, y_qkv);  // + 1.6 * (0.5 * 2.0) = +1.6
        assert(std::fabs(y_qkv[0] - 1.6f) < 1e-3f);
    }

    std::printf("[PASS] test_sparse_layer_rft_and_omp_v3_stacking (stem_layers=%d, stem_vram=%.3f MiB)\n",
                stem_rep.active_layers, stem_rep.estimated_vram_mib());
}

// ============================================================================
// Test 6: OpenUncensored-style blk.8..33 rank-2 ffn_down_exps + ssm_out /
//         attn_output / ffn_down_shexp loading, inspect_file(), and stacking
// ============================================================================
void test_openuncensored_blk8_33_moe_and_stacking(const std::string& dir) {
    using strata::mix::GgufLoraHost;
    using strata::mix::GgufLoraInspectReport;

    constexpr int kLayers = 40;
    constexpr int kStartLayer = 8;
    constexpr int kEndLayer = 33;  // inclusive -> 26 active layers
    constexpr int kRank = 2;
    constexpr int kIn = 32;
    constexpr int kOut = 64;
    constexpr int kExp = 8;

    std::vector<SynthTensor> ou_tensors;
    uint64_t expected_ou_bytes = 0;

    for (int il = kStartLayer; il <= kEndLayer; ++il) {
        const std::string pfx = "blk." + std::to_string(il) + ".";
        const bool is_qsa = ((il + 1) % 4 == 0);  // 11, 15, 19, 23, 27, 31 (6 layers)

        // 1) ssm_out (GDN) or attn_output (QSA), rank=2
        {
            std::vector<float> a(static_cast<size_t>(kRank) * kIn, 0.0f);
            std::vector<float> b(static_cast<size_t>(kOut) * kRank, 0.0f);
            a[0 * kIn + 0] = 1.0f;
            a[1 * kIn + 1] = 0.5f;
            b[0 * kRank + 0] = 2.0f;
            b[0 * kRank + 1] = 4.0f;
            const std::string name = is_qsa ? (pfx + "attn_output.weight") : (pfx + "ssm_out.weight");
            ou_tensors.push_back({name + ".lora_a", {kIn, kRank}, 1, pack_f16(a)});
            ou_tensors.push_back({name + ".lora_b", {kRank, kOut}, 1, pack_f16(b)});
            expected_ou_bytes += (static_cast<uint64_t>(kIn) * kRank + static_cast<uint64_t>(kOut) * kRank) * 2ULL;
        }

        // 2) ffn_down_shexp, rank=2
        {
            std::vector<float> a(static_cast<size_t>(kRank) * kIn, 0.0f);
            std::vector<float> b(static_cast<size_t>(kOut) * kRank, 0.0f);
            a[0 * kIn + 0] = 0.5f;
            b[0 * kRank + 0] = 1.0f;
            ou_tensors.push_back({pfx + "ffn_down_shexp.weight.lora_a", {kIn, kRank}, 1, pack_f16(a)});
            ou_tensors.push_back({pfx + "ffn_down_shexp.weight.lora_b", {kRank, kOut}, 1, pack_f16(b)});
            expected_ou_bytes += (static_cast<uint64_t>(kIn) * kRank + static_cast<uint64_t>(kOut) * kRank) * 2ULL;
        }

        // 3) 3D MoE ffn_down_exps, rank=2, n_exp=8
        {
            std::vector<float> a(static_cast<size_t>(kExp) * kRank * kIn, 0.0f);
            std::vector<float> b(static_cast<size_t>(kExp) * kOut * kRank, 0.0f);
            for (int e = 0; e < kExp; ++e) {
                const size_t a_off = static_cast<size_t>(e) * kRank * kIn;
                const size_t b_off = static_cast<size_t>(e) * kOut * kRank;
                a[a_off + 0 * kIn + 0] = 1.0f;
                b[b_off + 0 * kRank + 0] = static_cast<float>(e + 1) * 0.25f;
            }
            ou_tensors.push_back({pfx + "ffn_down_exps.weight.lora_a", {kIn, kRank, kExp}, 1, pack_f16(a)});
            ou_tensors.push_back({pfx + "ffn_down_exps.weight.lora_b", {kRank, kOut, kExp}, 1, pack_f16(b)});
            expected_ou_bytes += (static_cast<uint64_t>(kIn) * kRank * kExp +
                                  static_cast<uint64_t>(kOut) * kRank * kExp) * 2ULL;
        }
    }

    const std::string ou_path = dir + "/openuncensored_blk8_33_synth.gguf";
    write_synth_gguf(ou_path, {{"adapter.lora.alpha", 6, 4.0}}, ou_tensors);

    // Inspect OpenUncensored-style GGUF
    GgufLoraInspectReport ou_rep;
    std::string err;
    assert(GgufLoraHost::inspect_file(ou_path, kLayers, ou_rep, err) && err.empty());
    assert(ou_rep.active_layers == 26);
    assert(ou_rep.attn_out == 26);   // 20 ssm_out + 6 attn_output
    assert(ou_rep.sh_down == 26);
    assert(ou_rep.moe_down == 26);
    assert(ou_rep.matched_pairs == 78);
    assert(ou_rep.skipped_tensors == 0);
    assert(ou_rep.max_rank == kRank);
    assert(ou_rep.estimated_vram_bytes == expected_ou_bytes);
    assert(ou_rep.total_bytes() == expected_ou_bytes);
    assert(std::fabs(ou_rep.estimated_vram_mib() - (static_cast<double>(expected_ou_bytes) / 1048576.0)) < 1e-12);

    // Load with scale=0.5 (alpha=4, rank=2 -> eff_scale = 0.5 * 4 / 2 = 1.0)
    GgufLoraHost ou_host;
    assert(ou_host.load_from_file(ou_path, kLayers, err, 0.5f) && err.empty());
    assert(ou_host.loaded_pair_count == 78);
    for (int il = 0; il < kLayers; ++il) {
        const bool active = (il >= kStartLayer && il <= kEndLayer);
        assert(layer_has_any_pair(ou_host.layers[static_cast<size_t>(il)]) == active);
        if (active) {
            const auto& L = ou_host.layers[static_cast<size_t>(il)];
            assert(L.attn_out.valid() && L.attn_out.rank == 2 && L.attn_out.n_exp == 0);
            assert(L.sh_down.valid() && L.sh_down.rank == 2 && L.sh_down.n_exp == 0);
            assert(L.moe_down.valid() && L.moe_down.rank == 2 && L.moe_down.n_exp == kExp);
            assert(std::fabs(L.moe_down.eff_scale - 1.0f) < 1e-6f);
        }
    }

    // Build a second adapter to stack on blk.8 (ssm_out + ffn_down_exps, rank=4, pre-baked alpha=0)
    const std::string base_stack_path = dir + "/stack_partner_moe_synth.gguf";
    {
        constexpr int R2 = 4;
        std::vector<float> a2d(static_cast<size_t>(R2) * kIn, 0.0f);
        std::vector<float> b2d(static_cast<size_t>(kOut) * R2, 0.0f);
        a2d[0 * kIn + 0] = 1.0f;
        b2d[0 * R2 + 0] = 1.5f;

        std::vector<float> a3d(static_cast<size_t>(kExp) * R2 * kIn, 0.0f);
        std::vector<float> b3d(static_cast<size_t>(kExp) * kOut * R2, 0.0f);
        for (int e = 0; e < kExp; ++e) {
            a3d[static_cast<size_t>(e) * R2 * kIn + 0] = 1.0f;
            b3d[static_cast<size_t>(e) * kOut * R2 + 0] = 0.5f;
        }
        write_synth_gguf(
            base_stack_path,
            {},  // alpha_default = 0.0 (pre-baked -> eff_scale = user_scale)
            {
                {"blk.8.ssm_out.weight.lora_a",       {kIn, R2},       1, pack_f16(a2d)},
                {"blk.8.ssm_out.weight.lora_b",       {R2, kOut},      1, pack_f16(b2d)},
                {"blk.8.ffn_down_exps.weight.lora_a", {kIn, R2, kExp}, 1, pack_f16(a3d)},
                {"blk.8.ffn_down_exps.weight.lora_b", {R2, kOut, kExp},1, pack_f16(b3d)},
            });
    }

    GgufLoraHost partner_host;
    assert(partner_host.load_from_file(base_stack_path, kLayers, err, 0.8f) && err.empty());

    // Additive stacking on blk.8 ssm_out (2D)
    std::vector<float> x(kIn, 0.0f);
    x[0] = 2.0f;
    x[1] = 2.0f;
    {
        std::vector<float> y(kOut, 10.0f);
        // partner: eff=0.8, a[0,0]=1, b[0,0]=1.5 => 0.8 * (1.5 * 2.0) = +2.4
        apply_pair_2d_cpu(partner_host.layers[8].attn_out, x, y);
        // ou: eff=1.0, z0=1*2=2, z1=0.5*2=1, b[0]=2*2 + 4*1 = +8.0
        apply_pair_2d_cpu(ou_host.layers[8].attn_out, x, y);
        assert(std::fabs(y[0] - 20.4f) < 1e-3f);
    }

    // Additive stacking on blk.8 ffn_down_exps (3D MoE, verify distinct experts)
    for (int e : {0, 3, 7}) {
        std::vector<float> y(kOut, 1.0f);
        // partner: eff=0.8 * (0.5 * 2.0) = +0.8
        apply_pair_3d_expert_cpu(partner_host.layers[8].moe_down, e, x, y);
        // ou: eff=1.0 * ((e+1)*0.25 * 2.0) = +(e+1)*0.5
        apply_pair_3d_expert_cpu(ou_host.layers[8].moe_down, e, x, y);
        const float expected = 1.0f + 0.8f + static_cast<float>(e + 1) * 0.5f;
        assert(std::fabs(y[0] - expected) < 1e-3f);
    }

    // Error check: 3D n_exp mismatch between lora_a and lora_b must fail in both inspect_file() and load_from_file()
    {
        const std::string bad_exp_path = dir + "/bad_moe_exp_mismatch.gguf";
        write_synth_gguf(
            bad_exp_path,
            {{"adapter.lora.alpha", 6, 4.0}},
            {
                {"blk.8.ffn_down_exps.weight.lora_a", {kIn, kRank, 8}, 1, pack_f16(std::vector<float>(kIn * kRank * 8, 0.0f))},
                {"blk.8.ffn_down_exps.weight.lora_b", {kRank, kOut, 4}, 1, pack_f16(std::vector<float>(kRank * kOut * 4, 0.0f))},
            });
        GgufLoraInspectReport bad_rep;
        std::string bad_err;
        assert(!GgufLoraHost::inspect_file(bad_exp_path, kLayers, bad_rep, bad_err));
        assert(!bad_err.empty());
        GgufLoraHost bad_host;
        bad_err.clear();
        assert(!bad_host.load_from_file(bad_exp_path, kLayers, bad_err, 1.0f));
        assert(!bad_err.empty());
    }

    std::printf("[PASS] test_openuncensored_blk8_33_moe_and_stacking (layers=%d, pairs=%d, vram=%.3f MiB)\n",
                ou_rep.active_layers, ou_rep.matched_pairs, ou_rep.estimated_vram_mib());
}


void test_active_layer_mask_and_q8_vram(const std::string& dir) {
    using namespace strata::mix;

    // 1. Default-constructed report must have zero mask, zero Q8 VRAM, and 0.0 ratio.
    {
        GgufLoraInspectReport empty_rep;
        assert(empty_rep.active_layer_mask == 0ULL);
        assert(empty_rep.estimated_q8_vram_bytes == 0ULL);
        assert(empty_rep.q8_compression_ratio() == 0.0);
    }

    // 2. Sparse layers (0, 3 fused split, 8 3D MoE, 39) + lm_head, all dims divisible by 32.
    const std::string path = dir + "/mask_and_q8_vram.gguf";
    const int kLayers = 40;
    const uint64_t kIn = 64;
    const uint64_t kOut = 64;
    const uint64_t kRank = 4;
    const uint64_t kExp = 4;
    const uint64_t kFusedOut = static_cast<uint64_t>(GgufLoraHost::kQwen4GdnQkvGateRows);  // 12288

    std::vector<SynthTensor> tensors = {
        {"output.weight.lora_a", {kIn, kRank}, 1, pack_f16(std::vector<float>(kIn * kRank, 0.1f))},
        {"output.weight.lora_b", {kRank, kOut}, 1, pack_f16(std::vector<float>(kRank * kOut, 0.1f))},
        {"blk.0.attn_q.weight.lora_a", {kIn, kRank}, 1, pack_f16(std::vector<float>(kIn * kRank, 0.1f))},
        {"blk.0.attn_q.weight.lora_b", {kRank, kOut}, 1, pack_f16(std::vector<float>(kRank * kOut, 0.1f))},
        {"blk.3.attn_qkv_gate.weight.lora_a", {kIn, kRank}, 1, pack_f16(std::vector<float>(kIn * kRank, 0.1f))},
        {"blk.3.attn_qkv_gate.weight.lora_b", {kRank, kFusedOut}, 1, pack_f16(std::vector<float>(kRank * kFusedOut, 0.1f))},
        {"blk.8.ffn_down_exps.weight.lora_a", {kIn, kRank, kExp}, 1, pack_f16(std::vector<float>(kIn * kRank * kExp, 0.1f))},
        {"blk.8.ffn_down_exps.weight.lora_b", {kRank, kOut, kExp}, 1, pack_f16(std::vector<float>(kRank * kOut * kExp, 0.1f))},
        {"blk.39.attn_output.weight.lora_a", {kIn, kRank}, 1, pack_f16(std::vector<float>(kIn * kRank, 0.1f))},
        {"blk.39.attn_output.weight.lora_b", {kRank, kOut}, 1, pack_f16(std::vector<float>(kRank * kOut, 0.1f))},
    };
    write_synth_gguf(path, {{"adapter.lora.alpha", 6, 8.0}}, tensors);

    GgufLoraInspectReport rep;
    std::string err;
    assert(GgufLoraHost::inspect_file(path, kLayers, rep, err));
    assert(err.empty());
    assert(rep.active_layers == 4);
    const uint64_t expected_mask =
        (uint64_t{1} << 0) | (uint64_t{1} << 3) | (uint64_t{1} << 8) | (uint64_t{1} << 39);
    assert(rep.active_layer_mask == expected_mask);

    auto q8_bytes = [](uint64_t elems) -> uint64_t {
        return ((elems + 31ULL) / 32ULL) * 34ULL;
    };
    const uint64_t dense_a = kIn * kRank;
    const uint64_t dense_b = kOut * kRank;
    const uint64_t fused_a = kIn * kRank;
    const uint64_t fused_b = kFusedOut * kRank;
    const uint64_t moe_a = kIn * kRank * kExp;
    const uint64_t moe_b = kOut * kRank * kExp;

    const uint64_t expected_fp16 =
        (3ULL * (dense_a + dense_b) + (fused_a + fused_b) + (moe_a + moe_b)) * 2ULL;
    const uint64_t expected_q8 =
        3ULL * (q8_bytes(dense_a) + q8_bytes(dense_b)) +
        (q8_bytes(fused_a) + q8_bytes(fused_b)) +
        (q8_bytes(moe_a) + q8_bytes(moe_b));

    assert(rep.estimated_vram_bytes == expected_fp16);
    assert(rep.estimated_q8_vram_bytes == expected_q8);
    // Every tensor element count is a multiple of 32, so ratio is exactly 64/34 (~1.88235294).
    const double expected_ratio = 64.0 / 34.0;
    assert(std::fabs(rep.q8_compression_ratio() - expected_ratio) < 1e-9);

    // 3. Non-multiple-of-32 small tensor verifies ceiling Q8_0 block rounding (16 elems -> 1 block = 34 B).
    const std::string small_path = dir + "/small_q8_round.gguf";
    write_synth_gguf(
        small_path,
        {{"adapter.lora.alpha", 6, 4.0}},
        {
            {"blk.5.attn_q.weight.lora_a", {8, 2}, 1, pack_f16(std::vector<float>(16, 0.25f))},
            {"blk.5.attn_q.weight.lora_b", {2, 8}, 1, pack_f16(std::vector<float>(16, 0.25f))},
        });
    GgufLoraInspectReport small_rep;
    assert(GgufLoraHost::inspect_file(small_path, kLayers, small_rep, err));
    assert(small_rep.active_layers == 1);
    assert(small_rep.active_layer_mask == (uint64_t{1} << 5));
    assert(small_rep.estimated_vram_bytes == 64ULL);      // 32 elems * 2 B
    assert(small_rep.estimated_q8_vram_bytes == 68ULL);   // 2 tensors * 1 block * 34 B
    assert(std::fabs(small_rep.q8_compression_ratio() - (64.0 / 68.0)) < 1e-9);

    std::printf("[PASS] test_active_layer_mask_and_q8_vram (mask=0x%llx, q8=%llu B, ratio=%.4fx)\n",
                static_cast<unsigned long long>(rep.active_layer_mask),
                static_cast<unsigned long long>(rep.estimated_q8_vram_bytes),
                rep.q8_compression_ratio());
}

void test_per_layer_scale_mask_and_is_active(const std::string& dir) {
    using namespace strata::mix;

    // 1. Direct GgufLoraPairHost::is_active() checks.
    {
        GgufLoraPairHost p;
        assert(!p.valid());
        assert(!p.is_active());

        p.rank = 2;
        p.k_in = 4;
        p.n_out = 4;
        p.a_f16.assign(8, 0);
        p.b_f16.assign(8, 0);
        p.eff_scale = 0.0f;
        assert(p.valid());
        assert(!p.is_active());

        p.eff_scale = 1.25f;
        assert(p.is_active());

        p.eff_scale = -0.5f;
        assert(p.is_active());
    }

    // 2. Load a multi-layer LoRA and verify default layer_scales, set_layer_scale, set_layer_range_scale, effective_pair_scale.
    const std::string path = dir + "/layer_scale_mask.gguf";
    const int kLayers = 8;
    const uint64_t kIn = 8;
    const uint64_t kOut = 8;
    const uint64_t kRank = 2;

    std::vector<SynthTensor> tensors = {
        {"output.weight.lora_a", {kIn, kRank}, 1, pack_f16(std::vector<float>(kIn * kRank, 0.5f))},
        {"output.weight.lora_b", {kRank, kOut}, 1, pack_f16(std::vector<float>(kRank * kOut, 0.5f))},
    };
    for (int il = 0; il < 6; ++il) {
        tensors.push_back({"blk." + std::to_string(il) + ".attn_q.weight.lora_a",
                           {kIn, kRank}, 1, pack_f16(std::vector<float>(kIn * kRank, 0.5f))});
        tensors.push_back({"blk." + std::to_string(il) + ".attn_q.weight.lora_b",
                           {kRank, kOut}, 1, pack_f16(std::vector<float>(kRank * kOut, 0.5f))});
    }
    write_synth_gguf(path, {{"adapter.lora.alpha", 6, 4.0}}, tensors);

    GgufLoraHost host;
    std::string err;
    // alpha=4, rank=2, scale=0.5 => eff_scale = 1.0
    assert(host.load_from_file(path, kLayers, err, 0.5f));
    assert(host.layer_scales.size() == static_cast<size_t>(kLayers));
    for (int il = 0; il < kLayers; ++il) {
        assert(std::fabs(host.layer_scales[static_cast<size_t>(il)] - 1.0f) < 1e-6f);
    }
    assert(host.lm_head.is_active());
    assert(std::fabs(host.effective_pair_scale(-1, host.lm_head) - 1.0f) < 1e-6f);
    assert(std::fabs(host.effective_pair_scale(0, host.layers[0].attn_q) - 1.0f) < 1e-6f);

    // Single layer override & zero-masking
    host.set_layer_scale(2, 0.25f);
    host.set_layer_scale(3, 0.0f);
    assert(std::fabs(host.effective_pair_scale(2, host.layers[2].attn_q) - 0.25f) < 1e-6f);
    assert(std::fabs(host.effective_pair_scale(3, host.layers[3].attn_q) - 0.0f) < 1e-6f);
    assert(std::fabs(host.effective_pair_scale(1, host.layers[1].attn_q) - 1.0f) < 1e-6f);

    // Range override [1..4] inclusive
    host.set_layer_range_scale(1, 4, 2.5f);
    assert(std::fabs(host.effective_pair_scale(0, host.layers[0].attn_q) - 1.0f) < 1e-6f);
    for (int il = 1; il <= 4; ++il) {
        assert(std::fabs(host.layer_scales[static_cast<size_t>(il)] - 2.5f) < 1e-6f);
        assert(std::fabs(host.effective_pair_scale(il, host.layers[static_cast<size_t>(il)].attn_q) - 2.5f) < 1e-6f);
    }
    assert(std::fabs(host.effective_pair_scale(5, host.layers[5].attn_q) - 1.0f) < 1e-6f);

    // Invalid / edge inputs are safe no-ops or clamped cleanly
    host.set_layer_scale(-1, 9.0f);
    host.set_layer_scale(0, std::numeric_limits<float>::quiet_NaN());
    host.set_layer_scale(0, std::numeric_limits<float>::infinity());
    assert(std::fabs(host.layer_scales[0] - 1.0f) < 1e-6f);

    host.set_layer_range_scale(4, 2, 7.0f);  // inverted range -> no-op
    assert(std::fabs(host.layer_scales[3] - 2.5f) < 1e-6f);

    host.set_layer_range_scale(6, 99, 0.5f);  // clamped to layers.size()-1 = 7
    assert(host.layer_scales.size() == static_cast<size_t>(kLayers));
    assert(std::fabs(host.layer_scales[6] - 0.5f) < 1e-6f);
    assert(std::fabs(host.layer_scales[7] - 0.5f) < 1e-6f);

    // Inactive pair (unpopulated slot) returns 0.0f
    assert(!host.layers[0].attn_k.is_active());
    assert(host.effective_pair_scale(0, host.layers[0].attn_k) == 0.0f);

    // Loading with scale = 0.0f marks pairs valid() but !is_active()
    GgufLoraHost zero_host;
    assert(zero_host.load_from_file(path, kLayers, err, 0.0f));
    assert(zero_host.layers[0].attn_q.valid());
    assert(!zero_host.layers[0].attn_q.is_active());
    assert(zero_host.effective_pair_scale(0, zero_host.layers[0].attn_q) == 0.0f);

    std::printf("[PASS] test_per_layer_scale_mask_and_is_active\n");
}

void test_compute_cosine_overlap(const std::string& dir) {
    using namespace strata::mix;

    const int kLayers = 4;
    const uint64_t kIn = 8;
    const uint64_t kOut = 8;
    const uint64_t kRank = 2;

    // Adapter A: active on blk.0 attn_q (input dims 0..1, output dims 0..1) and blk.1 attn_out
    std::vector<float> a0_a(kRank * kIn, 0.0f);
    a0_a[0 * kIn + 0] = 1.0f;
    a0_a[1 * kIn + 1] = 1.0f;
    std::vector<float> a0_b(kOut * kRank, 0.0f);
    a0_b[0 * kRank + 0] = 2.0f;
    a0_b[1 * kRank + 1] = 3.0f;

    // Adapter B (orthogonal in A): active on input dims 4..5, same output dims 0..1
    std::vector<float> b0_a_orth(kRank * kIn, 0.0f);
    b0_a_orth[0 * kIn + 4] = 1.0f;
    b0_a_orth[1 * kIn + 5] = 1.0f;

    // Adapter C (orthogonal in B): same A as A, output dims 4..5
    std::vector<float> c0_b_orth(kOut * kRank, 0.0f);
    c0_b_orth[4 * kRank + 0] = 2.0f;
    c0_b_orth[5 * kRank + 1] = 3.0f;

    const std::string path_a = dir + "/cos_a.gguf";
    const std::string path_b_orth_a = dir + "/cos_b_orth_a.gguf";
    const std::string path_c_orth_b = dir + "/cos_c_orth_b.gguf";
    const std::string path_disjoint = dir + "/cos_disjoint.gguf";

    write_synth_gguf(
        path_a, {{"adapter.lora.alpha", 6, 2.0}},
        {
            {"blk.0.attn_q.weight.lora_a", {kIn, kRank}, 1, pack_f16(a0_a)},
            {"blk.0.attn_q.weight.lora_b", {kRank, kOut}, 1, pack_f16(a0_b)},
            {"blk.1.attn_output.weight.lora_a", {kIn, kRank}, 1, pack_f16(a0_a)},
            {"blk.1.attn_output.weight.lora_b", {kRank, kOut}, 1, pack_f16(a0_b)},
        });
    write_synth_gguf(
        path_b_orth_a, {{"adapter.lora.alpha", 6, 2.0}},
        {
            {"blk.0.attn_q.weight.lora_a", {kIn, kRank}, 1, pack_f16(b0_a_orth)},
            {"blk.0.attn_q.weight.lora_b", {kRank, kOut}, 1, pack_f16(a0_b)},
            {"blk.1.attn_output.weight.lora_a", {kIn, kRank}, 1, pack_f16(b0_a_orth)},
            {"blk.1.attn_output.weight.lora_b", {kRank, kOut}, 1, pack_f16(a0_b)},
        });
    write_synth_gguf(
        path_c_orth_b, {{"adapter.lora.alpha", 6, 2.0}},
        {
            {"blk.0.attn_q.weight.lora_a", {kIn, kRank}, 1, pack_f16(a0_a)},
            {"blk.0.attn_q.weight.lora_b", {kRank, kOut}, 1, pack_f16(c0_b_orth)},
        });
    write_synth_gguf(
        path_disjoint, {{"adapter.lora.alpha", 6, 2.0}},
        {
            {"blk.3.attn_q.weight.lora_a", {kIn, kRank}, 1, pack_f16(a0_a)},
            {"blk.3.attn_q.weight.lora_b", {kRank, kOut}, 1, pack_f16(a0_b)},
        });

    GgufLoraHost ha, ha_scaled, ha_neg, hb_orth_a, hc_orth_b, h_disjoint;
    std::string err;
    assert(ha.load_from_file(path_a, kLayers, err, 1.0f));
    assert(ha_scaled.load_from_file(path_a, kLayers, err, 2.5f));
    assert(ha_neg.load_from_file(path_a, kLayers, err, -1.0f));
    assert(hb_orth_a.load_from_file(path_b_orth_a, kLayers, err, 1.0f));
    assert(hc_orth_b.load_from_file(path_c_orth_b, kLayers, err, 1.0f));
    assert(h_disjoint.load_from_file(path_disjoint, kLayers, err, 1.0f));

    // Identical => 1.0
    const double cos_id = GgufLoraHost::compute_cosine_overlap(ha, ha);
    assert(std::fabs(cos_id - 1.0) < 1e-6);

    // Positive-scaled identical => 1.0
    const double cos_scaled = GgufLoraHost::compute_cosine_overlap(ha, ha_scaled);
    assert(std::fabs(cos_scaled - 1.0) < 1e-6);

    // Negated => -1.0
    const double cos_neg = GgufLoraHost::compute_cosine_overlap(ha, ha_neg);
    assert(std::fabs(cos_neg - (-1.0)) < 1e-6);

    // Orthogonal in A => 0.0
    const double cos_orth_a = GgufLoraHost::compute_cosine_overlap(ha, hb_orth_a);
    assert(std::fabs(cos_orth_a) < 1e-6);

    // Orthogonal in B => 0.0
    const double cos_orth_b = GgufLoraHost::compute_cosine_overlap(ha, hc_orth_b);
    assert(std::fabs(cos_orth_b) < 1e-6);

    // Disjoint layers => 0.0
    const double cos_disjoint = GgufLoraHost::compute_cosine_overlap(ha, h_disjoint);
    assert(std::fabs(cos_disjoint) < 1e-6);

    // Known 45-degree angle (cos = 1/sqrt(2)) + different ranks (rank=1 vs rank=2)
    {
        const std::string p1 = dir + "/cos_angle_r1.gguf";
        const std::string p2 = dir + "/cos_angle_r2.gguf";
        std::vector<float> a1(1 * kIn, 0.0f);
        a1[0] = 1.0f;
        std::vector<float> b1(kOut * 1, 0.0f);
        b1[0] = 1.0f;  // dW1 has 1.0 at (0,0)

        std::vector<float> a2(2 * kIn, 0.0f);
        a2[0 * kIn + 0] = 1.0f;
        a2[1 * kIn + 1] = 1.0f;
        std::vector<float> b2(kOut * 2, 0.0f);
        b2[0 * 2 + 0] = 1.0f;
        b2[0 * 2 + 1] = 1.0f;  // dW2 has 1.0 at (0,0) and (0,1)

        write_synth_gguf(p1, {{"adapter.lora.alpha", 6, 1.0}},
                         {{"blk.0.attn_q.weight.lora_a", {kIn, 1}, 1, pack_f16(a1)},
                          {"blk.0.attn_q.weight.lora_b", {1, kOut}, 1, pack_f16(b1)}});
        write_synth_gguf(p2, {{"adapter.lora.alpha", 6, 2.0}},
                         {{"blk.0.attn_q.weight.lora_a", {kIn, 2}, 1, pack_f16(a2)},
                          {"blk.0.attn_q.weight.lora_b", {2, kOut}, 1, pack_f16(b2)}});
        GgufLoraHost h1, h2;
        assert(h1.load_from_file(p1, kLayers, err, 1.0f));
        assert(h2.load_from_file(p2, kLayers, err, 1.0f));
        const double cos_45 = GgufLoraHost::compute_cosine_overlap(h1, h2);
        assert(std::fabs(cos_45 - std::sqrt(0.5)) < 1e-4);
    }

    // 3D MoE experts: identical = 1.0, disjoint experts = 0.0
    {
        const uint64_t kExp = 2;
        std::vector<float> moe_a_e0(kExp * 1 * kIn, 0.0f);
        std::vector<float> moe_b_e0(kExp * kOut * 1, 0.0f);
        moe_a_e0[0 * kIn + 0] = 1.0f;
        moe_b_e0[0 * kOut + 0] = 2.0f;

        std::vector<float> moe_a_e1(kExp * 1 * kIn, 0.0f);
        std::vector<float> moe_b_e1(kExp * kOut * 1, 0.0f);
        moe_a_e1[1 * kIn + 0] = 1.0f;
        moe_b_e1[1 * kOut + 0] = 2.0f;

        const std::string pe0 = dir + "/cos_moe_e0.gguf";
        const std::string pe1 = dir + "/cos_moe_e1.gguf";
        write_synth_gguf(pe0, {{"adapter.lora.alpha", 6, 1.0}},
                         {{"blk.2.ffn_down_exps.weight.lora_a", {kIn, 1, kExp}, 1, pack_f16(moe_a_e0)},
                          {"blk.2.ffn_down_exps.weight.lora_b", {1, kOut, kExp}, 1, pack_f16(moe_b_e0)}});
        write_synth_gguf(pe1, {{"adapter.lora.alpha", 6, 1.0}},
                         {{"blk.2.ffn_down_exps.weight.lora_a", {kIn, 1, kExp}, 1, pack_f16(moe_a_e1)},
                          {"blk.2.ffn_down_exps.weight.lora_b", {1, kOut, kExp}, 1, pack_f16(moe_b_e1)}});
        GgufLoraHost he0, he1;
        assert(he0.load_from_file(pe0, kLayers, err, 1.0f));
        assert(he1.load_from_file(pe1, kLayers, err, 1.0f));
        assert(std::fabs(GgufLoraHost::compute_cosine_overlap(he0, he0) - 1.0) < 1e-6);
        assert(std::fabs(GgufLoraHost::compute_cosine_overlap(he0, he1)) < 1e-6);
    }

    // Dynamic per-layer scale masking affects cosine overlap cleanly
    {
        GgufLoraHost m1 = ha;
        GgufLoraHost m2 = ha;
        m1.set_layer_scale(0, 0.0f);
        m2.set_layer_scale(1, 0.0f);
        assert(std::fabs(GgufLoraHost::compute_cosine_overlap(m1, m2)) < 1e-6);

        m1.set_layer_scale(0, 1.0f);
        m2.set_layer_scale(0, -1.0f);
        assert(std::fabs(GgufLoraHost::compute_cosine_overlap(m1, m2) - (-1.0)) < 1e-6);
    }

    std::printf("[PASS] test_compute_cosine_overlap (id=%.4f, orth_a=%.4f, orth_b=%.4f, neg=%.4f)\n",
                cos_id, cos_orth_a, cos_orth_b, cos_neg);
}


// ============================================================================
// Test 10: 3D MoE moe_gate (ffn_gate_exps) and moe_up (ffn_up_exps) targets
//          in GgufLoraLayerHost, GgufLoraInspectReport, load_from_file, and cosine overlap
// ============================================================================
void test_moe_gate_and_moe_up_targets(const std::string& dir) {
    using namespace strata::mix;

    constexpr int kLayers = 16;
    constexpr int kIn = 32;
    constexpr int kOut = 32;
    constexpr int kRank = 2;
    constexpr int kExp = 4;

    auto make_moe_a = [&](float base_val) {
        std::vector<float> a(static_cast<size_t>(kExp) * kRank * kIn, 0.0f);
        for (int e = 0; e < kExp; ++e) {
            const size_t off = static_cast<size_t>(e) * kRank * kIn;
            a[off + 0 * kIn + 0] = base_val;
            a[off + 1 * kIn + 1] = base_val * 0.5f;
        }
        return a;
    };
    auto make_moe_b = [&](float step_val) {
        std::vector<float> b(static_cast<size_t>(kExp) * kOut * kRank, 0.0f);
        for (int e = 0; e < kExp; ++e) {
            const size_t off = static_cast<size_t>(e) * kOut * kRank;
            b[off + 0 * kRank + 0] = static_cast<float>(e + 1) * step_val;
            b[off + 0 * kRank + 1] = static_cast<float>(e + 1) * step_val * 0.5f;
        }
        return b;
    };

    const auto gate_a = make_moe_a(1.0f);
    const auto gate_b = make_moe_b(0.5f);
    const auto up_a = make_moe_a(0.75f);
    const auto up_b = make_moe_b(0.25f);
    const auto down_a = make_moe_a(0.5f);
    const auto down_b = make_moe_b(0.25f);

    // Layer 4: FP16 moe_gate + moe_up + moe_down (with per-tensor alpha overrides on gate/up)
    // Layer 9: Q8_0 moe_gate + moe_up (verifying native Q8_0 retention on 3D MoE tensors)
    const std::string path = dir + "/moe_gate_up_targets.gguf";
    write_synth_gguf(
        path,
        {
            {"adapter.lora.alpha", 6, 4.0},
            {"blk.4.ffn_gate_exps.weight.alpha", 6, 8.0},
            {"blk.4.ffn_up_exps.weight.alpha", 6, 6.0},
        },
        {
            {"blk.4.ffn_gate_exps.weight.lora_a", {kIn, kRank, kExp}, 1, pack_f16(gate_a)},
            {"blk.4.ffn_gate_exps.weight.lora_b", {kRank, kOut, kExp}, 1, pack_f16(gate_b)},
            {"blk.4.ffn_up_exps.weight.lora_a",   {kIn, kRank, kExp}, 1, pack_f16(up_a)},
            {"blk.4.ffn_up_exps.weight.lora_b",   {kRank, kOut, kExp}, 1, pack_f16(up_b)},
            {"blk.4.ffn_down_exps.weight.lora_a", {kIn, kRank, kExp}, 1, pack_f16(down_a)},
            {"blk.4.ffn_down_exps.weight.lora_b", {kRank, kOut, kExp}, 1, pack_f16(down_b)},
            {"blk.9.ffn_gate_exps.weight.lora_a", {kIn, kRank, kExp}, 8, pack_q8_0(gate_a)},
            {"blk.9.ffn_gate_exps.weight.lora_b", {kRank, kOut, kExp}, 8, pack_q8_0(gate_b)},
            {"blk.9.ffn_up_exps.weight.lora_a",   {kIn, kRank, kExp}, 8, pack_q8_0(up_a)},
            {"blk.9.ffn_up_exps.weight.lora_b",   {kRank, kOut, kExp}, 8, pack_q8_0(up_b)},
        });

    // 1. Inspect report counts, layer mask, and VRAM estimates
    GgufLoraInspectReport rep;
    std::string err;
    assert(GgufLoraHost::inspect_file(path, kLayers, rep, err) && err.empty());
    assert(rep.moe_gate == 2);
    assert(rep.moe_up == 2);
    assert(rep.moe_down == 1);
    assert(rep.matched_pairs == 5);
    assert(rep.skipped_tensors == 0);
    assert(rep.active_layers == 2);
    assert(rep.active_layer_mask == ((uint64_t{1} << 4) | (uint64_t{1} << 9)));
    assert(rep.max_rank == kRank);

    const uint64_t a_elems = static_cast<uint64_t>(kIn) * kRank * kExp;
    const uint64_t b_elems = static_cast<uint64_t>(kOut) * kRank * kExp;
    const uint64_t expected_fp16_bytes = 5ULL * (a_elems + b_elems) * 2ULL;
    const uint64_t expected_q8_bytes = 5ULL * (((a_elems / 32ULL) * 34ULL) + ((b_elems / 32ULL) * 34ULL));
    assert(rep.estimated_vram_bytes == expected_fp16_bytes);
    assert(rep.estimated_q8_vram_bytes == expected_q8_bytes);

    // 2. Load with preserve_q8_0=true
    GgufLoraHost host_q8;
    assert(host_q8.load_from_file(path, kLayers, err, 0.5f, true) && err.empty());
    assert(host_q8.loaded_pair_count == 5);

    const auto& l4 = host_q8.layers[4];
    assert(l4.moe_gate.valid() && !l4.moe_gate.is_q8_0 && l4.moe_gate.n_exp == kExp);
    assert(l4.moe_up.valid() && !l4.moe_up.is_q8_0 && l4.moe_up.n_exp == kExp);
    assert(l4.moe_down.valid() && !l4.moe_down.is_q8_0 && l4.moe_down.n_exp == kExp);
    // alpha=8, rank=2, scale=0.5 => eff_scale=2.0; alpha=6 => 1.5; alpha=4 => 1.0
    assert(std::fabs(l4.moe_gate.eff_scale - 2.0f) < 1e-6f);
    assert(std::fabs(l4.moe_up.eff_scale - 1.5f) < 1e-6f);
    assert(std::fabs(l4.moe_down.eff_scale - 1.0f) < 1e-6f);

    const auto& l9 = host_q8.layers[9];
    assert(l9.moe_gate.valid() && l9.moe_gate.is_q8_0 && l9.moe_gate.n_exp == kExp);
    assert(l9.moe_up.valid() && l9.moe_up.is_q8_0 && l9.moe_up.n_exp == kExp);
    assert(!l9.moe_down.valid());
    assert(l9.moe_gate.a_f16.empty() && l9.moe_gate.b_f16.empty());
    assert(l9.moe_gate.a_q8.size() == (static_cast<size_t>(a_elems) / size_t{32}) * size_t{34});
    assert(l9.moe_gate.b_q8.size() == (static_cast<size_t>(b_elems) / size_t{32}) * size_t{34});
    assert(l9.moe_up.a_q8.size() == (static_cast<size_t>(a_elems) / size_t{32}) * size_t{34});
    assert(l9.moe_up.b_q8.size() == (static_cast<size_t>(b_elems) / size_t{32}) * size_t{34});

    // Numerical CPU verification on blk.4 moe_gate and moe_up
    std::vector<float> x(kIn, 0.0f);
    x[0] = 2.0f;
    x[1] = 4.0f;
    for (int e : {0, 2, 3}) {
        std::vector<float> yg(kOut, 0.0f);
        apply_pair_3d_expert_cpu(l4.moe_gate, e, x, yg);
        // z0 = 1.0*2 = 2, z1 = 0.5*4 = 2; b0 = (e+1)*0.5, b1 = (e+1)*0.25 => acc = (e+1)*1.5; eff=2.0 => (e+1)*3.0
        const float exp_g = static_cast<float>(e + 1) * 3.0f;
        assert(std::fabs(yg[0] - exp_g) < 1e-3f);

        std::vector<float> yu(kOut, 0.0f);
        apply_pair_3d_expert_cpu(l4.moe_up, e, x, yu);
        // z0 = 0.75*2 = 1.5, z1 = 0.375*4 = 1.5; b0 = (e+1)*0.25, b1 = (e+1)*0.125 => acc = (e+1)*0.5625; eff=1.5
        const float exp_u = static_cast<float>(e + 1) * 0.5625f * 1.5f;
        assert(std::fabs(yu[0] - exp_u) < 1e-3f);
    }

    // 3. Load with preserve_q8_0=false and verify FP16 fallback on blk.9
    GgufLoraHost host_f16;
    assert(host_f16.load_from_file(path, kLayers, err, 0.5f, false) && err.empty());
    assert(!host_f16.layers[9].moe_gate.is_q8_0 && host_f16.layers[9].moe_gate.a_q8.empty());
    assert(!host_f16.layers[9].moe_up.is_q8_0 && host_f16.layers[9].moe_up.a_q8.empty());
    assert(host_f16.layers[9].moe_gate.a_f16.size() == static_cast<size_t>(a_elems));
    assert(host_f16.layers[9].moe_up.b_f16.size() == static_cast<size_t>(b_elems));

    // 4. Error handling: n_exp mismatch on ffn_gate_exps and ffn_up_exps must fail
    for (const char* suffix : {"ffn_gate_exps.weight", "ffn_up_exps.weight"}) {
        const std::string bad_path = dir + "/bad_exp_" + std::string(suffix) + ".gguf";
        const std::string base = "blk.2." + std::string(suffix);
        write_synth_gguf(
            bad_path,
            {{"adapter.lora.alpha", 6, 4.0}},
            {
                {base + ".lora_a", {kIn, kRank, 4}, 1, pack_f16(std::vector<float>(static_cast<size_t>(kIn) * kRank * 4, 0.0f))},
                {base + ".lora_b", {kRank, kOut, 2}, 1, pack_f16(std::vector<float>(static_cast<size_t>(kRank) * kOut * 2, 0.0f))},
            });
        GgufLoraInspectReport bad_rep;
        std::string bad_err;
        assert(!GgufLoraHost::inspect_file(bad_path, kLayers, bad_rep, bad_err) && !bad_err.empty());
        GgufLoraHost bad_host;
        bad_err.clear();
        assert(!bad_host.load_from_file(bad_path, kLayers, bad_err, 1.0f, true) && !bad_err.empty());
    }

    std::printf("[PASS] test_moe_gate_and_moe_up_targets (moe_gate=%d, moe_up=%d, moe_down=%d)\n",
                rep.moe_gate, rep.moe_up, rep.moe_down);
}

// ============================================================================
// Test 11: compute_cosine_overlap() on native Q8_0 pairs (2D, 3D MoE, mixed Q8_0/FP16)
// ============================================================================
void test_compute_cosine_overlap_native_q8_0(const std::string& dir) {
    using namespace strata::mix;

    constexpr int kLayers = 6;
    constexpr uint64_t kIn = 64;
    constexpr uint64_t kOut = 64;
    constexpr uint64_t kRank = 2;   // 64 * 2 = 128 elems (4 Q8_0 blocks)
    constexpr uint64_t kExp = 2;    // 2 * 2 * 64 = 256 elems (8 Q8_0 blocks)

    // 2D Adapter A: active on input dims 0..1, output dims 0..1
    std::vector<float> a_a(static_cast<size_t>(kRank * kIn), 0.0f);
    a_a[0 * kIn + 0] = 1.0f;
    a_a[1 * kIn + 1] = 1.0f;
    std::vector<float> a_b(static_cast<size_t>(kOut * kRank), 0.0f);
    a_b[0 * kRank + 0] = 2.0f;
    a_b[1 * kRank + 1] = 3.0f;

    // 2D Adapter B (orthogonal in A): input dims 32..33, same B
    std::vector<float> b_a_orth(static_cast<size_t>(kRank * kIn), 0.0f);
    b_a_orth[0 * kIn + 32] = 1.0f;
    b_a_orth[1 * kIn + 33] = 1.0f;

    // 3D MoE Adapter on moe_gate + moe_up (expert 0 vs expert 1)
    std::vector<float> moe_a_e0(static_cast<size_t>(kExp * kRank * kIn), 0.0f);
    std::vector<float> moe_b_e0(static_cast<size_t>(kExp * kOut * kRank), 0.0f);
    moe_a_e0[0 * kRank * kIn + 0] = 1.0f;
    moe_b_e0[0 * kOut * kRank + 0] = 2.0f;

    std::vector<float> moe_a_e1(static_cast<size_t>(kExp * kRank * kIn), 0.0f);
    std::vector<float> moe_b_e1(static_cast<size_t>(kExp * kOut * kRank), 0.0f);
    moe_a_e1[1 * kRank * kIn + 0] = 1.0f;
    moe_b_e1[1 * kOut * kRank + 0] = 2.0f;

    const std::string path_a = dir + "/cos_q8_a.gguf";
    const std::string path_orth = dir + "/cos_q8_orth.gguf";
    const std::string path_moe0 = dir + "/cos_q8_moe0.gguf";
    const std::string path_moe1 = dir + "/cos_q8_moe1.gguf";

    write_synth_gguf(
        path_a, {{"adapter.lora.alpha", 6, 2.0}},
        {
            {"blk.0.attn_q.weight.lora_a", {kIn, kRank}, 8, pack_q8_0(a_a)},
            {"blk.0.attn_q.weight.lora_b", {kRank, kOut}, 8, pack_q8_0(a_b)},
            {"blk.1.attn_output.weight.lora_a", {kIn, kRank}, 8, pack_q8_0(a_a)},
            {"blk.1.attn_output.weight.lora_b", {kRank, kOut}, 8, pack_q8_0(a_b)},
        });
    write_synth_gguf(
        path_orth, {{"adapter.lora.alpha", 6, 2.0}},
        {
            {"blk.0.attn_q.weight.lora_a", {kIn, kRank}, 8, pack_q8_0(b_a_orth)},
            {"blk.0.attn_q.weight.lora_b", {kRank, kOut}, 8, pack_q8_0(a_b)},
            {"blk.1.attn_output.weight.lora_a", {kIn, kRank}, 8, pack_q8_0(b_a_orth)},
            {"blk.1.attn_output.weight.lora_b", {kRank, kOut}, 8, pack_q8_0(a_b)},
        });
    write_synth_gguf(
        path_moe0, {{"adapter.lora.alpha", 6, 2.0}},
        {
            {"blk.2.ffn_gate_exps.weight.lora_a", {kIn, kRank, kExp}, 8, pack_q8_0(moe_a_e0)},
            {"blk.2.ffn_gate_exps.weight.lora_b", {kRank, kOut, kExp}, 8, pack_q8_0(moe_b_e0)},
            {"blk.2.ffn_up_exps.weight.lora_a",   {kIn, kRank, kExp}, 8, pack_q8_0(moe_a_e0)},
            {"blk.2.ffn_up_exps.weight.lora_b",   {kRank, kOut, kExp}, 8, pack_q8_0(moe_b_e0)},
        });
    write_synth_gguf(
        path_moe1, {{"adapter.lora.alpha", 6, 2.0}},
        {
            {"blk.2.ffn_gate_exps.weight.lora_a", {kIn, kRank, kExp}, 8, pack_q8_0(moe_a_e1)},
            {"blk.2.ffn_gate_exps.weight.lora_b", {kRank, kOut, kExp}, 8, pack_q8_0(moe_b_e1)},
            {"blk.2.ffn_up_exps.weight.lora_a",   {kIn, kRank, kExp}, 8, pack_q8_0(moe_a_e1)},
            {"blk.2.ffn_up_exps.weight.lora_b",   {kRank, kOut, kExp}, 8, pack_q8_0(moe_b_e1)},
        });

    GgufLoraHost ha_q8, ha_q8_neg, ha_f16, horth_q8, hmoe0_q8, hmoe1_q8, hmoe0_f16;
    std::string err;
    assert(ha_q8.load_from_file(path_a, kLayers, err, 1.0f, true) && err.empty());
    assert(ha_q8_neg.load_from_file(path_a, kLayers, err, -1.0f, true) && err.empty());
    assert(ha_f16.load_from_file(path_a, kLayers, err, 1.0f, false) && err.empty());
    assert(horth_q8.load_from_file(path_orth, kLayers, err, 1.0f, true) && err.empty());
    assert(hmoe0_q8.load_from_file(path_moe0, kLayers, err, 1.0f, true) && err.empty());
    assert(hmoe1_q8.load_from_file(path_moe1, kLayers, err, 1.0f, true) && err.empty());
    assert(hmoe0_f16.load_from_file(path_moe0, kLayers, err, 1.0f, false) && err.empty());

    // Confirm native Q8_0 storage is active (no FP16 materialization)
    assert(ha_q8.layers[0].attn_q.is_q8_0 && ha_q8.layers[0].attn_q.a_f16.empty());
    assert(!ha_f16.layers[0].attn_q.is_q8_0 && ha_f16.layers[0].attn_q.a_q8.empty());
    assert(hmoe0_q8.layers[2].moe_gate.is_q8_0 && hmoe0_q8.layers[2].moe_up.is_q8_0);

    // 1. Identical native Q8_0 => 1.0
    const double cos_q8_id = GgufLoraHost::compute_cosine_overlap(ha_q8, ha_q8);
    assert(std::fabs(cos_q8_id - 1.0) < 1e-6);

    // 2. Negated native Q8_0 => -1.0
    const double cos_q8_neg = GgufLoraHost::compute_cosine_overlap(ha_q8, ha_q8_neg);
    assert(std::fabs(cos_q8_neg - (-1.0)) < 1e-6);

    // 3. Orthogonal native Q8_0 => 0.0
    const double cos_q8_orth = GgufLoraHost::compute_cosine_overlap(ha_q8, horth_q8);
    assert(std::fabs(cos_q8_orth) < 1e-6);

    // 4. Mixed native Q8_0 vs FP16 fallback of same file => 1.0
    const double cos_mixed = GgufLoraHost::compute_cosine_overlap(ha_q8, ha_f16);
    assert(std::fabs(cos_mixed - 1.0) < 1e-6);

    // 5. Native Q8_0 3D moe_gate + moe_up: identical = 1.0, mixed Q8/FP16 = 1.0, disjoint experts = 0.0
    const double cos_moe_id = GgufLoraHost::compute_cosine_overlap(hmoe0_q8, hmoe0_q8);
    const double cos_moe_mixed = GgufLoraHost::compute_cosine_overlap(hmoe0_q8, hmoe0_f16);
    const double cos_moe_disjoint = GgufLoraHost::compute_cosine_overlap(hmoe0_q8, hmoe1_q8);
    assert(std::fabs(cos_moe_id - 1.0) < 1e-6);
    assert(std::fabs(cos_moe_mixed - 1.0) < 1e-6);
    assert(std::fabs(cos_moe_disjoint) < 1e-6);

    // 6. Per-layer dynamic scale masking on native Q8_0 pairs
    GgufLoraHost m1 = ha_q8;
    GgufLoraHost m2 = ha_q8;
    m1.set_layer_scale(0, 0.0f);
    m2.set_layer_scale(1, 0.0f);
    assert(std::fabs(GgufLoraHost::compute_cosine_overlap(m1, m2)) < 1e-6);

    std::printf("[PASS] test_compute_cosine_overlap_native_q8_0 (id=%.4f, neg=%.4f, orth=%.4f, mixed=%.4f, moe_id=%.4f)\n",
                cos_q8_id, cos_q8_neg, cos_q8_orth, cos_mixed, cos_moe_id);
}

// ============================================================================
// Test 12: STRATA_MIX_LORA_LAYER_SCALES parsing and GgufLoraHost::apply_layer_scale_spec
// ============================================================================
void test_layer_scale_spec_parsing() {
    using strata::mix::GgufLoraHost;
    using strata::mix::parse_mix_lora_layer_scales;

    // 1. Direct parser verification: single-layer, range, whitespace, multi-segment, negative scale
    {
        std::vector<std::tuple<int, int, float>> ranges;
        parse_mix_lora_layer_scales(" 8 : 0.5 ; 27-39 : 1.2 ; 30 : -0.25 ", ranges);
        assert(ranges.size() == 3);
        assert(std::get<0>(ranges[0]) == 8 && std::get<1>(ranges[0]) == 8 &&
               std::fabs(std::get<2>(ranges[0]) - 0.5f) < 1e-6f);
        assert(std::get<0>(ranges[1]) == 27 && std::get<1>(ranges[1]) == 39 &&
               std::fabs(std::get<2>(ranges[1]) - 1.2f) < 1e-6f);
        assert(std::get<0>(ranges[2]) == 30 && std::get<1>(ranges[2]) == 30 &&
               std::fabs(std::get<2>(ranges[2]) - (-0.25f)) < 1e-6f);

        // Reusing output vector must clear prior entries
        parse_mix_lora_layer_scales("", ranges);
        assert(ranges.empty());
    }

    // 2. Invalid/malformed/non-finite segments ignored safely while valid neighbors survive
    {
        std::vector<std::tuple<int, int, float>> ranges;
        parse_mix_lora_layer_scales(
            " ; bad ; :1.0 ; 5: ; 0:nan ; 1:inf ; 2:-inf ; 3:abc ; 4:1.0extra ; "
            "-1:0.5 ; 10-5:0.5 ; 1-2-3:0.5 ; 0:1.0:2.0 ; 99999999999999999999:1.0 ; 6:0.75 ; 12-14:0.0 ",
            ranges);
        assert(ranges.size() == 2);
        assert(std::get<0>(ranges[0]) == 6 && std::get<1>(ranges[0]) == 6 &&
               std::fabs(std::get<2>(ranges[0]) - 0.75f) < 1e-6f);
        assert(std::get<0>(ranges[1]) == 12 && std::get<1>(ranges[1]) == 14 &&
               std::fabs(std::get<2>(ranges[1]) - 0.0f) < 1e-6f);
    }

    // 3. GgufLoraHost::apply_layer_scale_spec single-layer & range & multi-segment
    {
        constexpr int kLayers = 40;
        GgufLoraHost host;
        host.layers.resize(static_cast<size_t>(kLayers));
        host.layer_scales.assign(static_cast<size_t>(kLayers), 1.0f);

        // Single-layer
        host.apply_layer_scale_spec("8:0.5");
        assert(std::fabs(host.get_layer_scale(7) - 1.0f) < 1e-6f);
        assert(std::fabs(host.get_layer_scale(8) - 0.5f) < 1e-6f);
        assert(std::fabs(host.get_layer_scale(9) - 1.0f) < 1e-6f);

        // Multi-segment ranges covering full 0..39 stack
        host.apply_layer_scale_spec("18-39:1.0;0-17:0.0");
        for (int il = 0; il <= 17; ++il) {
            assert(std::fabs(host.get_layer_scale(il) - 0.0f) < 1e-6f);
        }
        for (int il = 18; il <= 39; ++il) {
            assert(std::fabs(host.get_layer_scale(il) - 1.0f) < 1e-6f);
        }

        // Mixed single + range + later override + whitespace + out-of-bounds upper clamp
        host.apply_layer_scale_spec(" 8 : 0.5 ; 27 - 39 : 1.2 ; 30 : 0.25 ; 38-99:0.75 ");
        assert(host.layer_scales.size() == static_cast<size_t>(kLayers));
        assert(std::fabs(host.get_layer_scale(8) - 0.5f) < 1e-6f);
        for (int il = 27; il <= 37; ++il) {
            const float expected = (il == 30) ? 0.25f : 1.2f;
            assert(std::fabs(host.get_layer_scale(il) - expected) < 1e-6f);
        }
        assert(std::fabs(host.get_layer_scale(38) - 0.75f) < 1e-6f);
        assert(std::fabs(host.get_layer_scale(39) - 0.75f) < 1e-6f);

        // Invalid inputs leave existing layer scales untouched
        const std::vector<float> snapshot = host.layer_scales;
        host.apply_layer_scale_spec("");
        host.apply_layer_scale_spec(" ; ; ");
        host.apply_layer_scale_spec("invalid;0:nan;1:inf;2:-inf;-3:0.5;20-10:0.5;5:abc;7:1.0:2.0");
        assert(host.layer_scales == snapshot);
    }

    std::printf("[PASS] test_layer_scale_spec_parsing\n");
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const std::string dir = (fs::temp_directory_path() / "strata_mix_lora_q8_inspect_test").string();
    fs::remove_all(dir);
    fs::create_directories(dir);

    test_q8_0_loading_and_accuracy(dir);
    test_per_tensor_alpha_overrides(dir);
    test_inspect_file_comprehensive(dir);
    test_inspect_file_error_handling(dir);
    test_sparse_layer_rft_and_omp_v3_stacking(dir);
    test_openuncensored_blk8_33_moe_and_stacking(dir);
    test_active_layer_mask_and_q8_vram(dir);
    test_per_layer_scale_mask_and_is_active(dir);
    test_compute_cosine_overlap(dir);
    test_moe_gate_and_moe_up_targets(dir);
    test_compute_cosine_overlap_native_q8_0(dir);
    test_layer_scale_spec_parsing();

    fs::remove_all(dir);
    std::printf("ALL C++ LORA Q8_0 & INSPECT TESTS PASSED\n");
    return 0;
}
