// Hardware-free C++17 unit tests for multi-LoRA GGUF loading, fused attn_qkv_gate
// splitting (wolfiesch/Qwen4-35B-A3B-omp-v3-lora), BF16/F16/F32 decoding, alpha/rank
// scaling, and additive multi-adapter stacking (OS-Software + omp-v3).

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "mix_gguf_lora.hpp"

namespace {

float f32_from_f16_bits(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

uint16_t bf16_bits_from_f32(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(float));
    return static_cast<uint16_t>(bits >> 16);
}

struct SynthTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ttype;  // 0=F32, 1=F16, 30=BF16
    std::vector<uint8_t> raw;
};

void write_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_f32(std::ofstream& f, float v)    { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_str(std::ofstream& f, const std::string& s) {
    write_u64(f, s.size());
    if (!s.empty()) f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void write_synth_gguf(const std::string& path, float alpha, bool include_alpha,
                      const std::vector<SynthTensor>& tensors) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    assert(f.good());
    f.write("GGUF", 4);
    write_u32(f, 3);
    write_u64(f, tensors.size());
    write_u64(f, include_alpha ? 2 : 1);

    // KV 1: general.alignment = 32
    write_str(f, "general.alignment");
    write_u32(f, 4);
    write_u32(f, 32);

    if (include_alpha) {
        write_str(f, "adapter.lora.alpha");
        write_u32(f, 6);
        write_f32(f, alpha);
    }

    uint64_t offset = 0;
    std::vector<uint64_t> offsets;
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
        f.write(reinterpret_cast<const char*>(tensors[i].raw.data()),
                static_cast<std::streamsize>(tensors[i].raw.size()));
        written += tensors[i].raw.size();
    }
    f.flush();
    assert(f.good());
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

std::vector<uint8_t> pack_f32(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 4);
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

// Compute y += eff_scale * B(A x) using FP16-stored GgufLoraPairHost
void apply_pair_cpu(const strata::mix::GgufLoraPairHost& p, const std::vector<float>& x, std::vector<float>& y) {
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

void test_env_parser() {
    auto s0 = strata::mix::parse_lora_env_specs(nullptr);
    assert(s0.empty());
    auto s1 = strata::mix::parse_lora_env_specs("  /models/ja.gguf@1.0 ; /models/omp-v3.gguf@0.75 ; /models/bare.gguf ");
    assert(s1.size() == 3);
    assert(s1[0].path == "/models/ja.gguf" && std::fabs(s1[0].scale - 1.0f) < 1e-6f);
    assert(s1[1].path == "/models/omp-v3.gguf" && std::fabs(s1[1].scale - 0.75f) < 1e-6f);
    assert(s1[2].path == "/models/bare.gguf" && std::fabs(s1[2].scale - 1.0f) < 1e-6f);
    std::printf("[PASS] test_env_parser\n");
}

void test_omp_v3_fused_split_and_stacking() {
    namespace fs = std::filesystem;
    const std::string dir = (fs::temp_directory_path() / "strata_mix_multi_lora_test").string();
    fs::create_directories(dir);
    const std::string omp_path = dir + "/omp_v3_synth.gguf";
    const std::string ja_path = dir + "/os_ja_synth.gguf";

    // --- 1. Build synthetic omp-v3 GGUF (alpha=32.0, F16, fused attn_qkv_gate r=32 -> 12288) ---
    constexpr int K = 16;
    constexpr int R_FUSED = 32;
    constexpr int R_STD = 16;
    constexpr int QKV_OUT = 8192;
    constexpr int Z_OUT = 4096;
    constexpr int FUSED_OUT = QKV_OUT + Z_OUT;

    std::vector<float> a_fused(static_cast<size_t>(R_FUSED) * K, 0.0f);
    for (int r = 0; r < R_FUSED; ++r) {
        a_fused[static_cast<size_t>(r) * K + (r % K)] = (r < 16) ? 0.5f : -0.25f;
    }
    std::vector<float> b_fused(static_cast<size_t>(FUSED_OUT) * R_FUSED, 0.0f);
    // First half (qkv) uses ranks 0..15, second half (z) uses ranks 16..31 (block-diagonal like omp-lora)
    b_fused[0 * R_FUSED + 0] = 2.0f;            // qkv row 0
    b_fused[100 * R_FUSED + 3] = 1.5f;          // qkv row 100
    b_fused[(QKV_OUT + 0) * R_FUSED + 16] = 4.0f;   // z row 0
    b_fused[(QKV_OUT + 7) * R_FUSED + 19] = -2.0f;  // z row 7

    std::vector<float> a_out(static_cast<size_t>(R_STD) * 8, 0.0f);
    std::vector<float> b_out(static_cast<size_t>(8) * R_STD, 0.0f);
    a_out[0 * 8 + 0] = 1.0f;
    b_out[0 * R_STD + 0] = 0.5f;

    std::vector<SynthTensor> omp_tensors = {
        {"blk.0.attn_qkv_gate.weight.lora_a", {K, R_FUSED}, 1, pack_f16(a_fused)},
        {"blk.0.attn_qkv_gate.weight.lora_b", {R_FUSED, FUSED_OUT}, 1, pack_f16(b_fused)},
        {"blk.0.ssm_out.weight.lora_a", {8, R_STD}, 1, pack_f16(a_out)},
        {"blk.0.ssm_out.weight.lora_b", {R_STD, 8}, 1, pack_f16(b_out)},
        {"blk.3.attn_q.weight.lora_a", {8, R_STD}, 1, pack_f16(a_out)},
        {"blk.3.attn_q.weight.lora_b", {R_STD, 8}, 1, pack_f16(b_out)},
        {"blk.3.ffn_gate_shexp.weight.lora_a", {8, R_STD}, 1, pack_f16(a_out)},
        {"blk.3.ffn_gate_shexp.weight.lora_b", {R_STD, 8}, 1, pack_f16(b_out)},
        {"blk.3.ffn_up_shexp.weight.lora_a", {8, R_STD}, 1, pack_f16(a_out)},
        {"blk.3.ffn_up_shexp.weight.lora_b", {R_STD, 8}, 1, pack_f16(b_out)},
        {"blk.3.ffn_down_shexp.weight.lora_a", {8, R_STD}, 1, pack_f16(a_out)},
        {"blk.3.ffn_down_shexp.weight.lora_b", {R_STD, 8}, 1, pack_f16(b_out)},
    };
    write_synth_gguf(omp_path, 32.0f, true, omp_tensors);

    // --- 2. Build synthetic OS-Software JA GGUF (alpha=0.0 pre-baked, BF16 + F32) ---
    std::vector<float> a_ja(static_cast<size_t>(4) * 8, 0.0f);
    std::vector<float> b_ja(static_cast<size_t>(8) * 4, 0.0f);
    a_ja[0 * 8 + 0] = 1.0f;
    b_ja[0 * 4 + 0] = 3.0f;

    std::vector<SynthTensor> ja_tensors = {
        {"blk.0.ssm_out.weight.lora_a", {8, 4}, 30, pack_bf16(a_ja)},   // BF16 -> F16
        {"blk.0.ssm_out.weight.lora_b", {4, 8}, 0, pack_f32(b_ja)},     // F32 -> F16
        {"output.weight.lora_a", {8, 4}, 1, pack_f16(a_ja)},
        {"output.weight.lora_b", {4, 8}, 1, pack_f16(b_ja)},
    };
    write_synth_gguf(ja_path, 0.0f, false, ja_tensors);

    // --- 3. Load both adapters with independent scales ---
    strata::mix::GgufLoraHost omp_host, ja_host;
    std::string err;
    assert(omp_host.load_from_file(omp_path, 40, err, 0.8f));
    assert(ja_host.load_from_file(ja_path, 40, err, 1.0f));

    // Verify fused split metadata & scaling
    assert(omp_host.split_fused_count == 1);
    assert(omp_host.layers[0].gdn_qkv.valid());
    assert(omp_host.layers[0].gdn_z.valid());
    assert(omp_host.layers[0].gdn_qkv.rank == 32);
    assert(omp_host.layers[0].gdn_z.rank == 32);
    assert(omp_host.layers[0].gdn_qkv.n_out == 8192);
    assert(omp_host.layers[0].gdn_z.n_out == 4096);
    // alpha=32, rank=32, user_scale=0.8 -> eff_scale = 0.8 * 32 / 32 = 0.8
    assert(std::fabs(omp_host.layers[0].gdn_qkv.eff_scale - 0.8f) < 1e-6f);
    assert(std::fabs(omp_host.layers[0].gdn_z.eff_scale - 0.8f) < 1e-6f);
    // alpha=32, rank=16, user_scale=0.8 -> eff_scale = 0.8 * 32 / 16 = 1.6
    assert(std::fabs(omp_host.layers[0].attn_out.eff_scale - 1.6f) < 1e-6f);
    assert(omp_host.layers[3].attn_q.valid());
    assert(omp_host.layers[3].sh_gate.valid());
    assert(omp_host.layers[3].sh_up.valid());
    assert(omp_host.layers[3].sh_down.valid());

    // Verify JA pre-baked scaling (alpha=0 -> eff_scale = user_scale = 1.0)
    assert(ja_host.lm_head.valid());
    assert(std::fabs(ja_host.lm_head.eff_scale - 1.0f) < 1e-6f);
    assert(ja_host.layers[0].attn_out.valid());
    assert(std::fabs(ja_host.layers[0].attn_out.eff_scale - 1.0f) < 1e-6f);

    // Numerical check on split gdn_qkv and gdn_z
    std::vector<float> x16(K, 0.0f);
    x16[0] = 2.0f;
    x16[3] = 4.0f;
    std::vector<float> y_qkv(QKV_OUT, 0.0f);
    std::vector<float> y_z(Z_OUT, 0.0f);
    apply_pair_cpu(omp_host.layers[0].gdn_qkv, x16, y_qkv);
    apply_pair_cpu(omp_host.layers[0].gdn_z, x16, y_z);
    // qkv[0] = 0.8 * (2.0 * (0.5 * 2.0)) = 1.6
    assert(std::fabs(y_qkv[0] - 1.6f) < 1e-3f);
    // qkv[100] = 0.8 * (1.5 * (0.5 * 4.0)) = 2.4
    assert(std::fabs(y_qkv[100] - 2.4f) < 1e-3f);
    // z[0] = 0.8 * (4.0 * (-0.25 * 2.0)) = -1.6
    assert(std::fabs(y_z[0] - (-1.6f)) < 1e-3f);
    // z[7] = 0.8 * (-2.0 * (-0.25 * 4.0)) = +1.6
    assert(std::fabs(y_z[7] - 1.6f) < 1e-3f);

    // Numerical check on additive stacking (JA + omp-v3 on blk.0.ssm_out)
    std::vector<float> x8(8, 0.0f);
    x8[0] = 2.0f;
    std::vector<float> y_stack(8, 10.0f);  // base W0*x = 10.0
    apply_pair_cpu(ja_host.layers[0].attn_out, x8, y_stack);   // + 1.0 * (3.0 * (1.0 * 2.0)) = +6.0
    apply_pair_cpu(omp_host.layers[0].attn_out, x8, y_stack);  // + 1.6 * (0.5 * (1.0 * 2.0)) = +1.6
    assert(std::fabs(y_stack[0] - 17.6f) < 1e-3f);

    fs::remove_all(dir);
    std::printf("[PASS] test_omp_v3_fused_split_and_stacking\n");
}

}  // namespace

int main() {
    test_env_parser();
    test_omp_v3_fused_split_and_stacking();
    std::printf("ALL C++ MULTI-LORA TESTS PASSED\n");
    return 0;
}
