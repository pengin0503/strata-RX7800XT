// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
//
// Standalone RTX 3060 (sm_86) FFN correctness + bandwidth microbenchmark using
// REAL weights sliced from Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf.

#include "cuda_ffn_sm86.hpp"
#include "strata/quant/iq4nl_codebook.h"
#include "kfd_hetero_2gpu.hpp"
#include "glimmer_config.hpp"
#include "glimmer_weight_loader.hpp"

#include "strata/quant/fp16.hpp"
#include "strata/quant/strata-quant-common.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <set>
#include <string>
#include <vector>

using namespace strata::kfd::cuda_ffn;
using namespace strata::glimmer;

namespace {

using strata::quant::fp16_to_fp32;
using strata::quant::fp32_to_fp16;

static void get_scale_min_k4_host(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6u) << 4u);
        m = (q[j + 4] >> 4u) | ((q[j] >> 6u) << 4u);
    }
}

static void dequant_row_host(const uint8_t* row_ptr, uint32_t qt, int K, float* out) {
    const int nb = K / 256;
    if (qt == kGgmlIq3Xxs) {
        for (int kb = 0; kb < nb; ++kb) {
            const uint8_t* blk = row_ptr + kb * 98;
            uint16_t d_bits; std::memcpy(&d_bits, blk, 2);
            const float d = fp16_to_fp32(d_bits);
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t aux; std::memcpy(&aux, blk + 66 + ib * 4, 4);
                const float db = d * (0.25f + 0.5f * static_cast<float>(aux >> 28));
                for (int l = 0; l < 4; ++l) {
                    const uint8_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 0x7Fu];
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t g = iq3xxs_grid[blk[2 + ib * 8 + l * 2 + h]];
                        for (int j = 0; j < 4; ++j) {
                            const float mag = static_cast<float>((g >> (8 * j)) & 0xFFu);
                            const bool neg = ((signs >> (h * 4 + j)) & 1u) != 0;
                            out[kb * 256 + ib * 32 + l * 8 + h * 4 + j] = neg ? (-db * mag) : (db * mag);
                        }
                    }
                }
            }
        }
    } else if (qt == kGgmlIq3S) {
        for (int kb = 0; kb < nb; ++kb) {
            const uint8_t* blk = row_ptr + kb * 110;
            uint16_t d_bits; std::memcpy(&d_bits, blk, 2);
            const float d = fp16_to_fp32(d_bits);
            uint32_t sc32; std::memcpy(&sc32, blk + 106, 4);
            for (int ib = 0; ib < 8; ++ib) {
                const int sc = static_cast<int>((sc32 >> (ib * 4)) & 0xFu);
                const float db = d * static_cast<float>(1 + 2 * sc);
                const uint8_t qh_b = blk[66 + ib];
                for (int q_i = 0; q_i < 8; ++q_i) {
                    const uint32_t idx = blk[2 + ib * 8 + q_i] | (((qh_b >> q_i) & 1u) << 8);
                    const uint32_t g = iq3s_grid[idx];
                    const uint8_t sb = (blk[74 + ib * 4 + (q_i >> 1)] >> ((q_i & 1) * 4)) & 0xFu;
                    for (int j = 0; j < 4; ++j) {
                        const float mag = static_cast<float>((g >> (8 * j)) & 0xFFu);
                        const bool neg = ((sb >> j) & 1u) != 0;
                        out[kb * 256 + ib * 32 + q_i * 4 + j] = neg ? (-db * mag) : (db * mag);
                    }
                }
            }
        }
    } else if (qt == kGgmlQ4K || qt == kGgmlQ5K) {
        const bool is_q5 = (qt == kGgmlQ5K);
        const size_t bsz = is_q5 ? 176 : 144;
        for (int kb = 0; kb < nb; ++kb) {
            const uint8_t* blk = row_ptr + kb * bsz;
            uint16_t db, mb; std::memcpy(&db, blk, 2); std::memcpy(&mb, blk + 2, 2);
            const float d = fp16_to_fp32(db), dmin = fp16_to_fp32(mb);
            const uint8_t* sc_p = blk + 4;
            const uint8_t* qh = is_q5 ? (blk + 16) : nullptr;
            const uint8_t* qs = is_q5 ? (blk + 48) : (blk + 16);
            for (int j64 = 0; j64 < 4; ++j64) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4_host(2 * j64, sc_p, sc0, m0);
                get_scale_min_k4_host(2 * j64 + 1, sc_p, sc1, m1);
                for (int l = 0; l < 32; ++l) {
                    const uint8_t q = qs[j64 * 32 + l];
                    const uint32_t q0 = (q & 0xFu) | (is_q5 ? (((qh[l] >> (2 * j64)) & 1u) << 4) : 0u);
                    const uint32_t q1 = (q >> 4)   | (is_q5 ? (((qh[l] >> (2 * j64 + 1)) & 1u) << 4) : 0u);
                    out[kb * 256 + j64 * 64 + l]      = d * static_cast<float>(sc0) * static_cast<float>(q0) - dmin * static_cast<float>(m0);
                    out[kb * 256 + j64 * 64 + 32 + l] = d * static_cast<float>(sc1) * static_cast<float>(q1) - dmin * static_cast<float>(m1);
                }
            }
        }
    } else if(qt==kGgmlQ8_0||qt==kGgmlQ4_0||qt==kGgmlIq4Nl||qt==kGgmlQ4_1) {
        constexpr int8_t lut[16]={STRATA_IQ4NL_CODEBOOK_VALUES};
        const bool q8=qt==kGgmlQ8_0,affine=qt==kGgmlQ4_1;
        const int bytes=q8?34:affine?20:18;
        for(int b=0;b<K/32;++b) {
            const auto* blk=row_ptr+static_cast<size_t>(b)*bytes;
            uint16_t bits;std::memcpy(&bits,blk,2);
            const float d=(bits&0x7c00u)==0x7c00u?0.0f:fp16_to_fp32(bits);
            float min=0;
            if(affine){std::memcpy(&bits,blk+2,2);min=(bits&0x7c00u)==0x7c00u?0.f:fp16_to_fp32(bits);}
            for(int k=0;k<32;++k) {
                const int q=blk[(affine?4:2)+(q8?k:k%16)],nib=(q>>(4*(k/16)))&15;
                const int signed_q=q8?(q<128?q:q-256):affine?nib:qt==kGgmlIq4Nl?lut[nib]:nib-8;
                out[b*32+k]=fp16_to_fp32(fp32_to_fp16(affine?std::fma(d,float(signed_q),min):d*float(signed_q)));
            }
        }
    } else if (qt == kGgmlQ6K) {
        for (int kb = 0; kb < nb; ++kb) {
            const uint8_t* blk = row_ptr + kb * 210;
            const uint8_t* ql  = blk;
            const uint8_t* qh  = blk + 128;
            const int8_t*  sc  = reinterpret_cast<const int8_t*>(blk + 192);
            uint16_t d_bits; std::memcpy(&d_bits, blk + 208, 2);
            const float d = fp16_to_fp32(d_bits);
            for (int n = 0; n < 2; ++n) {
                const uint8_t* ql_n = ql + n * 64;
                const uint8_t* qh_n = qh + n * 32;
                const int8_t*  sc_n = sc + n * 8;
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = static_cast<int>((ql_n[l + 0]  & 0x0Fu) | (((qh_n[l] >> 0) & 3u) << 4)) - 32;
                    const int q2 = static_cast<int>((ql_n[l + 32] & 0x0Fu) | (((qh_n[l] >> 2) & 3u) << 4)) - 32;
                    const int q3 = static_cast<int>((ql_n[l + 0]  >> 4)    | (((qh_n[l] >> 4) & 3u) << 4)) - 32;
                    const int q4 = static_cast<int>((ql_n[l + 32] >> 4)    | (((qh_n[l] >> 6) & 3u) << 4)) - 32;
                    out[kb * 256 + n * 128 + l + 0]  = d * static_cast<float>(sc_n[is + 0]) * static_cast<float>(q1);
                    out[kb * 256 + n * 128 + l + 32] = d * static_cast<float>(sc_n[is + 2]) * static_cast<float>(q2);
                    out[kb * 256 + n * 128 + l + 64] = d * static_cast<float>(sc_n[is + 4]) * static_cast<float>(q3);
                    out[kb * 256 + n * 128 + l + 96] = d * static_cast<float>(sc_n[is + 6]) * static_cast<float>(q4);
                }
            }
        }
    }
}

static void slice_down_rows(const uint8_t* full_down, uint32_t qt, int H, int nb_total, int nb_amd,
                            std::vector<uint8_t>& out_nv) {
    const size_t bb = raw_block_bytes(qt);
    const int nb_nv = nb_total - nb_amd;
    out_nv.resize(static_cast<size_t>(H) * nb_nv * bb);
    const size_t row_full_b = static_cast<size_t>(nb_total) * bb;
    const size_t row_nv_b   = static_cast<size_t>(nb_nv) * bb;
    const size_t off_b      = static_cast<size_t>(nb_amd) * bb;
    for (int r = 0; r < H; ++r) {
        std::memcpy(out_nv.data() + static_cast<size_t>(r) * row_nv_b,
                    full_down + static_cast<size_t>(r) * row_full_b + off_b,
                    row_nv_b);
    }
}

static void cpu_ref_ffn(
    const uint8_t* raw_g, uint32_t qt_g,
    const uint8_t* raw_u, uint32_t qt_u,
    const uint8_t* raw_d, uint32_t qt_d,
    int M, int H, int I_nv,
    const int8_t* x_i8, const float* x_sc,
    std::vector<float>& y_ref) {
    // Reconstruct dequantized X from (x_i8, x_sc) to match exact input sent to GPU
    std::vector<float> X(static_cast<size_t>(M) * H);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < H; ++k) {
            X[m * H + k] = static_cast<float>(x_i8[m * H + k]) * x_sc[(k >> 5) * M + m];
        }
    }
    const size_t rg_b = static_cast<size_t>(H / 256) * raw_block_bytes(qt_g);
    const size_t ru_b = static_cast<size_t>(H / 256) * raw_block_bytes(qt_u);
    const size_t rd_b = static_cast<size_t>(I_nv / 256) * raw_block_bytes(qt_d);

    std::vector<float> wrow(std::max(H, I_nv));
    std::vector<float> h(static_cast<size_t>(M) * I_nv, 0.0f);
    for (int n = 0; n < I_nv; ++n) {
        dequant_row_host(raw_g + n * rg_b, qt_g, H, wrow.data());
        std::vector<float> g_val(M, 0.0f);
        for (int m = 0; m < M; ++m) {
            double s = 0.0;
            for (int k = 0; k < H; ++k) {
                const float x=X[m*H+k];
                s+=static_cast<double>(wrow[k])*((qt_g==kGgmlQ8_0||qt_g==kGgmlQ4_0||qt_g==kGgmlIq4Nl||qt_g==kGgmlQ4_1)?fp16_to_fp32(fp32_to_fp16(x)):x);
            }
            g_val[m] = static_cast<float>(s);
        }
        dequant_row_host(raw_u + n * ru_b, qt_u, H, wrow.data());
        for (int m = 0; m < M; ++m) {
            double s = 0.0;
            for (int k = 0; k < H; ++k) {
                const float x=X[m*H+k];
                s+=static_cast<double>(wrow[k])*((qt_u==kGgmlQ8_0||qt_u==kGgmlQ4_0||qt_u==kGgmlIq4Nl||qt_u==kGgmlQ4_1)?fp16_to_fp32(fp32_to_fp16(x)):x);
            }
            const float u_val = static_cast<float>(s);
            const float g = g_val[m];
            h[m * I_nv + n] = (g / (1.0f + std::exp(-g))) * u_val;
        }
    }

    // Match intermediate quantization (per-32 i8 for IQ3 down, FP16 for Q4K/Q5K down)
    const bool is_iq3_down = (qt_d == kGgmlIq3Xxs || qt_d == kGgmlIq3S);
    if (is_iq3_down) {
        for (int m = 0; m < M; ++m) {
            for (int blk = 0; blk < I_nv / 32; ++blk) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(h[m * I_nv + blk * 32 + j]));
                const float d = (amax > 0.f) ? (amax / 127.f) : 0.f;
                const float id = (amax > 0.f) ? (127.f / amax) : 0.f;
                for (int j = 0; j < 32; ++j) {
                    int q = static_cast<int>(std::nearbyint(h[m * I_nv + blk * 32 + j] * id));
                    q = std::clamp(q, -127, 127);
                    h[m * I_nv + blk * 32 + j] = static_cast<float>(q) * d;
                }
            }
        }
    } else {
        for (auto& v : h) v = fp16_to_fp32(fp32_to_fp16(v));
    }

    y_ref.assign(static_cast<size_t>(M) * H, 0.0f);
    for (int r = 0; r < H; ++r) {
        dequant_row_host(raw_d + r * rd_b, qt_d, I_nv, wrow.data());
        for (int m = 0; m < M; ++m) {
            double s = 0.0;
            for (int k = 0; k < I_nv; ++k) s += static_cast<double>(wrow[k]) * h[m * I_nv + k];
            y_ref[m * H + r] = static_cast<float>(s);
        }
    }
}

static bool valid_projection(float value, uint16_t actual) {
    return (actual & 0x7c00u) != 0x7c00u && fp32_to_fp16(value) == actual;
}

static bool test_projection_rounding() {
    for (unsigned i = 0; i <= 0xffffu; ++i) {
        const auto h = static_cast<uint16_t>(i);
        if (valid_projection(fp16_to_fp32(h), h) != ((h & 0x7c00u) != 0x7c00u)) {
            std::cerr << "[FAIL] FP16 round trip at bits=" << i << "\n";
            return false;
        }
    }
    return valid_projection(0x1p-25f, 0) && valid_projection(-0x1.8p-24f, 0x8002)
        && valid_projection(1.0f + 0x1p-11f, 0x3c00)
        && !valid_projection(1.0f, 0x3c01) && !valid_projection(65520.0f, 0x7c00);
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        if (!test_projection_rounding()) return 1;
        std::cout << "[PASS] CPU projection rounding\n";
        return 0;
    }
    std::string model_path = "/home/pengin0503/muse-glimmer-1.5/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf";
    int split_blocks = 24; // 24 * 256 = 6144 (~30.8%)
    bool lm_only = false;
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if (a == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--split-blocks" && i + 1 < argc) split_blocks = std::stoi(argv[++i]);
        else if (a == "--lm-only") lm_only = true;
    }

    auto dev = CudaFfnEngine::probe(0);
    if (!dev.available) {
        std::cerr << "[FAIL] No CUDA device detected\n";
        return 1;
    }
    std::cout << "[CUDA PROBE] " << dev.name << " sm_" << dev.cc_major << dev.cc_minor
              << " (" << dev.sm_count << " SMs, "
              << (static_cast<double>(dev.free_vram_bytes) / (1024.0 * 1024.0)) << " / "
              << (static_cast<double>(dev.total_vram_bytes) / (1024.0 * 1024.0)) << " MiB free)\n";

    loader::GlimmerModelWeightMap wmap;
    std::string err;
    if (!wmap.load_file(model_path, loader::ArtifactKind::kTargetModel, err)) {
        std::cerr << "[FAIL] GGUF load: " << err << "\n";
        return 1;
    }

    constexpr int32_t H = GlimmerConfig::kHiddenSize;       // 6656
    constexpr int32_t I = GlimmerConfig::kIntermediateSize; // 19968
    const int32_t nb_total = I / 256;                       // 78
    if (split_blocks < 1 || split_blocks > nb_total - 4) {
        std::cerr << "[FAIL] --split-blocks must leave at least four blocks on AMD\n";
        return 1;
    }
    const int32_t I_nv     = split_blocks * 256;
    const int32_t I_amd    = I - I_nv;
    const int32_t nb_amd   = I_amd / 256;
    std::cout << "[SPLIT] H=" << H << " I=" << I << " -> I_amd=" << I_amd
              << " (" << (100.0 * I_amd / I) << "%) | I_nv=" << I_nv
              << " (" << (100.0 * I_nv / I) << "%)\n";

    // Fast --lm-only path: benchmark & CPU-verify 70/30 Q6_K LM-Head in ~2 seconds!
    if (lm_only) {
        const auto* t_out = wmap.find("output.weight");
        if (!t_out || static_cast<uint32_t>(t_out->ggml_type) != kGgmlQ6K) {
            std::cerr << "[FAIL] output.weight missing or not Q6_K\n";
            return 1;
        }
        const size_t row_bytes = static_cast<size_t>(H / 256) * raw_block_bytes(kGgmlQ6K);
        const int32_t V_total = static_cast<int32_t>(t_out->byte_size / row_bytes);
        const int32_t V_amd   = ((V_total * 70 / 100) / 128) * 128;
        const int32_t V_nv    = ((V_total - V_amd) / 32) * 32;
        const int32_t V_off   = V_total - V_nv;
        std::cout << "[LM-HEAD SPLIT] V_total=" << V_total << " V_amd=" << V_off
                  << " V_nv=" << V_nv << " (" << std::fixed << std::setprecision(2)
                  << (100.0 * V_nv / V_total) << "%, "
                  << (static_cast<double>(V_nv) * row_bytes / (1024.0 * 1024.0)) << " MiB)\n";
        CudaFfnEngine eng;
        if (!eng.init(0, 1, H, 256, 32, true, &err)) { std::cerr << "[FAIL] init: " << err << "\n"; return 1; }
        const uint8_t* raw_nv = static_cast<const uint8_t*>(t_out->host_ptr) + static_cast<size_t>(V_off) * row_bytes;
        if (!eng.upload_lm_head_q6k(raw_nv, V_nv, V_off, 1.0f, &err)) {
            std::cerr << "[FAIL] upload_lm_head_q6k: " << err << "\n"; return 1;
        }
        std::vector<float> row_w(static_cast<size_t>(H));
        uint64_t rng = 0x123456789ABCDEF0ull;
        auto next_f = [&]() -> float {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            uint64_t z = rng * 2685821657736338717ull;
            return (static_cast<float>(z & 0xFFFFu) / 32768.0f - 1.0f) * 0.8f;
        };
        for (int m : {1, 8, 16, 32}) {
            std::vector<uint16_t> xf16(static_cast<size_t>(m) * H);
            for (auto& v : xf16) v = fp32_to_fp16(next_f());
            std::vector<LmHeadArgmaxPair> gpu_out(static_cast<size_t>(m));
            CudaLmReceipt receipt{};
            if (!eng.run_lm_head_argmax(m,xf16.data(),gpu_out.data(),nullptr,&receipt) ||
                receipt.slice.first!=V_off || receipt.run.rows!=uint32_t(m) || receipt.device!=0 ||
                receipt.run.h2d!=xf16.size()*2 || receipt.run.d2h!=gpu_out.size()*8) return 1;
            std::array<double, 15> t_ms{};
            for (int it = -3; it < 15; ++it) {
                double ms = 0.0;
                if (!eng.run_lm_head_argmax(m,xf16.data(),gpu_out.data(),&ms,&receipt)) return 1;
                if (it >= 0) t_ms[static_cast<size_t>(it)] = ms;
            }
            std::cout<<"LM_REPLAY device="<<receipt.device<<" rows="<<receipt.run.rows
                     <<" hidden="<<receipt.slice.hidden<<" start="<<receipt.slice.first
                     <<" vocab="<<receipt.slice.vocab<<" scalar="<<receipt.run.scalar
                     <<" route="<<int(receipt.route)<<" H2D="<<receipt.run.h2d<<" D2H="<<receipt.run.d2h<<"\n";
            std::sort(t_ms.begin(), t_ms.end());
            const double med = t_ms[7];
            const double gbs = (static_cast<double>(V_nv) * row_bytes / 1e9) / (med / 1e3);
            std::vector<int> check_rows = (m == 1) ? std::vector<int>{0} : std::vector<int>{0, m - 1};
            int exact_id = 0;
            float max_val_err = 0.0f;
            for (int r : check_rows) {
                std::vector<float> x_f32(static_cast<size_t>(H));
                for (int k = 0; k < H; ++k) x_f32[k] = fp16_to_fp32(xf16[static_cast<size_t>(r) * H + k]);
                float bv = -INFINITY;
                int32_t bi = -1;
                for (int v = 0; v < V_nv; ++v) {
                    dequant_row_host(raw_nv + static_cast<size_t>(v) * row_bytes, kGgmlQ6K, H, row_w.data());
                    float acc = 0.0f;
                    for (int k = 0; k < H; ++k) acc += row_w[k] * x_f32[k];
                    if (acc > bv || (acc == bv && (v + V_off) < bi)) { bv = acc; bi = v + V_off; }
                }
                if (gpu_out[r].idx == bi) ++exact_id;
                max_val_err = std::max(max_val_err, std::fabs(gpu_out[r].val - bv));
            }
            std::cout << "  LM-Head M=" << std::setw(2) << m
                      << " | wall=" << std::fixed << std::setprecision(3) << med << " ms ("
                      << std::setprecision(1) << gbs << " GB/s)"
                      << " | argmax_exact=" << exact_id << "/" << check_rows.size()
                      << " max_val_err=" << std::scientific << std::setprecision(2) << max_val_err
                      << std::defaultfloat << "\n";
            if (exact_id != static_cast<int>(check_rows.size()) || max_val_err > 1e-2f) {
                std::cerr << "[FAIL] LM-Head CPU parity mismatch at M=" << m << "\n";
                return 1;
            }
        }
        std::cout << "[PASS] RTX 3060 70/30 LM-Head parity & speed verified\n";
        return 0;
    }

    // Equal Down types can have different Gate/Up input layouts.
    std::vector<uint32_t> rep_layers;
    std::set<std::array<uint32_t, 3>> seen;
    for (uint32_t l = 0; l < 52; ++l) {
        const std::string prefix = "blk." + std::to_string(l) + ".ffn_";
        const auto* g = wmap.find(prefix + "gate.weight");
        const auto* u = wmap.find(prefix + "up.weight");
        const auto* d = wmap.find(prefix + "down.weight");
        using strata::kfd::hetero::valid_split_weight;
        if (!g || !u || !d ||
            !valid_split_weight(g->dims, g->byte_size, static_cast<uint32_t>(g->ggml_type), I, H) ||
            !valid_split_weight(u->dims, u->byte_size, static_cast<uint32_t>(u->ggml_type), I, H) ||
            !valid_split_weight(d->dims, d->byte_size, static_cast<uint32_t>(d->ggml_type), H, I)) {
            std::cerr << "[FAIL] Missing or incompatible FFN tensor at layer " << l << "\n";
            return 1;
        }
        if (seen.insert({static_cast<uint32_t>(g->ggml_type), static_cast<uint32_t>(u->ggml_type),
                         static_cast<uint32_t>(d->ggml_type)}).second) rep_layers.push_back(l);
    }

    CudaFfnEngine eng;
    if (!eng.init(0, static_cast<uint32_t>(rep_layers.size()), H, I_nv, 64, true, &err)) {
        std::cerr << "[FAIL] init: " << err << "\n";
        return 1;
    }

    struct SavedSlice {
        uint32_t orig_l, qt_g, qt_u, qt_d;
        const uint8_t* raw_g;
        const uint8_t* raw_u;
        std::vector<uint8_t> raw_d;
        uint64_t total_bytes;
    };
    std::vector<SavedSlice> saved;

    for (uint32_t idx = 0; idx < rep_layers.size(); ++idx) {
        const uint32_t l = rep_layers[idx];
        const std::string p = "blk." + std::to_string(l) + ".";
        const auto* tg = wmap.find(p + "ffn_gate.weight");
        const auto* tu = wmap.find(p + "ffn_up.weight");
        const auto* td = wmap.find(p + "ffn_down.weight");
        const uint32_t qg = static_cast<uint32_t>(tg->ggml_type);
        const uint32_t qu = static_cast<uint32_t>(tu->ggml_type);
        const uint32_t qd = static_cast<uint32_t>(td->ggml_type);

        const uint64_t row_g_b = static_cast<uint64_t>(H / 256) * raw_block_bytes(qg);
        const uint64_t row_u_b = static_cast<uint64_t>(H / 256) * raw_block_bytes(qu);
        const uint8_t* ptr_g   = static_cast<const uint8_t*>(tg->host_ptr) + static_cast<uint64_t>(I_amd) * row_g_b;
        const uint8_t* ptr_u   = static_cast<const uint8_t*>(tu->host_ptr) + static_cast<uint64_t>(I_amd) * row_u_b;
        const uint64_t b_g     = static_cast<uint64_t>(I_nv) * row_g_b;
        const uint64_t b_u     = static_cast<uint64_t>(I_nv) * row_u_b;

        std::vector<uint8_t> d_nv;
        slice_down_rows(static_cast<const uint8_t*>(td->host_ptr), qd, H, nb_total, nb_amd, d_nv);

        LayerUploadDesc desc{};
        desc.layer_idx  = idx;
        desc.qt_gate    = qg;
        desc.qt_up      = qu;
        desc.qt_down    = qd;
        desc.raw_gate   = ptr_g; desc.bytes_gate = b_g;
        desc.raw_up     = ptr_u; desc.bytes_up   = b_u;
        // Exercise the same strided GGUF upload as the relay. The CPU oracle
        // keeps an independent packed copy in d_nv.
        desc.raw_down = static_cast<const uint8_t*>(td->host_ptr) + nb_amd * raw_block_bytes(qd);
        desc.bytes_down = d_nv.size();
        desc.down_stride = td->byte_size / H;

        if (!eng.upload_layer(desc, &err)) {
            std::cerr << "[FAIL] upload layer " << l << ": " << err << "\n";
            return 1;
        }
        saved.push_back({l, qg, qu, qd, ptr_g, ptr_u, std::move(d_nv), b_g + b_u + desc.bytes_down});
    }
    if (!eng.finalize_uploads(&err)) {
        std::cerr << "[FAIL] finalize: " << err << "\n";
        return 1;
    }
    std::cout << "[UPLOAD] " << saved.size() << " representative layers repacked in "
              << eng.repack_ms() << " ms | VRAM used=" << (static_cast<double>(eng.vram_used_bytes()) / (1024.0 * 1024.0)) << " MiB\n";

    // Deterministic synthetic input (realistic RMSNorm distribution)
    auto make_inputs = [&](int M, std::vector<int8_t>& xi8, std::vector<float>& xsc, std::vector<uint16_t>& xf16) {
        xi8.resize(static_cast<size_t>(M) * H);
        xsc.resize(static_cast<size_t>(M) * (H / 32));
        xf16.resize(static_cast<size_t>(M) * H);
        uint64_t rng = 0x123456789ABCDEF0ull;
        auto next_f = [&]() -> float {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            uint64_t z = rng * 2685821657736338717ull;
            return (static_cast<float>(z & 0xFFFFu) / 32768.0f - 1.0f) * 0.8f;
        };
        for (int m = 0; m < M; ++m) {
            for (int blk = 0; blk < H / 32; ++blk) {
                float vals[32];
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    vals[j] = next_f();
                    amax = std::max(amax, std::fabs(vals[j]));
                }
                const float d = amax / 127.0f;
                const float id = (amax > 0.f) ? (127.0f / amax) : 0.f;
                xsc[blk * M + m] = d;
                for (int j = 0; j < 32; ++j) {
                    int q = std::clamp(static_cast<int>(std::nearbyint(vals[j] * id)), -127, 127);
                    xi8[m * H + blk * 32 + j] = static_cast<int8_t>(q);
                    xf16[m * H + blk * 32 + j] = fp32_to_fp16(static_cast<float>(q) * d);
                }
            }
        }
    };

    // Include partial MMA tiles on either side of the MT dispatch boundaries.
    std::cout << "\n=== 1. CPU FP32 COSINE CHECK (REAL WEIGHTS) ===\n";
    for (int M : {1, 2, 16, 17, 32, 33, 64}) {
        std::vector<int8_t> xi8; std::vector<float> xsc; std::vector<uint16_t> xf16;
        make_inputs(M, xi8, xsc, xf16);
        std::vector<float> y_gpu(static_cast<size_t>(M) * H, 0.0f);
        std::vector<float> y_ref;
        for (uint32_t idx = 0; idx < saved.size(); ++idx) {
            const auto& s = saved[idx];
            if (!eng.run_layer_i8(idx, M, xi8.data(), xsc.data(), y_gpu.data())) {
                std::cerr << "[FAIL] run_layer_i8 failed\n";
                return 1;
            }
            cpu_ref_ffn(s.raw_g, s.qt_g, s.raw_u, s.qt_u, s.raw_d.data(), s.qt_d, M, H, I_nv, xi8.data(), xsc.data(), y_ref);

            double dot = 0.0, ng = 0.0, nr = 0.0, max_abs = 0.0, sum_sq_err = 0.0;
            for (size_t i = 0; i < y_ref.size(); ++i) {
                const double g = y_gpu[i], r = y_ref[i];
                dot += g * r; ng += g * g; nr += r * r;
                const double e = std::fabs(g - r);
                max_abs = std::max(max_abs, e);
                sum_sq_err += e * e;
            }
            const double cos = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-30);
            const double rel = std::sqrt(sum_sq_err) / (std::sqrt(nr) + 1e-30);
            std::cout << "  M=" << std::setw(2) << M << " blk." << std::setw(2) << s.orig_l
                      << " (g=" << s.qt_g << " u=" << s.qt_u << " d=" << s.qt_d << ")"
                      << " | cos=" << std::fixed << std::setprecision(8) << cos
                      << " | rel_l2=" << std::scientific << std::setprecision(3) << rel
                      << " | max_abs=" << max_abs << std::defaultfloat << "\n";
            if (cos < 0.9999 || !std::isfinite(cos)) {
                std::cerr << "[FAIL] Parity check failed for blk." << s.orig_l << " M=" << M << "\n";
                return 1;
            }
        }
    }

    auto row_scales = [](const std::vector<float>& scales, int M) {
        std::vector<float> result(scales.size());
        for (int r = 0; r < M; ++r)
            for (int b = 0; b < H / 32; ++b) result[r * (H / 32) + b] = scales[b * M + r];
        return result;
    };

    // Compare production row-major staging with synchronous pinned transfers
    // for the same chunks. Cover both slots, odd tails, reuse and final drain.
    for (int M : {1, 2, 16, 17, 32, 33, 64, 65, 145, 512}) {
        std::vector<int8_t> x;
        std::vector<float> sc;
        std::vector<uint16_t> xf16;
        make_inputs(M, x, sc, xf16);
        const auto rm = row_scales(sc, M);
        for (uint32_t idx = 0; idx < saved.size(); ++idx) {
            std::vector<float> out32(static_cast<size_t>(M) * H);
            std::vector<uint16_t> out16(out32.size());
            for (bool fp16 : {false, true}) {
                const size_t row_bytes = H * (fp16 ? sizeof(uint16_t) : sizeof(float));
                void* out = fp16 ? static_cast<void*>(out16.data()) : out32.data();
                if (!eng.run_layer_i8_batched(idx, M, x.data(), rm.data(), true, fp16, out)) return 1;
                for (int first = 0; first < M; first += 64) {
                    const int rows = std::min(64, M - first);
                    std::memcpy(eng.pinned_x_i8(), x.data() + first * H, rows * H);
                    for (int b = 0; b < H / 32; ++b)
                        std::memcpy(eng.pinned_x_sc() + b * rows, sc.data() + b * M + first, rows * sizeof(float));
                    if (!eng.run_layer_i8_pinned(idx, rows, fp16)) return 1;
                    const void* ref = fp16 ? static_cast<void*>(eng.pinned_y_f16()) : eng.pinned_y_f32();
                    if (std::memcmp(static_cast<const unsigned char*>(out) + first * row_bytes, ref, rows * row_bytes)) {
                        std::cerr << "[FAIL] Relay mismatch layer=" << saved[idx].orig_l << " M=" << M
                                  << " first=" << first << " fp16=" << fp16 << "\n";
                        return 1;
                    }
                }
            }
            // Pinned and batched transfers share the same device epilogue.
            // Independently check the fused conversion against the FP32 path.
            for (size_t i = 0; i < out32.size(); ++i) {
                if (!valid_projection(out32[i], out16[i])) {
                    std::cerr << "[FAIL] FP16 rounding layer=" << saved[idx].orig_l << " M=" << M
                              << " row=" << i / H << " col=" << i % H << " fp32=" << out32[i]
                              << " expected_bits=" << fp32_to_fp16(out32[i]) << " actual_bits=" << out16[i] << "\n";
                    return 1;
                }
            }
        }
    }
    std::cout << "[PASS] FP16 outputs matched finite CPU-rounded FP32 values\n";
    std::cout << "[PASS] Row-major relay matched pinned FP16 and FP32 outputs byte-for-byte\n";

    // 2. Real RTX 3060 Hardware Bandwidth & Per-Layer Latency Benchmark!
    std::cout << "\n=== 2. REAL RTX 3060 HARDWARE TIMING (PER LAYER, 20-ITER AVG) ===\n";
    for (int M : {1, 16, 32, 64}) {
        std::vector<int8_t> xi8; std::vector<float> xsc; std::vector<uint16_t> xf16;
        make_inputs(M, xi8, xsc, xf16);
        std::vector<float> y_f32(static_cast<size_t>(M) * H, 0.0f);
        std::vector<uint16_t> y_f16(static_cast<size_t>(M) * H, 0u);
        const auto rm = row_scales(xsc, M);

        for (uint32_t idx = 0; idx < saved.size(); ++idx) {
            const auto& s = saved[idx];
            // Warmup
            for (int w = 0; w < 5; ++w)
                if (!eng.run_layer_i8(idx, M, xi8.data(), rm.data(), y_f32.data(), nullptr, true)) return 1;

            constexpr int kIters = 20;
            LayerTimingStats acc32{};
            for (int it = 0; it < kIters; ++it) {
                LayerTimingStats st{};
                if (!eng.run_layer_i8(idx, M, xi8.data(), rm.data(), y_f32.data(), &st, true)) return 1;
                acc32.h2d_ms += st.h2d_ms; acc32.gu_ms += st.gu_ms; acc32.down_ms += st.down_ms;
                acc32.compute_ms += st.compute_ms; acc32.d2h_ms += st.d2h_ms; acc32.total_ms += st.total_ms;
            }
            const double h2d = acc32.h2d_ms / kIters;
            const double gu  = acc32.gu_ms / kIters;
            const double dn  = acc32.down_ms / kIters;
            const double cmp = acc32.compute_ms / kIters;
            const double d2h = acc32.d2h_ms / kIters;
            const double tot = acc32.total_ms / kIters;
            const double gbs = (static_cast<double>(s.total_bytes) / 1e9) / (cmp / 1e3);

            LayerTimingStats acc16{};
            for (int it = 0; it < kIters; ++it) {
                LayerTimingStats st{};
                if (!eng.run_layer_i8_out_f16(idx, M, xi8.data(), rm.data(), y_f16.data(), &st, true)) return 1;
                acc16.h2d_ms += st.h2d_ms; acc16.compute_ms += st.compute_ms;
                acc16.d2h_ms += st.d2h_ms; acc16.total_ms += st.total_ms;
            }
            const double tot16 = acc16.total_ms / kIters;
            const double d2h16 = acc16.d2h_ms / kIters;

            std::cout << "  M=" << std::setw(2) << M << " blk." << std::setw(2) << s.orig_l
                      << " (d=" << std::setw(2) << s.qt_d << ", " << std::fixed << std::setprecision(1)
                      << (static_cast<double>(s.total_bytes) / 1e6) << " MB)"
                      << " | FP32: h2d=" << std::setprecision(3) << h2d
                      << " gu=" << gu << " dn=" << dn << " cmp=" << cmp
                      << " (" << std::setprecision(1) << gbs << " GB/s)"
                      << " d2h=" << std::setprecision(3) << d2h
                      << " wall=" << tot << " ms"
                      << " | FP16-D2H: d2h=" << d2h16 << " wall=" << tot16 << " ms\n";
        }
    }

    // Events on individual streams overlap. Use complete host-to-host latency
    // for the eight-chunk prefill, including staging and draining both slots.
    std::cout << "\n=== 3. PF512 RELAY (PER LAYER, 9-ITER MEDIAN) ===\n";
    constexpr int rows = 512;
    std::vector<int8_t> x;
    std::vector<float> sc;
    std::vector<uint16_t> xf16;
    make_inputs(rows, x, sc, xf16);
    const auto rm = row_scales(sc, rows);
    std::vector<float> y(rows * H);
    for (uint32_t idx = 0; idx < saved.size(); ++idx) {
        for (bool fp16 : {false, true}) {
            std::array<double, 9> wall{};
            for (int it = -2; it < static_cast<int>(wall.size()); ++it) {
                LayerTimingStats stats{};
                if (!eng.run_layer_i8_batched(idx, rows, x.data(), rm.data(), true, fp16, y.data(), &stats)) return 1;
                if (it >= 0) wall[it] = stats.total_ms;
            }
            std::sort(wall.begin(), wall.end());
            std::cout << "  M=512 blk." << saved[idx].orig_l << (fp16 ? " FP16" : " FP32")
                      << " wall=" << std::fixed << std::setprecision(3) << wall[wall.size() / 2] << " ms\n";
        }
    }
    // Same pinned buffers, no timing events inside either path. Re-capture
    // between shapes and change the input on every pair to catch stale data.
    std::cout << "\n=== 4. DIRECT VS CUDA GRAPH (HOST-TO-HOST MEDIAN) ===\n";
    using Launch = CudaFfnEngine::Launch;
    using Clock = std::chrono::steady_clock;
    for (int m : {1, 16, 32}) {
        const bool fp16 = m > 1;
        if (!eng.finalize_uploads(&err, m)) {
            std::cerr << "[FAIL] graph M=" << m << " " << err << "\n";
            return 1;
        }
        make_inputs(m, x, sc, xf16);
        auto scales = row_scales(sc, m);
        const size_t bytes = x.size() * (fp16 ? sizeof(uint16_t) : sizeof(float));
        std::vector<float> direct(x.size()), replay(x.size());
        for (uint32_t idx = 0; idx < saved.size(); ++idx) {
            std::array<double, 9> latency[2]{};
            for (int it = -2; it < 9; ++it) {
                for (auto& v : x) v = static_cast<int8_t>(-v);
                scales.front() *= (it % 2 == 0) ? 0.5f : 2.f;
                for (int turn = 0; turn < 2; ++turn) {
                    const int graph = turn ^ ((it + 2) & 1);
                    const auto start = Clock::now();
                    if (!eng.run_layer_i8_batched(idx, m, x.data(), scales.data(), true, fp16,
                            graph ? replay.data() : direct.data(), nullptr,
                            graph ? Launch::RequireReplay : Launch::Direct)) {
                        std::cerr << "[FAIL] launch M=" << m << " graph=" << graph << "\n";
                        return 1;
                    }
                    const auto elapsed = Clock::now() - start;
                    if (it >= 0) latency[graph][it] = std::chrono::duration<double, std::micro>(elapsed).count();
                }
                if (std::memcmp(direct.data(), replay.data(), bytes) != 0) {
                    std::cerr << "[FAIL] graph mismatch M=" << m << " blk." << saved[idx].orig_l << "\n";
                    return 1;
                }
            }
            for (auto& samples : latency) std::sort(samples.begin(), samples.end());
            std::cout << "  M=" << m << " blk." << saved[idx].orig_l << (fp16 ? " FP16" : " FP32")
                      << " direct=" << latency[0][4] << " graph=" << latency[1][4] << " us\n";
        }
    }
    std::cout << "\n=== 5. 70/30 Q6_K LM-HEAD ARGMAX (RTX 3060 V_nv=60608) ===\n";
    if (const auto* t_out = wmap.find("output.weight"); t_out && static_cast<uint32_t>(t_out->ggml_type) == kGgmlQ6K) {
        constexpr int32_t kVTotal  = 202048;
        constexpr int32_t kVAmd    = 141440;
        constexpr int32_t kVNv     = kVTotal - kVAmd; // 60608
        constexpr float   kOutMult = 1.0f;
        const size_t row_bytes = static_cast<size_t>(H / 256) * raw_block_bytes(kGgmlQ6K);
        if (t_out->byte_size >= static_cast<uint64_t>(kVTotal) * row_bytes) {
            const uint8_t* raw_nv = static_cast<const uint8_t*>(t_out->host_ptr) + static_cast<size_t>(kVAmd) * row_bytes;
            if (!eng.upload_lm_head_q6k(raw_nv, kVNv, kVAmd, kOutMult, &err)) {
                std::cerr << "[FAIL] upload_lm_head_q6k: " << err << "\n";
                return 1;
            }
            // Fast CPU FP32 oracle over a 256-row planted-peak check + full 60608-row check for M=1 & M=16
            std::vector<float> row_w(static_cast<size_t>(H));
            for (int m : {1, 16, 32}) {
                make_inputs(m, x, sc, xf16);
                std::vector<LmHeadArgmaxPair> gpu_out(static_cast<size_t>(m));
                // Warmup + 11-iter median timing
                if (!eng.run_lm_head_argmax(m, xf16.data(), gpu_out.data())) {
                    std::cerr << "[FAIL] run_lm_head_argmax M=" << m << "\n";
                    return 1;
                }
                std::array<double, 11> t_ms{};
                for (int it = -2; it < 11; ++it) {
                    double ms = 0.0;
                    if (!eng.run_lm_head_argmax(m, xf16.data(), gpu_out.data(), &ms)) return 1;
                    if (it >= 0) t_ms[static_cast<size_t>(it)] = ms;
                }
                std::sort(t_ms.begin(), t_ms.end());
                const double med = t_ms[5];
                const double gbs = (static_cast<double>(kVNv) * row_bytes / 1e9) / (med / 1e3);
                // Verify row 0 (and row m-1 for m>1) against exact CPU FP32 dequant across all 60,608 vocab rows!
                std::vector<int> check_rows = (m == 1) ? std::vector<int>{0} : std::vector<int>{0, m - 1};
                int exact_id = 0;
                float max_val_err = 0.0f;
                for (int r : check_rows) {
                    std::vector<float> x_f32(static_cast<size_t>(H));
                    for (int k = 0; k < H; ++k) x_f32[k] = fp16_to_fp32(xf16[static_cast<size_t>(r) * H + k]);
                    float bv = -INFINITY;
                    int32_t bi = -1;
                    for (int v = 0; v < kVNv; ++v) {
                        dequant_row_host(raw_nv + static_cast<size_t>(v) * row_bytes, kGgmlQ6K, H, row_w.data());
                        float acc = 0.0f;
                        for (int k = 0; k < H; ++k) acc += row_w[k] * x_f32[k];
                        const float val = acc * kOutMult;
                        if (val > bv || (val == bv && (v + kVAmd) < bi)) { bv = val; bi = v + kVAmd; }
                    }
                    if (gpu_out[r].idx == bi) ++exact_id;
                    max_val_err = std::max(max_val_err, std::fabs(gpu_out[r].val - bv));
                }
                std::cout << "  LM-Head M=" << std::setw(2) << m
                          << " V_nv=" << kVNv << " (" << std::fixed << std::setprecision(1)
                          << (static_cast<double>(kVNv) * row_bytes / (1024.0 * 1024.0)) << " MiB)"
                          << " | wall=" << std::setprecision(3) << med << " ms (" << std::setprecision(1) << gbs << " GB/s)"
                          << " | argmax_exact=" << exact_id << "/" << check_rows.size()
                          << " max_val_err=" << std::scientific << std::setprecision(2) << max_val_err
                          << std::defaultfloat << "\n";
                if (exact_id != static_cast<int>(check_rows.size()) || max_val_err > 1e-2f) {
                    std::cerr << "[FAIL] LM-Head CPU parity mismatch at M=" << m << "\n";
                    return 1;
                }
            }
        }
    }

    std::cout << "\n[PASS] bench_cuda_ffn_sm86 complete\n";
    return 0;
}
