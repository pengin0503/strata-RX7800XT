// strata-split: load-time conversion of the small tensors of a GGUF whose types the engine does not read, to the types it does
// (what Unsloth's UD-Q4_K_XL file carries: Q8_0 for every dense matrix, the shared experts, the embeddings, the hyper-connection
// and PLE projections; F32 for the routers, the injections and the SSM gates). A set with other types for them (the ISTA-DAS IQ3_S
// set keeps K-quants, IQ4_XS and BF16 there) is dequantized to float and quantized again, once, at load. A tensor that already has the
// target type is never touched, so UD-Q4_K_XL and Q8_0 files load exactly as before. Pure host code, no CUDA.
//
// The dequantizers are ggml's reference ones (ggml-quants.c, dequantize_row_*), written out here because the engine does not link
// ggml's CPU library; tests/split/ check them against gguf-py on real tensors.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf.hpp"

#if __has_include("strata/quant/scalar_codecs.hpp")
#include "strata/quant/scalar_codecs.hpp"
#include "strata/quant/legacy_block_decode.hpp"
#else
#include "../../../include/strata/quant/scalar_codecs.hpp"
#include "../../../include/strata/quant/legacy_block_decode.hpp"
#endif

namespace fnx {
namespace conv {

inline float h2f(uint16_t h) { return ::strata::quant::fp16_to_fp32(h); }
inline uint16_t f2h(float x) { return ::strata::quant::fp32_to_fp16(x); }
inline float bf2f(uint16_t b) { return ::strata::quant::f32_from_bf16(b); }

inline const int8_t* kvalues_iq4nl() {
    static const int8_t k[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    return k;
}
// the K-quants' 6-bit scale and min of sub-block j (ggml get_scale_min_k4)
inline void scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    ::strata::quant::unpack_q4_k_scales_mins(q, j, d, m);
}

template<bool FiveBit,bool Affine>
inline void dequant_nibbles32(const uint8_t* src,size_t n,float* dst) {
    constexpr size_t head=Affine?4:2, qb=head+(FiveBit?4:0), block=qb+16;
    for(size_t i=0;i<n;i+=32,src+=block) {
        uint16_t hd; std::memcpy(&hd,src,2);
        float m=0.f;
        if constexpr(Affine) { uint16_t hm; std::memcpy(&hm,src+2,2); m=h2f(hm); }
        uint32_t high=0;
        if constexpr(FiveBit) std::memcpy(&high,src+head,4);
        ::strata::quant::decode_split_nibbles32<FiveBit,Affine>(src+qb,high,h2f(hd),m,dst+i);
    }
}

// n values (a whole number of blocks) of `type` at `src`, as floats; throws on a type it has no reader for
inline void dequantize(uint32_t type, const uint8_t* src, size_t n, float* y) {
    switch (type) {
    case T_F32: std::memcpy(y, src, n * 4); return;
    case T_F16:
        for (size_t i = 0; i < n; ++i) { uint16_t h; std::memcpy(&h, src + 2 * i, 2); y[i] = h2f(h); }
        return;
    case T_BF16:
        for (size_t i = 0; i < n; ++i) { uint16_t h; std::memcpy(&h, src + 2 * i, 2); y[i] = bf2f(h); }
        return;
    case T_Q4_1: dequant_nibbles32<false,true>(src,n,y); return;
    case T_Q5_0: dequant_nibbles32<true,false>(src,n,y); return;
    case T_Q5_1: dequant_nibbles32<true,true>(src,n,y); return;
    case T_Q8_0: case T_Q8_1: {
        const size_t offset=type==T_Q8_0?2:4;
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* p = src + b * (offset+32);
            uint16_t dh;
            std::memcpy(&dh, p, 2);
            const float d = h2f(dh);
            for (int j = 0; j < 32; ++j) y[b * 32 + j] = d * (float) (int8_t) p[offset + j];
        }
        return;
    }
    case T_Q4_0:
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* p = src + b * 18;
            uint16_t dh;
            std::memcpy(&dh, p, 2);
            const float d = h2f(dh);
            for (int j = 0; j < 16; ++j) {
                y[b * 32 + j] = d * (float) ((int) (p[2 + j] & 0xF) - 8);
                y[b * 32 + j + 16] = d * (float) ((int) (p[2 + j] >> 4) - 8);
            }
        }
        return;
    case T_Q2_0:
        for (size_t b = 0; b < n / 64; ++b) {
            const uint8_t* p = src + b * 18;
            uint16_t dh;
            std::memcpy(&dh, p, 2);
            const float d = h2f(dh);
            for (int j = 0; j < 64; ++j) y[b * 64 + j] = d * (float) ((int) ((p[2 + j / 4] >> (2 * (j % 4))) & 3) - 1);
        }
        return;
    case T_IQ4_NL:
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* p = src + b * 18;
            uint16_t dh;
            std::memcpy(&dh, p, 2);
            const float d = h2f(dh);
            for (int j = 0; j < 16; ++j) {
                y[b * 32 + j] = d * (float) kvalues_iq4nl()[p[2 + j] & 0xF];
                y[b * 32 + j + 16] = d * (float) kvalues_iq4nl()[p[2 + j] >> 4];
            }
        }
        return;
    case T_IQ4_XS:
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* p = src + b * 136;
            uint16_t dh, sh;
            std::memcpy(&dh, p, 2);
            std::memcpy(&sh, p + 2, 2);
            const uint8_t* sl = p + 4;
            const uint8_t* qs = p + 8;
            const float d = h2f(dh);
            float* o = y + b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                const float dl = d * (float) (ls - 32);
                for (int j = 0; j < 16; ++j) {
                    o[j] = dl * (float) kvalues_iq4nl()[qs[j] & 0xF];
                    o[j + 16] = dl * (float) kvalues_iq4nl()[qs[j] >> 4];
                }
                o += 32;
                qs += 16;
            }
        }
        return;
    case T_Q4_K:
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* p = src + b * 144;
            uint16_t dh, mh;
            std::memcpy(&dh, p, 2);
            std::memcpy(&mh, p + 2, 2);
            const float d = h2f(dh), mn = h2f(mh);
            const uint8_t* sc = p + 4;
            const uint8_t* q = p + 16;
            float* o = y + b * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                scale_min_k4(is, sc, s1, m1);
                scale_min_k4(is + 1, sc, s2, m2);
                const float d1 = d * s1, mm1 = mn * m1, d2 = d * s2, mm2 = mn * m2;
                for (int l = 0; l < 32; ++l) *o++ = d1 * (float) (q[l] & 0xF) - mm1;
                for (int l = 0; l < 32; ++l) *o++ = d2 * (float) (q[l] >> 4) - mm2;
                q += 32;
                is += 2;
            }
        }
        return;
    case T_Q5_K:
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* p = src + b * 176;
            uint16_t dh, mh;
            std::memcpy(&dh, p, 2);
            std::memcpy(&mh, p + 2, 2);
            const float d = h2f(dh), mn = h2f(mh);
            const uint8_t* sc = p + 4;
            const uint8_t* qh = p + 16;
            const uint8_t* ql = p + 48;
            float* o = y + b * 256;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                scale_min_k4(is, sc, s1, m1);
                scale_min_k4(is + 1, sc, s2, m2);
                const float d1 = d * s1, mm1 = mn * m1, d2 = d * s2, mm2 = mn * m2;
                for (int l = 0; l < 32; ++l) *o++ = d1 * (float) ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - mm1;
                for (int l = 0; l < 32; ++l) *o++ = d2 * (float) ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - mm2;
                ql += 32;
                is += 2;
                u1 = (uint8_t) (u1 << 2);
                u2 = (uint8_t) (u2 << 2);
            }
        }
        return;
    case T_Q6_K:
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* p = src + b * 210;
            const uint8_t* ql = p;
            const uint8_t* qh = p + 128;
            const int8_t* sc = (const int8_t*) (p + 192);
            uint16_t dh;
            std::memcpy(&dh, p + 208, 2);
            const float d = h2f(dh);
            float* o = y + b * 256;
            for (int h = 0; h < 256; h += 128) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = (int) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    o[l] = d * (float) sc[is] * (float) q1;
                    o[l + 32] = d * (float) sc[is + 2] * (float) q2;
                    o[l + 64] = d * (float) sc[is + 4] * (float) q3;
                    o[l + 96] = d * (float) sc[is + 6] * (float) q4;
                }
                o += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        return;
    }
    throw std::runtime_error("tensor_convert: no reader for ggml type " + std::to_string(type));
}

// Q8_0 as ggml's quantize_row_q8_0_ref: per 32 values d = amax / 127 (stored as f16), q = round(x / d)
inline void quantize_q8_0(const float* x, size_t n, uint8_t* dst) {
    for (size_t b = 0; b < n / 32; ++b) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f, id = d != 0.f ? 1.0f / d : 0.f;
        const uint16_t dh = f2h(d);
        std::memcpy(dst + b * 34, &dh, 2);
        for (int j = 0; j < 32; ++j) dst[b * 34 + 2 + j] = (uint8_t) (int8_t) std::lround(x[b * 32 + j] * id);
    }
}

// the type the engine reads a tensor of this name as (what UD-Q4_K_XL carries), or 0xFFFFFFFF for a tensor that is left alone
inline uint32_t wanted_type(const std::string& name) {
    auto ends = [&](const char* s) { const size_t l = std::strlen(s); return name.size() >= l && name.compare(name.size() - l, l, s) == 0; };
    static const char* q8[] = {".attn_gate.weight", ".attn_k.weight", ".attn_output.weight", ".attn_q.weight", ".attn_qkv.weight", ".attn_v.weight",
                               ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight", ".hc_attn_down.weight",
                               ".hc_attn_up.weight", ".hc_ffn_down.weight", ".hc_ffn_up.weight", ".ple_key.weight", ".ple_value.weight",
                               ".ssm_out.weight"};
    static const char* f32[] = {".ffn_gate_inp.weight", ".ffn_gate_inp_shexp.weight", ".hc_attn_inject.weight", ".hc_ffn_inject.weight",
                                ".ssm_alpha.weight", ".ssm_beta.weight", ".ple_conv1d.weight"};
    for (const char* s : q8)
        if (ends(s)) return T_Q8_0;
    for (const char* s : f32)
        if (ends(s)) return T_F32;
    if (name == "output.weight" || name == "output_hc_down.weight" || name == "output_hc_up.weight" || name == "token_embd.weight") return T_Q8_0;
    return 0xFFFFFFFFu;
}

// A caller may supply a Tensor outside the GGUF loader. Never size an
// output, or read an input, from unchecked dimensions or a partial block.
inline size_t checked_source_elements(const Tensor& t, const TypeInfo& from) {
    size_t n=1;
    for (const int64_t dim : t.ne) {
        if (dim<=0 || uint64_t(dim)>std::numeric_limits<size_t>::max()/n)
            throw std::runtime_error(t.name+": invalid conversion shape");
        n*=static_cast<size_t>(dim);
    }
    if (t.ne[0]%from.block || !t.data || t.nbytes%from.bytes || t.nbytes/from.bytes!=n/from.block)
        throw std::runtime_error(t.name+": inconsistent conversion payload");
    return n;
}

// `t` converted to `target` (Q8_0 or F32) into `out`; the Tensor then points at `out`
inline void convert(Tensor& t, uint32_t target, std::vector<uint8_t>& out) {
    const TypeInfo from = type_info(t.type);
    const size_t n = checked_source_elements(t, from);
    if (target == T_Q8_0 && t.ne[0] % 32) throw std::runtime_error(t.name + ": rows are not a whole number of Q8_0 blocks");
    if (target != T_F32 && target != T_Q8_0)
        throw std::runtime_error("tensor_convert: target type " + std::to_string(target));
    const TypeInfo to = type_info(target);
    if (n / to.block > std::numeric_limits<size_t>::max() / to.bytes)
        throw std::runtime_error(t.name + ": converted tensor is too large");
    // A caller can convert an owned result again using the same output
    // buffer. Growing it would invalidate its own source before the read.
    if (t.data == out.data() && target != t.type) {
        std::vector<uint8_t> fresh;
        convert(t,target,fresh);
        out.swap(fresh);
        return;
    }
    out.resize(n / to.block * to.bytes);

    if (target == t.type) {
        if (out.data()!=t.data) std::memcpy(out.data(),t.data,t.nbytes);
    } else if (target == T_F32 && (t.type == T_BF16 || t.type == T_F16)) {
        // Write bytes rather than aliasing vector<uint8_t> storage as float.
        // BF16 is exactly an FP32 high word, including NaN payloads.
        const uint8_t* source=t.data;
        uint8_t* dest=out.data();
        if (t.type == T_BF16) {
            for(size_t i=0;i<n;++i) {
                uint16_t h; std::memcpy(&h,source+2*i,2);
                const uint32_t x=uint32_t(h)<<16; std::memcpy(dest+4*i,&x,4);
            }
        } else {
            for(size_t i=0;i<n;++i) {
                uint16_t h; std::memcpy(&h,source+2*i,2);
                const float x=h2f(h); std::memcpy(dest+4*i,&x,4);
            }
        }
    } else {
        // Every physical input block divides 256, and scales on the target
        // are independent per 32 values. One L1-resident uninitialized tile,
        // no separate heap allocation and zero-fill per tensor.
        constexpr size_t chunk = 512;
        std::array<float,chunk> f;
        for (size_t off = 0; off < n; off += chunk) {
            const size_t count = std::min(chunk, n - off);
            dequantize(t.type, t.data + off / from.block * from.bytes, count, f.data());
            uint8_t* dst = out.data() + off / to.block * to.bytes;
            if (target == T_F32) std::memcpy(dst, f.data(), count * sizeof(float));
            else quantize_q8_0(f.data(), count, dst);
        }
    }
    t.type = target;
    t.data = out.data();
    t.nbytes = out.size();
    t.shard = -1;   // not in a GGUF file any more: readers that stage from the file by offset must take the bytes at t.data
    t.offset = 0;
}

// Strata's Q2_0 (64 values in 18 bytes: f16 d, two bits per value, value j in byte j / 4 at bit 2 (j % 4), meaning (code - 1) * d) as two
// Q4_0 blocks (32 values in 18 bytes: f16 d, nibble i of the low half = value i, of the high half = value i + 16, meaning (nibble - 8) * d).
// Lossless: nibble = code + 7 gives (code + 7 - 8) * d, the same product. The engine's Q4_0 kernels then read it (the draft layer's
// experts.bin goes the same way, model.cpp Mtp::experts). Twice the bytes.
inline void repack_q2_0_to_q4_0(Tensor& t, std::vector<uint8_t>& out) {
    if (t.type != T_Q2_0) throw std::runtime_error(t.name+": expected Q2_0 source");
    const size_t nb=checked_source_elements(t,type_info(t.type))/64;
    if (nb>out.max_size()/36) throw std::runtime_error(t.name+": repack is too large");
    if (t.data == out.data()) {
        std::vector<uint8_t> fresh;
        repack_q2_0_to_q4_0(t,fresh);
        out.swap(fresh);
        return;
    }
    out.resize(nb * 36);
    // Four bytes containing four independent low nibbles. Shifting the
    // entire word by four cannot carry between bytes (each is at most 10).
    static constexpr auto lanes=[] {
        std::array<std::array<uint8_t,4>,256> table{};
        for(unsigned b=0;b<256;++b)
            for(unsigned j=0;j<4;++j) table[b][j]=uint8_t(7+((b>>(2*j))&3));
        return table;
    }();
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* in=t.data+b*18;
        for(unsigned h=0;h<2;++h) {
            uint8_t* o=out.data()+(2*b+h)*18;
            std::memcpy(o,in,2);
            const uint8_t* qs=in+2+h*8;
            for(unsigned j=0;j<4;++j) {
                uint32_t lo,hi;
                std::memcpy(&lo,lanes[qs[j]].data(),4);
                std::memcpy(&hi,lanes[qs[4+j]].data(),4);
                const uint32_t packed=lo|(hi<<4);
                std::memcpy(o+2+j*4,&packed,4);
            }
        }
    }
    t.type = T_Q4_0;
    t.data = out.data();
    t.nbytes = out.size();
    t.shard = -1;
    t.offset = 0;
}

}  // namespace conv
}  // namespace fnx
