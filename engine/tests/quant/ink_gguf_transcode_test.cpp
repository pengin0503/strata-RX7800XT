// engine/tests/quant/ink_gguf_transcode_test.cpp - Unit tests for GGUF_RAW -> S_K streaming expert transcoder
// and Level Zero V1 default guard (Battlemage B70 oneMKL crash fix).
// MIT License - Copyright (c) 2026 Strata contributors
#include <bit>
#include <cmath>
#include <limits>
#include <random>
#include <fstream>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "inkling2/ink_gguf_transcode.h"
#include "strata/inkling2/inkling2_loop.hpp"
#include "strata/quant/sk_codecs.hpp"

using namespace strata::quant::sk;
using namespace ink2::transcode;

static float cos_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    return (na > 0.0 && nb > 0.0) ? static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0f;
}

static float prng_f(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return (static_cast<float>(s & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
}

static bool test_sk_roundtrip(SkCode code, float min_cos) {
    constexpr size_t N = 2304;
    std::vector<float> src(N), dec(N);
    uint32_t rng = 0x12345678u ^ static_cast<uint32_t>(code);
    for (size_t i = 0; i < N; ++i) {
        float x = prng_f(rng);
        if ((i % 97) == 0) x *= 2.5f;
        src[i] = x;
    }
    std::vector<uint8_t> packed((N / 256) * superblock_bytes(code));
    encode_sk_row(src.data(), N, code, packed.data());
    dequant_sk_row(packed.data(), code, dec.data(), N);
    float c = cos_sim(src.data(), dec.data(), N);
    printf("[test_sk_roundtrip] code=%d cos=%.6f (min=%.4f)\n", (int)code, c, min_cos);
    return c >= min_cos;
}

static bool test_gguf_raw_expert_transcode(uint32_t ggml_type, SkCode want_code, bool interleaved, float min_cos) {
    // Use real Inkling-2-Mini-compatible dimensions (multiples of 256): hidden=512, inter=256
    constexpr size_t H = 512;
    constexpr size_t I = 256;
    const size_t gu_row_b = ink2::gguf_detail::gguf_row_bytes(ggml_type, static_cast<int64_t>(H));
    const size_t dn_row_b = ink2::gguf_detail::gguf_row_bytes(ggml_type, static_cast<int64_t>(I));
    if (gu_row_b == 0 || dn_row_b == 0) {
        fprintf(stderr, "unsupported ggml_type %u in test\n", ggml_type);
        return false;
    }

    // Build synthetic GGUF_RAW expert with F32/F16/BF16/Q8_0 weights & non-unit scales
    const size_t raw_dn_off = sizeof(GgufExpertHeader) + (2 * I) * gu_row_b;
    const size_t raw_total  = raw_dn_off + H * dn_row_b;
    std::vector<uint8_t> raw(raw_total, 0);
    GgufExpertHeader hdr{};
    hdr.magic = 0x47475546u;
    hdr.gu_type = ggml_type;
    hdr.dn_type = ggml_type;
    hdr.flags = interleaved ? 1u : 0u;
    hdr.gate_scale = 1.25f;
    hdr.up_scale = 0.85f;
    hdr.dn_scale = 1.15f;
    std::memcpy(raw.data(), &hdr, sizeof(hdr));

    auto fill_row = [&](uint8_t* dst, size_t cols, uint32_t seed) {
        std::vector<float> f(cols);
        uint32_t rng = seed * 2654435761u + 0x9E3779B9u;
        for (size_t c = 0; c < cols; ++c) f[c] = prng_f(rng);
        if (ggml_type == 0) {  // F32
            std::memcpy(dst, f.data(), cols * 4);
        } else if (ggml_type == 1) {  // F16
            uint16_t* p = reinterpret_cast<uint16_t*>(dst);
            for (size_t c = 0; c < cols; ++c) p[c] = f32_to_fp16_bits(f[c]);
        } else if (ggml_type == 30) {  // BF16
            uint16_t* p = reinterpret_cast<uint16_t*>(dst);
            for (size_t c = 0; c < cols; ++c) {
                uint32_t u = 0; std::memcpy(&u, &f[c], 4);
                p[c] = static_cast<uint16_t>(u >> 16);
            }
        } else if (ggml_type == 8) {  // Q8_0 (32 elems: 2B fp16 d + 32B int8)
            for (size_t b = 0; b < cols / 32; ++b) {
                float amax = 0.0f;
                for (size_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(f[b * 32 + j]));
                float d = amax / 127.0f;
                uint16_t db = f32_to_fp16_bits(d);
                float df = fp16_bits_to_f32(db);
                uint8_t* blk = dst + b * 34;
                std::memcpy(blk, &db, 2);
                int8_t* qs = reinterpret_cast<int8_t*>(blk + 2);
                for (size_t j = 0; j < 32; ++j) {
                    int q = (df > 0.0f) ? static_cast<int>(std::lround(f[b * 32 + j] / df)) : 0;
                    qs[j] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
                }
            }
        }
    };

    for (size_t r = 0; r < 2 * I; ++r) fill_row(raw.data() + sizeof(GgufExpertHeader) + r * gu_row_b, H, static_cast<uint32_t>(r + 1));
    for (size_t r = 0; r < H; ++r)     fill_row(raw.data() + raw_dn_off + r * dn_row_b, I, static_cast<uint32_t>(r + 1000));

    uint32_t need_dn = 0, need_bytes = 0;
    transcoded_sk_expert_layout(want_code, want_code, H, I, need_dn, need_bytes);
    std::vector<uint8_t> sk_body(need_bytes, 0);
    uint32_t out_dn = 0;
    uint8_t out_gu = 0, out_dn_c = 0;
    std::string err;
    if (!transcode_gguf_raw_expert_into(raw.data(), raw.size(), static_cast<uint32_t>(raw_dn_off),
                                        H, I, sk_body.data(), sk_body.size(),
                                        out_dn, out_gu, out_dn_c, err)) {
        fprintf(stderr, "transcode failed: %s\n", err.c_str());
        return false;
    }
    if (out_gu != static_cast<uint8_t>(want_code) || out_dn_c != static_cast<uint8_t>(want_code) || out_dn != need_dn) {
        fprintf(stderr, "transcode metadata mismatch\n");
        return false;
    }

    // Compare eval_inkling2_expert on original GGUF_RAW vs transcoded S_K!
    std::vector<float> x(H), y_ref(H), y_sk(H);
    uint32_t xrng = 0xCAFEBABEu;
    for (size_t i = 0; i < H; ++i) x[i] = prng_f(xrng) * 1.4f;
    strata::inkling2::eval_inkling2_expert(raw.data(), SkCode::GGUF_RAW, SkCode::GGUF_RAW,
                                           static_cast<uint32_t>(raw_dn_off), x.data(), H, I, y_ref.data());
    strata::inkling2::eval_inkling2_expert(sk_body.data(), static_cast<SkCode>(out_gu), static_cast<SkCode>(out_dn_c),
                                           out_dn, x.data(), H, I, y_sk.data());
    float c = cos_sim(y_ref.data(), y_sk.data(), H);
    printf("[test_gguf_raw_expert] ggml=%u code=%u interleaved=%d cos=%.6f (min=%.4f)\n",
           ggml_type, (unsigned)out_gu, interleaved ? 1 : 0, c, min_cos);
    return c >= min_cos;
}

static bool test_mixed_wire_views() {
    using namespace strata::inkling2;
    constexpr size_t H=256,I=256,E=2,M=2;
    bool ok=true;
    const auto raw=SkCode::GGUF_RAW;
    // Equal geometry / different codec, unequal geometry, F32 (ID zero),
    // and a prepared-only codec which legacy artifact admission excludes.
    for (uint32_t uw : {20u,8u,0u,41u}) {
        const auto gd=ink2::gguf_detail::gguf_prepare_row_decode(2,H);
        const auto ud=ink2::gguf_detail::gguf_prepare_row_decode(uw,H);
        const auto dd=ink2::gguf_detail::gguf_prepare_row_decode(8,I);
        if (!gd || !ud || !dd) return false;
        ink2::GgufAdapter a; a.layers.resize(1); a.expert_dir.resize(E);
        auto& lm=a.layers[0];
        lm.gu_type=2; lm.up_type=uw; lm.dn_type=8; lm.hidden=H; lm.inter=I;
        lm.gu_stride=I*gd.row_bytes(); lm.up_stride=I*ud.row_bytes(); lm.dn_stride=H*dd.row_bytes();
        lm.dn_offset=uint32_t((32+lm.gu_stride+lm.up_stride+31)&~size_t(31)); lm.body_bytes=lm.dn_offset+lm.dn_stride;
        std::vector<uint8_t> gate(E*lm.gu_stride),up(E*lm.up_stride),down(E*lm.dn_stride);
        auto fill=[](uint32_t wire,size_t row_b,std::vector<uint8_t>& dst){
            const size_t block=wire==8?34:wire==0?4:18;
            for(size_t p=0;p<dst.size();p+=block){
                if(wire==0){const float v=float(int(p/4%7)-3)*0.0625f;std::memcpy(dst.data()+p,&v,4);continue;}
                const uint16_t scale=0x3000; std::memcpy(dst.data()+p,&scale,2);
                for(size_t k=2;k<block;++k)dst[p+k]=uint8_t(3*k+p/row_b+7*(p/block));
            }
        };
        fill(2,gd.row_bytes(),gate);fill(uw,ud.row_bytes(),up);fill(8,dd.row_bytes(),down);
        // A real read-only mapping: read_expert_body may advise copied pages
        // away. Running that on vector storage would discard anonymous data.
        struct Temp {std::filesystem::path p; ~Temp(){std::error_code ec;std::filesystem::remove(p,ec);}};
        Temp tmp{std::filesystem::temp_directory_path()/("strata-wire-"+std::to_string(std::random_device{}())+".gguf")};
        std::vector<uint8_t> header;
        auto put=[&](auto v){const auto* b=reinterpret_cast<const uint8_t*>(&v);header.insert(header.end(),b,b+sizeof(v));};
        put(uint32_t(0x46554747));put(uint32_t(3));put(uint64_t(3));put(uint64_t(0));
        auto info=[&](char name,uint32_t wire,uint64_t off) {
            put(uint64_t(1));put(uint8_t(name));put(uint32_t(3));
            put(uint64_t(H));put(uint64_t(I));put(uint64_t(E));put(wire);put(off);
        };
        info('g',2,0);info('u',uw,gate.size());info('d',8,gate.size()+up.size());
        header.resize((header.size()+31)/32*32);
        {std::ofstream f(tmp.p,std::ios::binary);for(auto* b:{&header,&gate,&up,&down})
            f.write(reinterpret_cast<const char*>(b->data()),b->size());if(!f)return false;}
        auto file=strata::GgufModel::open(tmp.p.string());
        auto ptr=[&](const char* key){auto* ti=file.find(key);return ti&&file.in_bounds(*ti,0)?file.shard(0).tensor_data(*ti):nullptr;};
        lm.gu_base=ptr("g");lm.up_base=ptr("u");lm.dn_base=ptr("d");
        if(!lm.gu_base||!lm.up_base||!lm.dn_base)return false;
        lm.gate_scale={1.f,-0.5f};lm.up_scale={0.5f,0.25f};lm.dn_scale={1.f,0.0625f};
        std::string err;
        GgufExpertView view;
        if(!a.native_expert_view(1,E,view,err) || view.up_wire()!=uw || view.gu!=lm.gu_base+lm.gu_stride ||
           view.up!=lm.up_base+lm.up_stride || view.dn!=lm.dn_base+lm.dn_stride) return false;
        std::vector<uint8_t> copy={57};
        ok &= !a.read_expert_body(1,E,copy,err) && copy==std::vector<uint8_t>{57};
        GgufExpertView owned;
        if(!a.read_expert_body(1,E,copy,err,&owned) || owned.up_wire()!=uw ||
           owned.gu!=copy.data()+32 || owned.up!=owned.gu+lm.gu_stride || owned.dn!=copy.data()+lm.dn_offset) return false;

        std::vector<float> x(M*H),expected(M*H),output(M*H),resident(M*H);
        for(size_t i=0;i<x.size();++i)x[i]=float(int(i%13)-6)*0.001f;
        for(size_t t=0;t<M;++t) {
            GgufExpertView only_g=view, only_u=view;
            only_g.up_type=only_g.hdr.gu_type; only_g.up=only_g.gu;
            only_u.hdr.gu_type=uw; only_u.gu=only_u.up;
            std::vector<float> g(2*I),u(2*I),pair(2*I),got(2*I,-4),act(I);
            expert_m1_gu_rows(nullptr,raw,x.data()+H*t,H,I,0,2*I,g.data(),&only_g);
            expert_m1_gu_rows(nullptr,raw,x.data()+H*t,H,I,0,2*I,u.data(),&only_u);
            for(size_t j=0;j<I;++j){pair[2*j]=g[2*j];pair[2*j+1]=u[2*j+1];}
            // Three disjoint, odd-boundary slices, no overlap or truncated Up.
            expert_m1_gu_rows(nullptr,raw,x.data()+H*t,H,I,0,1,got.data(),&view);
            expert_m1_gu_rows(nullptr,raw,x.data()+H*t,H,I,1,15,got.data(),&view);
            expert_m1_gu_rows(nullptr,raw,x.data()+H*t,H,I,15,2*I,got.data(),&view);
            if(got!=pair){std::fprintf(stderr,"mixed sliced wire %u mismatch\n",uw);return false;}
            expert_m1_act(pair.data(),0,I,act.data());
            expert_m1_dn_rows(nullptr,raw,lm.dn_offset,act.data(),H,I,0,H,expected.data()+H*t,&view);
        }
        eval_inkling2_expert_batch(nullptr,raw,raw,lm.dn_offset,x.data(),M,H,I,output.data(),nullptr,nullptr,&view);
        eval_inkling2_expert_batch(copy.data(),raw,raw,lm.dn_offset,x.data(),M,H,I,resident.data(),nullptr,nullptr,&owned);
        if(output!=expected || resident!=output){std::fprintf(stderr,"mixed whole wire %u mismatch\n",uw);return false;}
    }
    ink2::GgufAdapter::LayerExpertMeta scales;
    ok &= scales.gate_multiplier(99)==1 && scales.up_multiplier(99)==1 && scales.down_multiplier(99)==1;
    scales.gu_type=scales.up_type=scales.dn_type=40; scales.gate_scale={-0.f};scales.up_scale={0.f};
    ok &= !scales.sf4_repack_eligible(1);
    scales.up_scale={-0.f}; ok &= scales.sf4_repack_eligible(1) && !scales.sf4_repack_eligible(2);
    scales.is_fused_gu=true;scales.up_scale.clear();
    ok &= scales.sf4_repack_eligible(1) && std::signbit(scales.up_multiplier(0));
    for(uint32_t wire : {15u,25u,34u,35u,41u,43u}) {
        strata::TensorInfo ti{"role",{256,2,2},wire,0};
        const auto rb=ink2::gguf_detail::gguf_prepare_row_decode(wire,256).row_bytes();
        ok &= cpu_gguf_projection_supported(wire,256) && ink2::gguf_detail::expert_wire_stride(ti,256,2,2)==2*rb;
        ok &= !ink2::gguf_detail::expert_wire_stride(ti,256,1,4);
    }
    ok &= !cpu_gguf_projection_supported(143,256) &&
          ink2::gguf_detail::expert_wire_stride({"physical",{256,2,2},143,0},256,2,2)==112;
    return ok;
}

static bool test_transcode_failure_atomicity() {
    uint32_t off,bytes;
    if(transcoded_sk_expert_layout(SkCode::S8_K,SkCode::S4_K,SIZE_MAX-255,128,off,bytes)||off||bytes) return false;
    if(transcoded_sk_expert_layout(SkCode::S4_K,SkCode::S4_K,256,0,off,bytes)||off||bytes) return false;
    if(!transcoded_sk_expert_layout(SkCode::S8_K,SkCode::S8_K,256,128,off,bytes))return false;
    constexpr size_t rows=256, rb=272, dn_rb=136;
    constexpr uint32_t down=32+rows*rb;
    std::vector<uint8_t> raw(down+256*dn_rb),out(bytes+2,0xcd);
    GgufExpertHeader h{0x47475546u,8,8,0,1,1,1,0};
    std::memcpy(raw.data(),&h,32);
    std::string err;uint32_t doff=0;uint8_t g=0,d=0;
    auto run=[&](uint32_t src_off, size_t src_size,size_t dst_size) {
        return transcode_gguf_raw_expert_into(raw.data(),src_size,src_off,256,128,out.data()+1,dst_size,doff,g,d,err);
    };
    if(run(down-1,raw.size(),bytes)||run(down,raw.size()-1,bytes)||run(down,raw.size(),bytes-1))return false;
    raw[8]=143; // physical PTQ1_0, no CPU decoder for Down
    if(run(down,raw.size(),bytes)||!std::all_of(out.begin(),out.end(),[](uint8_t v){return v==0xcd;}))return false;
    raw[8]=8;
    return run(down,raw.size(),bytes) && doff==off && out.front()==0xcd && out.back()==0xcd;
}

static bool test_prepared_row_decoder() {
    namespace sq = strata::quant;
    bool ok = true;
    // Whole-row geometry must not silently floor alignment or wrap a
    // negative width into a huge positive size_t.
    ok &= ink2::gguf_detail::gguf_row_bytes(19, 2305) == 0;
    ok &= ink2::gguf_detail::gguf_row_bytes(0, -1) == 0;
    ok &= !sq::prepare_f32_row_decoder(sq::Type::Q4_K, 257);
    ok &= !sq::prepare_f32_row_decoder(static_cast<sq::Type>(143), 256);
    ok &= !sq::prepare_f32_row_decoder(sq::Type::F32, INT64_MAX);
    // Host decodability, not the GPU admission list, decides CPU fallback.
    for (uint32_t wire : {9u, 15u, 34u, 35u, 41u}) {
        const auto plan=ink2::gguf_detail::gguf_prepare_row_decode(wire,256);
        if (!plan) return false;
        std::vector<uint8_t> payload(3*plan.row_bytes(),0x23);
        std::vector<float> rowwise(768), batch(769,123.f);
        for(size_t i=0;i<3;++i) ok &= plan.decode(payload.data()+i*plan.row_bytes(),rowwise.data()+i*256);
        ok &= !plan.decode_rows(payload.data(),payload.size()-1,batch.data(),768,3);
        ok &= !plan.decode_rows(payload.data(),payload.size(),batch.data(),767,3);
        ok &= !plan.decode_rows(payload.data(),payload.size(),batch.data(),768,SIZE_MAX);
        ok &= batch.front()==123.f;
        ok &= plan.decode_rows(payload.data(),payload.size(),batch.data(),768,3);
        ok &= !std::memcmp(batch.data(),rowwise.data(),768*sizeof(float)) && batch.back()==123.f;
    }
    strata::TensorInfo ti;
    ti.shape={256,4};
    ok &= ink2::gguf_detail::gguf_has_rows(ti,3,256);
    ok &= !ink2::gguf_detail::gguf_has_rows(ti,5,256);
    ok &= !ink2::gguf_detail::gguf_has_rows(ti,4,128);

    // Deliberately unaligned source for scalar formats; all possible BF16
    // and FP16 bit patterns with both previous NaN semantics.
    std::vector<uint8_t> bytes(1+65536*2);
    std::vector<float> out(65536);
    for (uint32_t i=0;i<65536;++i) {
        const uint16_t h=static_cast<uint16_t>(i);
        std::memcpy(bytes.data()+1+2*i,&h,2);
    }
    auto bf=sq::prepare_f32_row_decoder(sq::Type::BF16,65536);
    ok &= bf && bf.row_bytes()==65536*2 && bf.decode(bytes.data()+1,out.data());
    for(uint32_t i=0;i<65536;++i) ok &= std::bit_cast<uint32_t>(out[i])==(i<<16);
    auto f16=sq::prepare_f32_row_decoder(sq::Type::F16,65536);
    ok &= f16 && f16.decode(bytes.data()+1,out.data());
    for(uint32_t i=0;i<65536;++i) {
        const float ref=sq::fp16_to_fp32(static_cast<uint16_t>(i));
        ok &= std::bit_cast<uint32_t>(out[i])==std::bit_cast<uint32_t>(ref);
    }
    auto rawhalf=sq::prepare_f32_row_decoder(sq::Type::F16,65536,sq::HalfNanPolicy::PreservePayload);
    ok &= rawhalf && rawhalf.decode(bytes.data()+1,out.data());
    for(uint32_t i=0;i<65536;++i) {
        const uint32_t ref=(i&0x7fffu)>0x7c00u ? ((i&0x8000u)<<16)|0x7f800000u|((i&0x3ffu)<<13)
            :std::bit_cast<uint32_t>(sq::fp16_to_fp32(static_cast<uint16_t>(i)));
        ok &= std::bit_cast<uint32_t>(out[i])==ref;
    }
    // Every short tail through multiple SIMD widths, with nonfinite
    // source at the vector boundary and guard floats after the destination.
    for (size_t n=1; n<=65; ++n) {
        std::vector<uint8_t> raw(1+2*n);
        std::vector<float> dst(n+2, 987.25f);
        for (size_t i=0;i<n;++i) {
            uint16_t h=static_cast<uint16_t>(i*577u);
            if (i==n/2) h=0x7c01u; // signaling NaN payload
            std::memcpy(raw.data()+1+2*i,&h,2);
        }
        for (auto type : {sq::Type::F16,sq::Type::BF16}) {
            for (auto policy : {sq::HalfNanPolicy::Arithmetic,sq::HalfNanPolicy::PreservePayload}) {
                auto plan=sq::prepare_f32_row_decoder(type,static_cast<int64_t>(n),policy);
                ok &= plan && plan.decode(raw.data()+1,dst.data()+1);
                ok &= dst.front()==987.25f && dst.back()==987.25f;
                for(size_t i=0;i<n;++i) {
                    uint16_t h; std::memcpy(&h,raw.data()+1+2*i,2);
                    uint32_t wanted;
                    if (type==sq::Type::BF16) wanted=uint32_t(h)<<16;
                    else if (policy==sq::HalfNanPolicy::PreservePayload && (h&0x7fffu)>0x7c00u)
                        wanted=(uint32_t(h&0x8000u)<<16)|0x7f800000u|(uint32_t(h&0x3ffu)<<13);
                    else wanted=std::bit_cast<uint32_t>(sq::fp16_to_fp32(h));
                    ok &= std::bit_cast<uint32_t>(dst[i+1])==wanted;
                }
            }
        }
    }
    ok &= !bf.decode(nullptr,out.data());

    // Prepared packed rows remain bit-identical to the established decoder.
    std::vector<uint8_t> packed(144*2,0x11);
    const auto q=sq::prepare_f32_row_decoder(sq::Type::Q4_K,512);
    std::vector<float> direct(512),ref(512);
    ok &= q && q.row_bytes()==packed.size() && q.decode(packed.data(),direct.data());
    ok &= sq::dequant_row(sq::Type::Q4_K,packed.data(),ref.data(),512);
    ok &= std::memcmp(direct.data(),ref.data(),512*sizeof(float))==0;
    // All prepared SIMD code-layouts versus the unchanged scalar row
    // oracle. Include sign-zero, subnormal, Inf/sNaN/qNaN scale blocks
    // and every packed byte/code index across the randomized fixture.
    std::mt19937 rng(9281);
    constexpr uint16_t half_scales[] = {0,0x8000,1,0x8001,0x3c00,0xbc00,0x7bff,0x7c00,0x7c01,0xfe11};
    for (auto type : {sq::Type::Q8_0,sq::Type::Q4_0,sq::Type::IQ4_NL,sq::Type::MXFP4,
                      sq::Type::NVFP4,sq::Type::IQ4_XS,sq::Type::Q2_0}) {
        const auto* info=sq::type_info(type);
        const int64_t cols=int64_t(info->blck)*127;
        const auto plan=sq::prepare_f32_row_decoder(type,cols);
        std::vector<uint8_t> weights(plan.row_bytes());
        for (auto& b:weights) b=uint8_t(rng());
        if(type!=sq::Type::MXFP4 && type!=sq::Type::NVFP4) {
            for(size_t b=0;b<127;++b) {
                const uint16_t h=half_scales[b%(sizeof(half_scales)/sizeof(half_scales[0]))];
                std::memcpy(weights.data()+b*info->bytes,&h,sizeof(h));
            }
        }
        std::vector<float> baseline(size_t(cols),-7.0f),result(size_t(cols)+2,-7.0f);
        ok &= plan && sq::dequant_row(type,weights.data(),baseline.data(),cols);
        ok &= plan.decode(weights.data(),result.data()+1);
        ok &= std::memcmp(baseline.data(),result.data()+1,size_t(cols)*sizeof(float))==0;
        ok &= result.front()==-7.0f && result.back()==-7.0f;
    }
    // K-quant scales are at the END of Q2_K and Q3_K blocks, unlike
    // the other tested codecs. Include both finite extremes and every
    // combination of non-finite/negative-zero Q2_K scale/minimum.
    for (auto type : {sq::Type::Q2_K,sq::Type::Q3_K,sq::Type::Q4_K,sq::Type::Q5_K,sq::Type::Q6_K}) {
        const auto* info=sq::type_info(type);
        constexpr size_t nb=110;
        const int64_t cols=int64_t(info->blck)*nb;
        auto plan=sq::prepare_f32_row_decoder(type,cols);
        std::vector<uint8_t> weights(plan.row_bytes());
        std::vector<float> baseline(size_t(cols),-7.f),result(size_t(cols)+2,-7.f);
        for(auto& b:weights)b=uint8_t(rng());
        for(size_t block=0;block<nb;++block) {
            const auto h=half_scales[block%10];
            auto* raw=weights.data()+block*info->bytes;
            const bool leading=type==sq::Type::Q4_K || type==sq::Type::Q5_K;
            const size_t offset=leading?0:info->bytes-(type==sq::Type::Q2_K?4:2);
            std::memcpy(raw+offset,&h,2);
            if(leading || type==sq::Type::Q2_K) {
                const auto m=half_scales[(block/10)%10];
                std::memcpy(raw+offset+2,&m,2);
            }
        }
        ok &= plan && sq::dequant_row(type,weights.data(),baseline.data(),cols);
        ok &= plan.decode(weights.data(),result.data()+1);
        ok &= std::memcmp(result.data()+1,baseline.data(),size_t(cols)*sizeof(float))==0;
        ok &= result.front()==-7.f && result.back()==-7.f;
    }
    // Prepared IQ sign-plane expansion flips the sign bit of the
    // already-scaled coefficient. This must not discard negative zero,
    // reverse negative scale semantics, or canonicalize IQ3 NaN payloads.
    for(auto type : {sq::Type::IQ2_XXS,sq::Type::IQ2_XS,sq::Type::IQ2_S,sq::Type::IQ3_XXS,sq::Type::IQ3_S}) {
        const auto* info=sq::type_info(type);
        constexpr size_t nb=256;
        const int64_t cols=int64_t(info->blck)*nb;
        auto plan=sq::prepare_f32_row_decoder(type,cols);
        std::vector<uint8_t> weights(plan.row_bytes());
        std::vector<float> baseline(size_t(cols),-7.f),result(size_t(cols)+2,-7.f);
        for(auto& b:weights)b=uint8_t(rng());
        for(size_t block=0;block<nb;++block) {
            const auto h=half_scales[block%10];
            std::memcpy(weights.data()+block*info->bytes,&h,2);
        }
        ok &= sq::dequant_row(type,weights.data(),baseline.data(),cols);
        ok &= plan.decode(weights.data(),result.data()+1);
        ok &= std::memcmp(baseline.data(),result.data()+1,size_t(cols)*sizeof(float))==0;
        ok &= result.front()==-7.f && result.back()==-7.f;
    }
    // Raw GGUF rows are byte spans, including when wrapped in other
    // artifact containers. Every recognized CPU decoder must accept an
    // arbitrary input offset without a typed unaligned dereference.
    for(int id=0;id<=43;++id) {
        const auto type=static_cast<sq::Type>(id);
        if(!sq::can_dequant(type)) continue;
        const auto* info=sq::type_info(type);
        const int64_t cols=int64_t(info->blck)*3;
        auto plan=sq::prepare_f32_row_decoder(type,cols);
        std::vector<uint8_t> weights(plan.row_bytes());
        std::vector<float> baseline(size_t(cols),-7.f),result(size_t(cols)+2,-7.f);
        for(auto& b:weights)b=uint8_t(rng());
        ok &= sq::dequant_row(type,weights.data(),baseline.data(),cols);
        for(size_t off : {1,2,3,7}) {
            std::vector<uint8_t> raw(off+weights.size());
            std::memcpy(raw.data()+off,weights.data(),weights.size());
            ok &= plan.decode(raw.data()+off,result.data()+1);
            ok &= std::memcmp(baseline.data(),result.data()+1,size_t(cols)*sizeof(float))==0;
            ok &= sq::dequant_row(type,raw.data()+off,result.data()+1,cols);
            ok &= std::memcmp(baseline.data(),result.data()+1,size_t(cols)*sizeof(float))==0;
            ok &= result.front()==-7.f && result.back()==-7.f;
        }
    }
    std::printf("prepared CPU row decoder all-half/shape/quant parity: %s\n",ok?"PASS":"FAIL");
    return ok;
}

int main() {
    bool ok = test_prepared_row_decoder();
    ok &= test_mixed_wire_views();
    ok &= test_transcode_failure_atomicity();
    ok &= test_sk_roundtrip(SkCode::S4_K, 0.994f);
    ok &= test_sk_roundtrip(SkCode::S6_K, 0.9997f);
    ok &= test_sk_roundtrip(SkCode::S8_K, 0.99997f);

    // Check codec auto-selection & block_geometry for IQ1_S (19) and IQ1_M (29)
    ok &= (choose_sk_code_for_ggml(12) == SkCode::S4_K);  // Q4_K -> S4_K
    ok &= (choose_sk_code_for_ggml(19) == SkCode::S4_K);  // IQ1_S -> S4_K
    ok &= (choose_sk_code_for_ggml(14) == SkCode::S6_K);  // Q6_K -> S6_K
    ok &= (choose_sk_code_for_ggml(8)  == SkCode::S8_K);  // Q8_0 -> S8_K
    ok &= (ink2::gguf_detail::gguf_row_bytes(19, 2304) == 9u * 50u);  // IQ1_S: 256 elems / 50 B
    ok &= (ink2::gguf_detail::gguf_row_bytes(29, 2304) == 9u * 56u);  // IQ1_M: 256 elems / 56 B

    // End-to-end GGUF_RAW -> S_K expert evaluation parity (split & interleaved, F16/BF16/Q8_0)
    ok &= test_gguf_raw_expert_transcode(8,  SkCode::S8_K, false, 0.9998f);
    ok &= test_gguf_raw_expert_transcode(8,  SkCode::S8_K, true,  0.9998f);
    ok &= test_gguf_raw_expert_transcode(1,  SkCode::S8_K, false, 0.9998f);
    ok &= test_gguf_raw_expert_transcode(30, SkCode::S8_K, true,  0.9998f);

    // Force S4_K & S6_K via INK_GGUF_SK_BITS override to verify both paths end-to-end
#ifdef _WIN32
    _putenv_s("INK_GGUF_SK_BITS", "4");
#else
    setenv("INK_GGUF_SK_BITS", "4", 1);
#endif
    ok &= test_gguf_raw_expert_transcode(8, SkCode::S4_K, false, 0.993f);
#ifdef _WIN32
    _putenv_s("INK_GGUF_SK_BITS", "6");
#else
    setenv("INK_GGUF_SK_BITS", "6", 1);
#endif
    ok &= test_gguf_raw_expert_transcode(8, SkCode::S6_K, true, 0.9990f);

    if (!ok) {
        fprintf(stderr, "ink_gguf_transcode_test: FAILED\n");
        return 1;
    }
    printf("ink_gguf_transcode_test: ALL PASS\n");
    return 0;
}
