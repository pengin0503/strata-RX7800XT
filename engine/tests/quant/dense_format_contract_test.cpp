// Storage, admission and expansion are distinct: do not infer GPU capability
// from a wire geometry, or a model name. No runtime SDK, GPU or model.
#include "strata/kernels/dense_formats.hpp"
#include "strata/kernels/dense_q4_1_group.hpp"
#include "strata/kernels/dense_q2_k_group.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/fp16.hpp"
#include "gguf_wire_registry_generated.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>

using namespace strata;
namespace d = kernels::dense_formats;
int main(int argc, char** argv) {
    int checks = 0;
    auto check = [&](bool ok) { ++checks; if (!ok) {
        std::fprintf(stderr, "dense_format_contract failed at check %d\n", checks); std::exit(1);
    }};
    // Every native CPU quant descriptor must agree with the generated
    // Python/Rust/Desktop wire table. External-only geometries are not promoted.
    for (int t=0;t<4096;++t) {
        const auto* native=quant::type_info(t);
        if (!native) continue;
        const auto it=std::find_if(std::begin(strata::test::kGgufWireGeometry),std::end(strata::test::kGgufWireGeometry),
                                   [t](auto r){return r.id==t;});
        check(it!=std::end(strata::test::kGgufWireGeometry));
        check(it->elements==native->blck && size_t(it->bytes)==native->bytes);
    }
    int count = 0, trial = 0;
    for (int t = -8; t < 265; ++t) {
        const auto f = d::get(t);
        if (f.expansion == d::Expansion::none) { check(!d::admitted(t)); continue; }
        ++count;
        trial += f.trial;
        const auto* ref = quant::type_info(t);
        int be = 0, bb = 0;
        check(ref && block_geometry(t, be, bb) && be == ref->blck && size_t(bb) == ref->bytes);
        check(f.trial == (t == 3 || t == 10) && (f.trial || d::admitted(t)));
        check(d::valid_slice(t, 1, 3, be, be, 2));
        check(!d::valid_slice(t, -1, 1, be, be, 2));
        check(!d::valid_slice(t, 0, 0, be, be, 2));
        check(!d::valid_slice(t, 0, 2, be - 1, be, 2)); // even if flattened count fits
        check(!d::valid_slice(t, 0, 2, be / 2, be, 2));
        check(!d::valid_slice(t, 0, 2, be, be - 1, 2));
        check(!d::valid_slice(t, INT64_MAX, 1, be, be, 2));
        check(!d::valid_slice(t, 0, INT64_MAX, be, be, 4));
        check(d::valid_slice(t, 0, 3, be, be + 8, 2));
        check(d::valid_slice(t, 0, 3, be, be + 1, 2));
    }
    check(count == 19 && trial == 2);
    const bool expect_trial = argc == 2 && std::strcmp(argv[1], "--q4-1-opt-in") == 0;
    check(d::admitted(3) == expect_trial);
    check(d::admitted(10) == (argc == 2 && std::strcmp(argv[1], "--q2-k-opt-in")==0));
    // 4 distinct rows; group offsets matter. Independent scalar decoder owns
    // the half/minimum conversion and wire interpretation.
    std::array<uint8_t, 80> wire{};
    auto half = [](const uint8_t* p){return quant::fp16_to_fp32(uint16_t(p[0]) | (uint16_t(p[1]) << 8));};
    for (int i = 0; i < 256; ++i) {
        for (int g = 0; g < 4; ++g) {
            uint8_t* p = wire.data() + 20*g;
            p[0]=uint8_t(i); p[1]=uint8_t(0x20 + 4*g);
            p[2]=uint8_t(255-i); p[3]=uint8_t(0xc0-g);
            for (int j=0; j<16; ++j) p[4+j]=uint8_t(i+j*17+9*g);
        }
        float reference[128], got[128];
        check(quant::dequant_row(quant::Type::Q4_1, wire.data(), reference, 128));
        for (int g = 0; g < 4; ++g)
            kernels::dense_q4_1_group(wire.data(),g,half,[&](int k,float x){got[g*32+k]=x;});
        check(std::memcmp(reference,got,sizeof(got)) == 0);
    }
    std::array<uint8_t,168> q2{};
    for(int i=0;i<256;++i) {
        for(int k=0;k<168;++k) q2[k]=uint8_t(i*17+31*k);
        for (int b=0;b<2;++b) { q2[b*84+81]=uint8_t(0x2c+b*4); q2[b*84+83]=0x40; }
        float got[512],ref[512];
        check(quant::dequant_row(quant::Type::Q2_K,q2.data(),ref,512));
        for(int g=0;g<16;++g) kernels::dense_q2_k_group(q2.data(),g,half,[&](int j,float x){got[g*32+j]=x;});
        check(std::memcmp(got,ref,sizeof(got))==0);
    }
    std::printf("dense format contract: %d checks, %d formats, 32768 Q4_1 and 131072 Q2_K values match\n",checks,count);
}
