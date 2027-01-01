// tests/quant/quant_selftest.cpp - the layer without ggml: type table, probe, and every kernel against the reference (selfcheck.hpp).
#include <algorithm>
#include <vector>
#include <cstdio>
#include "strata/quant/dequant.hpp"
#include <limits>
#include <cstring>

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/selfcheck.hpp"
#include "strata/quant/types.hpp"

namespace sq = strata::quant;

static int g_fail = 0;
#define CHECK(c, ...)                                  \
    do {                                               \
        if (!(c)) {                                    \
            ++g_fail;                                  \
            std::printf("FAIL line %d: ", __LINE__);   \
            std::printf(__VA_ARGS__);                  \
            std::printf("\n");                         \
        }                                              \
    } while (0)

// Use numeric wire IDs on purpose: this is a file-format oracle, independent
// of the engine's enum. Padded destinations and a misaligned file view catch
// the last-block and odd-offset cases that occur in packed expert payloads.
static bool extended_wire_decoders() {
    struct Codec { int id, elements, bytes, scale; };
    constexpr Codec codecs[]={{41,128,18,0},{34,256,54,52},{35,256,66,64},
                              {9,32,36,0},{15,256,292,0}};
    for (auto c:codecs) {
        constexpr int blocks=256;
        const int n=blocks*c.elements;
        const auto t=static_cast<sq::Type>(c.id);
        auto decoder=sq::prepare_f32_row_decoder(t,n);
        if (!decoder || decoder.row_bytes()!=size_t(blocks*c.bytes) ||
            sq::prepare_f32_row_decoder(t,n-1)) return false;
        std::vector<uint8_t> buf(1+blocks*c.bytes);
        std::vector<float> want(n), out(n+2,919.0f);
        for(int b=0;b<blocks;++b) {
            uint8_t* p=buf.data()+1+b*c.bytes;
            for (int j=0;j<c.bytes;++j) p[j]=uint8_t(b+j*97);
            const float scale=(b&1)?-0.5f:1.f;
            const uint16_t half=(b&1)?0xb800:0x3c00;
            if(c.id==15) std::memcpy(p,&scale,4); else std::memcpy(p+c.scale,&half,2);
            for(int j=0;j<c.elements;++j) {
                int code;
                if(c.id==41) code=((p[2+j/8]>>(j%8))&1)?1:-1;
                else if(c.id==35) code=int((p[(j/128)*32+j%32]>>((j%128/32)*2))&3)-1;
                else if(c.id==34) {
                    const int base=j<160?0:j<240?32:48, start=j<160?0:j<240?160:240, span=j<160?32:j<240?16:4;
                    unsigned x=p[base+(j-start)%span];
                    for(int k=0;k<(j-start)/span;++k) x=(x*3)&255;
                    code=int((x*3)>>8)-1;
                } else code=int(static_cast<int8_t>(p[4+j]));
                want[b*c.elements+j]=scale*code;
            }
        }
        if (!decoder.decode(buf.data()+1,out.data()+1) ||
            std::memcmp(want.data(),out.data()+1,size_t(n)*4) || out.front()!=919.f || out.back()!=919.f) return false;
        std::fill(out.begin()+1,out.end()-1,919.f);
        if (!sq::dequant_row(t,buf.data()+1,out.data()+1,n) ||
            std::memcmp(want.data(),out.data()+1,size_t(n)*4)) return false;
    }
    return true;
}

int main() {
    CHECK(extended_wire_decoders(), "actual bit/ternary/int8 block layouts to FP32");
    const sq::Caps& c = sq::caps();
    // A finite large scale saturates at FP16 max; quant code conversion
    // must saturate before integer casts, not turn +FLT_MAX into -128.
    {
        float x[32]{};
        x[0] = x[16] = std::numeric_limits<float>::max();
        x[1] = x[17] = -x[0];
        alignas(16) unsigned char q[36]{};
        sq::quantize_q8_0_ref(x,q,32);
        CHECK(static_cast<int8_t>(q[2]) == 127 && static_cast<int8_t>(q[3]) == -127, "Q8_0 extreme finite saturation");
        sq::quantize_q8_1_ref(x,q,32);
        CHECK(static_cast<int8_t>(q[4]) == 127 && static_cast<int8_t>(q[5]) == -127, "Q8_1 extreme finite saturation");
        sq::quantize_q4_0_ref(x,q,32);
        CHECK(q[2] == 0 && q[3] == 255, "Q4_0 extreme finite saturation");
    }

    std::printf("quant_selftest: best isa %s, default contract %s (avx=%d avx2=%d avx512=%d vnni=%d neon=%d)\n", sq::isa_name(sq::best_isa()),
                sq::arith_name(sq::default_arith()), c.avx, c.avx2, c.avx512, c.avx512_vnni, c.neon);

    // the table: sizes the GGUF format fixes, unknown ids answered nullptr
    CHECK(sq::row_bytes(12, 256) == 144, "q4_K row of 256 is 144 bytes");
    CHECK(sq::row_bytes(15, 512) == 584, "q8_K row of 512");
    CHECK(sq::row_bytes(8, 64) == 68, "q8_0 row of 64");
    CHECK(sq::row_bytes(42, 128) == 36, "q2_0 row of 128");
    CHECK(sq::row_bytes(12, 100) == 0, "not whole blocks");
    CHECK(sq::type_info(44) == nullptr && sq::type_info(-1) == nullptr && sq::type_info(100) == nullptr && sq::type_info(4) == nullptr, "unknown ids");
    CHECK(sq::type_info(sq::Type::IQ4_NL)->act == sq::Type::Q8_0, "iq4_nl takes q8_0");
    CHECK(sq::type_info(sq::Type::Q5_1)->act == sq::Type::Q8_1, "q5_1 takes q8_1");
    CHECK(sq::type_info(sq::Type::IQ2_S)->act == sq::Type::Q8_K, "iq2_s takes q8_K");

    // every dot kernel the layer has, that this CPU can run, against the Generic reference on exact data
    int dots = 0, acts = 0;
    for (int t = 0; t < 150; ++t) {
        const sq::TypeInfo* ti = sq::type_info(t);
        if (ti == nullptr || !ti->has_dot) continue;
        for (sq::Arith a : {sq::Arith::Generic, sq::Arith::Avx, sq::Arith::Avx2, sq::Arith::Neon}) {
            const sq::DotKernel* ks[16];
            const int n = sq::dot_kernels(ti->type, a, ks, 16);
            for (int i = 0; i < n; ++i) {
                if (!sq::isa_ok(ks[i]->isa)) continue;
                std::string why;
                const bool ok = sq::selfcheck(*ks[i], &why);
                CHECK(ok, "%s", why.c_str());
                alignas(64) uint8_t tiny[16]{};
                float malformed=93.0f;
                ks[i]->fn(ti->blck+1,&malformed,tiny,tiny);
                CHECK(malformed==0.0f,"%s partial block guard",ks[i]->name);
                malformed=93.0f;
                ks[i]->fn(ti->blck,&malformed,nullptr,tiny);
                CHECK(malformed==0.0f,"%s null weight guard",ks[i]->name);
                malformed=93.0f;
                ks[i]->fn(ti->blck,&malformed,tiny,nullptr);
                CHECK(malformed==0.0f,"%s null activation guard",ks[i]->name);
                ks[i]->fn(ti->blck,nullptr,tiny,tiny);
                ++dots;
            }
        }
        CHECK(sq::dot_kernel(ti->type, sq::Arith::Generic) != nullptr, "%s has no Generic dot", ti->name);
        CHECK(sq::checked_dot_kernel(ti->type, sq::Arith::Generic) != nullptr, "%s has no checked Generic kernel", ti->name);
        CHECK(sq::checked_dot_kernel(ti->type, sq::default_arith()) != nullptr, "%s has no checked kernel of the default contract", ti->name);
    }
    for (sq::Type t : {sq::Type::Q8_0, sq::Type::Q8_1, sq::Type::Q8_K})
        for (sq::Arith a : {sq::Arith::Generic, sq::Arith::Avx, sq::Arith::Avx2, sq::Arith::Neon}) {
            const sq::ActKernel* k = sq::act_kernel(t, a);
            if (k == nullptr || k->arith != a) continue;
            std::string why;
            CHECK(sq::selfcheck(*k, &why), "%s", why.c_str());
            alignas(64) unsigned char sentinel[16];
            std::memset(sentinel,0x5a,sizeof(sentinel));
            float tiny=0.0f;
            k->fn(&tiny,sentinel,sq::type_info(t)->blck+1);
            CHECK(sentinel[0]==0x5a && sentinel[15]==0x5a,"%s invalid block leaves output untouched",k->name);
            ++acts;
        }
    for (sq::Type t : {sq::Type::Q8_0, sq::Type::Q8_1, sq::Type::Q8_K}) { CHECK(sq::checked_act_kernel(t, sq::Arith::Generic) != nullptr, "no checked Generic activation kernel"); CHECK(sq::checked_act_kernel(t, sq::default_arith()) != nullptr, "no checked activation kernel of the default contract"); }

    for(int type=0;type<150;++type) {
        const auto* ti=sq::type_info(type);
        if(!ti) continue;
        for(auto isa:{sq::Isa::Avx2,sq::Isa::Avx512}) {
            const auto* k=sq::dot_x4_kernel(ti->type,sq::Arith::Avx2,isa);
            if(!k)continue;
            alignas(64) uint8_t tiny=0;
            float out[4]{1,2,3,4};
            k->fn(ti->blck,out,&tiny,1,&tiny);
            CHECK(out[0]==0 && out[1]==0 && out[2]==0 && out[3]==0,"%s short stride guard",k->name);
            out[0]=out[1]=out[2]=out[3]=1;
            k->fn(ti->blck,out,&tiny,std::numeric_limits<size_t>::max()/3,&tiny);
            CHECK(out[0]==0 && out[1]==0 && out[2]==0 && out[3]==0,"%s complete span overflow guard",k->name);
        }
    }
    // Padded strides remain legal and bit-exact.
    if(const auto* k=sq::dot_x4_kernel(sq::Type::Q8_0,sq::Arith::Avx2)) {
        alignas(64) unsigned char rows[4][64]{}, act[64]{};
        float input[32];for(int i=0;i<32;++i)input[i]=float(i)-16;
        sq::quantize_q8_0_ref(input,act,32);
        for(int r=0;r<4;++r) {
            input[0]=float(r+1);sq::quantize_q8_0_ref(input,rows[r],32);
        }
        float out[4]{};k->fn(32,out,rows,64,act);
        const auto* one=sq::dot_kernel(sq::Type::Q8_0,k->arith);
        for(int r=0;r<4;++r) {
            float single=0;one->fn(32,&single,rows[r],act);
            CHECK(out[r]==single,"padded x4 row equals single dot");
        }
    }
    // the Q4_0 requantizer: a ramp of 32 values 0..31 -> d = max/-8 with max = 31 -> d = -3.875, ids from the ggml rule
    float ramp[32];
    for (int i = 0; i < 32; ++i) ramp[i] = (float) i;
    unsigned char blk[18];
    sq::quantize_q4_0_ref(ramp, blk, 32);
    CHECK(blk[0] == 0xC0 && blk[1] == 0xC3, "q4_0 scale of the ramp is fp16 -3.875 (0xC3C0), got %02x%02x", blk[1], blk[0]);
    CHECK(blk[2] == 0x48, "q4_0 first byte of the ramp is 0x48 (x=0 -> 8, x=16 -> 4), got %02x", blk[2]);

    std::printf("quant_selftest: %d dot kernels, %d activation kernels checked, %d failures -> %s\n", dots, acts, g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
