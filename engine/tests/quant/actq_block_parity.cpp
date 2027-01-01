// Link this fixture against either native expert.cpp + q2_avx1/q2_avx2
// or the portable kernel. The scalar oracle is not production code.
#include "strata/kernels/cpu/expert.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace strata::kernels::cpu;
using Fn = void(*)(const float*, int, ActQ&);

static bool run(Fn fn, int& tested) {
    std::mt19937 rng(78003060);
    ActQ a{};
    std::array<float,QKA> row{};
    for(int trial=0;trial<1024;++trial) {
        for(float& x : row) x = float(int(rng()%2049)-1024) * 0.25f;
        if(trial<3*QKA)
            row[trial%QKA] = trial<QKA ? std::numeric_limits<float>::quiet_NaN() :
                            trial<2*QKA ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity();
        if (trial==3*QKA) row.fill(std::numeric_limits<float>::denorm_min());
        if (trial==3*QKA+1) row.fill(1e-36f);  // positive scale, reciprocal may overflow
        if (trial==3*QKA+2) row.fill(0);
        float m=0; bool bad=false;
        for(float x : row) { if(!std::isfinite(x)) bad=true; else m=std::max(m,std::abs(x)); }
        const float s = m / 127.f, inv=s>0 ? 1.f/s : 0.f;
        bad |= inv==0 || !std::isfinite(inv);
        a.bp_pairs=123; fn(row.data(),QKA,a);
        int sum=0;
        if (a.nchunks!=1 || a.bp_pairs!=0 || a.scale[0]!=(bad?0:s)) return false;
        for(int j=0;j<QKA;++j) {
            int v=0;
            if (!bad) {
                const float t=row[j]*inv;
                v=std::clamp(int(t+(t>=0?.5f:-.5f)),-127,127);
            }
            if(a.q[j]!=v) return false;
            sum+=v;
        }
        if(a.sum[0]!=sum || a.hx[0]!=(bad?0:s)*sum) return false;
        ++tested;
    }
    struct Guarded { ActQ a; uint64_t canary=0xabcd0321; } slot{};
    std::vector<float> w(H*2,1.f);
    fn(w.data(),int(w.size()),slot.a);
    if (slot.a.nchunks!=MAXC || slot.canary!=0xabcd0321) return false;
    slot.a.bp_pairs=120; fn(nullptr,0,slot.a);
    return slot.a.nchunks==0 && slot.a.bp_pairs==0;
}
int main() {
    int tested=0;
    if(!run(act_quant_q8_1,tested)) return 1;
#ifdef STRATA_ACTQ_NATIVE_FIXTURE
    if(!run(act_quant_q8_1_avx1,tested) || !run(act_quant_q8_1_avx2,tested)) return 1;
#endif
    std::printf("%d actual quantized blocks, per-lane bits/sidecars/bounds passed\n",tested);
}
