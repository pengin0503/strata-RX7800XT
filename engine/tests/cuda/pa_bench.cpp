// pa_bench - the prompt path's sparse attention (qsa_prompt_attn_batch) on a recorded selection: a STRATA_QSA_DUMP
// record of one QSA layer and chunk (int32 {layer, p0, T, cap}, T * cap cells, then T * kStepCount steps, written
// with STRATA_QSA_DUMP_STEPS=1), random q and int8 K/V (the values do not change the work), one page per 4 cells.
// usage: pa_bench DUMP [reps]   - prints the median time and a hash of the output (for A/B of kernel variants)
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "pa_bench_capture.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <limits>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); return 1; } } while (0)

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: pa_bench DUMP [reps] [--layer N --end-position N --kv int8|q4_0 --require-exact]\n");
        return 2;
    }
    if(argc==3&&std::strcmp(argv[2],"--list")==0) {
        strata::bench::QsaCapture ignored;
        std::string error;
        std::vector<std::array<int32_t,4>> records;
        if(!strata::bench::read_qsa_capture(argv[1],-1,-1,ignored,error,&records)) {
            std::fprintf(stderr,"QSA capture: %s\n",error.c_str());return 2;
        }
        for(const auto& h:records)
            std::printf("layer=%d pos0=%d rows=%d cap=%d end-position=%lld\n",
                        h[0],h[1],h[2],h[3],(long long)h[1]+h[2]);
        return 0;
    }
    int reps=5,want_layer=-1;
    int64_t want_end=-1;
    bool q4=false,require_exact=false;
    auto number=[](const char* v,auto& result) {
        const auto* end=v+std::strlen(v);
        auto r=std::from_chars(v,end,result);
        return r.ec==std::errc{}&&r.ptr==end;
    };
    int i=2;
    if(i<argc&&argv[i][0]!='-') {
        if(!number(argv[i++],reps))return 2;
    }
    for(;i<argc;++i) {
        if(std::strcmp(argv[i],"--layer")==0&&i+1<argc&&number(argv[++i],want_layer)&&want_layer>=0) {}
        else if(std::strcmp(argv[i],"--end-position")==0&&i+1<argc&&number(argv[++i],want_end)&&want_end>0) {}
        else if(std::strcmp(argv[i],"--kv")==0&&i+1<argc) {
            const std::string val=argv[++i];
            if(val!="int8"&&val!="q4_0")return 2;
            q4=val=="q4_0";
        } else if(std::strcmp(argv[i],"--require-exact")==0)require_exact=true;
        else {std::fprintf(stderr,"invalid option %s\n",argv[i]);return 2;}
    }
    if(reps<1||reps==INT_MAX||(require_exact&&!std::getenv("PA_BENCH_REF")))return 2;
    static_assert(strata::kernels::kStepCount==4&&strata::kernels::kStepWidth==3);
    strata::bench::QsaCapture capture;
    std::string error;
    if(!strata::bench::read_qsa_capture(argv[1],want_layer,want_end,capture,error)) {
        std::fprintf(stderr,"QSA capture: %s\n",error.c_str());return 2;
    }
    const int64_t p0=capture.pos0,T=capture.rows,cap=capture.cap;
    const auto& ids=capture.ids;
    const auto& steps=capture.steps;
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    const int64_t cells = p0 + T, HD = s.head_dim, KVH = s.n_head_kv, NH = s.n_head;
    if(HD<=0||KVH<=0||NH<=0||s.page_size<=0||s.idx_block<=0||(q4?HD%32:HD%64))return 2;
    // Confirm capture steps match the compiled operator's geometry, rather
    // than silently reinterpreting another model's selection.
    for(int64_t j=0;j<T;++j) {
        const auto* step=steps.data()+j*strata::kernels::kStepCount;
        const int64_t nk=p0+j+1;
        if(step[strata::kernels::kStepNBid]!=nk/s.idx_block||
           step[strata::kernels::kStepWidth]!=strata::kernels::qsa_selection_width(nk,s)) {
            std::fprintf(stderr,"capture shape differs from compiled QSA geometry\n");return 2;
        }
    }
    const int64_t pages = (cells + s.page_size - 1) / s.page_size;
    const auto safe_product=[](size_t a,size_t b,size_t c,size_t d) {
        return a&&b&&c&&d&&a<=SIZE_MAX/b/c/d;
    };
    if(!safe_product(T,NH,HD,sizeof(float))||!safe_product(pages,KVH,s.page_size,HD))return 2;
    std::printf("layer %d p0 %lld T %lld cap %lld, %lld cells, %lld heads / %lld KV heads x %lld\n", capture.layer, (long long) p0,
                (long long) T, (long long) cap, (long long) cells, (long long) NH, (long long) KVH, (long long) HD);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> u8(-127, 127);
    std::vector<float> q((size_t) (T * NH * HD));
    for (auto& x : q) x = nd(rng);
    // Same-fixture identity for diagnostic A/B, not a cryptographic artifact
    // or model-quality receipt. Full capture contents actually used enter it.
    uint64_t input_key=1469598103934665603ull;
    auto mix=[&](uint64_t v){input_key=(input_key^v)*1099511628211ull;};
    for(auto x:{int64_t(capture.layer),p0,T,cap,HD,KVH,NH,s.page_size,s.idx_block,s.idx_top_k,
                s.n_rot,int64_t(q4)})mix(static_cast<uint64_t>(x));
    for(auto x:ids)mix(static_cast<uint32_t>(x));
    for(auto x:steps)mix(static_cast<uint32_t>(x));
    const std::string scope="pa-bench-synthetic-v2:"+std::to_string(input_key);
    std::printf("fixture %s\n",scope.c_str());
    if(const char* rf=std::getenv("PA_BENCH_REF")) {
        std::ifstream source(std::string(rf)+".scope");
        std::string recorded;
        if(source&&std::getline(source,recorded)) {
            if(recorded!=scope){std::fprintf(stderr,"reference fixture differs\n");return 1;}
        } else if(require_exact) {
            std::fprintf(stderr,"exact comparison needs a matching reference scope receipt\n");return 1;
        }
    }
    std::printf("captured selections/steps; %s synthetic Q/K/V; screening only (not full-context Needle/KLD)\n",
                q4?"q4_0":"int8");
    const size_t kv_rows=static_cast<size_t>(pages)*KVH*s.page_size;
    const size_t kv_n=kv_rows*(q4?HD/32*18:HD);
    const size_t sc_n=q4?0:kv_rows*(HD/64);
    std::vector<uint8_t> kq(kv_n),vq(kv_n);
    std::vector<uint16_t> ks(sc_n),vs(sc_n);
    if(q4) {
        for(auto* pool:{&kq,&vq})for(size_t offset=0;offset<pool->size();offset+=18) {
            // Finite signed half scale, diverse nibble codes; reproducible
            // across fresh processes. These are not the captured model's K/V.
            uint16_t d=static_cast<uint16_t>(0x2000u+(rng()%2048));
            if(rng()&1)d|=0x8000u;
            std::memcpy(pool->data()+offset,&d,2);
            for(size_t j=2;j<18;++j)(*pool)[offset+j]=static_cast<uint8_t>(rng());
        }
    } else {
        for(auto& x:kq)x=static_cast<uint8_t>(u8(rng));
        for(auto& x:vq)x=static_cast<uint8_t>(u8(rng));
        for(size_t j=0;j<sc_n;++j) {
            ks[j]=0x2000+static_cast<uint16_t>(j%512);
            vs[j]=0x2000+static_cast<uint16_t>((j*7)%512);
        }
    }
    std::vector<int32_t> pt((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) pt[(size_t) i] = (int32_t) i;

    float *dq, *dattn;
    uint8_t *dk, *dv;
    uint16_t *dks=nullptr, *dvs=nullptr;
    int32_t *dids, *dsteps, *dpt;
    CK(cudaMalloc(&dq, q.size() * 4));
    CK(cudaMalloc(&dattn, (size_t) (T * NH * HD) * 4));
    CK(cudaMalloc(&dk, kv_n));
    CK(cudaMalloc(&dv, kv_n));
    if(sc_n) {CK(cudaMalloc(&dks,sc_n*2));CK(cudaMalloc(&dvs,sc_n*2));}
    CK(cudaMalloc(&dids, ids.size() * 4));
    CK(cudaMalloc(&dsteps, steps.size() * 4));
    CK(cudaMalloc(&dpt, pt.size() * 4));
    CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dk, kq.data(), kv_n, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, vq.data(), kv_n, cudaMemcpyHostToDevice));
    if(sc_n) {CK(cudaMemcpy(dks,ks.data(),sc_n*2,cudaMemcpyHostToDevice));
              CK(cudaMemcpy(dvs,vs.data(),sc_n*2,cudaMemcpyHostToDevice));}
    CK(cudaMemcpy(dids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsteps, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dpt, pt.data(), pt.size() * 4, cudaMemcpyHostToDevice));
    strata::kernels::QsaAttnPools pools;
    if(q4) {pools.k_q4=dk;pools.v_q4=dv;}
    else {pools.k_q=reinterpret_cast<int8_t*>(dk);pools.v_q=reinterpret_cast<int8_t*>(dv);
          pools.k_scale=dks;pools.v_scale=dvs;}
    pools.page_table=dpt;
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::vector<float> ms;
    for (int r = 0; r < reps + 1; ++r) {
        CK(cudaEventRecord(e0, st));
        if (!strata::kernels::qsa_prompt_attn_batch(dq, pools, dids, dsteps, cap, s, dattn, T, st)) {
            std::fprintf(stderr, "qsa_prompt_attn_batch declined\n");
            return 1;
        }
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float t = 0;
        CK(cudaEventElapsedTime(&t, e0, e1));
        if (r > 0) ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    std::vector<float> out((size_t) (T * NH * HD));
    CK(cudaMemcpy(out.data(), dattn, out.size() * 4, cudaMemcpyDeviceToHost));
    if(!std::all_of(out.begin(),out.end(),[](float x){return std::isfinite(x);})) {
        std::fprintf(stderr,"nonfinite attention output\n");return 1;
    }
    uint64_t h = 1469598103934665603ull;
    for (float x : out) { uint32_t b; std::memcpy(&b, &x, 4); h = (h ^ b) * 1099511628211ull; }
    double ss = 0;
    for (float x : out) ss += (double) x * x;
    std::printf("prompt attention: median %.3f ms (min %.3f) over %d; output hash %016llx, rms %.6g\n", ms[ms.size() / 2],
                ms[0], reps, (unsigned long long) h, std::sqrt(ss / (double) out.size()));
    if (const char* rf = std::getenv("PA_BENCH_REF")) {   // another variant's PA_BENCH_OUT: relative RMS and worst difference
        std::vector<float> ref(out.size());
        std::FILE* g=std::fopen(rf,"rb");
        if(!g) {std::perror(rf);return 1;}
        const size_t got=std::fread(ref.data(),4,ref.size(),g);
        const bool complete=got==ref.size()&&std::fgetc(g)==EOF&&!std::ferror(g);
        std::fclose(g);
        if(!complete||!std::all_of(ref.begin(),ref.end(),[](float x){return std::isfinite(x);})) {
            std::fprintf(stderr,"invalid reference length or values\n");return 1;
        }
        double e2=0,r2=0,worst=0;
        for(size_t j=0;j<out.size();++j) {
            const double d=(double)out[j]-ref[j];e2+=d*d;r2+=(double)ref[j]*ref[j];
            worst=std::max(worst,std::fabs(d));
        }
        const bool equal=std::memcmp(out.data(),ref.data(),out.size()*sizeof(float))==0;
        std::printf("against %s: relative RMS %.3e, worst |diff| %.3e, bit-exact=%d\n",
                    rf,std::sqrt(e2/std::max(r2,1e-30)),worst,int(equal));
        if(require_exact&&!equal)return 1;
    }
    if (const char* o = std::getenv("PA_BENCH_OUT")) {   // the output, for an accuracy comparison of two variants
        std::FILE* g=std::fopen(o,"wb");
        if(!g){std::perror(o);return 1;}
        const bool wrote=std::fwrite(out.data(),4,out.size(),g)==out.size();
        if(std::fclose(g)!=0||!wrote)return 1;
        std::ofstream receipt(std::string(o)+".scope",std::ios::trunc);
        if(!(receipt<<scope<<"\n"))return 1;
        receipt.close();
        if(!receipt)return 1;
    }
    return 0;
}
