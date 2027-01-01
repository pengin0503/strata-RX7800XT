#include "ffn_execution_plan.hpp"
#include "cuda_ffn_relay.hpp"
#include "../../glimmer/glimmer_quant_dequant.hpp"
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>
using namespace strata::kfd;
using namespace strata::kfd::ffn_quant;
using namespace strata::kfd::ffn_plan;

static void check_split(uint32_t gate,uint32_t up,uint32_t down,int32_t h,int32_t i,int32_t a) {
    auto p=split_ffn(gate,up,down,h,i,a);
    assert(p);
    auto check=[&](const Projection& full,const MatrixSlice& amd,const MatrixSlice& nv,bool columns) {
        assert(amd.projection.bytes+nv.projection.bytes==full.bytes);
        assert(amd.projection.owner==Owner::Amd && (a==i || nv.projection.owner==Owner::Cuda));
        assert(amd.projection.layout==Layout::Tile16 && (a==i || nv.projection.layout==Layout::Tile8));
        if(a==i) { assert(!nv.projection.bytes && amd.source_offset==0 && amd.source_span==full.bytes);return; }
        assert(amd.source_span<=full.bytes && nv.source_offset+nv.source_span<=full.bytes);
        std::vector<uint8_t> raw(full.bytes), result(full.bytes,0), mask(full.bytes,0);
        for(size_t j=0;j<raw.size();++j)raw[j]=uint8_t((j*7+j/79)&255);
        auto copy=[&](const MatrixSlice& s) {
            std::vector<uint8_t> packed(s.projection.bytes);
            for(uint64_t r=0;r<s.projection.n;++r) {
                auto at=s.source_offset+r*s.source_stride;
                std::memcpy(packed.data()+r*s.projection.row_bytes,raw.data()+at,s.projection.row_bytes);
                std::memcpy(result.data()+at,packed.data()+r*s.projection.row_bytes,s.projection.row_bytes);
                for(uint64_t b=0;b<s.projection.row_bytes;++b)++mask[at+b];
            }
        };
        copy(amd);copy(nv);
        assert(result==raw);
        for(auto m:mask)assert(m==1);
        if(columns)assert(nv.source_offset==amd.projection.row_bytes);
        else assert(nv.source_offset==amd.projection.bytes);
    };
    auto all=local_ffn(gate,up,down,h,i,Owner::Amd);
    assert(all);
    check(all->gate,p->amd.gate,p->cuda.gate,false);
    check(all->up,p->amd.up,p->cuda.up,false);
    check(all->down,p->amd.down,p->cuda.down,true);
    auto local=local_ffn(gate,up,down,h,i-a,Owner::Cuda);
    if(i!=a){
        assert(local && local->gate.bytes==p->cuda.gate.projection.bytes);
        assert(local->down.bytes==p->cuda.down.projection.bytes);
        assert(local->gu.packed==(format(gate).uses_i8()||format(up).uses_i8()));
        assert(local->gu.f16==(format(gate).uses_fp16()||format(up).uses_fp16()));
        assert(local->down_input.f16==format(down).uses_fp16());
    }
}
// Model-free execution oracle on real Q4_0/Q8_0 wire blocks. Compare
// split operands against slicing decoded full matrices; this tests the
// same gate/up/SILU/down semantics without pretending to run a GPU kernel.
static void check_ffn_output() {
    constexpr int h=256,i=768,a=256;
    const auto p=split_ffn(2,8,2,h,i,a);
    const auto full=local_ffn(2,8,2,h,i,Owner::Amd);
    assert(p&&full);
    using namespace strata::glimmer::quant;
    auto make_raw=[](const Projection& pr) {
        std::vector<uint8_t> data(pr.bytes);
        const size_t block=pr.wire==2?18:34;
        for(size_t pos=0;pos<data.size();pos+=block) {
            data[pos]=0;data[pos+1]=0x20; // exact half 2^-7
            for(size_t j=2;j<block;++j)data[pos+j]=uint8_t((pos/3+j*13)%256);
        }
        return data;
    };
    auto g=make_raw(full->gate),u=make_raw(full->up),d=make_raw(full->down);
    std::vector<double> x(h);
    for(int j=0;j<h;++j)x[j]=double(j%11-5)/32;
    auto row=[](const Projection& pr,const uint8_t* raw,std::span<float> decoded) {
        return pr.wire==2?dequantize_row_q4_0(raw,decoded.data(),decoded.size()):
                          dequantize_row_q8_0(raw,decoded.data(),decoded.size());
    };
    auto activation=[&](const MatrixSlice& gs,const MatrixSlice& us) {
        std::vector<double> y(gs.projection.n);
        std::vector<float> gd(h),ud(h);
        for(size_t j=0;j<y.size();++j) {
            assert(row(gs.projection,g.data()+gs.source_offset+j*gs.source_stride,gd));
            assert(row(us.projection,u.data()+us.source_offset+j*us.source_stride,ud));
            double ga=0,ua=0;
            for(int k=0;k<h;++k){ga+=gd[k]*x[k];ua+=ud[k]*x[k];}
            y[j]=ga/(1+std::exp(-ga))*ua;
        }
        return y;
    };
    const auto fg=source_slice(full->gate,0,full->gate.row_bytes,full->gate.bytes);
    const auto fu=source_slice(full->up,0,full->up.row_bytes,full->up.bytes);
    assert(fg&&fu);
    const auto all=activation(*fg,*fu);
    const auto aa=activation(p->amd.gate,p->amd.up),nn=activation(p->cuda.gate,p->cuda.up);
    assert(std::equal(aa.begin(),aa.end(),all.begin()));
    assert(std::equal(nn.begin(),nn.end(),all.begin()+a));
    std::vector<float> decoded(i),left(a),right(i-a);
    for(int n=0;n<h;++n) {
        assert(row(full->down,d.data()+size_t(n)*full->down.row_bytes,decoded));
        assert(row(p->amd.down.projection,d.data()+p->amd.down.source_offset+size_t(n)*p->amd.down.source_stride,left));
        assert(row(p->cuda.down.projection,d.data()+p->cuda.down.source_offset+size_t(n)*p->cuda.down.source_stride,right));
        assert(std::equal(left.begin(),left.end(),decoded.begin()));
        assert(std::equal(right.begin(),right.end(),decoded.begin()+a));
        double oa=0,on=0,pa=0,pn=0;
        for(int k=0;k<a;++k){oa+=decoded[k]*all[k];pa+=left[k]*aa[k];}
        for(int k=a;k<i;++k){on+=decoded[k]*all[k];pn+=right[k-a]*nn[k-a];}
        assert(std::isfinite(pa+pn)&&pa==oa&&pn==on&&pa+pn==oa+on);
    }
}
static void check_scale_plane() {
    std::mt19937 rng(20270101);
    for(int blocks:{8,80,128,208,624})for(int rows:{1,2,3,4,7,8,15,16,31,32,48,63,64,65,128,256}){
        const int first=3,total=rows+first+2,h=blocks*32;
        std::vector<float> src(size_t(total)*blocks),expected(size_t(rows)*blocks),out(expected.size());
        for(auto& value:src){const uint32_t bit=static_cast<uint32_t>(rng());std::memcpy(&value,&bit,4);}
        for(int r=0;r<rows;++r)for(int b=0;b<blocks;++b)
            std::memcpy(&expected[size_t(b)*rows+r],&src[size_t(first+r)*blocks+b],4);
        cuda_ffn::transpose_relay_scales(out.data(),src.data()+size_t(first)*blocks,rows,blocks);
        assert(std::memcmp(out.data(),expected.data(),out.size()*4)==0);
        std::vector<int8_t> x(size_t(total)*h);
        for(auto& q:x)q=static_cast<int8_t>(rng());
        cuda_ffn::I8RelayChunk chunk{rows,h};
        std::vector<uint32_t> storage((chunk.bytes()+3)/4);
        auto* packed=reinterpret_cast<int8_t*>(storage.data());
        assert(!chunk.stage(packed,x.data(),src.data(),total,first,true,18,21,false));
        assert(std::memcmp(packed,x.data()+size_t(first)*h,chunk.elements())==0);
        assert(std::memcmp(chunk.scales(packed),expected.data(),expected.size()*4)==0);
        assert(!chunk.stage_bound(packed,x.data(),src.data(),total,first,true,false));
        assert(std::memcmp(chunk.scales(packed),expected.data(),expected.size()*4)==0);
    }
}
int main(){
    check_scale_plane();
    check_ffn_output();
    constexpr uint32_t formats[]{2,3,8,12,13,14,18,20,21};
    // Same scale-policy decision for direct/captured calls, every pair.
    for(auto g:formats)for(auto u:formats)for(bool native:{false,true})for(int rows:{1,8,16,33,64,256}){
        auto layer=local_ffn(g,u,14,256,512,Owner::Cuda);
        assert(layer);
        const cuda_ffn::RelayScalePolicy policy{layer->gu,native};
        assert(policy.keep_rows(rows)==cuda_ffn::I8RelayChunk::keep_rows_for(g,u,native&&rows>1));
        for(bool row_major:{false,true})
            assert(policy.eligible(rows,row_major)==cuda_ffn::I8RelayChunk::row_native_eligible(rows,row_major,g,u));
    }
    // Nine wire formats independently tested in each semantic role.
    for(auto t:formats){check_split(t,12,18,256,768,256);check_split(18,t,13,256,768,512);check_split(12,21,t,256,512,256);}
    check_split(18,21,14,256,256,256);
    assert(!split_ffn(999,12,14,256,512,256));
    assert(!split_ffn(12,12,14,256,512,0));
    assert(!split_ffn(12,12,14,256,512,768));
    assert(!split_ffn(12,12,14,256,512,255));
    assert(!split_ffn(12,12,14,-256,512,256));
    assert(!local_ffn(12,12,14,256,512,Owner::None));
    assert(!local_ffn(12,12,14,256,0,Owner::Cuda));
    assert(!source_slice(Projection{Role::Gate,Owner::Amd,Layout::Tile16,12,256,256,144,36864}, UINT64_MAX, 144, UINT64_MAX));
    auto plan=local_ffn(18,12,21,6656,19968,Owner::Amd);
    assert(plan && plan->gu.packed && plan->gu.f16 && plan->down_input.packed && !plan->down_input.f16);
    assert(plan->bytes==matrix_bytes(18,19968,6656)+matrix_bytes(12,19968,6656)+matrix_bytes(21,6656,19968));
    std::cout<<"[PASS] physical FFN plan: reconstructed exact wire slices, mixed activation routes, overflow guards\n";
}
