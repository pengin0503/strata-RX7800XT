// Compact in-memory GGUF section layout: exercise the real CPU backend without model downloads.
#include "../ink_backend.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
using namespace ink2;
#define CHECK(c) do { if (!(c)) throw std::runtime_error(#c); } while(false)
struct Fixture {
    InkModelFile file;
    std::vector<std::vector<float>> weights;
    explicit Fixture(bool half) {
        file.kind = ModelSourceKind::Gguf;
        file.gguf_adapter = std::make_unique<GgufAdapter>();
        auto& gg = *file.gguf_adapter;
        auto& c = file.m.c;
        c.n_phys=4; c.core_start=1; c.core_end=3; c.num_passes=2;
        c.hidden=16; c.inter=16; c.n_head=4; c.head_dim=8; c.n_kv=2; c.d_rel=3;
        c.vocab_padded=c.vocab_unpadded=32; c.top_k=2; c.n_experts=3;
        c.swa_win=4; c.rel_extent=8; c.block_size=1; c.gate_rank=4;
        c.is_swa={1,0,1,0}; c.build_visit_schedule();
        file.m.dspark.target_visits={0,1,3,c.n_visits};
        unsigned seed=1;
        auto value=[&] { seed=seed*1664525u+1013904223u; return (float(int((seed>>16)%61)-30))/128.f; };
        auto add=[&](std::string name,int rows,int cols,float bias=0,bool emb=false) {
            auto& a=gg.sec1_arena;
            while(a.size()%4) a.push_back(0);
            const bool f16=half&&emb;
            TInfo ti;ti.name=name;ti.shape={rows,cols};ti.off=a.size();ti.fmt=f16?F_F16:F_F32;
            ti.bytes=size_t(rows)*cols*(f16?2:4);a.resize(a.size()+ti.bytes);
            for(int i=0;i<rows*cols;i++){float v=bias+value();uint16_t h=f32_to_fp16(v);
                if(f16)std::memcpy(a.data()+ti.off+2*i,&h,2);else std::memcpy(a.data()+ti.off+4*i,&v,4);}
            file.m.trunk.emplace(name,std::move(ti));
        };
        int D=c.hidden, H=c.n_head, KV=c.n_kv, kd=KV*c.head_dim, qd=H*c.head_dim;
        add("model.llm.embed.weight",32,D,0,true);add("model.llm.unembed.weight",32,D,0,true);
        add("model.llm.embed_norm.weight",1,D,1);add("model.llm.norm.weight",1,D,1);
        add("model.llm.attn_res.output_query",1,D);add("model.llm.middle_cycle_cross_pass_queries",4,D);
        add("model.llm.middle_cycle_cross_pass_kv_queries",4,D);
        for(int i=0;i<c.n_phys;i++){
            std::string p="model.llm.layers."+std::to_string(i);bool sw=c.is_swa[i];
            if(i)add("model.llm.attn_res.attn_queries."+std::to_string(i-1),sw?1:3,D);
            add("model.llm.attn_res.mlp_queries."+std::to_string(i),1,D);
            for(auto n:{"attn","k","v","mlp"}){
                auto s=p+".controllers."+n;
                add(s+".down_weight",c.gate_rank,2*D);add(s+".gain_weight",D,c.gate_rank);add(s+".forget_weight",D,c.gate_rank);
            }
            if(sw)add(p+".attn_norm.weight",1,D,1);
            else for(auto n:{".q_input_norm.weight",".k_input_norm.weight",".v_input_norm.weight"})add(p+n,1,D,1);
            add(p+".attn.wq_du.weight",qd,D);add(p+".attn.wk_dv.weight",kd,D);add(p+".attn.wv_dv.weight",kd,D);
            add(p+".attn.wr_du.weight",H*c.d_rel,D);add(p+".attn.attn_sink_proj.weight",H,D);
            add(p+".attn.gate_attn.weight",qd,D);add(p+".attn.wo_ud.weight",D,qd);
            for(auto n:{"k","v"}){
                auto s=p+".attn."+n+"_sconv";
                if(sw)add(s+".weight",kd,4);
                else {add(s+".static_w",4,kd);add(s+".weight_proj",KV*4,D);}
            }
            add(p+".attn.q_l2_clip.scale",1,c.head_dim,1);add(p+".attn.rel_l2_clip.scale",H,c.d_rel,1);
            add(p+".attn.rel_logits_proj.proj",c.d_rel,c.rel_extent);
            add(p+".attn_sconv.weight",D,4);add(p+".mlp_sconv.weight",D,4);
            add(p+".mlp_norm.weight",1,D,1);add(p+".mlp.gate.weight",c.n_experts,D);add(p+".mlp.gate.bias",1,c.n_experts);
            auto& lm=gg.layers.emplace_back();lm.hidden=D;lm.inter=c.inter;lm.gu_type=lm.dn_type=0;
            lm.gu_stride=lm.up_stride=lm.dn_stride=size_t(D)*c.inter*4;lm.dn_offset=32+2*lm.gu_stride;lm.body_bytes=lm.dn_offset+lm.dn_stride;
            for(auto ptr:{&lm.gu_base,&lm.up_base,&lm.dn_base}){auto& w=weights.emplace_back(lm.gu_stride/4*c.n_experts);for(float& v:w)v=value();*ptr=(const uint8_t*)w.data();}
            lm.gate_scale=lm.up_scale=lm.dn_scale=std::vector<float>(c.n_experts,1);
            for(int e=0;e<c.n_experts;e++){
                auto& de=gg.expert_dir.emplace_back();de.gu_code_id=de.dn_code_id=F_GGUF_RAW;de.dn_offset=lm.dn_offset;de.body_bytes=lm.body_bytes;
                file.dir_index_of.push_back(i*c.n_experts+e);file.vram_load_order.push_back(i*c.n_experts+e);
            }
        }
        auto& ds=file.m.dspark;
        ds.present=true; ds.hidden=D; ds.n_head=H; ds.n_kv=KV; ds.head_dim=c.head_dim;
        ds.inter=c.inter; ds.swa_win=5; ds.markov_rank=4;
        const int R=ds.markov_rank;
        auto dadd=[&](std::string n,int r,int k,float bias=0) {
            n="dspark."+n;add(n,r,k,bias);file.m.dspark_tensors.insert(file.m.trunk.extract(n));
        };
        dadd("mask_embed",1,D);dadd("norm.weight",1,D,1);dadd("fuse_weight",4,4);
        for(int l=0;l<ds.n_layers;l++){
            std::string n="layers."+std::to_string(l)+".";
            for(auto x:{"input_layernorm.weight","post_attention_layernorm.weight","dflare_norm.weight"})dadd(n+x,1,D,1);
            for(auto x:{"k_norm.weight","q_norm.weight","k_norm_ctx.weight"})dadd(n+"self_attn."+x,1,c.head_dim,1);
            for(auto x:{"k_proj.weight","v_proj.weight","k_proj_ctx.weight","v_proj_ctx.weight"})dadd(n+"self_attn."+x,kd,D);
            dadd(n+"self_attn.q_proj.weight",qd,D);dadd(n+"self_attn.o_proj.weight",D,qd);
            dadd(n+"mlp.gate_proj.weight",ds.inter,D);dadd(n+"mlp.up_proj.weight",ds.inter,D);
            dadd(n+"mlp.down_proj.weight",D,ds.inter);
        }
        dadd("markov_head.dflare_norm.weight",1,D,1);dadd("markov_head.markov_w1.weight",c.vocab_unpadded,R);
        dadd("markov_head.rnn_proj.weight",3*R,2*R+2*D);dadd("markov_head.rnn_proj.bias",1,3*R);
        dadd("markov_head.hidden_out.weight",D,R);dadd("markov_head.hidden_out.bias",1,D);
    }
};
static std::vector<float> run(Fixture& f, bool batched, KvDtype dt,bool cold=false) {
    auto b=make_cpu_backend();BackendOpts o;o.enable_dspark=false;o.parallel=2;o.threads=1;if(cold) o.ram_experts_gb=0;
    std::string err;CHECK(b->init(f.file,o,err));for(int s=0;s<2;s++)CHECK(b->alloc_slot(s,128,dt,err));
    std::vector<float> results; const int V=f.file.m.c.vocab_unpadded;
    for(int p=0;p<12;p+=3){
        StepBatch batch;
        auto execute=[&] {
            std::vector<float> lg(size_t(batch.count_logits())*V);
            CHECK(b->forward_batch(batch,lg.empty()?nullptr:lg.data(),nullptr,err));
            for(float x:lg)CHECK(std::isfinite(x));results.insert(results.end(),lg.begin(),lg.end());batch.clear();
        };
        for(int j=0;j<3;j++)for(int s=0;s<2;s++) {
            batch.push(s,p+j,(p+j+5*s)%V,j==2);if(!batched)execute();
        }
        if(batched)execute();
    }
    CHECK(!results.empty() && results.front()!=results.back());return results;
}
// A speculative window overwrites ring rows before a partial acceptance. Rerun
// from the same prefix without speculation and compare the very next logits.
static void rollback_case(Fixture& f, KvDtype dt, int keep, int window=6) {
    auto b=make_cpu_backend(); BackendOpts opts;opts.enable_dspark=false;opts.parallel=2;opts.threads=1;
    std::string err;CHECK(b->init(f.file,opts,err));for(int s=0;s<2;s++) CHECK(b->alloc_slot(s,64,dt,err));
    StepBatch batch;
    auto step=[&](int slot,int p,int tok,std::vector<float>& out){
        batch.clear();batch.push(slot,p,tok,true);CHECK(b->forward_batch(batch,out.data(),nullptr,err));
    };
    int V=f.file.m.c.vocab_unpadded;std::vector<float> a(V),z(V);
    for(int p=0;p<7;p++)for(int s=0;s<2;s++)step(s,p,p,a);
    b->snapshot_slot(0);batch.clear();for(int i=0;i<window;i++)batch.push(0,7+i,14+i,false);
    CHECK(b->forward_batch(batch,nullptr,nullptr,err));b->rollback_slot(0,7+keep);
    for(int i=0;i<keep;i++)step(1,7+i,14+i,z);
    step(0,7+keep,25,a);step(1,7+keep,25,z);CHECK(a==z);
}
static std::vector<int32_t> draft(Fixture& f) {
    auto b=make_cpu_backend();BackendOpts o;o.enable_dspark=true;o.parallel=1;o.threads=1;
    std::string err; CHECK(b->init(f.file,o,err));CHECK(b->alloc_slot(0,64,KvDtype::FP16,err));
    StepBatch batch;batch.capture_taps=true;for(int p=0;p<11;p++)batch.push(0,p,p,false);
    CHECK(b->forward_batch(batch,nullptr,nullptr,err));std::vector<int32_t> result;
    for(int p:{1,5,11}) {
        int32_t full[7];CHECK(b->dspark_draft(0,17,p,7,full,err)==7);
        for(int n:{1,3,6}){int32_t sub[7];CHECK(b->dspark_draft(0,17,p,n,sub,err)==n);
            CHECK(std::equal(sub,sub+n,full));}
        result.insert(result.end(),full,full+7);
    }
    return result;
}
static void odd_rows(){
    for(int d:{1,3,63,65,127}){
        SlotKvPages kv;kv.init(1,1,d,64,KvDtype::K8V4);
        CHECK(kv.v_row_bytes()==size_t(d+1)/2);
        std::vector<float> a(d),b(d),kx(d),vx(d),expected;
        for(int i=0;i<d;i++){a[i]=float(i%9);b[i]=float(-i%7);}
        kv.store_swa(0,62,a.data(),a.data());kv.load_swa(0,62,kx.data(),vx.data());expected=vx;
        kv.store_swa(0,63,b.data(),b.data());kv.load_swa(0,62,kx.data(),vx.data());CHECK(vx==expected);
    }
}
static void page_runs(){
    // Odd byte/group tails and a SWA wrap in the middle of a physical page.
    for(auto dt:{KvDtype::FP16,KvDtype::FP8_E4M3,KvDtype::K8V8,KvDtype::K8V4}){
        constexpr int D=67,W=69,N=144;
        SlotKvPages kv;kv.init(2,2,D,W,dt);
        std::vector<float> key(D),val(D),old_k(D),old_v(D),k(D),v(D);
        for(int i=0;i<N;++i){
            for(int j=0;j<D;++j){key[j]=float((j+i)%31-17);val[j]=float((3*j-i)%23);}
            kv.store_swa(1,i,key.data(),val.data());kv.store_global(1,i,key.data(),val.data());
        }
        CHECK(kv.swa_k_pages.back().size()==5*kv.k_row_bytes());
        for(bool swa:{true,false}){
            int seen=0,first=swa?N-W:0;
            kv.visit_rows(swa,1,first,N,k.data(),v.data(),[&](int pos){
                CHECK(pos==first+seen++);
                if(swa)kv.load_swa(1,pos,old_k.data(),old_v.data());
                else kv.load_global(1,pos,old_k.data(),old_v.data());
                CHECK(!std::memcmp(old_k.data(),k.data(),D*sizeof(float)));
                CHECK(!std::memcmp(old_v.data(),v.data(),D*sizeof(float)));
            });
            CHECK(seen==N-first);
        }
    }
}
static void draft_gap(Fixture& f) {
    auto b=make_cpu_backend();BackendOpts o;o.enable_dspark=true;o.parallel=1;o.threads=1;
    std::string err;CHECK(b->init(f.file,o,err));CHECK(b->alloc_slot(0,16,KvDtype::FP16,err));
    int32_t id=0;
    for(int i=0;i<3;++i){
        StepBatch batch;batch.capture_taps=(i!=1);batch.push(0,i,i,false);
        CHECK(b->forward_batch(batch,nullptr,nullptr,err));
    }
    CHECK(b->dspark_draft(0,0,1,1,&id,err)==1);
    CHECK(b->dspark_draft(0,2,3,1,&id,err)==0);
}
static void malformed(Fixture& f){
    auto b=make_cpu_backend();BackendOpts o;o.enable_dspark=false;o.parallel=2;o.threads=1;
    std::string err;CHECK(b->init(f.file,o,err));for(int i=0;i<2;i++)CHECK(b->alloc_slot(i,8,KvDtype::FP16,err));
    for(int which=0;which<6;which++) {
        StepBatch v;v.push(0,0,3,true);v.push(1,0,4,true);
        if(which==0)v.pos.pop_back();if(which==1)v.pos[1]=8;if(which==2)v.token_ids[1]=-1;
        if(which==3)v.token_ids[1]=32;if(which==4)v.img_embed_idx[1]=0;if(which==5)v.pos[1]=2;
        CHECK(!b->forward_batch(v,nullptr,nullptr,err));
    }
    StepBatch v;v.push(0,0,3,true);v.push(1,0,3,true);std::vector<float> lg(64);
    CHECK(b->forward_batch(v,lg.data(),nullptr,err));CHECK(std::equal(lg.begin(),lg.begin()+32,lg.begin()+32));
    CHECK(!b->save_prompt_checkpoint(0,2));CHECK(b->save_prompt_checkpoint(0,1));
    b->rollback_slot(0,0);CHECK(!b->restore_prompt_checkpoint(0,1));
    const double bytes=f.file.expert_directory().front().body_bytes;
    auto partial=make_cpu_backend();o.ram_experts_gb=(2*bytes+1)/1073741824.;
    f.file.vram_load_order.insert(f.file.vram_load_order.begin(),0);CHECK(partial->init(f.file,o,err));
    CHECK(partial->stats().ram_experts_loaded==2);f.file.vram_load_order.erase(f.file.vram_load_order.begin());
}
// Change only Up to a signed-integer wire plus exact binary scale. The
// original weights are dyadic, so logits must match the original full F32
// model for both privately resident bodies and demand-mapped views.
static void mixed_cpu_end_to_end(Fixture& reference) {
    Fixture alt(false);
    const int n=alt.file.m.c.n_experts;
    std::vector<std::vector<int16_t>> wire(alt.file.gguf_adapter->layers.size());
    for(size_t l=0;l<wire.size();++l) {
        auto& lm=alt.file.gguf_adapter->layers[l];
        auto& packed=wire[l];packed.reserve(lm.up_stride*n/sizeof(float));
        const auto* f=reinterpret_cast<const float*>(lm.up_base);
        for(size_t j=0;j<lm.up_stride*n/sizeof(float);++j) packed.push_back(int16_t(f[j]*128.f));
        lm.up_type=25;lm.up_stride/=2;lm.up_base=reinterpret_cast<const uint8_t*>(packed.data());
        lm.up_scale.assign(n,1.f/128.f);lm.dn_offset=32+lm.gu_stride+lm.up_stride;lm.body_bytes=lm.dn_offset+lm.dn_stride;
        for(int e=0;e<n;++e){auto& ent=alt.file.gguf_adapter->expert_dir[l*n+e];ent.dn_offset=lm.dn_offset;ent.body_bytes=lm.body_bytes;}
    }
    const auto expected=run(reference,true,KvDtype::FP16);
    CHECK(run(alt,true,KvDtype::FP16)==expected);
    CHECK(run(alt,true,KvDtype::FP16,true)==expected);
}
int main(int argc, char** argv) {
    try {
        Fixture full(false), half(true);
        if(argc==3 && std::string(argv[1])=="draft"){auto ids=draft(full);FILE* fp=std::fopen(argv[2],"wb");CHECK(fp);
            CHECK(std::fwrite(ids.data(),sizeof(int32_t),ids.size(),fp)==ids.size());std::fclose(fp);return 0;}
        if(argc==1) {
            for(int e=-13;e<=15;++e) for(int sign:{-1,1}) {
                float x=std::ldexp(float(sign),e);
                CHECK(f32_to_fp16(std::nextafter(x,0.f))==f32_to_fp16(x));
            }
            CHECK(f32_to_fp16(65504.f)==0x7bff && f32_to_fp16(65520.f)==0x7c00);
            mixed_cpu_end_to_end(full);malformed(full);odd_rows();page_runs();draft_gap(full);CHECK(draft(full)==draft(half));}
        for(auto fmt:{KvDtype::FP16,KvDtype::FP8_E4M3,KvDtype::K8V8,KvDtype::K8V4}) {
            auto a=run(full,false,fmt), b=run(full,true,fmt);
            CHECK(a==b);
            if(argc==2){FILE* fp=std::fopen(argv[1],"ab");CHECK(fp);std::fwrite(a.data(),sizeof(float),a.size(),fp);std::fclose(fp);}
            else { CHECK(run(half,true,fmt)==a); CHECK(run(full,true,fmt,true)==a); for(int keep : {0,1,3,6}) rollback_case(full,fmt,keep); rollback_case(full,fmt,10,13); }
        }
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
    return 0;
}
