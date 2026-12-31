#include "../ink_serve.h"
#include <cstdio>
#include <sstream>
#define CHECK(x) do { if(!(x)) { std::fprintf(stderr,"line %d failed: %s\n",__LINE__,#x); return 1; } } while(false)
// Independent full-order reference preserving the original normalization and RNG.
static int32_t reference_sample(const std::vector<float>& lg,const ink2::SampleOpts& s,
                                std::mt19937_64& rng,int draft=-1,bool* accepted=nullptr) {
    std::vector<int> ids(lg.size());std::iota(ids.begin(),ids.end(),0);
    std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return lg[a]>lg[b];});
    const int K=s.top_k<=0?static_cast<int>(lg.size()):std::min<int>(lg.size(),s.top_k);
    std::vector<double> p(K);
    double mx=lg[ids[0]],sum=0;
    for(int i=0;i<K;++i){p[i]=std::exp((lg[ids[i]]-mx)/static_cast<double>(s.temperature));sum+=p[i];}
    for(auto& v:p)v/=sum;
    int keep=K;
    if(s.min_p>0){const double lim=static_cast<double>(s.min_p)*p[0];keep=1;while(keep<K&&p[keep]>=lim)++keep;}
    if(s.top_p<1){double c=0;int j=0;while(j<keep){c+=p[j++];if(c>=static_cast<double>(s.top_p))break;}keep=std::max(1,j);}
    double z=0;int where=-1;
    for(int i=0;i<keep;++i){z+=p[i];if(ids[i]==draft)where=i;}
    if(!accepted) {
        std::uniform_real_distribution<double> u(0.,z);double r=u(rng),c=0;
        for(int i=0;i<keep;++i){c+=p[i];if(r<=c)return ids[i];}
        return ids[keep-1];
    }
    *accepted=false;
    std::uniform_real_distribution<double> u(0.,1.);
    if(where>=0&&(keep==1||u(rng)<p[where]/z)){*accepted=true;return draft;}
    const double rem=z-(where>=0?p[where]:0.);
    if(rem<=0){*accepted=where>=0;return where>=0?draft:ids[0];}
    const double r=u(rng)*rem;double c=0;int last=ids[0];
    for(int i=0;i<keep;++i){if(i==where)continue;last=ids[i];c+=p[i];if(r<=c)return ids[i];}
    return last;
}
int main() {
    using namespace ink2;
    ParsedGen p; std::string err;
    const std::string good="GENERATE q 128 seed=18446744073709551615 top_k=128 temperature=0.83 hold=12:34 1,2,3";
    CHECK(parse_gen_cmd(good,p,err));
    CHECK(p.s.seed==UINT64_MAX && p.s.hold_budget==12 && p.ids.size()==3 && p.s.top_k==128);
    for(const char* bad : {"BGEN foo 4 1,2","BGEN 999999999999 4 1,2","GEN 2 temperature=nan 1,2",
          "GEN 2 top_k=1e100 1,2","GEN 2 penalty_last_n=1.1 1,2","GEN 2 seed=garbage 1,2",
          "GEN 2 hold=nan:1 1,2","GEN 2 min_p=0.1garbage 1,2","GEN 2 temperature=1e-100 1,2"})
        CHECK(!parse_gen_cmd(bad,p,err));
    std::string long_cmd="GEN 2 ";
    for(int i=0;i<1000000;++i) { if(i) long_cmd+=','; long_cmd+="42"; }
    CHECK(parse_gen_cmd(long_cmd,p,err) && p.ids.size()==1000000 && p.ids.back()==42);
    std::vector<int32_t> prompt(4000), continuation(257), all;
    for(size_t i=0;i<prompt.size();++i) prompt[i]=i%73;
    for(size_t i=0;i<continuation.size();++i) continuation[i]=i%37;
    all=prompt; all.insert(all.end(),continuation.begin(),continuation.end());
    for(int from : {0,3900,4000,4100,4300})
    for(int n : {1,64,1000,4257}) {
        SampleOpts cfg{};
        cfg.temperature=.71f; cfg.rep=1.1f; cfg.freq=.03f; cfg.pres=.05f;
        cfg.last_n=n; cfg.pen_from=from; cfg.top_k=128;
        std::vector<float> x(300);
        for(size_t i=0;i<x.size();++i)x[i]=float(i%101)*.03f;
        auto y=x;
        std::mt19937_64 r1(1234),r2(1234);
        CHECK(sample_logits(x.data(),300,cfg,all,r1)==
              sample_logits(y.data(),300,cfg,prompt,r2,&continuation));
        CHECK(x==y);
        bool a=false,b=false;
        CHECK(verify_draft_logits(x.data(),300,cfg,all,r1,42,a)==
              verify_draft_logits(y.data(),300,cfg,prompt,r2,42,b,&continuation));
        CHECK(a==b && x==y && r1==r2);
    }
    ActiveReq history;
    std::vector<int32_t> full;
    std::mt19937 engine(2026);
    for(int i=0;i<10000;++i) {
        const int32_t tok=(i>=9500)?(i%32):static_cast<int32_t>(engine()%10000);
        full.push_back(tok);
        note_emitted(history,true,tok);
        CHECK(history.gen_ids.size()<=640);
        CHECK(detect_repetition_loop(history.gen_ids)==detect_repetition_loop(full));
    }
    CHECK(detect_repetition_loop(history.gen_ids));
    // Top-k routing, every tie and RNG state compared with full sorting.
    InkSamplerScratch ws;
    std::vector<float> row(1025);
    std::mt19937 rr(137);
    for(float& v:row)v=static_cast<float>(int(rr()%71)-35)/2;
    for(int k:{0,1,2,64,128,129,255,1024,INT_MAX})
    for(float temp:{.3f,1.f,1.7f})
    for(float minp:{0.f,.05f,.8f})
    for(float topp:{.1f,.95f,1.f}) {
        SampleOpts so;so.temperature=temp;so.top_k=k;so.min_p=minp;so.top_p=topp;
        CHECK(ink_candidate_sampling(row.size(),so)==(ink_effective_k(row.size(),k)<=128));
        for(int seed=0;seed<10;++seed) {
            std::mt19937_64 a(seed),b(seed);
            CHECK(sample_logits(row.data(),row.size(),so,{},a,nullptr,&ws)==reference_sample(row,so,b));
            CHECK(a==b);
            bool ac=false,bc=false;const int draft=seed*91;
            CHECK(verify_draft_logits(row.data(),row.size(),so,{},a,draft,ac,nullptr,&ws)==reference_sample(row,so,b,draft,&bc));
            CHECK(ac==bc && a==b);
        }
    }
    std::vector<float> big(200058);
    for(float& v:big)v=static_cast<float>(rr()%10000);
    std::vector<int> expected(big.size());
    std::iota(expected.begin(),expected.end(),0);
    std::stable_sort(expected.begin(),expected.end(),[&](int a,int b){return big[a]>big[b];});
    for(int k:{129,512,4096,25007,25008,65536,200058}) {
        std::vector<int> got;ink_top_k_ids(big.data(),big.size(),k,got);
        CHECK(std::equal(got.begin(),got.end(),expected.begin()));
    }
    std::fill(row.begin(),row.end(),1.f);
    std::vector<int> ranked;
    ink_top_k_ids(row.data(),row.size(),row.size(),ranked);
    for(size_t i=0;i<ranked.size();++i)CHECK(ranked[i]==static_cast<int>(i));
    SampleOpts sfull;sfull.temperature=1.f;sfull.top_k=0;
    std::mt19937_64 rfull(123);bool tail=false;
    for(int i=0;i<512;++i)tail|=sample_logits(row.data(),row.size(),sfull,{},rfull,nullptr,&ws)>=128;
    CHECK(tail);
    CHECK(parse_gen_cmd("GEN 5 top_k=100000 penalty_last_n=-1 1,2",p,err) && p.s.top_k==100000 && p.s.last_n==-1);
    CHECK(parse_gen_cmd("GEN 5 top_k=0 penalty_last_n=0 1,2",p,err) && p.s.top_k==0 && p.s.last_n==0);
    CHECK(!parse_gen_cmd("GEN 5 top_k=-1 1,2",p,err));
    CHECK(!parse_gen_cmd("GEN 5 penalty_last_n=-2 1,2",p,err));
    // A trimmed positive penalty window gives bit-identical logits to
    // retaining every token, including pen_from before/inside/after it.
    for(int lastn:{0,1,64,320,1024,4096,-1})
    for(int from:{0,100,4000,7500,16000})
    for(bool anti:{false,true}) {
        ActiveReq rq;rq.s.rep=1.2f;rq.s.freq=.03f;rq.s.pres=.05f;
        rq.s.last_n=lastn;rq.s.pen_from=from;
        const SampleOpts original=rq.s;
        std::vector<int32_t> emitted;
        for(size_t i=0;i<full.size();++i) {
            int32_t tok=full[i]%300;emitted.push_back(tok);note_emitted(rq,anti,tok);
            if(i%173==0 || i+1==full.size()){
                std::vector<float> x(300),y;
                for(int j=0;j<300;++j)x[j]=(j-150)*.03125f;
                y=x;std::vector<int> scratch;
                ink_apply_penalties(x.data(),300,original,prompt,&emitted,scratch);
                ink_apply_penalties(y.data(),300,rq.s,prompt,&rq.gen_ids,ws.penalty);
                CHECK(x==y);
                if(anti)CHECK(detect_repetition_loop(rq.gen_ids)==detect_repetition_loop(emitted));
            }
        }
        if(lastn<0) CHECK(rq.gen_ids==emitted);
        else {
            const size_t keep=std::max(anti?320:0,lastn);
            CHECK(rq.gen_ids.size()<=keep+std::max(keep/2,size_t{64}));
        }
    }
    std::istringstream input("STOP\r\nGEN 1 1,2\nQUIT\nSHOULD_NOT_READ\n");
    ServeInput q; q.start(input);
    std::string line;
    CHECK(q.wait_next(line) && line=="STOP");
    CHECK(q.wait_next(line) && line=="GEN 1 1,2");
    CHECK(q.wait_next(line) && line=="QUIT");
    CHECK(!q.wait_next(line) && q.is_eof());
    return 0;
}
