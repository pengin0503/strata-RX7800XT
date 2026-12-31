#include "../ink_serve.h"
#include <cstdio>
#include <sstream>
#define CHECK(x) do { if(!(x)) { std::fprintf(stderr,"line %d failed: %s\n",__LINE__,#x); return 1; } } while(false)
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
    history.s.rep=1.2f; history.s.last_n=4096;
    history.gen_ids.clear();
    for(auto tok : full) note_emitted(history,true,tok);
    CHECK(history.gen_ids==full);
    std::istringstream input("STOP\r\nGEN 1 1,2\nQUIT\nSHOULD_NOT_READ\n");
    ServeInput q; q.start(input);
    std::string line;
    CHECK(q.wait_next(line) && line=="STOP");
    CHECK(q.wait_next(line) && line=="GEN 1 1,2");
    CHECK(q.wait_next(line) && line=="QUIT");
    CHECK(!q.wait_next(line) && q.is_eof());
    return 0;
}
