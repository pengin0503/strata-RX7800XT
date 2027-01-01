// Standalone synthetic scalar-backend fixture: measures real target forward/rollback
// calls and checksums, not a GPU decode rate. Link with glimmer_runtime.
#include "glimmer_runtime_engine.hpp"
#include <cstdio>
using namespace strata::glimmer;
using namespace strata::glimmer::runtime;
struct B:IGlimmerBackend {
 uint32_t kv{}, calls{},backs{};
 std::string_view name()const noexcept override{return "fixture";}
 void reset_kv_cache()override{kv=calls=backs=0;}
 bool forward_token(int32_t t,uint32_t p,std::span<float> logits,const lora::LoraAdapterStack*,const cvec::ControlVectorRuntime*)override{
   if(p!=kv)return false;
   ++kv;++calls;std::fill(logits.begin(),logits.end(),-1.f);
   logits[(uint32_t(t)+1)%900+1]=3;return true;
 }
 uint32_t kv_seq_len()const noexcept override{return kv;}
 void rollback_kv_to(uint32_t n)override{++backs;kv=n;}
 std::span<const float> last_hook_features()const noexcept override{return {};}
};
struct D:IDFlash2Drafter{
 void draft_block(int32_t,uint32_t n,std::span<const float>,std::vector<int32_t>& ids,std::vector<float>& scores)override{ids.assign(n,901);scores.assign(n,1.f);}
};
int main(){
 auto b=std::make_shared<B>();GlimmerInferenceEngine engine(b,65536);engine.set_drafter(std::make_shared<D>());
 GenerationRequest r;r.prompt_tokens={1,2,3};r.enable_dflash2=true;r.max_new_tokens=1028;r.stop_on_eos_eot=false;
 GenerationStats stats;std::vector<int32_t> ids;
 uint64_t check=0;
 auto start=std::chrono::steady_clock::now();
 if(!engine.generate(r,ids,stats))return 1;
 for(auto t:ids)check=check*43+unsigned(t);
 printf("V=65536; 1028 outputs, forwards=%u rollbacks=%u next_KV=%u checksum=%llu %.2fms\n",b->calls,b->backs,b->kv,(unsigned long long)check,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
}
