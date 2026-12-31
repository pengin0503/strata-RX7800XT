#include "board_fixture.hpp"
#include "../hip/nemochonk_dsa_prefill_fused_gfx1101.hip"
#include <algorithm>
#include <limits>

namespace {
using namespace nano_board;
namespace k = strata::nemochonk::hip_gfx1101;

// The long prefill path uses eight wave-local softmax states. Different
// maxima between waves expose an incorrect cross-wave exponential base.
void run_mqa(unsigned tokens,unsigned dim,unsigned pad,unsigned q_offset) {
  constexpr unsigned heads=3, kv_rows=19, top=19;
  const unsigned stride=dim+pad;
  std::vector<float> q(tokens*heads*dim), key(kv_rows*stride), val(key.size(),-99.f);
  std::vector<int32_t> idx(tokens*top);
  for (unsigned t=0;t<tokens;++t) for(unsigned j=0;j<top;++j)
    idx[t*top+j]= t==1 ? -1 : (j==top-1 ? int(kv_rows+1) : int(j));
  for (unsigned t=0;t<tokens;++t) for(unsigned h=0;h<heads;++h)
    for(unsigned d=0;d<dim;++d) q[(t*heads+h)*dim+d]=float((d%7)+h)*.01f;
  for(unsigned r=0;r<kv_rows;++r) for(unsigned d=0;d<dim;++d) {
    key[r*stride+d]=float(r%8)*.7f;
    val[r*stride+d]=float(int(r)-10)*.125f+float(d%13)*.03f;
  }
  constexpr float scale=.5f;
  Device<float> dq(q),dk(key),dv(val),out(std::vector<float>(q.size()+1,123.f));
  Device<int32_t> di(idx);
  hip_check(k::launch_dsa_sparse_mqa_prefill_w32(dq.data(),dk.data(),dv.data(),di.data(),out.data(),
      tokens,heads,dim,kv_rows,stride,top,q_offset,scale,true,nullptr), "prefill MQA");
  hip_check(hipDeviceSynchronize(),"prefill completion");
  auto got=out.get();
  require(got.back()==123.f,"prefill result tail overwritten");
  for(unsigned t=0;t<tokens;++t) for(unsigned h=0;h<heads;++h) {
    const size_t base=(t*heads+h)*dim;
    double m=-1e300; std::vector<double> scores(top,-1e300);
    for(unsigned j=0;j<top;++j) {
      int p=idx[t*top+j];
      if(p<0||unsigned(p)>=kv_rows||uint64_t(p)>uint64_t(q_offset)+t) continue;
      double s=0;for(unsigned d=0;d<dim;++d) s+=double(q[base+d])*key[p*stride+d];
      scores[j]=s*scale; m=std::max(m,scores[j]);
    }
    double ell=0;
    for(auto& s:scores){s=s==-1e300?0:std::exp(s-m);ell+=s;}
    for(unsigned d=0;d<dim;++d) {
      double y=0;for(unsigned j=0;j<top;++j) if(scores[j]) y+=scores[j]*val[size_t(idx[t*top+j])*stride+d];
      near(got[base+d],ell?y/ell:0,2e-6,3e-5,"prefill scalar/vector oracle",base+d);
    }
  }
}
}
int main() {
  return nano_board::run("Nano sparse prefill softmax (all merge domains)",[] {
    for(unsigned tokens:{3u,17u}) for(unsigned dim:{128u,256u}) for(unsigned pad:{0u,1u})
      for(unsigned pos:{3u,std::numeric_limits<unsigned>::max()-1u}) run_mqa(tokens,dim,pad,pos);
  });
}
