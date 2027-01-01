// SPDX-License-Identifier: MIT
#include "strata/core/cuda_dflash2_index.hpp"
#include "strata/kernels/df2_sm86_work_plan.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <string>
int main(){
    using namespace strata::core;
    std::string s;
    for(int i=0;i<4100;i++)s+="cfg ext_"+std::to_string(i)+" value\n";
    for(int i=0;i<65537;i++)s+="t w_"+std::to_string(i)+" bf16 1 8 "+std::to_string(i*16)+" 16\n";
    s+="end\n"; Df2CudaPackIndex idx;std::string err;
    assert(parse_df2_cuda_pack_index(s,idx,err)&&idx.tensors.size()==65537);
    assert(!parse_df2_cuda_pack_index("cfg abc x\ncfg abc y\nt t bf16 1 8 0 16\nend\n",idx,err));
    assert(idx.tensors.size()==65537); // transactional
}
