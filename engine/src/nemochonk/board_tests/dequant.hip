#include "board_fixture.hpp"
#include "../hip/nemochonk_dequant_gemv_gfx1101.hip"
#include <algorithm>
#include <random>
#include <limits>

namespace {
using namespace nano_board;
namespace k=strata::nemochonk::hip_gfx1101;
constexpr unsigned rows=9, dim=768;
void quantized(k::QuantCodecId type, unsigned block_bytes, unsigned block_elems) {
  std::mt19937 rng(64+static_cast<unsigned>(type));
  const size_t blocks=dim/block_elems, rowbytes=blocks*block_bytes;
  std::vector<uint8_t> w(rows*rowbytes+1);
  for(auto& v:w)v=static_cast<uint8_t>(rng());
  for(size_t n=0;n<rows*blocks;++n) {
    uint8_t* p=w.data()+1+n*block_bytes;
    if(type==k::QuantCodecId::MXFP4) p[0]=126;
    else {p[0]=0;p[1]=0x28;}
  }
  std::vector<float> x(dim+1);
  for(unsigned i=1;i<=dim;++i) x[i]=float(int(rng()%127)-63)/64.f;
  Device<uint8_t> dw(w); Device<float> dx(x), out(std::vector<float>(rows+1,123.f));
  auto run=[&] {
    hip_check(k::launch_nemochonk_dequant_gemv_gfx1101(type,dw.data()+1,dx.data()+1,out.data(),
       rows,dim,nullptr,nullptr),"GGUF GEMV");
    hip_check(hipDeviceSynchronize(),"GGUF GEMV completion");
    std::vector<float> ref(rows);
    bool ok=false;
    if(type==k::QuantCodecId::IQ3_XXS) ok=k::host_sim_dequant_gemv_iq3_wave32(w.data()+1,x.data()+1,ref.data(),rows,dim,k::Iq3Variant::IQ3_XXS);
    if(type==k::QuantCodecId::IQ3_S) ok=k::host_sim_dequant_gemv_iq3_wave32(w.data()+1,x.data()+1,ref.data(),rows,dim,k::Iq3Variant::IQ3_S);
    if(type==k::QuantCodecId::IQ2_XS) ok=k::host_sim_dequant_gemv_iq2_xs_wave32(w.data()+1,x.data()+1,ref.data(),rows,dim);
    if(type==k::QuantCodecId::MXFP4) ok=k::host_sim_dequant_gemv_mxfp4_wave32(w.data()+1,x.data()+1,ref.data(),rows,dim);
    require(ok,"GGUF reference failed");
    auto got=out.get(); require(got.back()==123.f,"GGUF GEMV wrote row tail");
    for(unsigned r=0;r<rows;++r) near(got[r],ref[r],3e-4,2e-5,"GGUF GEMV wire",r);
  };
  run();
  // One-hot inputs distinguish low/high half mapping and signed subgroups.
  for(unsigned d:{0u,3u,15u,16u,31u,255u,256u,767u}) {
    std::fill(x.begin(),x.end(),0.f);x[d+1]=1.f;dx.put(x);run();
  }
}
}
int main() {
  return nano_board::run("Nano exact GGUF IQ and MXFP4 block layouts",[] {
    quantized(k::QuantCodecId::IQ2_XS,74,256);
    quantized(k::QuantCodecId::IQ3_XXS,98,256);
    quantized(k::QuantCodecId::IQ3_S,110,256);
    quantized(k::QuantCodecId::MXFP4,17,32);
  });
}
