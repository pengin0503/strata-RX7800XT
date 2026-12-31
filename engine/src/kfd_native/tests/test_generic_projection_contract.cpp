// No GPU/weights: compare actual command geometry against the historical five kernel ABIs.
#include "strata/common/gfx1101_projection.hpp"
#include <cassert>
#include <climits>
#include <initializer_list>

using namespace strata::gfx1101;
int main() {
 constexpr KernelBank<int> handles{1,2,3,4,5,6};
 static_assert(handles.get(quant_op(8).slot)==6 && handles.get(quant_op(21).slot)==5 &&
               handles.get(quant_op(13).slot)==2 && handles.get(quant_op(145).slot)==0);
 static_assert(KernelBank<int>{}.get(quant_op(18).slot)==0);
 for (unsigned m:{1u,8u,16u,32u,64u}) for(int k:{256,2048,6656,19968})
 for(int n:{256,4096,6656,19968}) for(unsigned t:{12u,13u,14u,18u,21u}) {
   auto p=row_projection(t,WeightLayout::Tile16,n,k,m);
   assert(p && p->family!=RowFamily::None);
   const bool iq=t==18||t==21;
   assert((p->family==RowFamily::IQ3I8)==iq);
   assert((p->family==RowFamily::Q6Wmma)==(t==14));
   assert(p->gx==(t==14?(n+63u)/64:(n+31u)/32*(iq?(m+7u)/8:m)));
   assert(p->gy==(t==14?(m+15u)/16:1u) && p->threads==(t==14?128u:64u));
 }
 constexpr uint64_t good[]{256,512},transposed[]{512,256},batched[]{256,512,1};
 static_assert(repack_for_row(12,good,512,256) && !repack_for_row(12,transposed,512,256));
 static_assert(!repack_for_row(8,good,512,256) && !repack_for_row(21,batched,512,256));
 for(unsigned q:{0u,8u,11u,143u,UINT_MAX})assert(!row_projection(q,WeightLayout::Tile16,256,256,1));
 assert(quant_op(8).repack && quant_op(8).row==RowFamily::None);
 assert(!quant_op(143).repack);
 assert(!row_projection(12,WeightLayout::RawGguf,256,256,1));
 assert(!row_projection(12,WeightLayout::Tile16,255,256,1));
 assert(!row_projection(21,WeightLayout::Tile16,256,257,1));
 assert(!row_projection(14,WeightLayout::Tile16,256,256,17));
 assert(!row_projection(12,WeightLayout::Tile16,1<<30,256,64));
 assert(!row_projection(18,WeightLayout::Tile16,256,1<<30,64));
}
