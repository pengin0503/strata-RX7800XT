// Shared entry body: Layout supplies exact 18/20 B physical wire geometry.
  const int grp=blockIdx.x,kb=blockIdx.y,lane16=threadIdx.x,row=grp*16+lane16;
  if(!src||!dst||row>=N||kb>=nb||lane16>=16)return;
  const uint8_t* in=src+(size_t(row)*nb+kb)*Layout::raw_superblock_bytes;
  uint8_t* out=dst+(size_t(grp)*nb+kb)*Layout::supertile_bytes;
#pragma unroll
  for(int s=0;s<8;++s) {
    const uint8_t* b=in+size_t(s)*Layout::raw_block_bytes;
    uint8_t* tile=out+size_t(s)*Layout::subtile_bytes;
    uint16_t d;__builtin_memcpy(&d,b,2);reinterpret_cast<uint16_t*>(tile)[lane16]=d;
    if constexpr(Layout::affine) {
      uint16_t m;__builtin_memcpy(&m,b+2,2);
      reinterpret_cast<uint16_t*>(tile+Layout::min_plane_offset)[lane16]=m;
    }
    uint4 q;__builtin_memcpy(&q,b+Layout::raw_params_bytes,16);
    reinterpret_cast<uint4*>(tile+Layout::scale_plane_bytes)[lane16]=q;
  }
