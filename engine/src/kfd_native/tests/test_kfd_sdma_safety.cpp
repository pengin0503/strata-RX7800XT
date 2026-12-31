#include "kfd_sdma_pipeline.hpp"
#include <array>
#include <cstdio>
using namespace strata::kfd;
int main() {
    int errors=0;
    auto check=[&](bool ok,const char* name){if(!ok){std::fprintf(stderr,"FAIL %s\n",name);++errors;}};
    std::array<uint8_t,16> host{};
    std::array<uint8_t,24> src{};src.fill(7);
    for(unsigned i=0;i<8;++i)src[i+16]=9;
    volatile uint32_t fence=0;
    unsigned submitted=0;
    auto submit=[&](const uint32_t*,uint32_t){++submitted;};
    auto wrong_wait=[](uint32_t){return true;}; // never publishes fence
    std::array<SdmaStagingSlot,2> slots{{{host.data(),0x1000,8},{host.data()+8,0x1008,8}}};
    {
        SdmaStagingRing ring(slots,&fence,0x3000,submit,wrong_wait);
        check(!ring.upload_tensor(src.data(),0x2000,24),"must not reuse slot before observed fence");
        check(host[0]==7&&submitted==2,"retained first in-flight slot");
        check(!ring.flush_all(),"flush cannot trust an unobserved fence");
    }
    {
        SdmaStagingRing ring(slots,&fence,0x3000,submit,wrong_wait);
        check(!ring.copy_back(0x1000,0x2000,4),"copy back cannot trust unobserved fence");
        const auto before=submitted;
        check(!ring.flush_all(),"unfinished direct copy remains pending");
        check(!ring.upload_tensor(src.data(),0x2000,8)&&submitted==before,
            "unfinished direct copy cannot allow more queued work");
    }
    {
        SdmaStagingRing ring(slots,&fence,0x3000,submit,wrong_wait);
        const auto before=submitted;
        check(!ring.copy_back(UINT64_MAX-1,0x2000,4)&&submitted==before,"source range overflow");
        check(!ring.copy_back(0x1000,UINT64_MAX-1,4)&&submitted==before,"destination range overflow");
        check(!ring.copy_back(0,0x2000,4)&&submitted==before,"null source address");
        check(!ring.copy_back(0x1000,0x1001,4)&&submitted==before,"overlapping copy_back");
        check(!ring.upload_tensor(src.data(),0,1)&&submitted==before,"null destination address");
    }
    {
        auto overlapping=slots;overlapping[1].host_ptr=host.data()+4;
        SdmaStagingRing ring(overlapping,&fence,0x3000,submit,wrong_wait);
        check(!ring.upload_tensor(src.data(),0x2000,8),"overlapping host slots");
        overlapping=slots;overlapping[1].gpu_va=0x1004;
        SdmaStagingRing ring2(overlapping,&fence,0x3000,submit,wrong_wait);
        check(!ring2.upload_tensor(src.data(),0x2000,8),"overlapping GPU slots");
    }
    {
        SdmaStagingRing ring(slots,&fence,0x3000,submit,wrong_wait);
        check(!ring.upload_rows(src.data(),0x2000,6,3,4),"strided wait must observe fence");
    }
    {
        SdmaStagingRing ring(slots,nullptr,0x3000,submit,wrong_wait);
        check(!ring.upload_tensor(src.data(),0x2000,8)&&!ring.flush_all(),"missing fence safely rejected");
        auto invalid=slots;invalid[0].size_bytes=0;
        SdmaStagingRing ring2(invalid,&fence,0x3000,submit,wrong_wait);
        check(!ring2.upload_tensor(src.data(),0x2000,8)&&!ring2.flush_all(),"empty slot safely rejected");
    }
    {
        SdmaStagingRing ring(slots,&fence,0x3000,submit,wrong_wait);
        check(!ring.copy_back(0x1000,0x2000,4),"copyback timeout");
        fence=ring.last_submitted_seq();
        check(ring.flush_all(),"later real fence retires copyback");
        check(ring.upload_tensor(src.data(),0x2000,8),"resumed after fence observed");
        fence=ring.last_submitted_seq();
        check(ring.flush_all(),"resumed copy drained");
    }
    check(repack_chunk_count(0xfffffff0ull,0xfffffff0u,32ull)==0x8000000u,
        "repack quotient cannot overflow row addition");
    return errors?1:0;
}
