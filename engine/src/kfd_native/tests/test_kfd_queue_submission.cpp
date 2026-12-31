// Host-only physical queue admission. Never submits to a real GPU.
#include "kfd_driver.hpp"
#include "kfd_sdma_pipeline.hpp"
#include <array>
#include <cstdio>
using namespace strata::kfd;
int main() {
    int errors=0;
    auto check=[&](bool b,const char* name){if(!b){std::fprintf(stderr,"FAIL %s\n",name);++errors;}};
    std::array<uint32_t,64> words{},ibwords{};
    words.fill(0xdeadc0de);const auto before=words;
    volatile uint64_t wptr=60,db=60,rptr=0;
    pm4::StaticIB ib{ibwords.data(),0x2000,8,ibwords.size()};
    pm4::ComputeRing ring{words.data(),63,&wptr,&db,60,&rptr};
    check(!ring.submit_ib_step(ib,0x3000,1)&&words==before&&wptr==60&&db==60,
          "single IB may not overwrite unread packets");
    check(!ring.submit_release(0x3000,1)&&words==before&&ring.put_dw==60,
          "standalone release must fit");
    check(!ring.submit_wait_ib_step(0x4000,1,ib,0x3000,2)&&words==before,
          "ACE wait+IB+release must fit atomically");
    rptr=60;
    auto bad=ib;bad.gpu_va=0x2001;
    check(!ring.submit_ib_step(bad,0x3000,1)&&words==before,"single IB address alignment");
    check(!ring.submit_ib_step(ib,0,1)&&words==before,"single IB null fence");
    check(!ring.submit_wait_ib_step(0,1,ib,0x3000,2)&&words==before,"nonzero wait with missing address");
    check(!ring.submit_release(0x3001,1)&&words==before,"unaligned release address");
    check(ring.submit_ib_step(ib,0x3000,1)&&wptr==72&&db==72,"valid wrap preserves PM4 packet count");
    rptr=72;
    check(ring.submit_wait_ib_step(0x4000,1,ib,0x3000,2)&&wptr==91&&db==91,"valid ACE packet count");

    words=before;wptr=240;db=240;rptr=0;
    std::array<uint32_t,12> sdma{};
    SdmaRing sr{words.data(),63,&wptr,&db,60,&rptr};
    check(!sr.submit_dwords(sdma.data(),12)&&words==before&&sr.put_dw==60&&wptr==240&&db==240,
          "SDMA byte rptr must protect occupied queue");
    rptr=240;
    check(!sr.submit_dwords(nullptr,1)&&words==before,"SDMA null source");
    check(!sr.submit_dwords(sdma.data(),65)&&words==before,"SDMA command count larger than ring");
    rptr=241;
    check(!sr.submit_dwords(sdma.data(),1)&&words==before,"SDMA unaligned read cursor");
    rptr=240;
    check(sr.submit_dwords(sdma.data(),12)&&wptr==288&&db==288&&sr.put_dw==72,
          "SDMA wrap and byte doorbell accounting");

    {
        // Native bulk write must produce identical circular packet bytes
        // and byte-oriented doorbell at every aligned ring cursor.
        std::array<uint32_t,64> a{},b{},packet{};
        for(unsigned i=0;i<64;++i)packet[i]=i*123u+7u;
        for(uint32_t off=0;off<64;++off)for(uint32_t n=1;n<=63;++n){
            a.fill(0xdeadbeef);b=a;
            volatile uint64_t ap=4ull*off,bp=ap,ad=ap,bd=ap,read=ap;
            SdmaRing x{a.data(),63,&ap,&ad,off,&read},y{b.data(),63,&bp,&bd,off,&read};
            y.bulk_copy=true;
            check(x.submit_dwords(packet.data(),n)&&y.submit_dwords(packet.data(),n)&&
                  a==b&&ap==bp&&ad==bd&&x.put_dw==y.put_dw,"bulk SDMA ring parity");
        }
    }

    std::array<uint8_t,16> host{},data{};
    data.fill(7);
    volatile uint32_t fence=0;
    bool fail=true;
    unsigned accepted=0;
    SdmaTelemetryCounters stats;
    std::array<SdmaStagingSlot,2> slots{{{host.data(),0x1000,8},{host.data()+8,0x1008,8}}};
    SdmaStagingRing staging(slots,&fence,0x3000,
        [&](const uint32_t* pkt,uint32_t count){
            if(fail)return false;
            ++accepted;fence=pkt[count-1];return true;
        },[&](uint32_t s){return fence==s;},&stats);
    check(!staging.upload_tensor(data.data(),0x2000,8),"staging submit errors reach caller");
    check(staging.last_submitted_seq()==0&&stats.snapshot().copy_packets==0&&accepted==0,
          "failed enqueue does not publish sequence or telemetry");
    check(!staging.flush_all()&&staging.last_submitted_seq()==0,"retry while ring full stays pending");
    fail=false;
    check(staging.flush_all()&&accepted==1&&fence==1&&host[0]==7,
          "pending bytes retained and successfully retried");
    fail=true;
    check(!staging.copy_back(0x10000,0x20000,4)&&staging.last_submitted_seq()==1,
          "failed copy-back enqueue cannot consume a sequence");
    fail=false;
    check(staging.copy_back(0x10000,0x20000,4)&&fence==2,"copy back retries after enqueue rejection");
    const auto completed=stats.snapshot();
    check(completed.bytes_copied==8&&completed.copy_packets==1&&completed.chunks_submitted==1&&
          completed.copyback_bytes_completed==4&&completed.copyback_packets_completed==1,
          "separate completed repack DMA and staged H2D telemetry");
    return errors?1:0;
}
