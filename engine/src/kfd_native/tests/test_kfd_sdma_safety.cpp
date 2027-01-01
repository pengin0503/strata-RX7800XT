#include "kfd_sdma_pipeline.hpp"
#include <array>
#include <cstdio>
using namespace strata::kfd;
int main() {
    int errors=0;
    auto check=[&](bool ok,const char* name){if(!ok){std::fprintf(stderr,"FAIL %s\n",name);++errors;}};
    {
        std::array<uint32_t,16> words{};
        words.fill(0xdeadbeef);
        const auto old=words;
        sdma6::CommandWriter short_copy{words.data(),6,0};
        short_copy.copy_linear(0x1000,0x2000,2);
        check(!short_copy.valid()&&short_copy.count_dw==0&&words==old,"short copy packet rejects before writing");
        short_copy.trap();
        check(words==old,"failed packet writer cannot be reused");
        sdma6::CommandWriter range{words.data(),16,0};
        range.copy_linear(UINT64_MAX,0x1000,2);
        check(!range.valid()&&words==old,"copy span address overflow rejected");
        sdma6::CommandWriter fence{words.data(),16,0};
        fence.fence64(UINT64_MAX-3,1);
        check(!fence.valid()&&words==old,"64-bit fence cannot wrap");
    }

    {
        std::array<uint32_t,32> commands{};
        sdma6::CommandWriter w{commands.data(),commands.size(),0};
        sdma6::LinearCopyRuns runs;
        // Each packet is disjoint, but the merged source/destination
        // would alias. Preserve ordered copies instead of merging.
        runs.add(w,0x1000,0x1100,256);
        runs.add(w,0x1100,0x1200,256);
        runs.flush(w);
        check(w.valid()&&w.count_dw==14&&commands[1]==255&&commands[8]==255,
              "adjacent ordered copy chain cannot coalesce into overlapping COPY");
    }
    {
        OrderedRepackSlots q;unsigned submitted=0,waits=0;
        const auto ok=[&]{++submitted;return true;};
        check(q.submit(0,1,ok)&&q.submit(1,2,ok),"submit independent repack owners");
        check(!q.submit(0,3,ok)&&submitted==2,"busy slot cannot overwrite");
        check(!q.drain([&](uint32_t seq){++waits;return seq!=2;}),"failed drain retains both owners");
        check(!q.submit(1,3,ok)&&!q.submit(0,3,ok),"no reuse on timeout");
        check(q.drain([&](uint32_t seq){++waits;return seq==2;})&&waits==2,"ordered tail retires both");
        check(!q.submit(0,0,ok)&&!q.submit(2,3,ok)&&!q.submit(0,3,[]{return false;}),"no false receipt");
        for(uint32_t i=0;i<20000;++i){
            check(q.acquire(i%2,[&](uint32_t seq){return i>=2&&seq==i+1;}),"retire only prior same-slot job");
            check(q.submit(i%2,i+3,ok),"bounded slot reused over long uploads");
        }
        check(q.drain([](uint32_t seq){return seq==20002;}),"last descriptor retired");
    }
    static_assert(valid_strided_host_span(2,3,9));
    static_assert(!valid_strided_host_span(2,3,uint64_t(PTRDIFF_MAX)));
    static_assert(valid_strided_host_span(1,3,uint64_t(PTRDIFF_MAX)));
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
        SdmaStagingRing ring(slots,&fence,0x3000,submit,wrong_wait);
        const auto before=submitted;
        check(!ring.upload_tensor(host.data(),0x2000,8)&&submitted==before,
              "host source aliases staging slot");
        check(!ring.upload_rows(host.data(),0x2000,2,3,4)&&submitted==before,
              "strided host source aliases staging slot");
        check(!ring.upload_tensor(src.data(),0x3000,4)&&submitted==before,
              "upload cannot overwrite its own completion fence");
        check(!ring.upload_tensor(src.data(),0x1000,8)&&submitted==before,
              "upload cannot overwrite staging source");
        check(!ring.copy_back(0x2000,0x3000,4)&&submitted==before,
              "copyback cannot overwrite completion fence");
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
    {
        alignas(64) std::array<uint8_t,320> slots_host{};
        std::array<uint8_t,320> received{};
        volatile uint32_t done=0;
        const std::array<SdmaStagingSlot,2> ss{{{slots_host.data(),0x4000,160},{slots_host.data()+160,0x5000,160}}};
        size_t packets=0;
        SdmaStagingRing staged(ss,&done,0x7000,[&](const uint32_t* dw,uint32_t n){
            if(n!=11)return false;
            const uint64_t source=uint64_t(dw[3])|(uint64_t(dw[4])<<32);
            const uint64_t destination=uint64_t(dw[5])|(uint64_t(dw[6])<<32);
            const uint32_t bytes=dw[1]+1;
            if(destination<0x8000||destination-0x8000+bytes>received.size())return false;
            const auto* srcp=source==0x4000?slots_host.data():slots_host.data()+160;
            std::memcpy(received.data()+destination-0x8000,srcp,bytes);
            ++packets;done=dw[10];return true;
        },[&](uint32_t seq){return done==seq;});
        bool ok=staged.upload_generated(0x8000,5,64,2,[&](void* dst,uint64_t first,uint64_t count){
            auto* b=static_cast<uint8_t*>(dst);
            for(uint64_t i=0;i<count*64u;++i)b[i]=static_cast<uint8_t>((first*64+i)%251);
            return true;
        });
        check(ok&&staged.flush_all()&&packets==3,"direct generated staging has three exact packets");
        bool same=true;for(unsigned i=0;i<received.size();++i)same&=received[i]==i%251;
        check(same,"generated staging covers every intended byte");
    }
    check(repack_chunk_count(0xfffffff0ull,0xfffffff0u,32ull)==0x8000000u,
        "repack quotient cannot overflow row addition");
    return errors?1:0;
}
