// Fault injection at the actual KFD retirement state machine boundary.
#include "kfd_driver.hpp"
#include <array>
#include <cstdio>
using namespace strata::kfd;
int main() {
    // Peak counts only simultaneous physical owners, retaining a live borrower
    // until the owner's confirmed retirement. Starting phase retains residency.
    static_assert([]{
        KfdOwnedBytes b{};b.acquire(8);b.acquire(2);b.retire(2);b.acquire(3);
        if(b.phase_peak!=11)return false;
        b.retire(3);b.next_phase();b.acquire(2);b.acquire(3);
        return b.phase_peak==13 && b.live==13;
    }());

    static_assert([]{
        KfdOwnedBytes over{},under{};over.acquire(UINT64_MAX);over.acquire(1);under.retire(1);
        return !over.known&&!under.known;
    }());
    int errors=0;
    auto check=[&](bool b,const char* name){if(!b){std::fprintf(stderr,"FAIL %s\n",name);++errors;}};
    std::array<uint8_t,4096> mapped{};
    for(int stop=0;stop<4;++stop) {
        KfdBuffer buf{0x10000,42,4096,mapped.data(),MemoryDomain::VramData,true,true};
        int fail=stop;
        std::vector<int> events;
        unsigned released=0;
        auto unmap=[&](const KfdBuffer&){events.push_back(1);return fail!=1;};
        auto restore=[&](const KfdBuffer&){events.push_back(2);return fail!=2;};
        auto free=[&](const KfdBuffer&){events.push_back(3);return fail!=3;};
        auto ledger=[&](const KfdBuffer& b){events.push_back(4);if(b.size==4096&&b.handle==42)++released;};
        check(retire_kfd_buffer(buf,unmap,restore,free,ledger)==(stop==0),"retirement result");
        if(stop) {
            check(buf.handle==42&&buf.gpu_va==0x10000&&buf.size==4096&&released==0,"failed release retains VA and VRAM ownership");
            check(events.size()==size_t(stop),"no step after failed retirement stage");
            check(buf.mapped_to_gpu==(stop==1),"mapping state reflects completed GPU unmap");
            check(buf.cpu_mapped==(stop<=2),"mapping state reflects completed CPU restore");
            fail=0;
            check(retire_kfd_buffer(buf,unmap,restore,free,ledger),"failed cleanup can resume safely");
        }
        check(!buf.handle&&!buf.gpu_va&&!buf.size&&!buf.host_ptr&&!buf.mapped_to_gpu&&!buf.cpu_mapped&&released==1,
              "confirmed cleanup clears all identity and charges exactly once");
        const auto n=events.size();
        check(retire_kfd_buffer(buf,unmap,restore,free,ledger)&&events.size()==n,"idempotent empty release");
    }
    // KFD doorbell offsets carry high mmap metadata bits; valid 8-byte
    // aligned in-window offsets must pass while misaligned/tail slots fail.
    check(valid_kfd_doorbell_offset(0x0000000000000808ull),"plain doorbell offset valid");
    check(valid_kfd_doorbell_offset(0xf48ac00000000808ull),"high-metadata doorbell offset valid");
    check(valid_kfd_doorbell_offset(0xf48ac00000001ff8ull),"last in-window doorbell valid");
    check(!valid_kfd_doorbell_offset(0xf48ac00000000004ull),"misaligned doorbell rejected");
    check(!valid_kfd_doorbell_offset(0xf48ac00000001ffcull),"out-of-window doorbell rejected");
    // A failed queue destruction must never unmap its doorbell or release
    // ring/CWSR/eop/ptr allocations that the queue might still access.
    KfdQueue q{};q.active=true;q.queue_id=7;q.doorbell_mmap=mapped.data();
    q.doorbell_mmap_size=mapped.size();q.doorbell64=reinterpret_cast<volatile uint64_t*>(mapped.data());
    q.wptr=q.rptr=q.doorbell64;
    std::vector<int> calls;
    int fail=1;
    auto stop=[&](const KfdQueue&){calls.push_back(1);return fail!=1;};
    auto unmap_doorbell=[&](const KfdQueue&){calls.push_back(2);return fail!=2;};
    auto free_buf=[&](KfdBuffer&){calls.push_back(3);return fail!=3;};
    check(!retire_kfd_queue(q,stop,unmap_doorbell,free_buf)&&q.active&&q.doorbell_mmap&&calls==std::vector<int>{1},"active queue must survive rejected destroy");
    fail=2;
    check(!retire_kfd_queue(q,stop,unmap_doorbell,free_buf)&&!q.active&&q.doorbell_mmap&&calls==std::vector<int>{1,1,2},"failed doorbell unmap cannot release queue buffers");
    fail=0;
    check(retire_kfd_queue(q,stop,unmap_doorbell,free_buf)&&!q.active&&!q.doorbell_mmap&&!q.doorbell64&&!q.wptr&&!q.rptr,"retired queue has no usable cursors");
    check(calls==std::vector<int>{1,1,2,2,3,3,3,3},"queue cleanup resumes without duplicate destroy");
    // Actual driver ioctl boundary, no device access: an unopened driver
    // returns EBADF and cannot be mistaken for confirmed resource release.
    {
        KfdDriver unopened;const auto q=unopened.create_compute_queue(4096,KFD_MAX_QUEUE_PRIORITY+1u);
        check(!q&&q.error().sys_errno==EINVAL,"invalid queue priority rejected before allocating");
    }
    {
        KfdDriver drv;KfdBuffer b{0x10000,42,4096,nullptr,MemoryDomain::VramData,false,false};
        check(!drv.free_buffer(b)&&b.handle==42&&drv.cleanup_failed(),"real failed FREE ioctl retains ownership");
        check(!drv.alloc_buffer(MemoryDomain::VramData,4096),"failed retirement disables further allocation");
    }
    {
        KfdDriver drv;KfdQueue queue{};queue.active=true;queue.queue_id=3;
        queue.ring_buf={0x20000,44,4096,nullptr,MemoryDomain::GttCoherent,false,false};
        check(!drv.destroy_queue(queue)&&queue.active&&queue.ring_buf.handle==44,"real failed DESTROY retains live queue");
        check(!drv.free_buffer(queue.ring_buf)&&queue.ring_buf.handle==44,"unsafe queue quarantines all frees");
    }
    return errors?1:0;
}
