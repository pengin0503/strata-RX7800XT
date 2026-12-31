#pragma once
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/device_error_exit.hpp"
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>
#include "strata/kernels/cpu/expert_layout.hpp"

namespace strata::core {
// The helper's VRAM remains its compute tier. For an optional batched warm fill,
// use stable tensor parts directly or resident pinned blobs. The source and
// arena remain owned until a single completion receipt. A transient/pageable
// reader keeps the previously safe synchronous path.
inline bool fill_helper_cache(ExpertCache& cache, ExpertSource& src,
                              const std::vector<std::pair<int32_t,int32_t>>& selected,
                              std::string& err) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    const char* flag = std::getenv("STRATA_EXPERT_HELPER_BATCH_FILL");
    const bool batch = flag && std::strcmp(flag,"1")==0;
    bool pending=false;
    auto drain = [&]() {
        if (!pending) return true;
        std::string fence;
        if (!cache.sync_queued(fence)) {
            if (!cache.sync_queued(fence)) exit_device_error("helper cache fill: outstanding DMA",fence.c_str());
            pending=false;
            err=fence;
            return false;
        }
        pending=false;
        return true;
    };
    try {
        for(const auto& [l,e] : selected) {
            const int32_t slot=cache.admit(l,e);
            const int64_t bytes=(int64_t)lay.blob_bytes(l);
            if(slot<0 || bytes<=0) { if(!drain())return false;err="invalid helper cache slot/extent";return false; }
            BlobPart parts[3]{};
            const int np=batch?src.blob_parts(l,e,parts):0;
            if(np>0) {
                // Only use complete, ordered destination extents. Nothing
                // else may be read from the slot as a complete weight blob.
                size_t at=0;
                bool complete=np<=3;
                for(int i=0;complete && i<np;++i) {
                    complete=parts[i].p && parts[i].at==at && parts[i].n<=uint64_t(bytes)-at;
                    if(complete)at+=(size_t)parts[i].n;
                }
                if(complete && at==size_t(bytes)) {
                    pending=true;
                    if(!cache.fill_slot_queued_parts(slot,parts,np,err)){(void)drain();return false;}
                    continue;
                }
            }
            if(batch && src.pinned(l,e)) {
                const uint8_t* blob=src.blob_stable(l,e);
                if(!blob){(void)drain();err="missing pinned helper blob";return false;}
                pending=true;
                if(!cache.fill_slot_queued(slot,blob,err,bytes)){(void)drain();return false;}
                // Source said stable; still preserve any actual staged borrow.
                src.note_async_read(blob,nullptr);
            } else {
                if(!drain())return false;
                const uint8_t* blob=src.blob(l,e);
                if(!blob){err="missing helper blob";return false;}
                if(!cache.fill_slot_blocking(slot,blob,err,bytes))return false;
            }
        }
        return drain();
    } catch (...) {
        (void)drain();
        throw;
    }
}
} // namespace strata::core
