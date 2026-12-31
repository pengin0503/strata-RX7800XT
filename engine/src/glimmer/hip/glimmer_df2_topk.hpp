#pragma once

#include <cmath>
#include <cstdint>

namespace strata::glimmer::draft_topk {

#if defined(__HIPCC__)
#define DF2_TOPK_INLINE __device__ __forceinline__
#else
#define DF2_TOPK_INLINE inline
#endif

struct Candidate {
    float value;
    int32_t index;
};

DF2_TOPK_INLINE bool better(Candidate a, Candidate b) {
    if (a.index < 0 || std::isnan(a.value)) return false;
    if (b.index < 0 || std::isnan(b.value)) return true;
    return a.value > b.value || (a.value == b.value && a.index < b.index);
}

struct MergeLane {
    Candidate items[4];

    DF2_TOPK_INLINE Candidate best() const {
        Candidate result{-INFINITY, -1};
#if defined(__HIPCC__)
#pragma unroll
#endif
        for (int i = 0; i < 4; ++i) {
            if (better(items[i], result)) result = items[i];
        }
        return result;
    }

    // Pass 1 emits each valid ID at most once across disjoint partitions.
    DF2_TOPK_INLINE void remove(int32_t index) {
#if defined(__HIPCC__)
#pragma unroll
#endif
        for (int i = 0; i < 4; ++i) {
            if (items[i].index == index) items[i].index = -1;
        }
    }
};

// A sorted disjoint list can contribute only its head to the global maximum.
// The first 32 lists use head0, and the next 32 use head1. Keeping two
// explicit cursors avoids dynamically indexing a lane-private array.
template<uint32_t ListLength> struct SortedHeadPair {
    uint32_t lane{}, rank0{}, rank1{};
    Candidate head0{-INFINITY,-1}, head1{-INFINITY,-1};

    template<class Load> DF2_TOPK_INLINE void initialize(uint32_t lane_id, Load&& load) {
        lane=lane_id; rank0=rank1=0;
        head0=load(lane,0); head1=load(lane+32,0);
    }
    DF2_TOPK_INLINE Candidate best() const {
        Candidate v{-INFINITY,-1};
        if(better(head0,v))v=head0;
        if(better(head1,v))v=head1;
        return v;
    }
    template<class Load> DF2_TOPK_INLINE void advance(Candidate winner, Load&& load) {
        if(winner.index<0)return;
        if(head0.index==winner.index) {
            ++rank0; head0=rank0<ListLength?load(lane,rank0):Candidate{-INFINITY,-1};
        } else if(head1.index==winner.index) {
            ++rank1; head1=rank1<ListLength?load(lane+32,rank1):Candidate{-INFINITY,-1};
        }
    }
};

#undef DF2_TOPK_INLINE
} // namespace strata::glimmer::draft_topk
