#pragma once
// dma_batch.hpp - independent host-to-device blob copies as one submission: copy_blobs.
//
// The batched path is midhatn's (PR #807, MIT-compatible contribution): cudaMemcpyBatchAsync for independent
// pinned expert uploads on CUDA 13+, with the Windows alias lookup it found necessary.  eddoursul's fork (F12) uses
// the same call for the adaptive tier's and the prefetch's copies: under WDDM a copy submitted alone raises an
// interrupt when it lands, on the processor its GPU's interrupts go to; a batch raises one.
//
// Modes (STRATA_DMA_BATCH, read per submission; `dma_batch_mode()`):
//   0  one cudaMemcpyAsync per blob: exactly the loop the engine always ran
//   1  cudaMemcpyBatchAsync (CUDA 13+, groups of 2..128), the copies in any order, each bounded batch ordered on the stream
//   2  as 1, plus CUDA 13.4's cudaMemcpyFlagPreferOverlapWithCompute (a hint)
// Every other build (HIP, CUDA before 13) and every single nonempty copy takes the loop. Larger opt-in groups are split into stack-bounded batches. A batch the
// runtime refuses is redone as the loop (with one warning), never dropped: readiness is signalled only for
// uploads that were submitted.
#include <cuda_runtime.h>

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>

namespace strata::core {

/// The mode: STRATA_DMA_BATCH (0, 1, 2); unset = the engine's default (`default_mode`, read dynamically).
inline int dma_batch_mode(int default_mode = 0) noexcept {
    const char* e = std::getenv("STRATA_DMA_BATCH");
    if (e == nullptr || e[0] == '\0') return default_mode;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(e, &end, 10);
    if (errno != 0 || end == e || *end != '\0' || v < 0 || v > 2) return default_mode;
    return static_cast<int>(v);
}

namespace detail {

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
inline constexpr bool has_batch_api = true;
#else
inline constexpr bool has_batch_api = false;
#endif

// Device aliases belong to live registrations, not to numeric host
// addresses. Sessions can unpin/reallocate a blob at the same address;
// a persistent process-wide pointer cache would then return a stale alias.
inline cudaError_t host_alias(const void* p, const void** out) {
    if (!p || !out) return cudaErrorInvalidValue;
    void* alias = nullptr;
    const cudaError_t e = cudaHostGetDevicePointer(&alias, const_cast<void*>(p), 0);
    if (e != cudaSuccess) { (void)cudaGetLastError(); return e; }
    if (!alias) return cudaErrorInvalidValue;
    *out=alias;
    return cudaSuccess;
}

inline constexpr size_t batch_cap=128;

// The accessors keep the ordinary HIP and single-copy paths allocation
// free and avoid constructing redundant dst/src/length arrays in the
// verifier. Pack only nonempty operations; a zero-length descriptor never
// needs a pointer alias or a driver call.
template<class Dst,class Src,class Bytes>
cudaError_t copy_chunks(size_t n,Dst dst,Src src,Bytes bytes,cudaStream_t stream,int mode) {
    if(!n)return cudaSuccess;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    if(mode==1 || mode==2) {
        size_t begin=0;
        while(begin<n) {
            std::array<void*,batch_cap> dsts;
            std::array<const void*,batch_cap> sources,aliases;
            std::array<size_t,batch_cap> sizes;
            size_t count=0;
            while(begin<n && count<batch_cap) {
                const size_t len=bytes(begin);
                if(len) {
                    dsts[count]=dst(begin);
                    sources[count]=src(begin);
                    sizes[count]=len;
                    if(!dsts[count] || !sources[count])return cudaErrorInvalidValue;
                    ++count;
                }
                ++begin;
            }
            if(!count)continue;
            bool aliased=count>1;
            if(aliased) for(size_t i=0;i<count;++i) {
                // The current submission owns all registration lifetimes.
                // Reusing adjacent repeated source pointers is safe only
                // within that submission.
                if(i && sources[i]==sources[i-1]) aliases[i]=aliases[i-1];
                else if(host_alias(sources[i],&aliases[i])!=cudaSuccess){aliased=false;break;}
            }
            if(aliased){
                cudaMemcpyAttributes attr{};
                attr.srcAccessOrder=cudaMemcpySrcAccessOrderStream;
#if CUDART_VERSION >= 13040
                if(mode==2)attr.flags=cudaMemcpyFlagPreferOverlapWithCompute;
#endif
                size_t first=0;
                const auto e=cudaMemcpyBatchAsync(dsts.data(),aliases.data(),sizes.data(),count,&attr,&first,1,stream);
                if(e==cudaSuccess)continue;
                static std::once_flag warning;
                std::call_once(warning,[e]{
                    std::fprintf(stderr,"strata: cudaMemcpyBatchAsync failed (%s); the uploads go one copy at a time\n",cudaGetErrorString(e));
                });
                (void)cudaGetLastError();
            }
            // Retry this chunk alone; successful earlier chunks are not
            // submitted again. Source order and stream readiness unchanged.
            for(size_t i=0;i<count;++i){
                const auto e=cudaMemcpyAsync(dsts[i],sources[i],sizes[i],cudaMemcpyHostToDevice,stream);
                if(e!=cudaSuccess)return e;
            }
        }
        return cudaSuccess;
    }
#else
    (void)mode;
#endif
    for(size_t i=0;i<n;++i){
        const size_t len=bytes(i);
        if(!len)continue;
        const auto d=dst(i);const auto s=src(i);
        if(!d || !s)return cudaErrorInvalidValue;
        const auto e=cudaMemcpyAsync(d,s,len,cudaMemcpyHostToDevice,stream);
        if(e!=cudaSuccess)return e;
    }
    return cudaSuccess;
}

}  // namespace detail

/// `n` independent copies, dst[i] <- src[i] (bytes[i] each), on `stream`.  The sources are immutable pinned host
/// blobs and the destinations disjoint; the caller keeps them alive until the stream completes.  Ordering with
/// earlier and later work on the stream is that of the copies one by one.  Returns the first error (the loop
/// continues past none: the first failing copy ends it).
inline cudaError_t copy_blobs(void* const* dst, const void* const* src, const std::size_t* bytes, std::size_t n,
                              cudaStream_t stream, int batch_mode) {
    if (n == 0) return cudaSuccess;
    if (!dst || !src || !bytes) return cudaErrorInvalidValue;
    return detail::copy_chunks(n,[&](size_t i){return dst[i];},[&](size_t i){return src[i];},
                               [&](size_t i){return bytes[i];},stream,batch_mode);
}

/// The verifier's form: `n` blobs of `bytes` each into consecutive slots of `dst`.
inline cudaError_t copy_expert_blobs(std::uint8_t* dst, const std::uint8_t* const* src, int n, std::size_t bytes,
                                     cudaStream_t stream, int batch_mode) {
    if (n <= 0 || bytes == 0) return cudaSuccess;
    if (!dst || !src) return cudaErrorInvalidValue;
    if (bytes > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(n)) return cudaErrorInvalidValue;
    return detail::copy_chunks(static_cast<size_t>(n),
        [&](size_t i){return static_cast<void*>(dst+i*bytes);},
        [&](size_t i){return static_cast<const void*>(src[i]);},
        [&](size_t){return bytes;},stream,batch_mode);
}

}  // namespace strata::core
