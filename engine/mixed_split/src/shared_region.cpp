#include "strata/mixed_split/shared_region.hpp"
#include "strata/platform/raw_host_memory_room.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <new>

namespace strata::mixed_split {

SharedRegion::SharedRegion(SharedRegion&& o) noexcept
    : fd_(o.fd_), base_(o.base_), bytes_(o.bytes_), sizes_(std::move(o.sizes_)), offsets_(std::move(o.offsets_)) {
    o.fd_ = -1; o.base_ = nullptr; o.bytes_ = 0; o.sizes_.clear(); o.offsets_.clear();
}

SharedRegion& SharedRegion::operator=(SharedRegion&& o) noexcept {
    if (this != &o) {
        release();
        fd_ = o.fd_; base_ = o.base_; bytes_ = o.bytes_;
        sizes_ = std::move(o.sizes_); offsets_ = std::move(o.offsets_);
        o.fd_ = -1; o.base_ = nullptr; o.bytes_ = 0; o.sizes_.clear(); o.offsets_.clear();
    }
    return *this;
}

void SharedRegion::release() noexcept {
    if (base_ != nullptr) (void) ::munmap(base_, bytes_);
    if (fd_ >= 0) (void) ::close(fd_);
    base_ = nullptr; fd_ = -1; bytes_ = 0;
    sizes_.clear(); offsets_.clear();
}

bool SharedRegion::layout(const std::vector<size_t>& slot_bytes, std::vector<size_t>& offsets, size_t& total,
                          std::string& err) {
    if (slot_bytes.empty() || slot_bytes.size() > kMaxSlots) { err = "shared region: bad slot count"; return false; }
    offsets.clear();
    total = 0;
    for (const size_t b : slot_bytes) {
        if (b == 0 || b > kMaxBytes) { err = "shared region: bad slot size"; return false; }
        offsets.push_back(total);
        total += (b + kPage - 1) / kPage * kPage;
        if (total > kMaxBytes) { err = "shared region: too large"; return false; }
    }
    return true;
}

bool SharedRegion::create(const std::vector<size_t>& slot_bytes, SharedRegion& out, std::string& err) {
    std::vector<size_t> offsets;
    size_t total = 0;
    if (!layout(slot_bytes, offsets, total, err)) return false;
    // Creator only: a receiver maps the same already-backed pages and
    // must not charge them a second time. Check all visible parent limits
    // before faulting resident memfd pages into the user's RAM.
    const auto room = strata::platform::raw_host_memory_room();
    if (!room) { err = "shared region: cannot verify RAM/cgroup room"; return false; }
    if (total > *room) { err = "shared region: insufficient RAM/cgroup room"; return false; }
#if !defined(MFD_ALLOW_SEALING) || !defined(F_ADD_SEALS) || !defined(F_GET_SEALS) || \
    !defined(F_SEAL_SHRINK) || !defined(F_SEAL_GROW) || !defined(F_SEAL_SEAL)
    err = "shared region: this Linux build lacks size-sealed memfd support";
    return false;
#else
    const int fd = ::memfd_create("strata-mixed-split-handoff", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    if (fd < 0) { err = std::string("shared region: memfd_create: ") + std::strerror(errno); return false; }
    int tr_rc = 0;
    do { tr_rc = ::ftruncate(fd, static_cast<off_t>(total)); } while (tr_rc != 0 && errno == EINTR);
    if (tr_rc != 0) {
        err = std::string("shared region: ftruncate: ") + std::strerror(errno);
        (void) ::close(fd);
        return false;
    }
    // Both sides register these pages with DMA. Refuse a descriptor
    // whose length can still be changed, instead of letting a later
    // accidental truncation become a SIGBUS or GPU page fault.
    int seal_rc;
    do { seal_rc = ::fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL); }
    while (seal_rc < 0 && errno == EINTR);
    if (seal_rc < 0) {
        err = std::string("shared region: sealing memfd: ") + std::strerror(errno);
        (void) ::close(fd);
        return false;
    }
    return adopt(fd, slot_bytes, out, err);
#endif
}

bool SharedRegion::adopt(int fd, const std::vector<size_t>& slot_bytes, SharedRegion& out, std::string& err) {
    SharedRegion candidate;
    // Own the descriptor from entry, including exceptions while building
    // the slot table. Never invalidate the destination on a failed adopt.
    candidate.fd_ = fd;
    if (fd < 0) { err = "shared region: no descriptor"; return false; }
    size_t total = 0;
    try {
        if (!layout(slot_bytes, candidate.offsets_, total, err)) return false;
        candidate.sizes_ = slot_bytes;
    } catch (const std::bad_alloc&) {
        err = "shared region: cannot allocate slot table";
        return false;
    }
#if defined(F_GET_SEALS) && defined(F_SEAL_SHRINK) && defined(F_SEAL_GROW)
    int seals;
    do { seals = ::fcntl(fd, F_GET_SEALS); } while (seals < 0 && errno == EINTR);
    if (seals < 0 || (seals & (F_SEAL_SHRINK | F_SEAL_GROW)) != (F_SEAL_SHRINK | F_SEAL_GROW)) {
        err = "shared region: descriptor is not sealed against size changes";
        return false;
    }
#else
    err = "shared region: this Linux build lacks size-sealed memfd support";
    return false;
#endif
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 || uint64_t(st.st_size) != total) {
        err = "shared region: the descriptor's size does not match the slot table";
        return false;
    }
    void* p = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
        err = std::string("shared region: mmap: ") + std::strerror(errno);
        return false;
    }
    candidate.base_ = static_cast<uint8_t*>(p);
    candidate.bytes_ = total;
    // Hint 2 MiB THP before prefaulting so shmem THP-advise kernels back large
    // hand-off buffers with hugepages (cutting CPU/IOMMU TLB misses and first-touch
    // minor page faults during hipHostRegister/cudaHostRegister and PCIe DMA).
    if (total >= kHugePage) {
#ifdef MADV_HUGEPAGE
        (void) ::madvise(p, total, MADV_HUGEPAGE);
#endif
    }
#ifdef MADV_POPULATE_WRITE
    if (::madvise(p, total, MADV_POPULATE_WRITE) != 0) {
        // Only an unsupported advice justifies a compatibility fallback.
        // A real allocation failure cannot be hidden behind WILLNEED.
        const int e = errno;
        if (e != EINVAL && e != ENOSYS && e != EOPNOTSUPP) {
            err = std::string("shared region: prefault: ") + std::strerror(e);
            return false;
        }
#endif
        // Older kernels: reserve backing pages explicitly before exposing
        // the mapping. WILLNEED alone does not prove writable backing.
        int reserve_rc;
        do { reserve_rc = ::posix_fallocate(fd, 0, static_cast<off_t>(total)); }
        while (reserve_rc == EINTR);
        if (reserve_rc != 0) {
            err = std::string("shared region: reserve backing: ") + std::strerror(reserve_rc);
            return false;
        }
#ifdef MADV_WILLNEED
        (void) ::madvise(p, total, MADV_WILLNEED);
#endif
#ifdef MADV_POPULATE_WRITE
    }
#endif
    out = std::move(candidate);
    return true;
}

} // namespace strata::mixed_split
