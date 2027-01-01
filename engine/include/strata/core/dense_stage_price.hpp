#pragma once
#include "strata/core/dense_arena.hpp"
#include <cstdint>
#include <iterator>
#include <map>
#include <array>
#include <string>
#include <vector>
#ifdef __linux__
#include <sys/stat.h>
#endif

namespace strata::core {
// Costs are separated because arena granularity is applied ONCE per physical stage,
// not per tensor or layer. Global charges include physically replicated projections.
class DenseStagePrice {
    struct Cost {
        uint64_t arena{}, separate{};
        bool add(Cost x) noexcept {
            if (x.arena > UINT64_MAX-arena || x.separate > UINT64_MAX-separate) return false;
            arena += x.arena;
            separate += x.separate;
            return true;
        }
    };
    Cost shared_{};
    std::map<int64_t,Cost> layers_;
    bool ready_ = false, failed_ = false;
#ifdef __linux__
    using Stamp = std::array<uint64_t,7>;
    static Stamp stamp(const struct stat& st) noexcept {
        return {uint64_t(st.st_dev),uint64_t(st.st_ino),uint64_t(st.st_size),uint64_t(st.st_mtim.tv_sec),
                uint64_t(st.st_mtim.tv_nsec),uint64_t(st.st_ctim.tv_sec),uint64_t(st.st_ctim.tv_nsec)};
    }
    std::vector<std::pair<std::string,Stamp>> files_;
#endif
public:
#ifdef __linux__
    // Bind to the already-open GGUF that supplied this header, never a later open of its pathname.
    bool observe(const std::string& path, int fd) {
        struct stat st{};
        if (fd<0 || ::fstat(fd,&st)!=0 || !S_ISREG(st.st_mode)) return false;
        files_.emplace_back(path,stamp(st));
        return true;
    }
#endif
    bool sources_current() const noexcept {
#ifdef __linux__
        for (const auto& [path,version] : files_) {
            struct stat st{};
            if (::stat(path.c_str(),&st)!=0 || stamp(st)!=version) return false;
        }
#endif
        return true;
    }
    bool add(int64_t layer, uint64_t arena, uint64_t separate) {
        if (ready_ || failed_) return false;
        failed_ = !(layer < 0 ? shared_ : layers_[layer]).add({arena,separate});
        return !failed_;
    }
    bool finish() noexcept {
        if (ready_) return true;
        if (failed_) return false;
        Cost sum{};
        for (auto& [layer,cost] : layers_) {
            if (!sum.add(cost)) { failed_ = true; return false; }
            cost = sum;
        }
        ready_ = true;
        return true;
    }
    bool quote(int64_t lo, int64_t hi, uint64_t& bytes) const noexcept {
        if (!ready_ || hi < lo || !sources_current()) return false;
        const auto prefix = [&](int64_t bound) {
            const auto it = layers_.lower_bound(bound);
            return it == layers_.begin() ? Cost{} : std::prev(it)->second;
        };
        const Cost a=prefix(lo), b=prefix(hi);
        Cost cost = shared_;
        if (!cost.add({b.arena-a.arena,b.separate-a.separate})) return false;
        const uint64_t slab = dense_arena_granule_bytes(cost.arena);
        if ((cost.arena && !slab) || slab > UINT64_MAX-cost.separate) return false;
        bytes = slab+cost.separate;
        return true;
    }
};
} // namespace strata::core
