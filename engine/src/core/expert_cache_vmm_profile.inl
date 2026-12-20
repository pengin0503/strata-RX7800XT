// engine/src/core/expert_cache_vmm_profile.inl - expert profile I/O and segmented VMM helpers
// Included inside `namespace strata::core` by expert_cache.cpp.

bool read_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err) {
    if (n_layers <= 0 || n_expert <= 0) {
        err = "read_expert_profile: invalid model geometry";
        return false;
    }
    struct FileCloser {
        std::FILE* f = nullptr;
        ~FileCloser() { if (f != nullptr) std::fclose(f); }
    } fc{std::fopen(path.c_str(), "rb")};
    if (fc.f == nullptr) {
        err = "read_expert_profile: cannot open " + path;
        return false;
    }
    char magic[4] = {0, 0, 0, 0};
    uint32_t hdr[5] = {0, 0, 0, 0, 0};
    if (std::fread(magic, 1, 4, fc.f) != 4 || std::fread(hdr, 4, 5, fc.f) != 5) {
        err = "read_expert_profile: " + path + " is too short to hold a header";
        return false;
    }
    if (std::memcmp(magic, "STRP", 4) != 0) {
        err = "read_expert_profile: " + path + " does not start with STRP";
        return false;
    }
    const uint32_t version = hdr[0], nl = hdr[1], ne = hdr[2], want = hdr[3], n_ranked = hdr[4];
    // the version comes first: the fields after it are only known to be these in a version 1 file, so a later
    // format is refused by its number rather than read as if it were this one
    if (version != 1) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "read_expert_profile: %s is a version %u profile but this engine reads version 1 - it was "
                      "written by a different release's tools/make_profile.py or --expert-profile-save",
                      path.c_str(), version);
        err = buf;
        return false;
    }
    if ((int64_t) nl != n_layers || (int64_t) ne != n_expert) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "read_expert_profile: %s is %ux%u but this model is %lldx%lld - it is a profile for a "
                      "different artifact", path.c_str(), nl, ne, (long long) n_layers, (long long) n_expert);
        err = buf;
        return false;
    }
    if (n_ranked > want) {
        err = "read_expert_profile: the header claims more ranked pairs than slots";
        return false;
    }
    if ((uint64_t) n_layers > (std::numeric_limits<uint64_t>::max)() / (uint64_t) n_expert ||
        (uint64_t) n_ranked > (uint64_t) n_layers * (uint64_t) n_expert ||
        (size_t) n_ranked > (std::numeric_limits<size_t>::max)() / sizeof(std::pair<int32_t, int32_t>)) {
        err = "read_expert_profile: ranked pair count exceeds model expert count";
        return false;
    }
    // Decode into a candidate and commit both outputs together. A full
    // 40x256 Swift roster needs 1.25 KiB of scratch to validate uniqueness
    // while decoding; keep sort-based validation for sparse/large rosters.
    std::vector<uint32_t> raw(n_ranked);
    if (n_ranked > 0 && std::fread(raw.data(), sizeof(uint32_t), n_ranked, fc.f) != n_ranked) {
        err = "read_expert_profile: the ranked list is truncated";
        return false;
    }
    std::vector<std::pair<int32_t, int32_t>> candidate;
    candidate.reserve(n_ranked);
    const uint64_t roster = (uint64_t) n_layers * (uint64_t) n_expert;
    const bool use_seen = roster <= (uint64_t{1} << 20) && uint64_t(n_ranked) * 4 >= roster;
    std::vector<uint8_t> seen(use_seen ? (size_t)((roster + 7) / 8) : 0, 0);
    for (uint32_t i = 0; i < n_ranked; ++i) {
        const int32_t l = (int32_t) (raw[i] & 0xffffu), e = (int32_t) (raw[i] >> 16);
        if (l >= n_layers || e >= n_expert) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "read_expert_profile: pair %u is (layer %d, expert %d), out of range",
                          i, l, e);
            err = buf;
            return false;
        }
        if (use_seen) {
            const size_t flat = (size_t) l * (size_t) n_expert + (size_t) e;
            const uint8_t bit = uint8_t(1u << (flat % 8));
            if (seen[flat / 8] & bit) {
                err = "read_expert_profile: duplicate ranked pair";
                return false;
            }
            seen[flat / 8] |= bit;
        }
        candidate.emplace_back(l, e);
    }
    if (!use_seen) {
        std::sort(raw.begin(), raw.end());
        if (std::adjacent_find(raw.begin(), raw.end()) != raw.end()) {
            err = "read_expert_profile: duplicate ranked pair";
            return false;
        }
    }
    ranked.swap(candidate);
    slots = (int64_t) want;
    return true;
}

std::vector<std::pair<int32_t, int32_t>> rank_learned_profile(int64_t n_layers, int64_t n_expert,
                                                              const std::vector<uint8_t>& resident,
                                                              const std::vector<double>& heat,
                                                              const std::vector<std::pair<int32_t, int32_t>>& prior) {
    if (n_layers <= 0 || n_expert <= 0) return {};
    if ((uint64_t) n_layers > (std::numeric_limits<size_t>::max)() / (uint64_t) n_expert) return {};
    const size_t n = (size_t) ((uint64_t) n_layers * (uint64_t) n_expert);
    const bool lfu_guard = expert_cache_lfu_guard_enabled();
    const double pin_min = lfu_guard ? static_cast<double>(expert_cache_lfu_pin_threshold()) : 0.0;
    // Cold and uniformly heated snapshots have no heat tie to sort.
    // The old ordering is exactly (tier, first prior position, layer, expert).
    // Split the prior and then the unseen rows in encounter order.
    const double common_heat = heat.empty() ? 0.0 : heat.front();
    const size_t explicit_heat = std::min(heat.size(), n);
    if (std::isfinite(common_heat) && (explicit_heat == n || common_heat == 0.0) &&
        std::all_of(heat.begin(), heat.begin() + explicit_heat, [common_heat](double h) { return h == common_heat; })) {
        const bool split_on_residency = !lfu_guard || (common_heat > 0.0 && common_heat < pin_min);
        std::vector<uint8_t> seen(prior.empty() ? 0 : n, 0);
        std::vector<std::pair<int32_t, int32_t>> hot, cold;
        cold.reserve(n);
        auto visit = [&](int64_t l, int64_t e) {
            const size_t idx = (size_t) l * (size_t) n_expert + (size_t) e;
            if (!seen.empty()) {
                if (seen[idx]) return;
                seen[idx] = 1;
            }
            auto& bucket = split_on_residency && idx < resident.size() && resident[idx] ? hot : cold;
            bucket.emplace_back((int32_t) l, (int32_t) e);
        };
        for (const auto& [l, e] : prior)
            if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) visit(l, e);
        for (int64_t l = 0; l < n_layers; ++l)
            for (int64_t e = 0; e < n_expert; ++e) visit(l, e);
        if (hot.empty()) return cold;
        hot.reserve(n);
        hot.insert(hot.end(), cold.begin(), cold.end());
        return hot;
    }
    // Most experts may still be untouched long after adaptation starts.
    // Admit the zero-bucket path only for a predominantly untouched roster;
    // a warm/dense roster stops the probe after the first n/8 nonzero keys.
    size_t active = 0;
    const bool sparse_heat = n >= 256 &&
        std::none_of(heat.begin(), heat.begin() + explicit_heat,
                     [&](double v) { return v != 0.0 && ++active > n / 8; });
    std::vector<int64_t> prior_rank(prior.empty() ? 0 : n, INT64_MAX);
    for (size_t r = 0; r < prior.size(); ++r) {
        const auto [l, e] = prior[r];
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) {
            int64_t& pr = prior_rank[(size_t) (l * n_expert + e)];
            if (pr == INT64_MAX) pr = (int64_t) r;
        }
    }
    struct ProfileSortKey {
        uint8_t tier;
        double heat;
        int64_t prior;
        int32_t layer;
        int32_t expert;
    };
    std::vector<ProfileSortKey> keys;
    keys.reserve(sparse_heat ? active : n);
    const auto heat_at = [&](size_t idx) { return idx < explicit_heat ? heat[idx] : 0.0; };
    const auto prior_at = [&](size_t idx) { return prior_rank.empty() ? INT64_MAX : prior_rank[idx]; };
    for (int64_t l = 0; l < n_layers; ++l) {
        const size_t row = (size_t) l * (size_t) n_expert;
        for (int64_t e = 0; e < n_expert; ++e) {
            const size_t idx = row + (size_t) e;
            const bool is_res = idx < resident.size() && resident[idx] != 0;
            double h = heat_at(idx);
            if (sparse_heat && h == 0.0) continue;
            if (!std::isfinite(h)) h = -std::numeric_limits<double>::infinity();
            const uint8_t tier = lfu_guard
                                     ? (h >= pin_min ? 2u : ((is_res && h > 0.0) ? 1u : 0u))
                                     : (is_res ? 1u : 0u);
            keys.push_back(ProfileSortKey{tier, h, prior_at(idx), (int32_t) l, (int32_t) e});
        }
    }
    std::sort(keys.begin(), keys.end(), [](const ProfileSortKey& a, const ProfileSortKey& b) {
        if (a.tier != b.tier) return a.tier > b.tier;
        if (a.heat != b.heat) return a.heat > b.heat;
        if (a.prior != b.prior) return a.prior < b.prior;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });
    std::vector<std::pair<int32_t, int32_t>> ranked;
    ranked.reserve(n);
    if (!sparse_heat) {
        for (const auto& k : keys) ranked.emplace_back(k.layer, k.expert);
        return ranked;
    }
    std::vector<std::pair<int32_t, int32_t>> zeros[2];
    const auto add_zero = [&](int64_t l, int64_t e) {
        const size_t idx = (size_t) l * (size_t) n_expert + (size_t) e;
        if (heat_at(idx) != 0.0) return;
        const int tier = !lfu_guard && idx < resident.size() && resident[idx] ? 1 : 0;
        zeros[tier].emplace_back((int32_t) l, (int32_t) e);
    };
    for (size_t r = 0; r < prior.size(); ++r) {
        const auto [l, e] = prior[r];
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert &&
            prior_at((size_t) l * (size_t) n_expert + (size_t) e) == (int64_t) r) add_zero(l, e);
    }
    for (int64_t l = 0; l < n_layers; ++l)
        for (int64_t e = 0; e < n_expert; ++e)
            if (prior_at((size_t) l * (size_t) n_expert + (size_t) e) == INT64_MAX) add_zero(l, e);
    auto k = keys.begin();
    for (int tier = 2; tier >= 0; --tier) {
        while (k != keys.end() && k->tier == tier && k->heat > 0.0) {
            ranked.emplace_back(k->layer, k->expert);
            ++k;
        }
        if (tier < 2) ranked.insert(ranked.end(), zeros[tier].begin(), zeros[tier].end());
        while (k != keys.end() && k->tier == tier) {
            ranked.emplace_back(k->layer, k->expert);
            ++k;
        }
    }
    return ranked;
}

bool write_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                          const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err) {
    if (n_layers <= 0 || n_expert <= 0 || n_layers > 65535 || n_expert > 65535 ||
        ranked.size() > (size_t) (n_layers * n_expert) ||
        ranked.size() > (size_t) (std::numeric_limits<int32_t>::max)()) {
        err = "write_expert_profile: the model's layout does not fit the format";
        return false;
    }
    std::vector<int32_t> table((size_t) (n_layers * n_expert), -1);
    std::vector<uint16_t> pairs;
    pairs.reserve(ranked.size() * 2);
    for (size_t r = 0; r < ranked.size(); ++r) {
        const auto [l, e] = ranked[r];
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) {
            err = "write_expert_profile: a ranked pair is out of range";
            return false;
        }
        auto& rank = table[(size_t) (l * n_expert + e)];
        if (rank != -1) {
            err = "write_expert_profile: duplicate ranked pair";
            return false;
        }
        rank = (int32_t) r;
        pairs.push_back((uint16_t) l);
        pairs.push_back((uint16_t) e);
    }
    const uint32_t hdr[5] = {1u, (uint32_t) n_layers, (uint32_t) n_expert, (uint32_t) ranked.size(),
                             (uint32_t) ranked.size()};
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) {
        err = "write_expert_profile: cannot create " + tmp;
        return false;
    }
    // the format is little-endian (make_profile.py's "<"): so is every machine this engine runs on
    bool ok = std::fwrite("STRP", 1, 4, f) == 4 && std::fwrite(hdr, 4, 5, f) == 5 &&
              (pairs.empty() || std::fwrite(pairs.data(), 2, pairs.size(), f) == pairs.size()) &&
              std::fwrite(table.data(), 4, table.size(), f) == table.size();
    ok = (std::fclose(f) == 0) && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, path, ec);   // replaces an existing file (MoveFileEx / rename(2))
    if (!ok || ec) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp, rm_ec);
        err = "write_expert_profile: cannot write " + path;
        return false;
    }
    return true;
}


// ---- #533: the segmented arena (--vram-elastic).  The driver API's virtual memory functions, looked up through the
// runtime (no link against the driver library): one address range for the whole arena, backed by physical segments,
// and the tail's segments unmapped / mapped again later.  Nothing here runs unless a segment size was set.
#if !defined(STRATA_EC_NO_VMM)
namespace {
struct Vmm {
    CUresult (CUDAAPI* device_get)(CUdevice*, int) = nullptr;
    CUresult (CUDAAPI* attribute)(int*, CUdevice_attribute, CUdevice) = nullptr;
    CUresult (CUDAAPI* granularity)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) = nullptr;
    CUresult (CUDAAPI* reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
    CUresult (CUDAAPI* address_free)(CUdeviceptr, size_t) = nullptr;
    CUresult (CUDAAPI* create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*,
                               unsigned long long) = nullptr;
    CUresult (CUDAAPI* release)(CUmemGenericAllocationHandle) = nullptr;
    CUresult (CUDAAPI* map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
    CUresult (CUDAAPI* unmap)(CUdeviceptr, size_t) = nullptr;
    CUresult (CUDAAPI* set_access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
    bool ok = false;
};

template <class F> bool entry(const char* name, F& f) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = reinterpret_cast<F>(p);
    return true;
}

const Vmm& vmm() {
    static const Vmm v = [] {
        Vmm x;
        x.ok = entry("cuDeviceGet", x.device_get) && entry("cuDeviceGetAttribute", x.attribute) &&
               entry("cuMemGetAllocationGranularity", x.granularity) && entry("cuMemAddressReserve", x.reserve) &&
               entry("cuMemAddressFree", x.address_free) && entry("cuMemCreate", x.create) &&
               entry("cuMemRelease", x.release) && entry("cuMemMap", x.map) && entry("cuMemUnmap", x.unmap) &&
               entry("cuMemSetAccess", x.set_access);
        return x;
    }();
    return v;
}

CUmemAllocationProp device_prop(int dev) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    return prop;
}

// one segment: a physical allocation mapped at `va`, readable and writable by this device
bool map_segment(const Vmm& v, int dev, CUdeviceptr va, size_t bytes, unsigned long long& handle) {
    const CUmemAllocationProp prop = device_prop(dev);
    CUmemGenericAllocationHandle h = 0;
    if (v.create(&h, bytes, &prop, 0) != CUDA_SUCCESS) return false;
    if (v.map(va, bytes, 0, h, 0) != CUDA_SUCCESS) {
        v.release(h);
        return false;
    }
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (v.set_access(va, bytes, &access, 1) != CUDA_SUCCESS) {
        v.unmap(va, bytes);
        v.release(h);
        return false;
    }
    handle = (unsigned long long) h;
    return true;
}

CUdeviceptr seg_va(CUdeviceptr va, size_t idx, int64_t seg_bytes) {
    return va + (CUdeviceptr) ((uint64_t) idx * (uint64_t) seg_bytes);
}

bool vmm_query_device(int& dev) {
    const Vmm& v = vmm();
    int supported = 0;
    CUdevice cu = 0;
    return v.ok && cudaGetDevice(&dev) == cudaSuccess && v.device_get(&cu, dev) == CUDA_SUCCESS &&
           v.attribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu) == CUDA_SUCCESS &&
           supported != 0;
}
}  // namespace
#endif

#if !defined(STRATA_EC_NO_VMM)
// the driver and this GPU offer the virtual memory functions the segmented arena needs (the check open_segmented makes first)
static bool segmented_supported() {
    int dev = 0;
    return vmm_query_device(dev);
}
#endif

bool ExpertCache::open_segmented(uint64_t want, std::string& err) {
#if defined(STRATA_EC_NO_VMM)
    (void) want;
    err = "ExpertCache: --vram-elastic (a segmented expert cache) is CUDA-only for now";
    return false;
#else
    const Vmm& v = vmm();
    int dev = 0;
    if (!vmm_query_device(dev)) {
        err = "ExpertCache: --vram-elastic needs the driver's virtual memory management, which this GPU or driver "
              "does not offer";
        return false;
    }
    const CUmemAllocationProp prop = device_prop(dev);
    size_t gran = 0;
    if (v.granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS || gran == 0) {
        err = "ExpertCache: cannot read the driver's allocation granularity";
        return false;
    }
    const uint64_t g = (uint64_t) gran;
    if (want == 0 || seg_req_ <= 0 ||
        want > (std::numeric_limits<uint64_t>::max)() - (g - 1) ||
        (uint64_t) seg_req_ > (std::numeric_limits<uint64_t>::max)() - (g - 1)) {
        err = "ExpertCache: invalid segmented cache size or segment size";
        return false;
    }
    const uint64_t total = (want + g - 1) / g * g;
    const uint64_t seg_u = ((uint64_t) seg_req_ + g - 1) / g * g;
    if (total == 0 || seg_u == 0 || total > (std::numeric_limits<size_t>::max)() ||
        total > (uint64_t) (std::numeric_limits<int64_t>::max)() ||
        seg_u > (uint64_t) (std::numeric_limits<int64_t>::max)()) {
        err = "ExpertCache: segmented cache size overflow";
        return false;
    }
    seg_ = (int64_t) seg_u;
    CUdeviceptr va = 0;
    if (v.reserve(&va, (size_t) total, 0, 0, 0) != CUDA_SUCCESS) {
        err = "ExpertCache: cannot reserve the address range of the segmented expert cache";
        return false;
    }
    base_ = reinterpret_cast<uint8_t*>(va);
    reserved_ = total;
    const size_t n_segs = (size_t) ((total + (uint64_t) seg_ - 1) / (uint64_t) seg_);
    segs_.reserve(n_segs);
    seg_size_.reserve(n_segs);
    for (uint64_t at = 0; at < total; at += (uint64_t) seg_) {
        segs_.push_back(0);
        seg_size_.push_back((int64_t) std::min<uint64_t>((uint64_t) seg_, total - at));
    }
    for (size_t i = 0; i < segs_.size(); ++i) {
        if (!map_segment(v, dev, seg_va(va, i, seg_), (size_t) seg_size_[i], segs_[i])) {
            char buf[200];
            std::snprintf(buf, sizeof buf, "ExpertCache: cudaMalloc failed: segment %zu of %zu (%.2f GiB) of the "
                          "segmented cache could not be allocated", i + 1, segs_.size(),
                          (double) seg_size_[i] / 1073741824.0);
            err = buf;   // "cudaMalloc failed": the auto cache's smaller-retry path reads it as an allocation failure
            release_segmented();
            return false;
        }
        mapped_segs_ = (int64_t) i + 1;
    }
    return true;
#endif
}

void ExpertCache::release_segmented() {
#if !defined(STRATA_EC_NO_VMM)
    const Vmm& v = vmm();
    if (base_ != nullptr && mapped_segs_ > 0) cudaDeviceSynchronize();
    const CUdeviceptr va = reinterpret_cast<CUdeviceptr>(base_);
    for (size_t i = 0; i < segs_.size(); ++i)
        if (segs_[i] != 0) {
            // a handle past mapped_segs_ is one a shrink unmapped and the driver did not take back: released only
            if (i < (size_t) mapped_segs_) v.unmap(seg_va(va, i, seg_), (size_t) seg_size_[i]);
            v.release((CUmemGenericAllocationHandle) segs_[i]);
        }
    if (base_ != nullptr && reserved_ > 0) v.address_free(va, (size_t) reserved_);
#endif
    segs_.clear();
    seg_size_.clear();
    mapped_segs_ = 0;
    reserved_ = 0;
    base_ = nullptr;
}

int64_t ExpertCache::mapped_bytes() const {
    if (segs_.empty()) return base_ != nullptr ? full_bytes() : 0;
    const size_t limit = std::min<size_t>((size_t) std::max<int64_t>(0, mapped_segs_), seg_size_.size());
    if (limit == 0) return 0;
    if (seg_ > 0) return static_cast<int64_t>(limit - 1) * seg_ + seg_size_[limit - 1];
    int64_t b = 0;
    for (size_t i = 0; i < limit; ++i) b += seg_size_[i];
    return b;
}

int64_t ExpertCache::slots_within(int64_t bytes) const {
    if (bytes >= full_bytes()) return slots_;
    if (bytes <= 0) return 0;
    if (off_.empty()) return blob_ > 0 ? bytes / blob_ : 0;
    // off_[i + 1] is slot i's end: count the slots whose end is at most `bytes`
    return (int64_t) (std::upper_bound(off_.begin() + 1, off_.end(), (uint64_t) bytes) - (off_.begin() + 1));
}

bool ExpertCache::shrink(int64_t keep_bytes, std::string& err) {
    if (segs_.empty()) {
        err = "the expert cache is not segmented (the engine needs --vram-elastic)";
        return false;
    }
#if defined(STRATA_EC_NO_VMM)
    (void) keep_bytes;
    return false;
#else
    const Vmm& v = vmm();
    const int64_t clamped_keep = keep_bytes > 0 ? keep_bytes : 0;
    const int64_t n_segs = (int64_t) segs_.size();
    int64_t keep = 0;   // the segments [0, keep) hold the first keep_bytes
    if (clamped_keep > 0) {
        if (seg_ > 0) {
            const int64_t q = clamped_keep / seg_;
            const int64_t r = clamped_keep % seg_;
            keep = (q >= n_segs) ? n_segs : std::min<int64_t>(n_segs, q + (r > 0 ? 1 : 0));
        } else {
            int64_t at = 0;
            while (keep < n_segs && at < clamped_keep) at += seg_size_[(size_t) keep++];
        }
    }
    if (keep >= mapped_segs_) return true;
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("the device failed before the cache shrank: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const CUdeviceptr va = reinterpret_cast<CUdeviceptr>(base_);
    auto refused = [](const char* call, int64_t seg) {
        auto fn = ec_test::refuse_segment_call;
        return fn != nullptr && fn(call, seg);
    };
    for (int64_t i = mapped_segs_ - 1; i >= keep; --i) {
        const CUdeviceptr p = seg_va(va, (size_t) i, seg_);
        if (refused("unmap", i) || v.unmap(p, (size_t) seg_size_[(size_t) i]) != CUDA_SUCCESS) {
            err = "the driver refused to release an expert-cache segment";
            live_slots_ = slots_within(mapped_bytes());   // segment i is still mapped: [0, i] stay
            return false;
        }
        mapped_segs_ = i;   // unmapped: its slots are gone, whether or not the driver takes the handle back
        if (refused("release", i) || v.release((CUmemGenericAllocationHandle) segs_[(size_t) i]) != CUDA_SUCCESS) {
            err = "the driver refused to release an expert-cache segment";
            live_slots_ = slots_within(mapped_bytes());   // the handle stays in segs_[i]: grow and close release it again
            return false;
        }
        segs_[(size_t) i] = 0;
    }
    live_slots_ = slots_within(mapped_bytes());
    return true;
#endif
}

bool ExpertCache::grow(int64_t want_bytes, std::string& err) {
    if (segs_.empty()) {
        err = "the expert cache is not segmented (the engine needs --vram-elastic)";
        return false;
    }
#if defined(STRATA_EC_NO_VMM)
    (void) want_bytes;
    return false;
#else
    int64_t at = mapped_bytes();
    if (mapped_segs_ >= (int64_t) segs_.size() || want_bytes <= at ||
        seg_size_[(size_t) mapped_segs_] > want_bytes - at) {
        return true;
    }
    const Vmm& v = vmm();
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "the device could not be queried before growing the expert cache";
        return false;
    }
    const CUdeviceptr va = reinterpret_cast<CUdeviceptr>(base_);
    while (mapped_segs_ < (int64_t) segs_.size() && want_bytes >= at &&
           seg_size_[(size_t) mapped_segs_] <= want_bytes - at) {
        const size_t i = (size_t) mapped_segs_;
        if (segs_[i] != 0) {   // a shrink unmapped this segment and the driver kept its handle then: it goes back first
            if (v.release((CUmemGenericAllocationHandle) segs_[i]) != CUDA_SUCCESS) {
                err = "the driver has no VRAM for another expert-cache segment";
                live_slots_ = slots_within(mapped_bytes());
                return false;
            }
            segs_[i] = 0;
        }
        if (!map_segment(v, dev, seg_va(va, i, seg_), (size_t) seg_size_[i], segs_[i])) {
            (void) cudaGetLastError();
            err = "the driver has no VRAM for another expert-cache segment";
            live_slots_ = slots_within(mapped_bytes());
            return false;
        }
        at += seg_size_[i];
        ++mapped_segs_;
    }
    live_slots_ = slots_within(mapped_bytes());
    return true;
#endif
}

