namespace {
#if defined(_WIN32)
inline uint64_t pin_complement_wddm_reserve_bytes() noexcept {
    static std::atomic<uint64_t> cached{std::numeric_limits<uint64_t>::max()};
    uint64_t val = cached.load(std::memory_order_relaxed);
    if (val != std::numeric_limits<uint64_t>::max()) return val;
    const char* r = std::getenv("STRATA_WDDM_SHARED_RESERVE_MIB");
    uint64_t mib = 2048ull;
    if (r != nullptr && *r != '\0') {
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(r, &end, 10);
        if (end != r) mib = (uint64_t) parsed;
    }
    val = mib << 20;
    cached.store(val, std::memory_order_relaxed);
    return val;
}
#endif

inline uint64_t pin_complement_reserve_bytes(uint64_t headroom_bytes) noexcept {
    static std::atomic<int> state{-1};   // -1: uninit, 0: unset/default, 1: override ready
    static std::atomic<uint64_t> cached_bytes{0};
    int st = state.load(std::memory_order_acquire);
    if (st < 0) {
        const char* v = std::getenv("STRATA_PIN_RESERVE_GIB");
        int next_st = 0;
        if (v != nullptr && v[0] != '\0') {
            char* end = nullptr;
            const double gib = std::strtod(v, &end);
            if (end != v && std::isfinite(gib) && gib > 0.0) {
                constexpr double kMaxGib = 17179869183.0;
                const uint64_t b = gib >= kMaxGib ? (std::numeric_limits<uint64_t>::max)()
                                                  : (uint64_t) (gib * 1073741824.0);
                cached_bytes.store(b, std::memory_order_relaxed);
                next_st = 1;
            }
        }
        state.store(next_st, std::memory_order_release);
        st = next_st;
    }
    return st == 1 ? cached_bytes.load(std::memory_order_relaxed)
                   : std::max<uint64_t>(headroom_bytes, 2ull << 30);
}

#if defined(__linux__)
inline int pin_complement_guard_from_env() noexcept {
    static std::atomic<int> cached{std::numeric_limits<int>::min()};
    int val = cached.load(std::memory_order_relaxed);
    if (val != std::numeric_limits<int>::min()) return val;
    const char* v = std::getenv("STRATA_PIN_GUARD");
    if (v == nullptr) {
        val = 1;
    } else {
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        val = (end == v) ? 0 : (int) parsed;
    }
    cached.store(val, std::memory_order_relaxed);
    return val;
}
#endif

inline bool pin_complement_partial_on_from_env() noexcept {
    static std::atomic<int> cached{-1};
    int val = cached.load(std::memory_order_relaxed);
    if (val >= 0) return val != 0;
    const char* v = std::getenv("STRATA_PARTIAL_PIN");
    if (v == nullptr) {
        val = 0;
    } else {
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        val = (end != v && parsed != 0) ? 1 : 0;
    }
    cached.store(val, std::memory_order_relaxed);
    return val != 0;
}

inline uint64_t pin_complement_partial_cap_bytes() noexcept {
    static std::atomic<uint64_t> cached{0};
    uint64_t val = cached.load(std::memory_order_relaxed);
    if (val != 0) return val;
    const char* v = std::getenv("STRATA_PARTIAL_PIN_GIB");
    double gib = 24.0;
    if (v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const double parsed = std::strtod(v, &end);
        if (end != v && std::isfinite(parsed) && parsed > 0.0) gib = parsed;
    }
    constexpr double kMaxGib = 17179869183.0;
    val = gib >= kMaxGib ? (std::numeric_limits<uint64_t>::max)() : (uint64_t) (gib * 1073741824.0);
    if (val == 0) val = 1;
    cached.store(val, std::memory_order_relaxed);
    return val;
}

inline bool pin_complement_verify_from_env() noexcept {
    static std::atomic<int> cached{-1};
    int val = cached.load(std::memory_order_relaxed);
    if (val >= 0) return val != 0;
    val = (std::getenv("STRATA_VERIFY_COMPLEMENT") != nullptr) ? 1 : 0;
    cached.store(val, std::memory_order_relaxed);
    return val != 0;
}
}  // namespace

bool FileExpertSource::pin_cache_complement(
    const ExpertCache& cache, std::string& err, bool pin,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs, int64_t lend_from_slot,
    uint64_t headroom_bytes, uint64_t budget_bytes, const std::vector<std::pair<int32_t, int32_t>>* rank) {
    err.clear();
    const auto pin_t0 = std::chrono::steady_clock::now();
    if (base_ == nullptr) { err = "FileExpertSource: open the mapped experts before pinning a complement"; return false; }
    if (complement_ready_) { err = "FileExpertSource: the cache complement is already pinned"; return false; }
    if (!cache.valid()) { err = "FileExpertSource: the GPU expert cache is not open"; return false; }
    if (cache.fills() != cache.resident()) {
        err = "FileExpertSource: the GPU expert cache is not fully filled";
        return false;
    }
    const cudaError_t sync = cudaDeviceSynchronize();
    if (sync != cudaSuccess) {
        err = std::string("FileExpertSource: GPU expert cache is not ready: ") + cudaGetErrorString(sync);
        (void) cudaGetLastError();
        return false;
    }

    // The GPU cache's experts, and the bytes each slot's expert takes here (for the lend region below).
    const int64_t n_slots = cache.slots();
    const bool need_lend_slots = lend_from_slot >= 0 && lend_from_slot < n_slots && additional_gpu_pairs.empty();
    const bool need_slot_bytes = need_lend_slots && budget_bytes == 0;
    std::vector<std::pair<int32_t, int32_t>> primary_gpu_pairs;
    std::vector<int32_t> pair_slot;
    std::vector<uint64_t> slot_bytes(need_slot_bytes ? (size_t) std::max<int64_t>(n_slots, 0) : 0, 0);
    primary_gpu_pairs.reserve((size_t) cache.resident());
    if (need_lend_slots) pair_slot.reserve((size_t) cache.resident());
    for (int64_t layer = 0; layer < n_layers_; ++layer) {
        for (int64_t expert = 0; expert < n_expert_; ++expert) {
            const int32_t slot = cache.slot_of(layer, expert);
            if (slot == kNotResident) continue;
            primary_gpu_pairs.emplace_back((int32_t) layer, (int32_t) expert);
            if (need_lend_slots) pair_slot.push_back(slot);
            if (need_slot_bytes && slot >= 0 && slot < n_slots) slot_bytes[(size_t) slot] = layer_blob_bytes_[(size_t) layer];
        }
    }
    std::vector<uint64_t> offsets;
    uint64_t bytes = 0;
    if (!detail::make_cache_complement_plan(n_layers_, n_expert_, layer_blob_bytes_, primary_gpu_pairs,
                                            additional_gpu_pairs, offsets, bytes, err)) return false;
#if defined(_WIN32)
    // #467: the GPU cache's pre-fill touched its experts through the mapping (~19 GiB on a 24 GB card), and Windows
    // counts those file pages in this process's working set, not as available: a 32 GB PC read 0.44 GiB here
    // (20.7 GiB before the start).  Trimmed, they move to the standby list (still cached, counted as available).
    // Resident mode only: nothing else calls this function.  Locked/pinned pages stay; the rest fault back softly.
    {
        uint64_t before = 0, after = 0;
        const bool read_before = available_memory_bytes(before);
        (void) SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1);
        if (read_before && available_memory_bytes(after))
            std::fprintf(stderr, "FileExpertSource: available RAM %.2f GiB, %.2f GiB after the mapped experts left the "
                                 "process working set (#467)\n",
                         (double) before / 1073741824.0, (double) after / 1073741824.0);
    }
#endif
    const bool what_fits = budget_bytes == kResidentWhatFits;   // #467: the soft mode's second try
    int64_t budget_lent = 0, budget_lendable = 0;   // the lend region's slots kept by a budget (below), and its size
    uint64_t budget_physical = 0;   // #403: reuse the memory snapshot a budget was sized from
    uint64_t budget_commit = std::numeric_limits<uint64_t>::max();
    // #7089: with a partial lend reservation, how many of each stage lend region's pairs (highest slot first) the RAM budget reserved before it
    // filled the complement (empty: all of them, or no budget).  The stage lend regions are appended in this order further down, so the
    // reserved ones are certain to be kept.
    std::vector<size_t> lend_reserved_prefix;
    if (budget_bytes > 0) {
        // CS-T: a RAM budget.  The complement's experts in `rank` order (the expert profile, hottest first) while
        // they fit, the rest left on the mapped files; Windows commit capacity also limits the allocation (#730).
        uint64_t physical = 0;
        std::string mem_why;
        if (!available_memory_bytes(physical, &budget_commit, &mem_why)) {
            err = std::string(budget_automatic_ ? "FileExpertSource: cannot determine available memory for the automatic RAM copy"
                                                : "FileExpertSource: cannot determine available memory for --resident-budget-gib") + mem_why;
            return false;
        }
        budget_physical = physical;
        const uint64_t available = std::min(physical, budget_commit);
        const char* limit = budget_commit < physical ? "commit" : "RAM";
        const uint64_t clamped = detail::clamp_resident_budget(budget_bytes, physical, budget_commit, headroom_bytes);
        if (budget_bytes > clamped) {
            // #403: 256 MiB under the room, so the engine's own allocations after this reading still leave the
            // headroom (a budget clamped to exactly the room failed the safety check below on a reading a few MB
            // lower).  An unclamped budget is unchanged.
            // the automatic RAM copy names no flag: none was given (its line used to say --resident-budget-gib)
            const ResidentBudgetFrom from = what_fits ? ResidentBudgetFrom::WhatFits
                                          : budget_automatic_ ? ResidentBudgetFrom::Automatic : ResidentBudgetFrom::Flag;
            std::fputs(resident_clamp_line(from, budget_bytes, limit, available, headroom_bytes, clamped).c_str(), stderr);
            budget_bytes = clamped;
        }
#if defined(_WIN32)
        if (pin) {
            // #3725: the page-locked complement is charged to the GPU's shared (non-local) WDDM segment on every CUDA device
            // it is mapped into, a segment of about half the RAM that the commit capacity above does not show.  A 31 GB PC
            // with two cards pinned 14.8 GiB of 15.5 GiB, and the next tiny cudaMalloc ("prefill: the token id buffer")
            // failed with out of memory.  Cut the budget to what the tightest GPU has left, less what the engine maps
            // after the complement (the lend ring, the hand-off and staging buffers: ~1.5 GiB measured on a two-card
            // split; STRATA_WDDM_SHARED_RESERVE_MIB changes the 2 GiB kept).  Where DXGI cannot tell, nothing changes.
            // Only with two or more CUDA devices (the reported case: every card maps the whole complement and the ring and
            // hand-off buffers of the split come on top); a one-card PC keeps the sizing it has always had, so its
            // resident RAM copy is not cut.
            uint64_t left = std::numeric_limits<uint64_t>::max();
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess) devices = 0;
            for (int d = 0; d < devices && devices >= 2; ++d) {
                cudaDeviceProp prop{};
                uint64_t seg_budget = 0, seg_usage = 0;
                std::string seg_why;
                if (cudaGetDeviceProperties(&prop, d) == cudaSuccess &&
                    strata::platform::gpu_shared_memory_budget(prop.luid, seg_budget, seg_usage, seg_why))
                    left = std::min(left, seg_budget > seg_usage ? seg_budget - seg_usage : 0);
            }
            (void) cudaGetLastError();
            if (left != std::numeric_limits<uint64_t>::max()) {
                const uint64_t reserve = pin_complement_wddm_reserve_bytes();
                const uint64_t cut = detail::clamp_budget_to_shared_segment(budget_bytes, left, reserve);
                std::fprintf(stderr, "FileExpertSource: WDDM shared segment: %.2f GiB left on the tightest GPU, %.2f GiB kept "
                                     "for the engine's later mapped buffers\n",
                             (double) left / 1073741824.0, (double) reserve / 1073741824.0);
                if (cut < budget_bytes) {
                    std::fprintf(stderr, "FileExpertSource: the complement is limited by the WDDM shared segment: %.2f -> %.2f "
                                         "GiB (STRATA_WDDM_SHARED_RESERVE_MIB changes the reserve)\n",
                                 (double) budget_bytes / 1073741824.0, (double) cut / 1073741824.0);
                    budget_bytes = cut;
                }
            }
        }
#endif
        std::vector<uint64_t> ranked(offsets.size(), kNoComplement);
        // #6583: on a multi-GPU layer split under a RAM budget, reserve room for the stages' prompt-path lend
        // regions BEFORE filling the coldest tail of the complement.  Borrowed slots hold GPU-resident hot experts
        // that are evicted and re-read on every prompt chunk; letting the coldest complement experts crowd them out
        // turns every chunk into hundreds of uncached SSD blob reads.
        // #7089 (PR #7091 by @svonolfen): the reservation is paid out of the complement, which is what decode reads.  On a RAM-tight 2-GPU layer split
        // (RTX 4090 + 3090, UD-Q4_K_XL, --resident-budget-gib 47 of 64 GiB) switching it off gave +9% decode (82.6 -> 90.1 tok/s) and cost ~5% cold
        // prompt reading at 18K tokens; on 2 x A6000 with the same lend regions +5.5% decode and -17% (reservation 100% -> 0%).  The default stays whole:
        // it is what #6583 measured on Windows (2 x RTX 3090: 315 unbacked slots cost 9% prefill).  STRATA_SPLIT_LEND_RESERVE=0 (none) or 1..99 (that
        // percent, from the highest slot of each region) is an opt-in.
        uint64_t stage_lend_reserve = 0;
        int lend_percent = 100;
        if (!stage_lend_regions_.empty()) {
            std::string why;
            lend_percent = detail::split_lend_reserve_percent(std::getenv("STRATA_SPLIT_LEND_RESERVE"), &why);
            if (lend_percent != 100)   // the default says nothing: the line below it already reports the kept slots
                std::fprintf(stderr, "FileExpertSource: the stage lend reservation takes %d%% of the lend regions before the complement is filled: %s\n",
                             lend_percent, why.c_str());
        }
        if (lend_percent > 0 && !stage_lend_regions_.empty()) {
            std::vector<uint8_t> seen(offsets.size(), 0);
            if (lend_percent < 100) lend_reserved_prefix.assign(stage_lend_regions_.size(), 0);
            size_t region_no = 0;
            for (const auto& region : stage_lend_regions_) {
                const size_t take = lend_percent >= 100 ? region.size() : (region.size() * (size_t) lend_percent + 99) / 100;
                if (lend_percent < 100) lend_reserved_prefix[region_no] = take;
                ++region_no;
                size_t seen_pairs = 0;
                for (const auto& pair : region) {
                    if (seen_pairs++ >= take) break;
                    if (pair.first < 0 || pair.first >= n_layers_ || pair.second < 0 || pair.second >= n_expert_) continue;
                    const size_t idx = (size_t) pair.first * (size_t) n_expert_ + (size_t) pair.second;
                    if (offsets[idx] != kNoComplement || seen[idx]) continue;
                    seen[idx] = 1;
                    const uint64_t b = layer_blob_bytes_[(size_t) pair.first];
                    if (b > budget_bytes - stage_lend_reserve) {
                        stage_lend_reserve = budget_bytes;
                        break;
                    }
                    stage_lend_reserve += b;
                }
                if (stage_lend_reserve >= budget_bytes) break;
            }
        }
        const uint64_t comp_cap = budget_bytes - stage_lend_reserve;
        uint64_t at = 0;
        int64_t held = 0;
        int64_t total_complement_experts = 0;
        for (size_t i = 0; i < offsets.size(); ++i) {
            if (offsets[i] != kNoComplement) ++total_complement_experts;
        }
        auto place_ranked_pair = [&](int32_t layer, int32_t expert) -> bool {
            if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
            const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
            if (offsets[i] == kNoComplement || ranked[i] != kNoComplement) return false;
            const uint64_t b = layer_blob_bytes_[(size_t) layer];
            const uint64_t aligned_at = align_up_cacheline_64(at);
            if (aligned_at < at || aligned_at > comp_cap || b > comp_cap - aligned_at) return false;
            ranked[i] = aligned_at;
            at = aligned_at + b;
            ++held;
            return true;
        };
        if (rank != nullptr) {
            if (learned_expert_placement_from_env()) {
                // Latency-weighted utility (hit_prob * miss_latency_us / expert_bytes) with per-layer residency floor
                // so high-miss-cost layers do not starve under 15360 MiB partial residency.
                std::vector<ExpertPlacementCandidate> candidates;
                candidates.reserve(std::min<size_t>(rank->size(), (size_t) total_complement_experts));
                const double inv_n = rank->empty() ? 1.0 : (1.0 / static_cast<double>(rank->size()));
                for (size_t r_idx = 0; r_idx < rank->size(); ++r_idx) {
                    const auto& pr = (*rank)[r_idx];
                    if (pr.first < 0 || pr.second < 0 || pr.first >= n_layers_ || pr.second >= n_expert_) continue;
                    const size_t i = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                    if (offsets[i] == kNoComplement) continue;
                    const uint64_t b = layer_blob_bytes_[(size_t) pr.first];
                    if (b == 0u) continue;
                    const double hit_prob = std::max(inv_n, 1.0 - static_cast<double>(r_idx) * inv_n);
                    // Include 8.0 us fixed PCIe dispatch overhead so latency/byte utility does not cancel `b`.
                    const double miss_latency_us = 8.0 + static_cast<double>(b) / 24000.0;
                    candidates.push_back(ExpertPlacementCandidate{pr.first, pr.second, hit_prob, miss_latency_us, b});
                }
                const auto ordered = plan_learned_expert_placement(candidates, n_layers_, /*per_layer_floor=*/1, comp_cap);
                for (const auto& pr : ordered) (void) place_ranked_pair(pr.first, pr.second);
            } else {
                for (const auto& pr : *rank) (void) place_ranked_pair(pr.first, pr.second);
            }
        }
        if (strict_zero_ssd_from_env() && held < total_complement_experts) {
            err = "FileExpertSource: STRATA_STRICT_ZERO_SSD=1 forbids partial RAM complement spilling " +
                  std::to_string(total_complement_experts - held) + " experts to SSD";
            return false;
        }
        if (what_fits && held == 0 && stage_lend_reserve == 0) {   // #467: nothing to keep - the caller's plain mmap fallback, not an empty copy
            err = "FileExpertSource: available memory cannot hold any expert of the complement";
            return false;
        }
        std::fprintf(stderr, "FileExpertSource: RAM budget %.2f GiB: %lld of the %.2f GiB of experts the GPU cache does "
                             "not hold, by profile rank; the rest are read from the files\n",
                     (double) budget_bytes / 1073741824.0, (long long) held, (double) bytes / 1073741824.0);
        // The prompt path's lend region under a budget.  Until now a budget turned the loan off (`lend_from_slot = -1`
        // below), so every lent slot's expert was read from the pack during every prompt chunk and again when the slot
        // was refilled after the prompt - even with room left in the budget.  Measured on an RX 6900 XT 16 GB with
        // --resident-budget-gib 71 and UD-Q4_K_XL: the copy kept all 63.47 GiB of the experts outside the cache, 7.5
        // GiB of the budget stayed unused, and every agent turn read 0.5-2.6 GB of the 1,231 lent slots' experts (3.6
        // GiB) from the GGUF (a fresh 17K-token prompt 24 GB).  As the unbudgeted path does, take the lend region's
        // experts from the last slot down (the order the borrowing takes them) while they fit in what the budget has
        // left; the ones past it keep the file fallback, and `rank` keeps its precedence (the hottest experts first).
        if (lend_from_slot >= 0 && lend_from_slot < n_slots && additional_gpu_pairs.empty()) {
            budget_lendable = n_slots - lend_from_slot;
            std::vector<size_t> order;   // the pairs in the lend region, highest slot first
            order.reserve((size_t) budget_lendable);
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i)
                if (pair_slot[i] >= lend_from_slot && pair_slot[i] < n_slots) order.push_back(i);
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return pair_slot[a] > pair_slot[b]; });
            const uint64_t at0 = at;
            for (size_t i : order) {
                const auto& pr = primary_gpu_pairs[i];
                const size_t idx = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                if (ranked[idx] != kNoComplement) continue;
                const uint64_t b = layer_blob_bytes_[(size_t) pr.first];
                const uint64_t aligned_at = align_up_cacheline_64(at);
                if (aligned_at < at || aligned_at > budget_bytes || b > budget_bytes - aligned_at) break;   // a contiguous tail of the region: a short prompt lends only the last few
                ranked[idx] = aligned_at;
                at = aligned_at + b;
                ++budget_lent;
            }
            std::fprintf(stderr, "FileExpertSource: the prompt path's lend region: %lld of its %lld slots keep their experts "
                                 "in RAM too (%.2f GiB of the budget's remaining %.2f GiB)\n",
                         (long long) budget_lent, (long long) budget_lendable, (double) (at - at0) / 1073741824.0,
                         (double) (budget_bytes - at0) / 1073741824.0);
        }
        offsets.swap(ranked);
        bytes = at;
        lend_from_slot = -1;
    }

    const bool lend = lend_from_slot >= 0 && lend_from_slot < n_slots && additional_gpu_pairs.empty();
    uint64_t budget = std::numeric_limits<uint64_t>::max();
    if (bytes > 0 || lend) {
        // #403: with a budget, the reading it was sized from - a second reading a few MB lower (the engine's own
        // allocations, the file cache) failed a budget the first one had clamped.  (A budget turns `lend` off.)
        uint64_t physical = budget_physical;
        uint64_t commit = budget_commit;
        std::string mem_why3;
        if (physical == 0 && !available_memory_bytes(physical, &commit, &mem_why3)) {
            err = "FileExpertSource: cannot determine available memory for the resident-memory safety check" + mem_why3;
            return false;
        }
        const uint64_t available = std::min(physical, commit);
        budget = available > headroom_bytes ? available - headroom_bytes : 0;
        if (bytes > budget) {
            char message[320];
            std::snprintf(message, sizeof message,
                          "FileExpertSource: resident complement %.2f GiB exceeds available %s (%.2f GiB) minus the "
                          "%.0f GiB safety headroom",
                          (double) bytes / 1073741824.0, commit < physical ? "commit" : "RAM",
                          (double) available / 1073741824.0, (double) headroom_bytes / 1073741824.0);
            err = message;
#if defined(__linux__)
            if (std::ifstream mi("/proc/meminfo"); mi) {
                std::stringstream mt;
                mt << mi.rdbuf();
                err += detail::page_cache_hint(mt.str());
            }
#endif
            return false;
        }
    }
    // The prompt path's lend region: its slots' experts are streamed from here during a prompt and copied back into
    // their slots after it, so the ones that fit are kept here too (from the last slot down: a short prompt lends
    // only the last few).  The rest keep the mapped-file fallback.
    int64_t keep_from = n_slots;
    if (lend) {
        keep_from = detail::choose_resident_keep_from(slot_bytes, bytes, budget, lend_from_slot);
        if (keep_from < 0) keep_from = n_slots;
        if (keep_from < n_slots) {
            std::vector<std::pair<int32_t, int32_t>> core;
            core.reserve(primary_gpu_pairs.size());
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i)
                if (pair_slot[i] < keep_from) core.push_back(primary_gpu_pairs[i]);
            if (!detail::make_cache_complement_plan(n_layers_, n_expert_, layer_blob_bytes_, core,
                                                    additional_gpu_pairs, offsets, bytes, err)) return false;
        }
    }

    // A layer split: generate hands the copy every stage's lend region (`stage_lend_regions`, set before the
    // call).  The prompt path borrows the tail slots of EVERY part's cache, and with `additional_gpu_pairs`
    // non-empty the single lend region above is off - so without this the borrowed experts sat in neither
    // VRAM nor RAM during a prompt and came back through page faults from the mapped shards: measured
    // 2026-10-06 on an RTX 2000 Ada + 5060 Ti rig (17/48 split, IQ3_S mapped from the GGUF, --prefill auto,
    // one 73K-token prompt) 3.7 GiB read from the NVMe for the one prompt (arena mode reads 1.1 GiB), and one
    // 8192-token chunk spent 1.5 s of its 3.9 s on host staging (arena: 0.37 s).  The regions walk each
    // stage's highest slots first, as the borrowing does; the whole copy - complement and regions
    // together - stays within one budget, and experts past it keep the file fallback they had.
    int64_t stage_lent = 0;
    uint64_t stage_lent_bytes = 0;
    if (!stage_lend_regions_.empty()) {
        if (budget == std::numeric_limits<uint64_t>::max()) {   // #403: the one reading, taken now
            uint64_t physical = budget_physical, commit = budget_commit;
            std::string mem_why2;
            if (physical == 0 && !available_memory_bytes(physical, &commit, &mem_why2)) {
                err = "FileExpertSource: cannot determine available memory for the stage lend regions" + mem_why2;
                return false;
            }
            const uint64_t available = std::min(physical, commit);
            budget = available > headroom_bytes ? available - headroom_bytes : 0;
        }
        uint64_t cap = budget;   // an explicit --resident-budget-gib caps the whole copy, regions included
        if (budget_bytes > 0 && budget_bytes != kResidentWhatFits && budget_bytes < cap) cap = budget_bytes;
        const uint64_t before = bytes;
        if (lend_reserved_prefix.size() == stage_lend_regions_.size() && !lend_reserved_prefix.empty()) {
            // #7089: a partial reservation. The reserved first part of every region goes in first (it fits: its bytes were taken from the
            // complement's room), then what is left of the regions, while the budget lasts.
            std::vector<std::vector<std::pair<int32_t, int32_t>>> first(stage_lend_regions_.size()), rest(stage_lend_regions_.size());
            for (size_t r = 0; r < stage_lend_regions_.size(); ++r) {
                const auto& region = stage_lend_regions_[r];
                const size_t cut = std::min(lend_reserved_prefix[r], region.size());
                first[r].assign(region.begin(), region.begin() + (std::ptrdiff_t) cut);
                rest[r].assign(region.begin() + (std::ptrdiff_t) cut, region.end());
            }
            stage_lent = detail::append_stage_lend_regions(n_layers_, n_expert_, layer_blob_bytes_, offsets, bytes, cap, first, err);
            if (stage_lent >= 0) {
                const int64_t more = detail::append_stage_lend_regions(n_layers_, n_expert_, layer_blob_bytes_, offsets, bytes, cap, rest, err);
                stage_lent = more < 0 ? -1 : stage_lent + more;
            }
        } else {
            stage_lent = detail::append_stage_lend_regions(n_layers_, n_expert_, layer_blob_bytes_, offsets, bytes, cap,
                                                           stage_lend_regions_, err);
        }
        if (stage_lent < 0) return false;
        stage_lent_bytes = bytes - before;
    }

    void* arena = nullptr;
    const uint8_t* host = nullptr;
    const uint8_t* device = nullptr;
    bool pinned_ok = false;
    bool paced = false;         ///< #1250: the pages are taken in steps and page-locked afterwards
    uint64_t locked = 0;
    uint64_t partial_pin = 0;   ///< CS-T: a registered prefix of a locked arena
    uint64_t lock_off = 0;      ///< where the working-set lock starts (after the registered prefix)
    std::string note;
#if defined(__linux__)
    NumaComplementPlacement numa;   ///< STRATA_NUMA_SPLIT step B; inert unless the live pool split on real nodes
#endif
    auto release = [&]() {
        if (arena == nullptr) return;
        if (pinned_ok) (void) cudaFreeHost(arena);
        else {
            if (partial_pin > 0) (void) cudaHostUnregister(arena);
            if (locked > 0) strata::platform::unlock_resident((uint8_t*) arena + lock_off, locked);
            std::free(arena);
        }
        arena = nullptr;
    };
#if defined(__linux__)
    // #1250: the cached pages of the model files this source maps (the engine read them itself), given back
    auto drop_file_cache = [&]() {
        auto drop = [](const uint8_t* at, uint64_t len, int fd) {
            if (at != nullptr && len > 0) (void) madvise((void*) at, (size_t) len, MADV_DONTNEED);
            if (fd >= 0) (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        };
        if (maps_.empty()) drop(base_, mapped_bytes_, fd_);
        else for (const Map& m : maps_) drop(m.closed ? nullptr : m.base, m.bytes, m.fd);
        // the files read at start outside this source (set_extra_drop_files): their pages are already copied to VRAM
        // or RAM, and they sat on whichever node read them (~2.2 GiB on node 0 measured on the 3090 box)
        // CBA: whole files by path; a file read at start but not listed stays cached (the per-node free line shows
        // it), a registry of the files the loaders open if that ever bites
        for (const std::string& p : extra_drop_files_) {
            const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                ::close(fd);
            }
        }
    };
#endif
    if (bytes > 0) {
        std::fprintf(stderr, "FileExpertSource: allocating %.2f GiB %s cache complement\n",
                     (double) bytes / 1073741824.0, pin ? "page-locked" : "pageable resident");
        log_complement_memory("before complement allocation", bytes);
        std::fflush(stderr);
        // #1250: the driver takes page-locked pages in one go and cannot wait for the kernel to reclaim file cache: with
        // the cache of the model files the engine read itself in the way (MemFree low, MemAvailable high) a host was
        // OOM-killed here.  First give those pages back (the engine's own mappings); when what is really free still
        // does not cover the complement, register it in steps, each only while the RAM left stays above the reserve.
        // STRATA_PIN_GUARD=0 pages-locks in one go as before, =2 always registers in steps (a test); STRATA_PIN_RESERVE_GIB
        // is the RAM that must stay above every step (default: the resident headroom, at least 2 GiB)
        // STRATA_NUMA_SPLIT placement forces the drop and the paced path whatever the guard (STRATA_PIN_GUARD=0 included)
        const uint64_t pace_reserve = pin_complement_reserve_bytes(headroom_bytes);
#if defined(__linux__)
        if (pin) {
            const int guard = pin_complement_guard_from_env();
            uint64_t free_now = 0;
            numa.init(offsets, n_expert_, layer_blob_bytes_, role_bytes_);   // STRATA_NUMA_SPLIT: placed by the paced loop
            if (numa.place) {
                // the engine's own mapped model pages sit on whichever node read them, and a toucher on a full node
                // gets its pages from the other one (no local reclaim): give them back first, as the guard=1 path does
                drop_file_cache();
                numa.free_after = NumaComplementPlacement::node_free();
                std::fprintf(stderr, "FileExpertSource: NUMA placement: the model files' cached pages were released; "
                                     "free after the drop: %s\n",
                             NumaComplementPlacement::free_text(numa.free_after).c_str());
                // CBA: half the pace reserve as each node's share of the headroom; a per-node reserve if one node
                // carries the host's other allocations
                numa.check_room(pace_reserve / 2);
                if (guard == 0)
                    std::fprintf(stderr, "FileExpertSource: STRATA_PIN_GUARD=0 overridden: NUMA placement needs the "
                                         "paced path\n");
            }
            if (guard == 2 || numa.place) {
                paced = true;
                std::fprintf(stderr, "FileExpertSource: %s: page-locking the complement in steps\n",
                             guard == 2 ? "STRATA_PIN_GUARD=2" : "STRATA_NUMA_SPLIT");
            } else if (guard != 0 && free_memory_bytes(free_now) &&
                       detail::pin_depends_on_reclaim(free_now, bytes, pace_reserve)) {
                drop_file_cache();
                const uint64_t before = free_now;
                if (free_memory_bytes(free_now))
                    std::fprintf(stderr, "FileExpertSource: %.2f GiB really free for a %.2f GiB page-locked complement; "
                                         "the model files' cached pages were released: %.2f GiB free\n",
                                 (double) before / 1073741824.0, (double) bytes / 1073741824.0,
                                 (double) free_now / 1073741824.0);
                paced = detail::pin_depends_on_reclaim(free_now, bytes, pace_reserve);
                if (paced)
                    std::fprintf(stderr, "FileExpertSource: the rest comes from reclaimed cache of other files: "
                                         "page-locking it in steps, as far as the RAM allows (#1250)\n");
            }
        } else if (strata::kernels::cpu::active_numa_split().on && !strata::kernels::cpu::active_numa_split().test) {
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: the complement is not page-locked, "
                                 "nothing placed\n");
        }
#endif
        if (pin && !paced) {
            const cudaError_t allocated = cudaHostAlloc(&arena, (size_t) bytes,
                                                         cudaHostAllocMapped | cudaHostAllocPortable);
            if (allocated == cudaSuccess) {
                void* alias = nullptr;
                const cudaError_t aliased = cudaHostGetDevicePointer(&alias, arena, 0);
                if (aliased == cudaSuccess && alias != nullptr) {
                    device = (const uint8_t*) alias;
                    pinned_ok = true;
                    note = "page-locked and mapped";
                } else {
                    note = std::string("no device alias (") + cudaGetErrorString(aliased) + ")";
                    (void) cudaGetLastError();
                    (void) cudaFreeHost(arena);
                    arena = nullptr;
                }
            } else {
                // Refused (the driver's page-locked limit): the same bytes in ordinary memory, locked in the working
                // set instead, as the arena does - resident either way, only copied by the CPU instead of by DMA.
                note = std::string("page-locking refused (") + cudaGetErrorString(allocated) + ")";
                (void) cudaGetLastError();
                arena = nullptr;
            }
        }
        if (arena == nullptr) {
            if (!note.empty()) {
                std::fprintf(stderr, "FileExpertSource: %s; trying pageable memory\n", note.c_str());
                log_complement_memory("before pageable allocation", bytes);
                std::fflush(stderr);
            }
            errno = 0;
            if (paced) {   // page-aligned: 2 MiB THP alignment when not NUMA-split cuts PCIe IOMMU/GPUVM TLB walks 512x
#if !defined(_WIN32)
                void* aligned = nullptr;
#if defined(__linux__)
                const uint64_t page = numa.place ? 4096ull : (2ull << 20);
#else
                const uint64_t page = 4096ull;
#endif
                size_t alloc_bytes = 0;
                bool huge_aligned = false;
                if (bytes <= std::numeric_limits<uint64_t>::max() - (page - 1)) {
                    const uint64_t rounded = (bytes + page - 1) / page * page;
                    if (rounded <= (uint64_t) std::numeric_limits<size_t>::max()) {
                        alloc_bytes = (size_t) rounded;
                        if (posix_memalign(&aligned, (size_t) page, alloc_bytes) == 0) {
                            arena = aligned;
                            huge_aligned = (page >= (2ull << 20));
                        }
                    }
                }
                if (arena == nullptr && page > 4096ull &&
                    bytes <= std::numeric_limits<uint64_t>::max() - 4095ull) {
                    const uint64_t rounded4k = (bytes + 4095ull) & ~4095ull;
                    if (rounded4k <= (uint64_t) std::numeric_limits<size_t>::max()) {
                        alloc_bytes = (size_t) rounded4k;
                        if (posix_memalign(&aligned, 4096u, alloc_bytes) == 0) arena = aligned;
                    }
                }
#endif
#if defined(__linux__)
                // STRATA_NUMA_SPLIT: a 2 MiB huge page would put several slices on its toucher's node, so the arena
                // takes 4 KiB pages (one call, no VMA split). Otherwise hint MADV_HUGEPAGE for DDR5->PCIe streaming.
                if (arena != nullptr && alloc_bytes > 0) {
                    if (numa.place) {
                        if (madvise(arena, alloc_bytes, MADV_NOHUGEPAGE) != 0)
                            std::fprintf(stderr, "FileExpertSource: WARNING: madvise(MADV_NOHUGEPAGE) on the complement "
                                                 "failed (errno %d)\n", errno);
                    } else if (huge_aligned) {
                        (void) madvise(arena, alloc_bytes, MADV_HUGEPAGE);
                    }
                }
#endif
            } else {
#if !defined(_WIN32)
                void* aligned64 = nullptr;
                if (posix_memalign(&aligned64, kZen5CacheLineBytes, (size_t) bytes) == 0 && aligned64 != nullptr) {
                    arena = aligned64;
                } else {
                    arena = std::malloc((size_t) bytes);
                }
#else
                arena = std::malloc((size_t) bytes);
#endif
            }
            if (arena == nullptr) {
                const int allocation_errno = errno;
                err = "FileExpertSource: pageable resident complement allocation failed (malloc errno " +
                      std::to_string(allocation_errno) + ": " + std::strerror(allocation_errno) + ")";
                if (!note.empty()) err += "; " + note;
                log_complement_memory("after pageable allocation failure", bytes);
                return false;
            }
            if (pin) {
                // CS-T, a RAM budget: its bytes are in profile order, hottest first, so the driver is asked to
                // register the largest prefix it takes (from the cap down in 2 GiB steps).  Those experts can be
                // read by the GPU over PCIe (--pcie-frac) and copied by DMA; only the rest is locked in the working
                // set (the registered prefix is page-locked by the driver already - locking it twice made the next
                // device allocation fail).
                // opt-in (STRATA_PARTIAL_PIN=1): on the RTX 5070 PC the GPU's PCIe share of the misses measured no
                // faster than the CPU computing them (7.30 / 7.44 tok/s with 24 / 16 GiB registered against 7.05-7.74
                // unpinned at a 40 GiB budget), and registering adds startup time and driver memory pressure
                const bool partial_on = pin_complement_partial_on_from_env();
                // at most STRATA_PARTIAL_PIN_GIB (default 24): registering 30 GiB of a 40 GiB arena left the driver
                // unable to page-lock the prompt path's small buffers afterwards (RTX 5070, WDDM)
                const uint64_t pin_cap = pin_complement_partial_cap_bytes();
                auto trim_to_expert_boundary = [&](uint64_t limit) -> uint64_t {
                    if (limit >= bytes) return limit;
                    for (size_t i = 0; i < offsets.size(); ++i) {
                        if (offsets[i] == kNoComplement) continue;
                        const uint64_t b = layer_blob_bytes_[i / (size_t) n_expert_];
                        if (offsets[i] < limit && offsets[i] + b > limit) return offsets[i];
                    }
                    return limit;
                };
                auto register_prefix = [&](uint64_t start, uint64_t min_want, const char** stop_reason) {
                    constexpr uint64_t kRegStep = 2ull << 30;
                    bool reg_ok = false;
                    for (uint64_t want = start; want >= min_want && want > 0; want = want > kRegStep ? want - kRegStep : 0) {
                        const uint64_t cw = trim_to_expert_boundary(want);
                        if (cw == 0) break;
                        if (cudaHostRegister(arena, (size_t) cw, cudaHostRegisterMapped | cudaHostRegisterPortable) ==
                            cudaSuccess) {
                            void* alias = nullptr;
                            if (cudaHostGetDevicePointer(&alias, arena, 0) == cudaSuccess && alias != nullptr) {
                                device = (const uint8_t*) alias;
                                partial_pin = cw;
                                reg_ok = true;
                                if (cw < start && stop_reason != nullptr && *stop_reason == nullptr)
                                    *stop_reason = "the driver capped the page-locked prefix";
                                break;
                            }
                            (void) cudaGetLastError();
                            (void) cudaHostUnregister(arena);
                            if (stop_reason != nullptr && *stop_reason == nullptr) *stop_reason = "no device alias";
                            break;
                        }
                        (void) cudaGetLastError();
                        if (want <= kRegStep) break;
                    }
                    if (!reg_ok && stop_reason != nullptr && *stop_reason == nullptr)
                        *stop_reason = "the driver refused to page-lock it";
                };
                if (paced) {
                    // #1250: the pages are taken in 1 GiB steps by ordinary page faults (which reclaim file cache as
                    // they need to), each only while the RAM available (the cgroup's room included) stays above the
                    // reserve; then the pages that are there are page-locked in ONE registration (nothing is
                    // allocated then, the driver only pins them), so a blob never straddles two registrations.  The
                    // hottest experts come first in the arena: they are the pinned ones; the rest is locked pageable
                    // memory, as when the driver refuses the page-locking.
                    constexpr uint64_t kStep = 1ull << 30, kPage = 4096;
                    uint64_t got = 0;
                    const char* stop = nullptr;
                    while (got < bytes) {
                        const uint64_t step = std::min<uint64_t>(kStep, bytes - got);
                        uint64_t avail_now = 0;
                        if (!available_memory_bytes(avail_now) || !detail::pin_step_fits(avail_now, step, pace_reserve)) {
                            stop = "the RAM left would fall under the reserve";
                            break;
                        }
#if defined(__linux__)
                        if (numa.place) numa.touch_step((uint8_t*) arena, got, got + step);   // slices on their nodes
                        else
#endif
                        if (step >= (256ull << 20)) {
                            // Parallel 4-thread page-fault touch accelerates 1 GiB DDR5-5600 pre-faulting.
                            constexpr int kTouchThreads = 4;
                            const uint64_t part = ((step / kTouchThreads) + kPage - 1) & ~(kPage - 1);
                            auto touch_part = [&](int tid) {
                                const uint64_t lo = got + (uint64_t) tid * part;
                                const uint64_t hi = std::min<uint64_t>(got + step, lo + part);
                                for (uint64_t at = lo; at < hi; at += kPage) ((volatile uint8_t*) arena)[at] = 0;
                            };
                            std::thread tpool[kTouchThreads - 1];
                            int spawned = 1;
                            for (int tid = 1; tid < kTouchThreads; ++tid) {
                                try {
                                    tpool[tid - 1] = std::thread(touch_part, tid);
                                    ++spawned;
                                } catch (const std::exception&) {
                                    break;
                                }
                            }
                            touch_part(0);
                            for (int tid = spawned; tid < kTouchThreads; ++tid) touch_part(tid);
                            for (int i = 0; i < spawned - 1; ++i) tpool[i].join();
                        } else {
                            for (uint64_t at = got; at < got + step; at += kPage) ((volatile uint8_t*) arena)[at] = 0;
                        }
                        got += step;
                    }
                    const uint64_t w = trim_to_expert_boundary(got);
                    if (w > 0) register_prefix(w, 1ull, &stop);
                    lock_off = partial_pin;
                    char msg[240];
                    if (stop != nullptr)
                        std::snprintf(msg, sizeof msg, "WARNING: only %.2f of %.2f GiB could be page-locked (%s); the rest is "
                                      "resident but pageable, so its copies to the GPU go through the CPU (#1250)",
                                      (double) partial_pin / 1073741824.0, (double) bytes / 1073741824.0, stop);
                    else
                        std::snprintf(msg, sizeof msg, "%.2f GiB page-locked after taking the pages in steps",
                                      (double) partial_pin / 1073741824.0);
                    note += std::string(note.empty() ? "" : "; ") + msg;
                    if (stop != nullptr) std::fprintf(stderr, "FileExpertSource: %s\n", msg);
#if defined(__linux__)
                    // judged on the final state: registered pages no longer move; before the copy fills them
                    if (numa.place) numa.report((const uint8_t*) arena, got, partial_pin, bytes, stop);
#endif
                } else if (budget_bytes > 0 && partial_on) {
                    register_prefix(std::min(bytes, pin_cap), 2ull << 30, nullptr);
                    char msg[160];
                    std::snprintf(msg, sizeof msg, "%.2f GiB of it registered for the GPU (the hottest)",
                                  (double) partial_pin / 1073741824.0);
                    note += std::string("; ") + msg;
                }
                if (!paced) lock_off = partial_pin;
                // (paced: lock_off was set above)
                const strata::platform::LockResult lr =
                    lock_off < bytes ? strata::platform::lock_resident((uint8_t*) arena + lock_off, bytes - lock_off)
                                     : strata::platform::LockResult{true, 0, ""};
                locked = lr.locked_bytes;
                note += (note.empty() ? "" : "; ") + lr.note;
            }
        }
        host = (const uint8_t*) arena;
    }

    // Copied layer by layer on a few threads: the page faults of the mapped file are the cost, and they overlap.
#if !defined(_WIN32)
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        err = "FileExpertSource: cannot determine page size for mapped-page release";
        release();
        return false;
    }
#endif
    alignas(64) std::atomic<int64_t> next_layer{0};
    alignas(64) std::atomic<int64_t> layers_done{0};
    alignas(64) std::atomic<uint64_t> copied{0};
    alignas(64) std::atomic<bool> failed{false};
    std::mutex fail_mu;
    const auto copy_t0 = std::chrono::steady_clock::now();
    std::string fail_msg;
    auto fail = [&](const std::string& m) {
        std::lock_guard<std::mutex> lock(fail_mu);
        if (fail_msg.empty()) fail_msg = m;
        failed.store(true);
    };
    auto worker = [&]() {
        Fill batch[32];   // #286, unbuffered: 32 blobs' reads in flight at once, merged where near
        size_t batch_n = 0;
        std::vector<std::pair<int32_t, int32_t>> ahead;
        if (direct_.empty()) ahead.reserve((size_t) n_expert_);
        for (;;) {
            const int64_t layer = next_layer.fetch_add(1, std::memory_order_relaxed);
            if (layer >= n_layers_ || failed.load(std::memory_order_acquire)) return;
            const uint64_t blob_bytes = layer_blob_bytes_[(size_t) layer];
            uint64_t layer_copied = 0;
            batch_n = 0;
            auto flush = [&]() {
                if (batch_n == 0) return true;
                bool ok = read_direct(batch, batch_n);
                for (size_t i = 0; !ok && i < batch_n; ++i)
                    if (!copy_from_files(batch[i].layer, batch[i].e, batch[i].dst)) return false;
                layer_copied += blob_bytes * (uint64_t) batch_n;
                batch_n = 0;
                return true;
            };
            if (direct_.empty()) {   // mapped reads: ask for the layer's blobs before copying them
                ahead.clear();
                for (int64_t expert = 0; expert < n_expert_; ++expert)
                    if (offsets[(size_t) layer * (size_t) n_expert_ + (size_t) expert] != kNoComplement)
                        ahead.emplace_back((int32_t) layer, (int32_t) expert);
                (void) advise_pairs(ahead.data(), (int64_t) ahead.size());
            }
            for (int64_t expert = 0; expert < n_expert_; ++expert) {
                const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
                const uint64_t offset = offsets[index];
                if (offset == kNoComplement) continue;
                if (offset > bytes || blob_bytes > bytes - offset) {
                    fail("FileExpertSource: invalid blob bounds while building the cache complement");
                    return;
                }
                uint8_t* dst = (uint8_t*) host + (size_t) offset;
                if (!direct_.empty()) {
                    batch[batch_n++] = {0, layer, expert, dst};
                    if (batch_n == 32 && !flush()) {
                        fail("FileExpertSource: an expert could not be read while building the cache complement");
                        return;
                    }
                    continue;
                }
                if (!copy_from_files(layer, expert, dst)) {
                    fail("FileExpertSource: invalid blob bounds while building the cache complement");
                    return;
                }
                layer_copied += blob_bytes;
#if !defined(_WIN32)
                // R02: Staged interior-page return for GGUF (!role_ptr_.empty()) experts just copied into the RAM
                // complement. Strictly interior whole pages ONLY (align_up start, align_down end) so boundary pages
                // shared with adjacent roles or uncopied file-tier experts are never evicted.
                static const bool staged_page_return_on = []() {
                    const char* e = std::getenv("STRATA_STAGED_PAGE_RETURN");
                    return e == nullptr || std::atoi(e) != 0;
                }();
                if (staged_page_return_on && !role_ptr_.empty() && direct_.empty() && !unmapped_) {
                    Span sp[3];
                    const int ns = spans(layer, expert, sp);
                    const uintptr_t pg = static_cast<uintptr_t>(page_size);
                    for (int si = 0; si < ns; ++si) {
                        if (sp[si].p == nullptr || sp[si].n < static_cast<uint64_t>(pg)) continue;
                        const uintptr_t raw_start = reinterpret_cast<uintptr_t>(sp[si].p);
                        if (sp[si].n > static_cast<uint64_t>((std::numeric_limits<uintptr_t>::max)() - raw_start)) continue;
                        const uintptr_t raw_end = raw_start + static_cast<uintptr_t>(sp[si].n);
                        if (raw_start > (std::numeric_limits<uintptr_t>::max)() - (pg - 1u)) continue;
                        const uintptr_t pg_start = (raw_start + (pg - 1u)) & ~(pg - 1u);
                        const uintptr_t pg_end = raw_end & ~(pg - 1u);
                        if (pg_end > pg_start) {
                            const size_t interior_len = static_cast<size_t>(pg_end - pg_start);
                            (void) madvise(reinterpret_cast<void*>(pg_start), interior_len, MADV_DONTNEED);
#if !defined(__APPLE__)
                            if (sp[si].fd >= 0) {
                                const uint64_t delta = static_cast<uint64_t>(pg_start - raw_start);
                                (void) posix_fadvise(sp[si].fd, static_cast<off_t>(sp[si].off + delta),
                                                     static_cast<off_t>(interior_len), POSIX_FADV_DONTNEED);
                            }
#endif
                        }
                    }
                }
#endif
            }
            if (!flush()) {
                fail("FileExpertSource: an expert could not be read while building the cache complement");
                return;
            }
            if (layer_copied > 0) copied.fetch_add(layer_copied, std::memory_order_relaxed);
#if !defined(_WIN32)
            if (role_ptr_.empty()) {   // experts.bin; the GGUF in place leaves its pages to the OS
            const uint64_t layer_offset = layer_offsets_[(size_t) layer];
            const uint64_t layer_bytes = blob_bytes * (uint64_t) n_expert_;
            const uint64_t layer_end = layer_offset + layer_bytes;
            const uint64_t page = (uint64_t) page_size;
            if (!unmapped_ && base_ != nullptr && layer_end <= mapped_bytes_) {
                const uint64_t advice_start = layer_offset - layer_offset % page;
                const uint64_t end_remainder = layer_end % page;
                const uint64_t extra = end_remainder == 0 ? 0 : page - end_remainder;
                const uint64_t advice_end = extra > mapped_bytes_ - layer_end ? mapped_bytes_ : layer_end + extra;
                if (advice_end > advice_start &&
                    madvise((void*) (base_ + (size_t) advice_start), (size_t) (advice_end - advice_start), MADV_DONTNEED) != 0) {
                    fail("FileExpertSource: madvise could not release mapped expert layer " + std::to_string(layer));
                    return;
                }
            }
#if !defined(__APPLE__)   // macOS has no posix_fadvise; the madvise above already released the mapping
            if (fd_ >= 0 && posix_fadvise(fd_, (off_t) layer_offset, (off_t) layer_bytes, POSIX_FADV_DONTNEED) != 0) {
                fail("FileExpertSource: posix_fadvise could not release expert layer " + std::to_string(layer));
                return;
            }
#endif
            }
#endif
            const int64_t done = layers_done.fetch_add(1, std::memory_order_relaxed) + 1;
#if defined(_WIN32)
            // R5070: the copy reads through the mapped view, and Windows counts those file pages in this process's working
            // set, not as available: on the owner's 64 GB PC (8 GiB headroom asked for) available RAM fell to 0.9 GiB for
            // ~10 s during the copy.  Every 4 layers the mapped pages go to the standby list (VirtualUnlock on pages that
            // are not locked does exactly that; the same call runs once after the copy below).  No data changes.
            if (done % 4 == 0 && direct_.empty() && maps_.empty() && !unmapped_) (void) VirtualUnlock((LPVOID) base_, (SIZE_T) mapped_bytes_);
            if (done % 4 == 0 && direct_.empty()) for (const Map& m : maps_) if (!m.closed) (void) VirtualUnlock((LPVOID) m.base, (SIZE_T) m.bytes);
#endif
            if (done % 8 == 0 || done == n_layers_)
                std::fprintf(stderr, "FileExpertSource: copied cache complement through layer %lld/%lld (%.2f GiB, %.0f s)\n",
                             (long long) done, (long long) n_layers_, (double) copied.load() / 1073741824.0,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - copy_t0).count());
        }
    };
    {
        const int threads = (int) std::max<int64_t>(1, std::min<int64_t>(6, n_layers_));
        std::thread pool[5];
        int spawned = 0;
        for (int i = 1; i < threads; ++i) {
            try { pool[spawned] = std::thread(worker); ++spawned; }
            catch (const std::exception&) { break; }
        }
        worker();
        for (int i = 0; i < spawned; ++i) pool[i].join();
    }
    std::fflush(stderr);
    if (failed.load()) {
        err = fail_msg;
        release();
        return false;
    }
#if defined(_WIN32)
    // The mapped pages this process touched (the GPU cache's fill and this copy) leave its working set for the
    // standby list: VirtualUnlock on pages that are not locked does exactly that (it then reports ERROR_NOT_LOCKED).
    // Not with the view closed (begin_startup_unbuffered): its range may hold other memory by now.
    if (maps_.empty() && !unmapped_) (void) VirtualUnlock((LPVOID) base_, (SIZE_T) mapped_bytes_);
    for (const Map& m : maps_) if (!m.closed) (void) VirtualUnlock((LPVOID) m.base, (SIZE_T) m.bytes);
#endif
    if (pin_complement_verify_from_env() && host != nullptr && bytes > 0) {
        // tests: the copy's checksum (FNV-1a of each 1 GiB piece on its own thread, then of those), any reader
        constexpr uint64_t kPiece = 1ull << 30;
        const size_t pieces = (size_t) ((bytes + kPiece - 1) / kPiece);
        std::vector<uint64_t> ph(pieces, 0);
        std::atomic<size_t> next_piece{0};
        auto hash_work = [&] {
            for (size_t i; (i = next_piece.fetch_add(1)) < pieces;)
                ph[i] = fnv1a64(host + (size_t) (i * kPiece), std::min<uint64_t>(kPiece, bytes - i * kPiece));
        };
        std::thread hth[7];
        int hspawned = 0;
        for (int t = 1; t < 8; ++t) {
            try { hth[hspawned] = std::thread(hash_work); ++hspawned; }
            catch (const std::exception&) { break; }
        }
        hash_work();
        for (int t = 0; t < hspawned; ++t) hth[t].join();
        uint64_t h = fnv1a64((const uint8_t*) offsets.data(), (uint64_t) (offsets.size() * sizeof(uint64_t)));
        h = fnv1a64((const uint8_t*) ph.data(), (uint64_t) (ph.size() * sizeof(uint64_t)), h);
        std::fprintf(stderr, "FileExpertSource: cache complement checksum %016llx (%.2f GiB, its offsets included)\n",
                     (unsigned long long) h, (double) bytes / 1073741824.0);
    }

    complement_arena_ = arena;
    complement_host_ = host;
    complement_device_ = device;
    complement_bytes_ = bytes;
    complement_offsets_ = std::move(offsets);
    complement_pinned_ = (pinned_ok || partial_pin > 0) && bytes > 0;
    complement_pin_limit_ = pinned_ok ? bytes : partial_pin;
    complement_registered_ = !pinned_ok && partial_pin > 0;
    // a paced registration that covers the whole arena is as good as a cudaHostAlloc'd one
    complement_partial_ = complement_registered_ && !(paced && partial_pin >= bytes);
    complement_locked_ = locked;
    complement_lock_off_ = lock_off;
    complement_lent_slots_ = lend ? n_slots - keep_from : budget_lent;   // a budget keeps its own tail of the region
    complement_lent_slots_ += stage_lent;   // and the split stages' regions: pairs the copy kept of them
    complement_ready_ = true;
    std::fprintf(stderr, "FileExpertSource: %s cache complement ready: resident %.2f GiB, pinned %.2f GiB in %.0f s%s%s\n",
                 complement_pinned_ ? "mapped pinned" : pin ? "locked resident" : "pageable resident",
                 (double) resident_bytes() / 1073741824.0, (double) pinned_bytes() / 1073741824.0,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - pin_t0).count(),
                 note.empty() ? "" : "; ", note.c_str());
    const int64_t kept_lent = lend ? n_slots - keep_from : budget_lent;
    const int64_t lendable_all = lend ? n_slots - lend_from_slot : budget_lendable;   // 0: no lend region at all
    if (lendable_all > 0)
        std::fprintf(stderr, "FileExpertSource: %lld of the prompt path's %lld lendable slots keep their experts in RAM "
                             "too%s\n", (long long) kept_lent, (long long) lendable_all,
                     kept_lent < lendable_all
                         ? " (the others are read from the file when lent: not enough RAM for them)" : "");
    if (lendable_all > 0 && kept_lent < lendable_all) {
        // #1389: below full coverage the uncovered experts are read from the pack during a long prompt (a 74K prompt
        // routes through nearly all experts, so the misses repeat). The reporter measured 18% uncovered = -26% prompt
        // speed on a gfx1100; short prompts barely touch them. A warning, not a refusal.
        const long long lendable = (long long) lendable_all;
        const long long missing = lendable - (long long) kept_lent;
        std::fprintf(stderr, "FileExpertSource: WARNING: %lld of %lld lendable slots (%.0f%%) will read their experts from the pack "
                             "during a long prompt; expect a slower prompt read on 50K+ token prompts (one measurement: 18%% uncovered "
                             "cost 26%%). %s and restart; the line above should read N of N.\n", missing, lendable,
                     100.0 * (double) missing / (double) std::max<long long>(1, lendable),
                     lend ? "Free RAM or lower STRATA_RESIDENT_HEADROOM_GIB (now the RAM left free at start)"
                          : budget_automatic_ ? "Free more RAM for the automatic RAM copy (the lend region comes after the ranked experts)"
                                              : "Raise --resident-budget-gib (the lend region comes after the ranked experts)");
    }
    if (!stage_lend_regions_.empty()) {
        int64_t offered = 0;
        for (const auto& region : stage_lend_regions_) offered += (int64_t) region.size();
        std::fprintf(stderr, "FileExpertSource: the split stages lend %lld slots to the prompt path: %lld keep "
                             "their experts in RAM too (%.2f GiB)%s\n",
                     (long long) offered, (long long) stage_lent, (double) stage_lent_bytes / 1073741824.0,
                     stage_lent < offered ? " (the rest are read from the file when lent: not enough RAM for them)" : "");
    }
    if (!additional_gpu_pairs.empty()) {
        std::fprintf(stderr, "FileExpertSource: %zu verified additional-GPU experts remain on the mmap fallback\n",
                     additional_gpu_pairs.size());
    }
    std::fflush(stderr);
    return true;
}

