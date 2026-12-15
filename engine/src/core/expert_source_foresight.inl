// ---- Foresight swap space (see include/strata/core/foresight_swap.hpp) ------------------------------------------

namespace {

// Wave 2 Lane 7: lock-free ExpertMissExposureTracker wired into ForesightSwap async DMA path.
inline ExpertMissExposureTracker& foresight_miss_exposure_tracker() noexcept {
    static ExpertMissExposureTracker tracker;
    return tracker;
}

inline ExpertMissExposureStats foresight_miss_exposure_stats() noexcept {
    return foresight_miss_exposure_tracker().snapshot();
}

inline void reset_foresight_miss_exposure_stats() noexcept {
    foresight_miss_exposure_tracker().reset();
}

// Lock-free std::atomic + std::strtol parser (replaces all legacy env integer parsing in ForesightSwap).
inline long foresight_env_long(const char* name, long default_val, long lo, long hi) noexcept {
    static std::atomic<long> s_last_val{0L};
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0' || v[0] == ' ' || v[0] == '\t') return default_val;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0') return default_val;
    const long clamped = std::clamp(parsed, lo, hi);
    s_last_val.store(clamped, std::memory_order_relaxed);
    return clamped;
}

inline bool foresight_antithrash_enabled() noexcept {
    static std::atomic<int> s_last{-1};
    const int resolved = parse_env_tristate_strtol("STRATA_FS_ANTITHRASH", 1);
    s_last.store(resolved, std::memory_order_relaxed);
    return resolved != 0;
}

}  // namespace

bool ForesightSwap::init(int slots_per_layer, int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                         const std::vector<int>& devices, std::string& err) {
    if (slots_per_layer <= 0 || layers <= 0 || experts <= 0 || (int64_t) card_of_layer.size() < layers) {
        err = "invalid foresight swap dimensions";
        return false;
    }
    slots = slots_per_layer;
    n_layers = layers;
    n_expert = experts;
    const size_t ns = (size_t) (layers * slots);
    slot.reset(new Slot[ns]);
    where.assign((size_t) (layers * experts), -1);
    miss_cnt.assign((size_t) (layers * experts), 0);
    miss_at.assign((size_t) (layers * experts), 0);
    layer_card = card_of_layer;
    layer_dev.resize((size_t) layers);
    card_dev = devices;
    card_stream.assign(devices.size(), nullptr);
    card_mem.assign(devices.size(), nullptr);
    card_round.assign(devices.size(), ~0ull);
    card_used.assign(devices.size(), 0);
    const auto& lay = strata::kernels::cpu::expert_layout();
    for (size_t c = 0; c < devices.size(); ++c) {
        uint64_t bytes = 0;
        for (int64_t l = 0; l < layers; ++l)
            if (card_of_layer[(size_t) l] == (int) c) {
                const uint64_t bb_aligned = ((uint64_t) lay.blob_bytes(l) + 255ULL) & ~255ULL;
                bytes += (uint64_t) slots * bb_aligned;
            }
        if (bytes == 0) continue;
        const OnDevice on(devices[c]);
        cudaStream_t s = nullptr;
        if (cudaMalloc(&card_mem[c], bytes) != cudaSuccess ||
            cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot allocate " + std::to_string(bytes >> 20) + " MiB on CUDA" + std::to_string(devices[c]) +
                  " (raise --vram-reserve-mib by about that much)";
            return false;
        }
        card_stream[c] = s;
        uint64_t off = 0;
        for (int64_t l = 0; l < layers; ++l) {
            if (card_of_layer[(size_t) l] != (int) c) continue;
            layer_dev[(size_t) l] = devices[c];
            const uint64_t bb = (uint64_t) lay.blob_bytes(l);
            const uint64_t bb_aligned = (bb + 255ULL) & ~255ULL;
            for (int s2 = 0; s2 < slots; ++s2) {
                Slot& sl = slot[(size_t) (l * slots + s2)];
                sl.dptr = (unsigned long long) ((uint8_t*) card_mem[c] + off);
                sl.bytes = bb;
                cudaEvent_t ev = nullptr;
                if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                    cudaGetLastError();
                    err = "cannot create the copy events";
                    return false;
                }
                sl.ev = ev;
                off += bb_aligned;
            }
        }
    }
    filler_ = std::thread([this] { fill_loop(); });
    return true;
}

ForesightSwap::~ForesightSwap() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (filler_.joinable()) filler_.join();
    for (size_t c = 0; c < card_dev.size(); ++c) {
        const OnDevice on(card_dev[c]);
        if (card_stream[c]) cudaStreamSynchronize((cudaStream_t) card_stream[c]);
        if (slot) {
            for (int64_t l = 0; l < n_layers; ++l) {
                if (l < (int64_t) layer_card.size() && layer_card[(size_t) l] == (int) c) {
                    for (int s2 = 0; s2 < slots; ++s2) {
                        Slot& sl = slot[(size_t) (l * slots + s2)];
                        if (sl.ev) { cudaEventDestroy((cudaEvent_t) sl.ev); sl.ev = nullptr; }
                    }
                }
            }
        }
        if (card_mem[c]) cudaFree(card_mem[c]);
        if (card_stream[c]) cudaStreamDestroy((cudaStream_t) card_stream[c]);
    }
}

void ForesightSwap::fill_loop() {
    strata::platform::name_this_thread("strata-fill");
    int cur_dev = -1;
    std::vector<int64_t> batch;
    batch.reserve(32);
    for (;;) {
        batch.clear();
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            while (!queue_.empty()) {
                batch.push_back(queue_.front());
                queue_.pop_front();
            }
        }
        const bool async_overlap = gfx11_async_dma_overlap_enabled();
        if (async_overlap && batch.size() > 1u) {
            // Coalesce async PCIe/DMA prefetches by (card, layer) so layer L+1 non-resident experts
            // stream in one contiguous DMA wave overlapping layer L GPU compute.
            std::sort(batch.begin(), batch.end(), [&](int64_t a, int64_t b) {
                const int64_t la = a / slots, lb = b / slots;
                const int ca = layer_card[(size_t) la], cb = layer_card[(size_t) lb];
                return ca != cb ? ca < cb : la < lb;
            });
        }
        for (const int64_t idx : batch) {
            Slot& sl = slot[(size_t) idx];
            const int64_t l = idx / slots;
            const int dev = layer_dev[(size_t) l];
            if (dev != cur_dev) { cudaSetDevice(dev); cur_dev = dev; }
            cudaStream_t s = (cudaStream_t) card_stream[(size_t) layer_card[(size_t) l]];
            if (cudaMemcpyAsync((void*) sl.dptr, sl.src, sl.bytes, cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaEventRecord((cudaEvent_t) sl.ev, s) != cudaSuccess) {
                cudaGetLastError();
                if (!failed.exchange(true)) std::fprintf(stderr, "strata serve: foresight swap: a copy failed - swap space off\n");
                continue;   // never marked issued: the slot is never used
            }
            sl.issued.store(true, std::memory_order_release);
            foresight_miss_exposure_tracker().record_miss(sl.bytes, async_overlap);
        }
    }
}

bool ForesightSwap::take(int64_t layer, int32_t expert, unsigned long long& ptr) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return false;
    std::lock_guard<std::mutex> smu_lk(smu_);
    const int s = where[(size_t) (layer * n_expert + expert)];
    if (s < 0) return false;
    Slot& sl = slot[(size_t) (layer * slots + s)];
    if (!sl.ready) {
        if (!sl.loading || !sl.issued.load(std::memory_order_acquire)) {
            ++pending;
            foresight_miss_exposure_tracker().record_miss(sl.bytes, false);
            return false;
        }
        const cudaError_t q = cudaEventQuery((cudaEvent_t) sl.ev);
        if (q != cudaSuccess) {
            if (q != cudaErrorNotReady) cudaGetLastError();
            ++pending;
            foresight_miss_exposure_tracker().record_miss(sl.bytes, false);
            return false;
        }
        sl.ready = true;
        sl.loading = false;
        if (verify) {   // test mode: the bytes the GPU will read must be the expert's own
            thread_local std::vector<uint8_t> back;
            back.resize((size_t) sl.bytes);
            const OnDevice on(layer_dev[(size_t) layer]);
            cudaStream_t s = (cudaStream_t) card_stream[(size_t) layer_card[(size_t) layer]];
            const bool same = cudaMemcpyAsync(back.data(), (const void*) sl.dptr, (size_t) sl.bytes, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                              cudaStreamSynchronize(s) == cudaSuccess &&
                              std::memcmp(back.data(), sl.src, (size_t) sl.bytes) == 0;
            if (same) ++verify_ok;
            else {
                cudaGetLastError();
                ++verify_bad;
                sl.ready = false;                           // never serve it
                where[(size_t) (layer * n_expert + expert)] = -1;
                sl.expert = -1;
                return false;
            }
        }
    }
    sl.last_ref = completed.load(std::memory_order_acquire);
    ptr = sl.dptr;
    ++hits;
    foresight_miss_exposure_tracker().record_hit(sl.bytes);
    return true;
}

void ForesightSwap::hold(int64_t layer, int32_t expert) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    const size_t key = (size_t) (layer * n_expert + expert);
    const int s = where[key];
    where[key] = kHeld;
    if (s < 0) return;
    Slot& sl = slot[(size_t) (layer * slots + s)];
    sl.expert = kDropped;   // `loading` and `last_ref` stay: a copy in flight and a window that read it are waited for
    sl.ready = false;
    ++dropped;
}

void ForesightSwap::unhold(int64_t layer, int32_t expert) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    int16_t& w = where[(size_t) (layer * n_expert + expert)];
    if (w == kHeld) w = -1;
}

void ForesightSwap::note_miss(ExpertSource* src, int64_t layer, int32_t expert) {
    std::lock_guard<std::mutex> smu_lk(smu_);
    request_locked(src, layer, expert, false);
}

void ForesightSwap::predict(ExpertSource* src, int64_t layer, int32_t expert) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    request_locked(src, layer, expert, true);
}

void ForesightSwap::request_locked(ExpertSource* src, int64_t layer, int32_t expert, bool predicted_copy) {
    if (failed.load(std::memory_order_relaxed)) return;
    const size_t key = (size_t) (layer * n_expert + expert);
    if (where[key] != -1) return;                       // already on its way, or held by an exchange (#2134)
    const uint64_t now = completed.load(std::memory_order_acquire);
    if (admit > 1 && !predicted_copy) {
        if (now > miss_at[key] + 4) miss_cnt[key] = 0;
        miss_at[key] = now;
        if (miss_cnt[key] < 255) ++miss_cnt[key];
        if (miss_cnt[key] < admit) return;
    }
    const int c = layer_card[(size_t) layer];
    if (card_round[(size_t) c] != now) { card_round[(size_t) c] = now; card_used[(size_t) c] = 0; }
    if (card_used[(size_t) c] >= budget) { ++over_budget; return; }
    if (src == nullptr || !src->pinned(layer, expert)) return;   // async copies need the pinned arena
    const uint8_t* b = src->blob(layer, expert);
    if (b == nullptr) return;
    const bool fs_antithrash = foresight_antithrash_enabled();
    int best = -1;
    uint64_t best_ref = ~0ull;
    uint8_t best_cnt = 255u;
    for (int s = 0; s < slots; ++s) {   // an empty slot, else the coldest/oldest slot that no window can still read
        Slot& sl = slot[(size_t) (layer * slots + s)];
        if (sl.loading) {   // copied in but never asked for since: landed long ago -> an ordinary candidate
            if (sl.last_ref + (uint64_t) depth > now || !sl.issued.load(std::memory_order_acquire)) continue;
            const cudaError_t q = cudaEventQuery((cudaEvent_t) sl.ev);
            if (q != cudaSuccess) { if (q != cudaErrorNotReady) cudaGetLastError(); continue; }
            sl.loading = false;
            sl.ready = true;
        }
        if (sl.expert == -1) { best = s; break; }      // never used (a dropped slot, kDropped, waits like a used one)
        if (sl.last_ref + (uint64_t) depth > now) continue;
        const size_t sl_key = (sl.expert >= 0 && sl.expert < n_expert)
            ? (size_t) (layer * n_expert + sl.expert) : 0u;
        // Decay stale miss counts so a once-hot expert cannot pin a Foresight slot indefinitely.
        const uint8_t sl_cnt = (fs_antithrash && sl.expert >= 0 && sl.expert < n_expert &&
                                now <= miss_at[sl_key] + 16u)
            ? miss_cnt[sl_key]
            : uint8_t(0);
        if (fs_antithrash) {
            if (sl_cnt < best_cnt || (sl_cnt == best_cnt && sl.last_ref < best_ref)) {
                best_cnt = sl_cnt;
                best_ref = sl.last_ref;
                best = s;
            }
        } else if (sl.last_ref < best_ref) {
            best_ref = sl.last_ref;
            best = s;
        }
    }
    if (best < 0) { ++busy; return; }
    Slot& sl = slot[(size_t) (layer * slots + best)];
    if (sl.expert >= 0) {
        const size_t ev_key = (size_t) (layer * n_expert + sl.expert);
        where[ev_key] = -1;
        if (ev_key < miss_cnt.size()) miss_cnt[ev_key] = 0;
    }
    sl.expert = expert;
    sl.ready = false;
    sl.loading = true;
    sl.issued.store(false, std::memory_order_relaxed);
    sl.src = b;
    sl.last_ref = now;
    where[key] = (int16_t) best;
    ++card_used[(size_t) c];
    ++copies;
    if (predicted_copy) ++predicted;
    {
        std::lock_guard<std::mutex> lk(mu_);
        queue_.push_back(layer * slots + best);
    }
    cv_.notify_one();
}

std::string ForesightSwap::report() const {
    std::lock_guard<std::mutex> smu_lk(const_cast<std::mutex&>(smu_));
    char buf[320];
    std::snprintf(buf, sizeof buf, "foresight swap: %llu experts served from the swap space, %llu copies (%llu from the "
                                   "router look-ahead), %llu not landed yet, %llu no free slot, %llu over budget",
                  (unsigned long long) hits, (unsigned long long) copies, (unsigned long long) predicted,
                  (unsigned long long) pending, (unsigned long long) busy, (unsigned long long) over_budget);
    std::string r = buf;
    if (dropped > 0) r += ", " + std::to_string(dropped) + " dropped by exchanges";
    if (verify) r += ", verified " + std::to_string(verify_ok) + " ok / " + std::to_string(verify_bad) + " BAD";
    const ExpertMissExposureStats me = foresight_miss_exposure_stats();
    if (me.miss_count > 0ull || me.hit_count > 0ull) {
        char mbuf[192];
        std::snprintf(mbuf, sizeof mbuf,
                      ", miss_exposure(hits=%llu, overlapped=%llu, stalled=%llu, pcie_mib=%.2f)",
                      (unsigned long long) me.hit_count,
                      (unsigned long long) me.overlapped_miss_count,
                      (unsigned long long) me.stalled_miss_count,
                      (double) me.exposed_pcie_bytes / 1048576.0);
        r += mbuf;
    }
    return r;
}

ForesightSwap* foresight_swap_from_env(int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                                       const std::vector<int>& devices) {
    const int slots = static_cast<int>(foresight_env_long("STRATA_FS_SLOTS", 0L, 0L, 64L));
    if (slots <= 0) return nullptr;
    const bool dev_plan = parse_env_tristate_strtol("STRATA_VERIFY_DEVICE_PLAN", 0) != 0;
    const bool dev_hits = parse_env_tristate_strtol("STRATA_VERIFY_DEVICE_HITS", 0) != 0;
    if (dev_plan || dev_hits) {
        std::fprintf(stderr, "strata serve: foresight swap: off beside STRATA_VERIFY_DEVICE_PLAN/HITS (the device would plan "
                             "resident layers without the host)\n");
        return nullptr;
    }
    auto* f = new ForesightSwap();
    f->budget = static_cast<int>(foresight_env_long("STRATA_FS_BUDGET", 32L, 1L, 1024L));
    f->admit = static_cast<int>(foresight_env_long("STRATA_FS_ADMIT", 1L, 1L, 255L));
    f->depth = static_cast<int>(foresight_env_long("STRATA_FS_DEPTH", 4L, 2L, 64L));
    f->verify = foresight_env_long("STRATA_FS_VERIFY", 0L, 0L, 1L) != 0L;
    std::string err;
    if (!f->init(std::min(slots, 64), layers, experts, card_of_layer, devices, err)) {
        std::fprintf(stderr, "strata serve: foresight swap: %s - swap space off\n", err.c_str());
        delete f;
        return nullptr;
    }
    std::fprintf(stderr, "strata serve: foresight swap: %d slots per layer on %zu card(s), up to %d copies per card and "
                         "window, admit after %d miss(es), reuse after %d windows\n",
                 f->slots, devices.size(), f->budget, f->admit, f->depth);
    return f;
}

