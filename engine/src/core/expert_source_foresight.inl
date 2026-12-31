// ---- Foresight swap space (see include/strata/core/foresight_swap.hpp) ------------------------------------------

namespace {
int fs_env_int_clamped(const char* name, int def, int lo, int hi) noexcept {
    if (name == nullptr) return def;
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return def;
    long parsed = 0;
    if (!parse_env_long(e, parsed)) return def;
    if (parsed < lo) return lo;
    if (parsed > hi) return hi;
    return static_cast<int>(parsed);
}

// Exceptional DMA paths must not release a borrowed host/device range on an
// error return alone.  Recover only once the owning stream proves completion.
void fs_drain(cudaStream_t s) {
    const cudaError_t q = cudaStreamSynchronize(s);
    if (q != cudaSuccess) exit_device_error("foresight DMA drain", cudaGetErrorString(q));
}

void fs_require_device(const OnDevice& on) {
    if (!on.ok()) exit_device_error("foresight DMA owner device", cudaGetErrorString(on.err));
}
}  // namespace

bool ForesightSwap::init(int slots_per_layer, int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                         const std::vector<int>& devices, std::string& err) {
    if (slot || filler_.joinable()) {
        err = "foresight swap already initialized";
        return false;
    }
    if (slots_per_layer <= 0 || slots_per_layer > (std::numeric_limits<int16_t>::max)() ||
        layers <= 0 || experts <= 0 || devices.empty() ||
        (int64_t) card_of_layer.size() < layers ||
        layers > (std::numeric_limits<int64_t>::max)() / slots_per_layer ||
        layers > (std::numeric_limits<int64_t>::max)() / experts ||
        (uint64_t) layers > (std::numeric_limits<size_t>::max)() / (uint64_t) experts ||
        (uint64_t) layers > (std::numeric_limits<size_t>::max)() / (uint64_t) slots_per_layer ||
        experts > (std::numeric_limits<int32_t>::max)() ||
        devices.size() > (size_t)(std::numeric_limits<int>::max)()) {
        err = "invalid foresight swap dimensions";
        return false;
    }
    for (int64_t l = 0; l < layers; ++l) {
        if (card_of_layer[(size_t) l] < 0 || card_of_layer[(size_t) l] >= (int) devices.size()) {
            err = "invalid card_of_layer index";
            return false;
        }
    }
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (lay.native && lay.bytes.size() < (size_t) layers) {
        err = "missing foresight layer geometry";
        return false;
    }
    // Calculate all card sizes before allocating any device memory.  A new model
    // may have different per-layer expert blob sizes.
    std::vector<size_t> sizes(devices.size(), 0);
    for (int64_t l = 0; l < layers; ++l) {
        const uint64_t bb = lay.blob_bytes(l);
        const uint64_t limit = (std::numeric_limits<size_t>::max)();
        if (bb == 0 || bb > limit - 255) {
            err = "invalid foresight blob size";
            return false;
        }
        const uint64_t aligned = (bb + 255) & ~255ULL;
        auto& size = sizes[(size_t) card_of_layer[(size_t) l]];
        if (aligned > (limit - size) / (uint64_t) slots_per_layer) {
            err = "foresight allocation size overflow";
            return false;
        }
        size += (size_t) aligned * (size_t) slots_per_layer;
    }
    antithrash_ = expert_source_env_bool("STRATA_FS_ANTITHRASH", true);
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
    card_stream.assign(devices.size(), nullptr);
    card_mem.assign(devices.size(), nullptr);
    card_dev = devices;
    card_round.assign(devices.size(), ~0ull);
    card_used.assign(devices.size(), 0);
    for (size_t c = 0; c < devices.size(); ++c) {
        const size_t bytes = sizes[c];
        if (bytes == 0) continue;
        const OnDevice on(devices[c]);
        if (!on.ok()) { err = "cannot select foresight CUDA device"; return false; }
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
        if (!card_stream[c] && !card_mem[c]) continue;
        const OnDevice on(card_dev[c]);
        fs_require_device(on);
        if (card_stream[c]) fs_drain((cudaStream_t) card_stream[c]);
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
    try {
        int cur_dev = -1;
        for (;;) {
            // Submission and queue cancellation share this mutex. Once hold()
            // obtains it, the copy is either still queued (cancel safely) or
            // it has a real event receipt. Never race a host arena rewrite.
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_ || failed.load(std::memory_order_acquire)) return;
            const int64_t idx = queue_.front();
            queue_.pop_front();
            Slot& sl = slot[(size_t) idx];
            const int64_t l = idx / slots;
            const int dev = layer_dev[(size_t) l];
            if (dev != cur_dev) {
                if (cudaSetDevice(dev) != cudaSuccess) {
                    cudaGetLastError();
                    failed.store(true, std::memory_order_release);
                    return;
                }
                cur_dev = dev;
            }
            cudaStream_t s = (cudaStream_t) card_stream[(size_t) layer_card[(size_t) l]];
            const bool copy_ok = (sl.bytes == 0) ||
                (sl.src != nullptr && cudaMemcpyAsync((void*) sl.dptr, sl.src, sl.bytes, cudaMemcpyHostToDevice, s) == cudaSuccess);
            if (!copy_ok || cudaEventRecord((cudaEvent_t) sl.ev, s) != cudaSuccess) {
                // Event recording can fail after the DMA was submitted.
                // Drain while the host source is still protected by mu_.
                cudaGetLastError();
                fs_drain(s);
                if (!failed.exchange(true)) std::fprintf(stderr, "strata serve: foresight swap: a copy failed - swap space off\n");
                return;
            }
            sl.issued.store(true, std::memory_order_release);
        }
    } catch (const std::exception& e) {
        if (!failed.exchange(true))
            std::fprintf(stderr, "strata serve: foresight swap worker exception: %s\n", e.what());
    } catch (...) {
        if (!failed.exchange(true))
            std::fprintf(stderr, "strata serve: foresight swap worker unknown exception\n");
    }
}

bool ForesightSwap::take(int64_t layer, int32_t expert, unsigned long long& ptr) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return false;
    std::lock_guard<std::mutex> smu_lk(smu_);
    const int s = where[(size_t) (layer * n_expert + expert)];
    if (s < 0 || failed.load(std::memory_order_acquire)) return false;
    Slot& sl = slot[(size_t) (layer * slots + s)];
    if (!sl.ready) {
        if (!sl.loading || !sl.issued.load(std::memory_order_acquire)) { ++pending; return false; }
        const OnDevice on_ev(layer_dev[(size_t) layer]);
        if (!on_ev.ok()) { failed.store(true, std::memory_order_release); return false; }
        const cudaError_t q = cudaEventQuery((cudaEvent_t) sl.ev);
        if (q != cudaSuccess) {
            if (q != cudaErrorNotReady) {
                cudaGetLastError();
                failed.store(true, std::memory_order_release);
            }
            ++pending;
            return false;
        }
        if (verify) {   // test mode: the bytes the GPU will read must be the expert's own
            bool same = true;
            if (sl.bytes > 0) {
                thread_local std::vector<uint8_t> back;
                try { back.resize((size_t) sl.bytes); }
                catch (const std::bad_alloc&) { return false; }
                catch (const std::length_error&) { return false; }
                cudaStream_t st = (cudaStream_t) card_stream[(size_t) layer_card[(size_t) layer]];
                if (sl.src == nullptr) same = false;
                else {
                    const bool read_ok = cudaMemcpyAsync(back.data(), (const void*) sl.dptr, (size_t) sl.bytes,
                                                        cudaMemcpyDeviceToHost, st) == cudaSuccess;
                    if (!read_ok) cudaGetLastError();
                    fs_drain(st);  // also on a partial failed async read
                    same = read_ok && std::memcmp(back.data(), sl.src, (size_t) sl.bytes) == 0;
                }
            }
            if (same) ++verify_ok;
            else {
                cudaGetLastError();
                ++verify_bad;
                sl.ready = false;                           // never serve it
                sl.loading = false;
                where[(size_t) (layer * n_expert + expert)] = -1;
                sl.expert = -1;
                return false;
            }
        }
        sl.ready = true;
        sl.loading = false;
    }
    sl.last_ref = completed.load(std::memory_order_acquire);
    ptr = sl.dptr;
    ++hits;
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
    // A dropped slot may still be read by an inference window, and its
    // host source may be about to be overwritten. Cancel unsubmitted work,
    // otherwise wait for the exact H2D event before returning to that writer.
    if (sl.loading) {
        std::lock_guard<std::mutex> submit_lk(mu_);
        const int64_t idx = layer * slots + s;
        const auto queued = std::find(queue_.begin(), queue_.end(), idx);
        if (queued != queue_.end()) {
            queue_.erase(queued);
        } else if (sl.issued.load(std::memory_order_acquire)) {
            const OnDevice on(layer_dev[(size_t) layer]);
            fs_require_device(on);
            if (cudaEventSynchronize((cudaEvent_t) sl.ev) != cudaSuccess) {
                cudaGetLastError();
                fs_drain((cudaStream_t) card_stream[(size_t) layer_card[(size_t) layer]]);
                failed.store(true, std::memory_order_release);
            }
        }
        // Unissued, nonqueued work can only be an already drained failure.
        sl.loading = false;
    }
    sl.src = nullptr;
    sl.expert = kDropped;   // last_ref still protects the windows reading device bytes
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
    if (failed.load(std::memory_order_relaxed) || layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    request_locked(src, layer, expert, false);
}

void ForesightSwap::predict(ExpertSource* src, int64_t layer, int32_t expert) {
    if (failed.load(std::memory_order_relaxed) || layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return;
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
    const bool fs_antithrash = antithrash_;
    int best = -1;
    uint64_t best_ref = ~0ull;
    uint8_t best_cnt = 255u;
    for (int s = 0; s < slots; ++s) {   // an empty slot, else the coldest/oldest slot that no window can still read
        Slot& sl = slot[(size_t) (layer * slots + s)];
        if (sl.loading) {   // copied in but never asked for since: landed long ago -> an ordinary candidate
            if (sl.last_ref + (uint64_t) depth > now || !sl.issued.load(std::memory_order_acquire)) continue;
            const OnDevice on_ev(layer_dev[(size_t) layer]);
            if (!on_ev.ok()) { failed.store(true, std::memory_order_release); return; }
            const cudaError_t q = cudaEventQuery((cudaEvent_t) sl.ev);
            if (q != cudaSuccess) {
                if (q != cudaErrorNotReady) {
                    cudaGetLastError();
                    failed.store(true, std::memory_order_release);
                    return;
                }
                continue;
            }
            // This scan does not publish readiness: a later take() must
            // still perform its optional content verification.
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
    // Allocate/publish the queue node before mutating the slot directory.
    // The worker cannot consume it until the borrowing metadata is ready.
    std::lock_guard<std::mutex> submit_lk(mu_);
    if (failed.load(std::memory_order_acquire) || stop_) return;
    try { queue_.push_back(layer * slots + best); }
    catch (const std::bad_alloc&) { return; }
    catch (const std::length_error&) { return; }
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
    return r;
}

ForesightSwap* foresight_swap_from_env(int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                                       const std::vector<int>& devices) {
    const int slots = fs_env_int_clamped("STRATA_FS_SLOTS", 0, 0, 64);
    if (slots <= 0) return nullptr;
    if (expert_source_env_bool("STRATA_VERIFY_DEVICE_PLAN", false) ||
        expert_source_env_bool("STRATA_VERIFY_DEVICE_HITS", false)) {
        std::fprintf(stderr, "strata serve: foresight swap: off beside STRATA_VERIFY_DEVICE_PLAN/HITS (the device would plan "
                             "resident layers without the host)\n");
        return nullptr;
    }
    auto f = std::make_unique<ForesightSwap>();
    f->budget = fs_env_int_clamped("STRATA_FS_BUDGET", 32, 1, (std::numeric_limits<int>::max)());
    f->admit = fs_env_int_clamped("STRATA_FS_ADMIT", 1, 1, 255);
    f->depth = fs_env_int_clamped("STRATA_FS_DEPTH", 4, 2, (std::numeric_limits<int>::max)());
    f->verify = expert_source_env_bool("STRATA_FS_VERIFY", false);
    std::string err;
    bool ok = false;
    try { ok = f->init(slots, layers, experts, card_of_layer, devices, err); }
    catch (const std::exception& e) { err = e.what(); }
    if (!ok) {
        std::fprintf(stderr, "strata serve: foresight swap: %s - swap space off\n", err.c_str());
        return nullptr;
    }
    std::fprintf(stderr, "strata serve: foresight swap: %d slots per layer on %zu card(s), up to %d copies per card and "
                         "window, admit after %d miss(es), reuse after %d windows\n",
                 f->slots, devices.size(), f->budget, f->admit, f->depth);
    return f.release();
}
