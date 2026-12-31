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

// Finished-window counters can wrap or be reset by a new session. Never
// deem an apparently future reference reusable on unsigned addition wrap.
bool fs_age_elapsed(uint64_t now,uint64_t stamp,uint64_t age) noexcept {
    return now>=stamp && now-stamp>=age;
}
bool fs_recent(uint64_t now,uint64_t stamp,uint64_t age) noexcept {
    return now>=stamp && now-stamp<=age;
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
    // Canonicalize repeated physical device IDs. Their layer slots share
    // one budget and one copy stream; aliases must not multiply the OCuLink
    // traffic budget or create duplicate driver resources.
    std::vector<int> unique_dev,card_map(devices.size()),mapped_layers((size_t)layers);
    for(size_t i=0;i<devices.size();++i){
        if(devices[i]<0){err="invalid foresight device";return false;}
        auto it=std::find(unique_dev.begin(),unique_dev.end(),devices[i]);
        if(it==unique_dev.end()){card_map[i]=(int)unique_dev.size();unique_dev.push_back(devices[i]);}
        else card_map[i]=(int)(it-unique_dev.begin());
    }
    std::vector<size_t> sizes(unique_dev.size(),0),offset((size_t)layers,0);
    std::vector<uint64_t> bytes_per_layer((size_t)layers,0),stride((size_t)layers,0);
    std::vector<std::vector<int64_t>> layers_on_card(unique_dev.size());
    std::vector<size_t> key_offset((size_t)layers,0);
    size_t keys=0;
    for(int64_t l=0;l<layers;++l){
        const size_t li=(size_t)l;
        const int c=card_map[(size_t)card_of_layer[li]];
        mapped_layers[li]=c;
        const uint64_t bb=lay.blob_bytes(l);
        bytes_per_layer[li]=bb;
        if(!bb)continue; // a legal dense or non-expert layer uses no swap VRAM/event
        key_offset[li]=keys;keys+=(size_t)experts; // layers*experts already validated
        layers_on_card[(size_t)c].push_back(l);
        const uint64_t limit=(std::numeric_limits<size_t>::max)();
        if(bb>limit-255){err="invalid foresight blob size";return false;}
        const uint64_t aligned=(bb+255)&~255ULL;
        if(aligned>(limit-sizes[(size_t)c])/(uint64_t)slots_per_layer){
            err="foresight allocation size overflow";return false;
        }
        stride[li]=aligned;offset[li]=sizes[(size_t)c];
        sizes[(size_t)c]+=(size_t)aligned*(size_t)slots_per_layer;
    }
    if(std::none_of(sizes.begin(),sizes.end(),[](size_t n){return n!=0;})){
        err="no expert layers to stage";return false;
    }
    antithrash_ = expert_source_env_bool("STRATA_FS_ANTITHRASH", true);
    slots = slots_per_layer;
    n_layers = layers;
    n_expert = experts;
    const size_t ns = (size_t) (layers * slots);
    slot.reset(new Slot[ns]);
    where.assign(keys,-1);
    layer_key_offset=std::move(key_offset);
    // Default admission of 1 never accumulates miss history. No need
    // to allocate nine bytes/expert just to repeatedly read zeros.
    if(admit>1){miss_cnt.assign(keys,0);miss_at.assign(keys,0);}
    layer_card=std::move(mapped_layers);layer_bytes=std::move(bytes_per_layer);
    layer_dev.resize((size_t)layers,-1);
    card_stream.assign(unique_dev.size(),nullptr);
    card_mem.assign(unique_dev.size(),nullptr);
    card_dev=unique_dev;
    card_round.assign(unique_dev.size(),~0ull);
    card_used.assign(unique_dev.size(),0);
    card_used_bytes.assign(unique_dev.size(),0);
    for (size_t c = 0; c < unique_dev.size(); ++c) {
        const size_t bytes = sizes[c];
        if (bytes == 0) continue;
        const OnDevice on(unique_dev[c]);
        if (!on.ok()) { err = "cannot select foresight CUDA device"; return false; }
        cudaStream_t s = nullptr;
        if (cudaMalloc(&card_mem[c], bytes) != cudaSuccess ||
            cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot allocate " + std::to_string(bytes >> 20) + " MiB on CUDA" + std::to_string(unique_dev[c]) +
                  " (raise --vram-reserve-mib by about that much)";
            return false;
        }
        card_stream[c]=s;
        // Grouped while planning: one ownership selection per card, no
        // card×layer scan or event-time switch per layer.
        for(int64_t l:layers_on_card[c]){
            const size_t li=(size_t)l;
            const uint64_t bb=layer_bytes[li];
            layer_dev[li]=unique_dev[c];
            size_t off=offset[li];
            for(int s2=0;s2<slots;++s2){
                auto& sl=slot[(size_t)(l*slots+s2)];
                sl.dptr=(unsigned long long)((uint8_t*)card_mem[c]+off);
                sl.bytes=bb;
                cudaEvent_t ev=nullptr;
                if(cudaEventCreateWithFlags(&ev,cudaEventDisableTiming)!=cudaSuccess || !ev){
                    cudaGetLastError();err="cannot create the copy events";return false;
                }
                sl.ev=ev;off+=(size_t)stride[li];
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
            cv_.wait(lk, [&] { return stop_ || !queue_empty(); });
            if (stop_ || failed.load(std::memory_order_acquire)) return;
            const int64_t idx=queue_head_;
            queue_erase(idx);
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
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert || !layer_bytes[(size_t)layer]) return false;
    std::lock_guard<std::mutex> smu_lk(smu_);
    const int s = where[key_of(layer,expert)];
    if (s < 0 || failed.load(std::memory_order_acquire)) return false;
    Slot& sl = slot[(size_t) (layer * slots + s)];
    if (!sl.ready) {
        if (!sl.loading || !sl.issued.load(std::memory_order_acquire)) { ++pending; return false; }
        if(!sl.landed){
            const OnDevice on_ev(layer_dev[(size_t)layer]);
            if(!on_ev.ok()){failed.store(true,std::memory_order_release);return false;}
            const auto q=cudaEventQuery((cudaEvent_t)sl.ev);
            if(q!=cudaSuccess){
                if(q!=cudaErrorNotReady){cudaGetLastError();failed.store(true,std::memory_order_release);}
                ++pending;return false;
            }
            sl.landed=true;
        }
        if (verify) {   // test mode: the bytes the GPU will read must be the expert's own
            bool same = true;
            if (sl.bytes > 0) {
                const OnDevice on_verify(layer_dev[(size_t)layer]);
                if(!on_verify.ok()){failed.store(true,std::memory_order_release);return false;}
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
                sl.landed=false;
                where[key_of(layer,expert)] = -1;
                sl.expert = -1;
                return false;
            }
        }
        sl.ready = true;
        sl.loading = false;
        sl.src=nullptr; // no host borrower remains once verification completed
    }
    sl.last_ref = completed.load(std::memory_order_acquire);
    ptr = sl.dptr;
    ++hits;
    return true;
}

void ForesightSwap::hold(int64_t layer, int32_t expert) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert || !layer_bytes[(size_t)layer]) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    const size_t key = key_of(layer,expert);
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
        if(sl.queued){
            queue_erase(idx);
        } else if (!sl.landed && sl.issued.load(std::memory_order_acquire)) {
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
    sl.landed=false;
    sl.expert = kDropped;   // last_ref still protects the windows reading device bytes
    sl.ready = false;
    ++dropped;
}

void ForesightSwap::unhold(int64_t layer, int32_t expert) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert || !layer_bytes[(size_t)layer]) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    int16_t& w = where[key_of(layer,expert)];
    if (w == kHeld) w = -1;
}

void ForesightSwap::note_miss(ExpertSource* src, int64_t layer, int32_t expert) {
    if (failed.load(std::memory_order_relaxed) || layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert || !layer_bytes[(size_t)layer]) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    request_locked(src, layer, expert, false);
}

void ForesightSwap::predict(ExpertSource* src, int64_t layer, int32_t expert) {
    if (failed.load(std::memory_order_relaxed) || layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert || !layer_bytes[(size_t)layer]) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    request_locked(src, layer, expert, true);
}

void ForesightSwap::request_locked(ExpertSource* src, int64_t layer, int32_t expert, bool predicted_copy) {
    if (failed.load(std::memory_order_relaxed)) return;
    const size_t key = key_of(layer,expert);
    if (where[key] != -1) return;                       // already on its way, or held by an exchange (#2134)
    const uint64_t now = completed.load(std::memory_order_acquire);
    if (admit > 1 && !predicted_copy) {
        // Configuration is normally fixed before init; allow a later
        // explicit admission change without dereferencing an absent table.
        if(miss_cnt.empty()){
            try {miss_cnt.resize(where.size());miss_at.resize(where.size());}
            catch(const std::bad_alloc&){miss_cnt.clear();miss_at.clear();return;}
            catch(const std::length_error&){miss_cnt.clear();miss_at.clear();return;}
        }
        if (!fs_recent(now,miss_at[key],4)) miss_cnt[key] = 0;
        miss_at[key] = now;
        if (miss_cnt[key] < 255) ++miss_cnt[key];
        if (miss_cnt[key] < admit) return;
    }
    const int c = layer_card[(size_t) layer];
    if (card_round[(size_t)c]!=now){
        card_round[(size_t)c]=now;card_used[(size_t)c]=0;card_used_bytes[(size_t)c]=0;
    }
    const uint64_t bytes=layer_bytes[(size_t)layer];
    if(card_used[(size_t)c]>=budget || (byte_budget && (card_used_bytes[(size_t)c]>byte_budget ||
           bytes>byte_budget-card_used_bytes[(size_t)c]))){++over_budget;return;}
    if (src == nullptr || !src->pinned(layer, expert)) return;   // async copies need the pinned arena
    const bool fs_antithrash = antithrash_;
    int best = -1;
    uint64_t best_ref = ~0ull;
    uint8_t best_cnt = 255u;
    // Prefer an unused slot before polling any existing receipt. Old
    // policy already chose that exact slot even after scanning old ones.
    for(int s=0;s<slots;++s){
        const auto& sl=slot[(size_t)(layer*slots+s)];
        if(sl.expert==-1 && !sl.loading){best=s;break;}
    }
    if(best<0)for (int s = 0; s < slots; ++s) {
        Slot& sl = slot[(size_t) (layer * slots + s)];
        if (sl.loading && !sl.landed) {
            if (!fs_age_elapsed(now,sl.last_ref,(uint64_t)depth) || !sl.issued.load(std::memory_order_acquire)) continue;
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
            // Cache only the positive DMA receipt, not readiness: take()
            // still performs optional content verification.
            sl.landed=true;
        }
        if (sl.expert == -1) { best = s; break; }      // never used (a dropped slot, kDropped, waits like a used one)
        if (!fs_age_elapsed(now,sl.last_ref,(uint64_t)depth)) continue;
        const size_t sl_key = (sl.expert >= 0 && sl.expert < n_expert)
            ? key_of(layer,sl.expert) : 0u;
        // Decay stale miss counts so a once-hot expert cannot pin a Foresight slot indefinitely.
        const uint8_t sl_cnt = (fs_antithrash && sl.expert >= 0 && sl.expert < n_expert &&
                                sl_key<miss_at.size() && fs_recent(now,miss_at[sl_key],16u))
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
    // Only fetch a pinned source after a viable victim was found. Busy
    // layers do not touch the file/arena read path at all.
    const uint8_t* b=src->blob(layer,expert);
    if(!b)return;
    // The queue link is preallocated with its slot: no metadata allocation
    // or linear cancellation scan after borrowing the host source.
    std::lock_guard<std::mutex> submit_lk(mu_);
    if (failed.load(std::memory_order_acquire) || stop_) return;
    Slot& sl=slot[(size_t)(layer*slots+best)];
    if(sl.queued)return; // cannot replace an unsubmitted source
    queue_push(layer*slots+best);
    if (sl.expert >= 0) {
        const size_t ev_key = key_of(layer,sl.expert);
        where[ev_key] = -1;
        if (ev_key < miss_cnt.size()) miss_cnt[ev_key] = 0;
    }
    sl.expert = expert;
    sl.ready = false;
    sl.landed=false;
    sl.loading = true;
    sl.issued.store(false, std::memory_order_relaxed);
    sl.src = b;
    sl.last_ref = now;
    where[key] = (int16_t) best;
    ++card_used[(size_t)c];
    auto add_saturating=[](uint64_t& total,uint64_t n){total=n>UINT64_MAX-total?UINT64_MAX:total+n;};
    add_saturating(card_used_bytes[(size_t)c],bytes);
    add_saturating(copied_bytes,bytes);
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
    r += ", "+std::to_string(copied_bytes)+" logical requested bytes";
    if (dropped > 0) r += ", " + std::to_string(dropped) + " dropped by exchanges";
    if (verify) r += ", verified " + std::to_string(verify_ok) + " ok / " + std::to_string(verify_bad) + " BAD";
    return r;
}

ForesightSwap* foresight_swap_from_env(int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                                       const std::vector<int>& devices) {
    const int slots = fs_env_int_clamped("STRATA_FS_SLOTS", 0, 0, (std::numeric_limits<int16_t>::max)());
    if (slots <= 0) return nullptr;
    if (expert_source_env_bool("STRATA_VERIFY_DEVICE_PLAN", false) ||
        expert_source_env_bool("STRATA_VERIFY_DEVICE_HITS", false)) {
        std::fprintf(stderr, "strata serve: foresight swap: off beside STRATA_VERIFY_DEVICE_PLAN/HITS (the device would plan "
                             "resident layers without the host)\n");
        return nullptr;
    }
    auto f = std::make_unique<ForesightSwap>();
    f->budget = fs_env_int_clamped("STRATA_FS_BUDGET", 32, 1, (std::numeric_limits<int>::max)());
    if(const char* v=std::getenv("STRATA_FS_BYTE_BUDGET_MIB")){
        long mib=0;
        if(parse_env_long(v,mib) && mib>0 && uint64_t(mib)<=UINT64_MAX/(1ull<<20))
            f->byte_budget=uint64_t(mib)<<20;
    }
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
                 f->slots, f->card_dev.size(), f->budget, f->admit, f->depth);
    return f.release();
}
