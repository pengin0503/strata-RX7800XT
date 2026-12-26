const uint8_t* FileExpertSource::resident_blob(size_t index) const {
    if (exchange_storage_.active()) return exchange_storage_.resident(index).host;
    if (complement_host_ == nullptr || index >= complement_offsets_.size()) return nullptr;
    const uint64_t off = complement_offsets_[index];
    if (off == kNoComplement) return nullptr;
    const uint8_t* ptr = complement_host_ + static_cast<size_t>(off);
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 3);
#endif
    return ptr;
}

PinnedRamComplementView FileExpertSource::fast_complement_lookup() const noexcept {
    PinnedRamComplementView view{};
    if (!complement_ready_ || exchange_storage_.active() || complement_host_ == nullptr ||
        complement_offsets_.empty() || layer_blob_bytes_.empty() || n_layers_ <= 0 || n_expert_ <= 0) {
        return view;
    }
    view.host_base = complement_host_;
    view.device_base = complement_pinned_ ? complement_device_ : nullptr;
    view.offsets = complement_offsets_.data();
    view.offset_count = complement_offsets_.size();
    view.layer_blob_bytes = layer_blob_bytes_.data();
    view.complement_bytes = complement_bytes_;
    view.pin_limit = complement_pin_limit_;
    view.n_layers = n_layers_;
    view.n_expert = n_expert_;
    view.partial_pin = complement_partial_;
    return view;
}

bool FileExpertSource::has_resident(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    return resident_blob(index) != nullptr;
}

bool FileExpertSource::reserve_exchanges(int64_t n, std::string& err, int64_t bounce) {
    err.clear();
    if (n <= xstage_cap_) return true;
    if (!staged_.empty()) { err = "FileExpertSource: exchange buffers are in use"; return false; }
    if (exchange_storage_.active()) {
        err = "FileExpertSource: reserve maximum exchange capacity before enabling rotation";
        return false; // the original exchange allocation can now contain live resident experts
    }
    uint64_t blob = 0;
    for (const uint64_t b : layer_blob_bytes_) blob = std::max(blob, b);
    if (blob == 0 || n <= 0) { err = "FileExpertSource: no expert geometry for the exchange buffers"; return false; }
    if (xstage_ != nullptr) {
        if (xstage_pinned_) (void) cudaFreeHost(xstage_);
        else std::free(xstage_);
        xstage_ = nullptr;
        xstage_dev_ = nullptr;
        xstage_pinned_ = false;
        xstage_cap_ = 0;
        xstage_blob_ = 0;
    }
    if ((uint64_t)n > std::numeric_limits<size_t>::max() / blob) {
        err = "FileExpertSource: exchange allocation size overflow"; return false;
    }
    const char* rotate_env = std::getenv("STRATA_EXCHANGE_ROTATE");
    const bool requested = rotate_env && std::strcmp(rotate_env, "1") == 0;
    // layers of several block sizes (a GGUF's mixed i-quants): spares of every size, see ExchangeStorage
    bounce = std::max<int64_t>(0, std::min(bounce, n));
    const uint64_t rotate_total = detail::ExchangeStorage::exchange_bytes_needed(layer_blob_bytes_, (size_t) n, (size_t) bounce);
    const bool eligible = requested && rotate_total != 0 && rotate_total <= std::numeric_limits<size_t>::max() &&
                          complement_pinned_ && !complement_partial_ &&
                          complement_host_ && complement_device_ && complement_bytes_ > 0;
    const size_t total = eligible ? (size_t) rotate_total : (size_t) n * (size_t) blob;
    void* p = nullptr;
    // Always map pinned exchange buffers when the complement is pinned so soft_commit_exchanges() gets a device pointer on ROCm HIP.
    if (cudaHostAlloc(&p, total, (eligible || complement_pinned_) ? cudaHostAllocMapped : cudaHostAllocDefault) == cudaSuccess && p != nullptr) {
        xstage_pinned_ = true;
    } else {
        (void) cudaGetLastError();
        p = std::malloc(total);
        xstage_pinned_ = false;
        if (p == nullptr) { err = "FileExpertSource: cannot allocate the exchange buffers"; return false; }
    }
    xstage_ = (uint8_t*) p;
    xstage_cap_ = n;
    xstage_blob_ = blob;
    if (requested) {
        std::string reason = "requires a fully mapped/pinned RAM complement";
        void* device = nullptr;
        if (eligible && xstage_pinned_ && cudaHostGetDevicePointer(&device, p, 0) == cudaSuccess && device) {
            try {
                std::vector<uint64_t> sizes(complement_offsets_.size(), 0);
                if (n_expert_ > 0) {
                    const size_t ne = (size_t) n_expert_;
                    for (size_t layer = 0; layer < layer_blob_bytes_.size(); ++layer) {
                        const size_t start = layer * ne;
                        if (start >= sizes.size()) break;
                        const size_t count = std::min(ne, sizes.size() - start);
                        std::fill_n(sizes.begin() + (std::ptrdiff_t) start, count, layer_blob_bytes_[layer]);
                    }
                }
                if (exchange_storage_.initialize_sized(complement_offsets_, sizes, (uint8_t*)complement_host_, complement_device_,
                        complement_bytes_, xstage_, (const uint8_t*)device, (uint64_t)total, (size_t)n, (size_t)bounce, reason)) {
                    std::fprintf(stderr, "FileExpertSource: exchange buffer rotation enabled: %lld buffers in %zu block sizes "
                                         "(largest %llu bytes, %.2f GiB page-locked); no host commit memcpy\n",
                                 (long long)n, exchange_storage_.block_sizes(), (unsigned long long)blob,
                                 (double)total / 1073741824.0);
                }
            } catch (const std::bad_alloc&) { reason = "buffer metadata allocation failed"; }
        } else if (eligible) {
            (void) cudaGetLastError();
            reason = "exchange buffers could not be pinned and mapped";
        }
        if (!exchange_storage_.active())
            std::fprintf(stderr, "FileExpertSource: exchange rotation unavailable; retaining copy path: %s\n", reason.c_str());
    }
    return true;
}

uint8_t* FileExpertSource::exchange_buffer(int64_t q, int64_t layer) const {
    if (xstage_ == nullptr || q < 0 || q >= xstage_cap_) return nullptr;
    if (exchange_storage_.active())
        return layer >= 0 && layer < n_layers_ ? exchange_storage_.spare((size_t)q, (size_t)layer_blob_bytes_[(size_t)layer]).host
                                             : exchange_storage_.spare((size_t)q).host;
    return xstage_ + (size_t) q * (size_t) xstage_blob_;
}

bool FileExpertSource::stage_exchange(int64_t layer, int64_t in, int64_t out, int64_t q) {
    if (!complement_ready_ || layer < 0 || layer >= n_layers_ || in < 0 || in >= n_expert_ ||
        out < 0 || out >= n_expert_ || in == out) return false;
    const uint64_t bbytes = layer_blob_bytes_[(size_t) layer];
    if (bbytes == 0) return false;
    const size_t layer_base = (size_t) layer * (size_t) n_expert_;
    const size_t i_in = layer_base + (size_t) in;
    const size_t i_out = layer_base + (size_t) out;
    if (resident_blob(i_in) == nullptr || resident_blob(i_out) != nullptr) return false;
    uint8_t* const xbuf = exchange_buffer(q, layer);
    if (xbuf == nullptr) return false;
    if (override_.empty()) override_.assign((size_t) blobs_, nullptr);
    if (override_[i_out] != nullptr) return false;
    for (const Exchange& x : staged_)
        if (x.in == i_in || x.q == q) return false;
    override_[i_out] = xbuf;
    staged_.push_back({i_in, i_out, q, bbytes});
    return true;
}

bool FileExpertSource::soft_commit_exchanges() {
    if (staged_.empty()) return true;
    if (exchange_storage_.active() || !xstage_pinned_ || xstage_ == nullptr || !complement_pinned_ || complement_device_ == nullptr)
        return false;
    if (xstage_dev_ == nullptr) {
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, xstage_, 0) != cudaSuccess || d == nullptr) { (void) cudaGetLastError(); return false; }
        xstage_dev_ = (const uint8_t*) d;
    }
    if (soft_in_.empty()) soft_in_.assign((size_t) blobs_, SIZE_MAX);
    for (const Exchange& x : staged_) soft_in_[x.out] = x.in;
    return true;
}

void FileExpertSource::fs_hold_staged(bool hold) {
    ForesightSwap* fs = fs_swap_.load(std::memory_order_acquire);
    if (fs == nullptr || n_expert_ <= 0) return;
    for (const Exchange& x : staged_)
        for (const size_t i : {x.in, x.out}) {
            const int64_t layer = (int64_t) (i / (size_t) n_expert_);
            const int32_t expert = (int32_t) (i % (size_t) n_expert_);
            if (hold) fs->hold(layer, expert);
            else fs->unhold(layer, expert);
        }
}

int64_t FileExpertSource::commit_exchanges() {
    if (staged_.empty()) return 0;
    int64_t n = 0;
    fs_hold_staged(true);   // #2134: both experts' bytes move (in's place takes out's bytes, out leaves its buffer)
    for (const Exchange& x : staged_)
        if (!soft_in_.empty()) soft_in_[x.out] = SIZE_MAX;
    for (size_t xi = 0; xi < staged_.size(); ++xi) {
        const Exchange& x = staged_[xi];
        const uint8_t* src = (override_.empty() || x.out >= override_.size()) ? nullptr : override_[x.out];
        if (exchange_storage_.active()) {
            if (!exchange_storage_.commit(x.in, x.out, (size_t)x.q, src, (size_t)x.bytes)) {
                // Admitting the GPU swap after a failed RAM ownership update would lose an expert.
                std::fprintf(stderr, "FileExpertSource: invalid exchange rotation commit; refusing corrupt residency\n");
                std::abort();
            }
            ++n;
            if (!override_.empty() && x.out < override_.size()) override_[x.out] = nullptr;
            continue;
        }
#if defined(__GNUC__) || defined(__clang__)
        if (xi + 1 < staged_.size()) {
            const Exchange& nx = staged_[xi + 1];
            if (!override_.empty() && nx.out < override_.size() && override_[nx.out] != nullptr)
                __builtin_prefetch(override_[nx.out], 0, 0);
            if (nx.in < complement_offsets_.size() && complement_host_ != nullptr) {
                const uint64_t nat = complement_offsets_[nx.in];
                if (nat != kNoComplement && nat < complement_bytes_)
                    __builtin_prefetch((const uint8_t*) complement_host_ + (size_t) nat, 1, 0);
            }
        }
#endif
        const uint64_t at = x.in < complement_offsets_.size() ? complement_offsets_[x.in] : kNoComplement;
        if (src != nullptr && x.bytes > 0 && at != kNoComplement && at <= complement_bytes_ &&
            x.bytes <= complement_bytes_ - at && complement_host_ != nullptr) {
            std::memcpy((uint8_t*) complement_host_ + (size_t) at, src, (size_t) x.bytes);
            if (detail::exchange_cache_complement(complement_offsets_, x.in, x.out)) ++n;
        }
        if (!override_.empty() && x.out < override_.size()) override_[x.out] = nullptr;
    }
    fs_hold_staged(false);
    staged_.clear();
    exchanges_ += n;
    return n;
}

bool FileExpertSource::validate_resident_swap(int64_t layer, int64_t in, int64_t out,
                                              size_t& i_in, size_t& i_out, uint64_t& at, uint64_t& bytes) const {
    if (!complement_ready_ || complement_host_ == nullptr || exchange_storage_.active() || !staged_.empty() ||
        layer < 0 || layer >= n_layers_ || in < 0 || out < 0 || in >= n_expert_ || out >= n_expert_ || in == out)
        return false;
    i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    if (i_in >= complement_offsets_.size() || i_out >= complement_offsets_.size()) return false;
    if (!override_.empty() && (override_[i_in] != nullptr || override_[i_out] != nullptr)) return false;
    at = complement_offsets_[i_out];
    bytes = layer_blob_bytes_[(size_t) layer];
    return bytes > 0 && at != kNoComplement && complement_offsets_[i_in] == kNoComplement &&
           at <= complement_bytes_ && bytes <= complement_bytes_ - at;
}

bool FileExpertSource::replace_resident(int64_t layer, int64_t in, int64_t out) {
    size_t i_in = 0, i_out = 0;
    uint64_t at = 0, bytes = 0;
    if (!validate_resident_swap(layer, in, out, i_in, i_out, at, bytes)) return false;
    // read beside the copy first: a failed read leaves `out` where it was
    if (ram_adapt_buf_.size() < (size_t) bytes) ram_adapt_buf_.resize((size_t) bytes);
    const auto t0 = std::chrono::steady_clock::now();
    if (!copy_from_files(layer, in, ram_adapt_buf_.data())) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return install_resident(layer, in, out, ram_adapt_buf_.data());
}

bool FileExpertSource::replace_resident_staged(int64_t layer, int64_t in, int64_t out) {
    size_t i_in = 0, i_out = 0;
    uint64_t at = 0, bytes = 0;
    if (!validate_resident_swap(layer, in, out, i_in, i_out, at, bytes) || bytes > stage_blob_) return false;
    ForesightSwap* fs = fs_swap_.load(std::memory_order_acquire);
    bool moved = false;
    {
        // held across the copy: claim_stage cannot hand the buffer to another blob meanwhile
        std::lock_guard<std::mutex> lk(stage_mu_);
        const auto it = stage_of_.find((int64_t) i_in);
        if (it == stage_of_.end() || stage_busy_[it->second] || stage_key_[it->second] != (int64_t) i_in) return false;
        if (fs != nullptr) fs->hold(layer, (int32_t) out);
        std::memcpy((uint8_t*) complement_host_ + (size_t) at, stage_buf_[it->second].get(), (size_t) bytes);
        moved = detail::exchange_cache_complement(complement_offsets_, i_out, i_in);
        if (fs != nullptr) fs->unhold(layer, (int32_t) out);
    }
    if (moved) { ++ram_adapts_; ++ram_staged_; }
    return moved;
}

// `in`'s bytes (src) into `out`'s place of the compact copy, and the two offsets swapped - the checks again, as the caller
// may have read `src` a while ago (149-prefetch: ram_install)
bool FileExpertSource::install_resident(int64_t layer, int64_t in, int64_t out, const uint8_t* src) {
    size_t i_in = 0, i_out = 0;
    uint64_t at = 0, bytes = 0;
    if (src == nullptr || !validate_resident_swap(layer, in, out, i_in, i_out, at, bytes)) return false;
    // #2134: a Foresight slot may be copying out of `out`'s place right now; it is dropped (never served) before the place is rewritten
    ForesightSwap* fs = fs_swap_.load(std::memory_order_acquire);
    if (fs != nullptr) fs->hold(layer, (int32_t) out);
    std::memcpy((uint8_t*) complement_host_ + (size_t) at, src, (size_t) bytes);
    const bool moved = detail::exchange_cache_complement(complement_offsets_, i_out, i_in);
    if (fs != nullptr) fs->unhold(layer, (int32_t) out);
    if (!moved) return false;
    ++ram_adapts_;
    return true;
}

namespace {
// Lock-free empty check + per-source O(1) active key index and RamJob buffer pool
// (all per-source state is protected by that source's ram_mu_ and erased in ram_stop()).
std::atomic<size_t> g_ram_active_jobs{0};
std::mutex g_ram_aux_mu;
struct RamQueueAux {
    std::unordered_set<int64_t> active_keys;
    std::vector<std::vector<uint8_t>> free_bufs;
};
std::unordered_map<const FileExpertSource*, std::shared_ptr<RamQueueAux>> g_ram_aux_map;

std::shared_ptr<RamQueueAux> ram_aux_get(const FileExpertSource* owner, bool create) {
    std::lock_guard<std::mutex> lk(g_ram_aux_mu);
    auto it = g_ram_aux_map.find(owner);
    if (it != g_ram_aux_map.end()) return it->second;
    if (!create) return nullptr;
    auto aux = std::make_shared<RamQueueAux>();
    aux->active_keys.reserve(128);
    g_ram_aux_map[owner] = aux;
    return aux;
}

void ram_aux_erase(const FileExpertSource* owner) {
    std::lock_guard<std::mutex> lk(g_ram_aux_mu);
    g_ram_aux_map.erase(owner);
}
}  // namespace

// ---- 149-prefetch: staged promotions.  The read of `in` runs on this source's own thread (one at a time: the drive's
// queue stays the decode's first); the install is the decode thread's (ram_install, at a window boundary).
bool FileExpertSource::ram_stage(int64_t layer, int64_t in, int64_t out) {
    if (!complement_ready_ || complement_host_ == nullptr || layer < 0 || layer >= n_layers_ || in < 0 || out < 0 ||
        in >= n_expert_ || out >= n_expert_ || in == out || layer_blob_bytes_[(size_t) layer] == 0)
        return false;
    const size_t cap = expert_source_env_size("STRATA_RAM_ADAPT_QUEUE", 64u, 1u);
    auto aux = ram_aux_get(this, true);
    const int64_t key_in = layer * n_expert_ + in;
    const int64_t key_out = layer * n_expert_ + out;
    {
        std::lock_guard<std::mutex> lk(ram_mu_);
        if (ram_jobs_.size() >= cap) return false;
        if (aux->active_keys.count(key_in) != 0 || aux->active_keys.count(key_out) != 0) return false;
        auto j = std::make_unique<RamJob>();
        j->layer = layer; j->in = in; j->out = out; j->state = 0;
        if (!aux->free_bufs.empty()) {
            j->buf = std::move(aux->free_bufs.back());
            aux->free_bufs.pop_back();
        }
        if (!ram_thread_.joinable()) {
            ram_quit_ = false;
            try {
                ram_thread_ = std::thread([this] { ram_worker(); });
            } catch (const std::exception&) {
                if (!j->buf.empty()) aux->free_bufs.push_back(std::move(j->buf));
                return false;
            }
        }
        aux->active_keys.insert(key_in);
        aux->active_keys.insert(key_out);
        ram_jobs_.push_back(std::move(j));
        g_ram_active_jobs.fetch_add(1, std::memory_order_release);
    }
    ram_cv_.notify_one();
    return true;
}

bool FileExpertSource::ram_queued(int64_t layer, int64_t expert) const {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return false;
    if (g_ram_active_jobs.load(std::memory_order_acquire) == 0) return false;
    auto aux = ram_aux_get(this, false);
    if (!aux) return false;
    const int64_t key = layer * n_expert_ + expert;
    std::lock_guard<std::mutex> lk(ram_mu_);
    return aux->active_keys.count(key) != 0;
}

void FileExpertSource::ram_worker() {
    strata::platform::name_this_thread("strata-ram");
    for (;;) {
        RamJob* job = nullptr;
        {
            std::unique_lock<std::mutex> lk(ram_mu_);
            ram_cv_.wait(lk, [&] {
                if (ram_quit_) return true;
                for (const auto& j : ram_jobs_)
                    if (j->state == 0) return true;
                return false;
            });
            if (ram_quit_) return;
            for (const auto& j : ram_jobs_)
                if (j->state == 0) { job = j.get(); break; }
            if (job == nullptr) continue;
            job->state = 1;
        }
        if (job->layer < 0 || (size_t) job->layer >= layer_blob_bytes_.size()) {
            std::lock_guard<std::mutex> lk(ram_mu_);
            job->state = 3;
            continue;
        }
        const uint64_t bytes = layer_blob_bytes_[(size_t) job->layer];
        if (bytes == 0) {
            std::lock_guard<std::mutex> lk(ram_mu_);
            job->state = 3;
            continue;
        }
        bool ok = false;
        try {
            if (job->buf.size() != (size_t) bytes) job->buf.resize((size_t) bytes);
            const auto t0 = std::chrono::steady_clock::now();
            ok = copy_from_files(job->layer, job->in, job->buf.data());
            file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                               std::memory_order_relaxed);
            if (ok) {
                file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
                ram_staged_reads_.fetch_add(1, std::memory_order_relaxed);
            }
        } catch (...) {
            ok = false;
        }
        std::lock_guard<std::mutex> lk(ram_mu_);
        job->state = ok ? 2 : 3;
    }
}

int64_t FileExpertSource::ram_install(const int32_t* host_res, int64_t n_expert) {
    if (g_ram_active_jobs.load(std::memory_order_acquire) == 0) return 0;
    auto aux = ram_aux_get(this, false);
    thread_local std::vector<std::unique_ptr<RamJob>> done;
    done.clear();
    {
        std::lock_guard<std::mutex> lk(ram_mu_);
        size_t w = 0;
        for (size_t r = 0; r < ram_jobs_.size(); ++r) {
            if (ram_jobs_[r]->state >= 2) {
                if (aux) {
                    const int64_t base = ram_jobs_[r]->layer * n_expert_;
                    aux->active_keys.erase(base + ram_jobs_[r]->in);
                    aux->active_keys.erase(base + ram_jobs_[r]->out);
                }
                done.push_back(std::move(ram_jobs_[r]));
            } else {
                if (w != r) ram_jobs_[w] = std::move(ram_jobs_[r]);
                ++w;
            }
        }
        ram_jobs_.resize(w);
        if (!done.empty()) g_ram_active_jobs.fetch_sub(done.size(), std::memory_order_release);
    }
    if (done.empty()) return 0;
    int64_t n = 0;
    for (const auto& j : done) {
        if (j->state != 2) { ram_install_skips_.fetch_add(1, std::memory_order_relaxed); continue; }
        if (host_res != nullptr && n_expert > 0 && j->layer >= 0 && j->layer < n_layers_ &&
            j->in >= 0 && j->in < n_expert && j->out >= 0 && j->out < n_expert &&
            (host_res[(size_t) j->layer * (size_t) n_expert + (size_t) j->in] >= 0 ||
             host_res[(size_t) j->layer * (size_t) n_expert + (size_t) j->out] >= 0)) {
            ram_install_gpu_.fetch_add(1, std::memory_order_relaxed);   // the GPU tier took one of them meanwhile
            continue;
        }
        if (install_resident(j->layer, j->in, j->out, j->buf.data())) ++n;
        else ram_install_skips_.fetch_add(1, std::memory_order_relaxed);
    }
    if (aux) {
        std::lock_guard<std::mutex> lk(ram_mu_);
        for (auto& j : done) {
            if (aux->free_bufs.size() >= 4) break;
            if (!j->buf.empty()) aux->free_bufs.push_back(std::move(j->buf));
        }
    }
    done.clear();
    return n;
}

void FileExpertSource::ram_stop() {
    {
        std::lock_guard<std::mutex> lk(ram_mu_);
        ram_quit_ = true;
    }
    ram_cv_.notify_all();
    if (ram_thread_.joinable()) ram_thread_.join();
    auto aux = ram_aux_get(this, false);
    {
        std::lock_guard<std::mutex> lk(ram_mu_);
        const size_t dropped = ram_jobs_.size();
        ram_jobs_.clear();
        if (dropped > 0) g_ram_active_jobs.fetch_sub(dropped, std::memory_order_release);
        if (aux) {
            aux->active_keys.clear();
            aux->free_bufs.clear();
        }
        ram_quit_ = false;
    }
    ram_aux_erase(this);
}

int FileExpertSource::tier_of(int64_t layer, int64_t expert) const {
    if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return 2;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_ && resident_blob(index) != nullptr) return 0;
#if defined(__linux__)
    uint64_t total = 0;
    const uint64_t c = cached_bytes(layer, expert, total, false);
    return total > 0 && c >= total ? 1 : 2;
#else
    return 2;
#endif
}

void FileExpertSource::commit_copies() {
    if (staged_.empty()) return;
    fs_hold_staged(true);   // #2134: held until commit_flip has pointed `out` at its new place
    if (exchange_storage_.active()) return;   // STRATA_EXCHANGE_ROTATE: ownership moves in commit_flip, nothing to copy
    for (size_t xi = 0; xi < staged_.size(); ++xi) {
        const Exchange& x = staged_[xi];
#if defined(__GNUC__) || defined(__clang__)
        if (xi + 1 < staged_.size()) {
            const Exchange& nx = staged_[xi + 1];
            if (!override_.empty() && nx.out < override_.size() && override_[nx.out] != nullptr)
                __builtin_prefetch(override_[nx.out], 0, 0);
            if (nx.in < complement_offsets_.size() && complement_host_ != nullptr) {
                const uint64_t nat = complement_offsets_[nx.in];
                if (nat != kNoComplement && nat < complement_bytes_)
                    __builtin_prefetch((const uint8_t*) complement_host_ + (size_t) nat, 1, 0);
            }
        }
#endif
        const uint8_t* src = (override_.empty() || x.out >= override_.size()) ? nullptr : override_[x.out];
        const uint64_t at = x.in < complement_offsets_.size() ? complement_offsets_[x.in] : kNoComplement;
        if (src != nullptr && x.bytes > 0 && at != kNoComplement && at <= complement_bytes_ &&
            x.bytes <= complement_bytes_ - at && complement_host_ != nullptr)
            std::memcpy((uint8_t*) complement_host_ + (size_t) at, src, (size_t) x.bytes);
    }
}

int64_t FileExpertSource::commit_flip() {
    if (staged_.empty()) return 0;
    int64_t n = 0;
    fs_hold_staged(true);   // (already held by commit_copies; idempotent)
    for (const Exchange& x : staged_) {
        const uint8_t* src = (override_.empty() || x.out >= override_.size()) ? nullptr : override_[x.out];
        if (exchange_storage_.active()) {   // STRATA_EXCHANGE_ROTATE: the same ownership transfer as commit_exchanges
            if (!exchange_storage_.commit(x.in, x.out, (size_t) x.q, src, (size_t) x.bytes)) {
                std::fprintf(stderr, "FileExpertSource: invalid exchange rotation commit; refusing corrupt residency\n");
                std::abort();
            }
            ++n;
            if (!override_.empty() && x.out < override_.size()) override_[x.out] = nullptr;
            if (!soft_in_.empty() && x.out < soft_in_.size()) soft_in_[x.out] = SIZE_MAX;
            continue;
        }
        const uint64_t at = x.in < complement_offsets_.size() ? complement_offsets_[x.in] : kNoComplement;
        // the same test as commit_copies: an exchange whose bytes were copied is the one that flips
        if (src != nullptr && x.bytes > 0 && at != kNoComplement && at <= complement_bytes_ &&
            x.bytes <= complement_bytes_ - at && complement_host_ != nullptr &&
            detail::exchange_cache_complement(complement_offsets_, x.in, x.out))
            ++n;
        if (!override_.empty() && x.out < override_.size()) override_[x.out] = nullptr;
        if (!soft_in_.empty() && x.out < soft_in_.size()) soft_in_[x.out] = SIZE_MAX;
    }
    fs_hold_staged(false);
    staged_.clear();
    exchanges_ += n;
    return n;
}

const uint8_t* FileExpertSource::resident_blob(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || complement_host_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ ||
        expert >= n_expert_) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (index >= complement_offsets_.size()) return nullptr;
    return resident_blob(index);   // through the rotation's ownership table when STRATA_EXCHANGE_ROTATE is on
}

const uint8_t* FileExpertSource::blob_stable(int64_t layer, int64_t expert) {
    if (io_pf_ && role_ptr_.empty() && direct_.empty()) {
        if (base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
        if (complement_ready_) {
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
            if (const uint8_t* res = resident_blob(index)) {
                ram_reads_.fetch_add(1, std::memory_order_relaxed);
                reads_.fetch_add(1, std::memory_order_relaxed);
                return res;
            }
            if (!override_.empty() && override_[index] != nullptr) {
                reads_.fetch_add(1, std::memory_order_relaxed);
                return override_[index];
            }
        }
        const uint8_t* b = mapped_blob(layer, expert);
        if (b != nullptr) file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        return b;
    }
    return blob(layer, expert);
}

int FileExpertSource::blob_parts(int64_t layer, int64_t expert, BlobPart* out) {
    // the GGUF mapped in place only (three tensors per expert); the RAM copy, an exchange override, the unbuffered
    // reads, a closed mapping and the I/O prefetch (STRATA_IO_PREFETCH: it preads the ranges the page cache lacks, which a copy out
    // of the mapping would fault in one page at a time) keep going through blob(), which knows them
    if (out == nullptr || role_ptr_.empty() || !direct_.empty() || io_pf_ || unmapped_ || base_ == nullptr || layer < 0 || expert < 0 ||
        layer >= n_layers_ || expert >= n_expert_)
        return 0;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_ && (resident_blob(index) != nullptr || (!override_.empty() && override_[index] != nullptr))) return 0;
    Span sp[3];
    const int ns = spans(layer, expert, sp);
    for (int i = 0; i < ns; ++i) out[i] = {sp[i].p, sp[i].n, sp[i].at};
    if (ns > 0) {
        file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        ++reads_;
    }
    return ns;
}

const uint8_t* FileExpertSource::blob(int64_t layer, int64_t expert) {
    if (base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint8_t* result = nullptr;
    bool from_files = true;
    if (complement_ready_) {
        result = resident_blob(index);
        if (result != nullptr) {
            ram_reads_.fetch_add(1, std::memory_order_relaxed);
            from_files = false;
        } else if (!override_.empty() && override_[index] != nullptr) {
            result = override_[index];
            from_files = false;
        }
    }
    if (from_files) {
        if (io_pf_ && role_ptr_.empty() && direct_.empty()) {
            result = io_blob(layer, expert);              // staged when it had to be read, the mapping when cached
        } else if (staged()) {
            result = staged_blob(layer, expert);          // counts its bytes
        } else {
            result = mapped_blob(layer, expert);
            if (result != nullptr) {
                file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
#if defined(__linux__)
                if (io_stats_) {   // STRATA_IO_STATS=1: what the page cache held when the kernels were handed the blob
                    uint64_t total = 0;
                    const uint64_t c = cached_bytes(layer, expert, total);
                    io_cached_.fetch_add(c, std::memory_order_relaxed);
                    io_uncached_.fetch_add(total - c, std::memory_order_relaxed);
                }
#endif
            }
        }
        if (complement_ready_ && result != nullptr) file_reads_.fetch_add(1, std::memory_order_relaxed);
    }
    if (result != nullptr) reads_.fetch_add(1, std::memory_order_relaxed);
    return result;
}

bool FileExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || !complement_pinned_ || complement_host_ == nullptr || layer < 0 || expert < 0 ||
        layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (exchange_storage_.active()) return exchange_storage_.resident(index).host != nullptr;
    // soft_commit_exchanges: a staged `out` is judged by the place it will take (`in`'s), as after the commit
    const size_t at_index = !soft_in_.empty() && soft_in_[index] != SIZE_MAX ? soft_in_[index] : index;
    if (at_index >= complement_offsets_.size() || complement_offsets_[at_index] == kNoComplement) return false;
    // a partial pin (CS-T): only the registered prefix
    return !complement_partial_ ||
           (complement_offsets_[at_index] <= complement_pin_limit_ &&
            layer_blob_bytes_[(size_t) layer] <= complement_pin_limit_ - complement_offsets_[at_index]);
}

const uint8_t* FileExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || !complement_pinned_ || complement_host_ == nullptr || complement_device_ == nullptr ||
        layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (exchange_storage_.active()) {
        const auto r = exchange_storage_.resident(index);
        return r.host != nullptr ? r.device : nullptr;
    }
    const bool soft = !soft_in_.empty() && soft_in_[index] != SIZE_MAX;
    const size_t at_index = soft ? soft_in_[index] : index;
    if (at_index >= complement_offsets_.size()) return nullptr;
    const uint64_t off = complement_offsets_[at_index];
    if (off == kNoComplement) return nullptr;
    if (complement_partial_ &&
        (off > complement_pin_limit_ || layer_blob_bytes_[(size_t) layer] > complement_pin_limit_ - off))
        return nullptr;
    if (soft) {   // soft_commit_exchanges: out is read from its exchange buffer
        return override_.empty() || override_[index] == nullptr || xstage_ == nullptr || xstage_dev_ == nullptr ||
                       override_[index] < xstage_
                   ? nullptr : xstage_dev_ + (size_t) (override_[index] - xstage_);
    }
    return complement_device_ + (size_t) off;
}

bool FileExpertSource::pcie_layer(int64_t layer) const {
    if (complement_ready_ && complement_pinned_ && complement_device_ != nullptr)
        return layer >= 0 && layer < n_layers_;
    return device_alias(layer, 0) != nullptr;
}
