// Included inside namespace strata::core from conversation_snapshot.cpp
namespace {
std::array<ConversationBuffer*, 5> swap_buffers(ConversationKv& kv) {
    return {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled};
}

bool swap_range(const void* p, size_t n) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    return n == 0 || (p != nullptr && n <= UINTPTR_MAX - a);
}

struct SwapRange {
    uintptr_t lo;
    size_t len;
};

bool swap_ranges_have_overlap(std::vector<SwapRange>& ranges) {
    if (ranges.size() < 2) return false;
    std::sort(ranges.begin(), ranges.end(), [](const SwapRange& a, const SwapRange& b) {
        return a.lo < b.lo || (a.lo == b.lo && a.len < b.len);
    });
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].lo - ranges[i - 1].lo < ranges[i - 1].len) return true;
    }
    return false;
}

cudaError_t stream_sync_if_busy(cudaStream_t s) {
    const cudaError_t q = cudaStreamQuery(s);
    return q == cudaErrorNotReady ? cudaStreamSynchronize(s) : q;
}

cudaError_t event_sync_if_busy(cudaEvent_t ev) {
    const cudaError_t q = cudaEventQuery(ev);
    return q == cudaErrorNotReady ? cudaEventSynchronize(ev) : q;
}

// Check full allocated segment capacities, not merely the currently used bytes.
// Device aliases are compared in their own address space; they may have the
// same numeric value as their corresponding CPU mapping on a UVA platform.
// O(N log N) sort-and-sweep over the two disjoint address spaces:
//   dev_ranges  = {scratch} U device_pools[0..4] U buffer_allocs
//   host_ranges = {scratch} U host_active[0..3] U device_pools[4] U buffer_allocs
bool swap_ranges_valid(const ConversationSwapPlan& plan, const uint8_t* scratch, size_t scratch_bytes,
                       std::string& error) {
    auto bad = [&] { error = "conversation swap: overlapping or invalid address range"; return false; };
    if (scratch_bytes && !swap_range(scratch, scratch_bytes)) return bad();
    const size_t approx = plan.layers.size() * 12 + 1;
    std::vector<SwapRange> dev_ranges;
    std::vector<SwapRange> host_ranges;
    dev_ranges.reserve(approx);
    host_ranges.reserve(approx);
    auto push_range = [](std::vector<SwapRange>& out, const void* p, size_t n) -> bool {
        if (n == 0) return true;
        if (!swap_range(p, n)) return false;
        out.push_back({reinterpret_cast<uintptr_t>(p), n});
        return true;
    };
    if (scratch_bytes) {
        const SwapRange sr{reinterpret_cast<uintptr_t>(scratch), scratch_bytes};
        dev_ranges.push_back(sr);
        host_ranges.push_back(sr);
    }
    for (const auto& layer : plan.layers) {
        strata::core::progress_beat();
        const auto d = pools(*layer.state);
        for (size_t p = 0; p < 5; ++p) {
            const size_t n = std::max(layer.active_bytes[p], layer.incoming_bytes[p]);
            if (!push_range(dev_ranges, d[p], n)) return bad();
            if (p < 4) {
                if (!push_range(host_ranges, layer.active[p], n)) return bad();
            } else {
                if (!push_range(host_ranges, d[p], n)) return bad();
            }
        }
        const auto bufs = swap_buffers(*layer.image);
        for (size_t p = 0; p < 6; ++p) {
            const ConversationBuffer& b = p == 5 ? layer.pooled : *bufs[p];
            if (!b.visit_allocations([&](const uint8_t* bp, size_t bn, size_t) {
                if (bn == 0) return true;
                if (!swap_range(bp, bn)) return false;
                const SwapRange r{reinterpret_cast<uintptr_t>(bp), bn};
                dev_ranges.push_back(r);
                host_ranges.push_back(r);
                return true;
            })) return bad();
        }
    }
    if (swap_ranges_have_overlap(dev_ranges) || swap_ranges_have_overlap(host_ranges)) return bad();
    return true;
}
} // namespace

bool conversation_kv_swap_prepare(ConversationSwapPlan& plan, SavedConversation& incoming,
                                  const SessionState& ss, const ModelGeometry& g,
                                  const QsaState* draft, int64_t active_tokens, std::string& error) {
    (void) plan; (void) incoming; (void) ss; (void) g; (void) draft; (void) active_tokens;
    error = "conversation swap: host mapping is not verified on this backend";
    return false;
}

bool conversation_kv_swap_reserve(ConversationSwapPlan& plan, uint8_t* scratch, size_t block_bytes,
                                  bool& transfer_failed, std::string& error) {
    transfer_failed = false;
    if (!scratch || !block_bytes) { error = "conversation swap: no scratch block"; return false; }
    plan.final_additional_bytes = block_bytes;
    for (auto& layer : plan.layers) {
        const auto buffers = swap_buffers(*layer.image);
        for (size_t i = 0; i < 4; ++i) {
            ConversationBuffer& buffer = *buffers[i];
            const size_t old_size = buffer.size(), old_bytes = buffer.bytes();
            const size_t target = std::max(layer.active_bytes[i], layer.incoming_bytes[i]);
            size_t old_capacity = 0;
            if (target > old_size && !buffer.visit_allocations([&](const uint8_t*, size_t n, size_t) {
                    return conversation_detail::add(old_capacity, n);
                })) {
                error = "conversation swap: growth capacity overflow";
                return false;
            }
            buffer.resize_for_overwrite(target);
            const size_t new_bytes = buffer.bytes();
            // Existing spare capacity may not have been touched by B. Charge it
            // when A grows into it, as well as every newly reserved allocation.
            if (new_bytes < old_bytes || (target > old_size && old_capacity < old_size) ||
                !conversation_detail::add(plan.final_additional_bytes, new_bytes - old_bytes) ||
                (target > old_size && !conversation_detail::add(plan.final_additional_bytes, old_capacity - old_size))) {
                error = "conversation swap: growth byte count overflow";
                return false;
            }
        }
        layer.pooled.resize_for_overwrite(layer.active_bytes[4]);
        // The subsequent synchronous transfer populates pooled.size() bytes.
        // Its unused capacity and directory need not have been resident.
        if (layer.pooled.bytes() < layer.pooled.size() ||
            !conversation_detail::add(plan.final_additional_bytes, layer.pooled.bytes() - layer.pooled.size())) {
            error = "conversation swap: index capacity overflow";
            return false;
        }
    }
    if (!swap_ranges_valid(plan, scratch, block_bytes, error)) return false;
    // Save the outgoing device index, including its moving spare row, before
    // restoring any of the incoming pooled rows or checkpoint state.
    for (auto& layer : plan.layers) {
        if (layer.pooled.size() == 0) continue;
        const void* source = pools(*layer.state)[4];
        if (!layer.pooled.visit(0, layer.pooled.size(), [&](uint8_t* p, size_t n, size_t at) {
                return transfer(p, source ? static_cast<const uint8_t*>(source) + at : nullptr, n, error);
            })) {
            transfer_failed = true;
            return false;
        }
    }
    return true;
}

void conversation_kv_swap_rollback(ConversationSwapPlan& plan) {
    for (auto& layer : plan.layers) {
        const auto buffers = swap_buffers(*layer.image);
        for (size_t i = 0; i < 4; ++i) buffers[i]->resize_for_overwrite(layer.incoming_bytes[i]);
    }
}

bool conversation_kv_swap_exchange(ConversationSwapPlan& plan, const ModelGeometry& g,
                                   int64_t incoming_tokens, uint8_t* scratch, size_t block_bytes,
                                   bool& written, std::string& error) {
    for (auto& layer : plan.layers) {
        const auto buffers = swap_buffers(*layer.image);
        for (size_t i = 0; i < 4; ++i) {
            if (!conversation_buffer_exchange(*buffers[i], layer.active[i], layer.active_bytes[i],
                                              layer.incoming_bytes[i], scratch, block_bytes, written)) {
                error = "conversation swap: host exchange failed";
                return false;
            }
        }
    }
    // The device index is not a CPU mapping. Restore it using the existing
    // transfer path, then invalidate streaming slots or refill the draft ring.
    for (auto& layer : plan.layers) {
        if (layer.incoming_bytes[4] > 0) {
            void* target = pools(*layer.state)[4];
            if (!layer.image->pooled.visit(0, layer.incoming_bytes[4], [&](const uint8_t* p, size_t n, size_t at) {
                    return transfer(target ? static_cast<uint8_t*>(target) + at : nullptr, p, n, error);
                })) return false;
        }
        if (!refresh_residency(*layer.state, g, incoming_tokens, error)) return false;
    }
    return true;
}

void conversation_kv_swap_publish(ConversationSwapPlan& plan, SavedConversation& incoming,
                                 SavedConversation& outgoing, const ModelGeometry& g) {
    for (auto& layer : plan.layers) {
        auto& kv = *layer.image;
        const auto buffers = swap_buffers(kv);
        for (size_t i = 0; i < 4; ++i) buffers[i]->resize_for_overwrite(layer.active_bytes[i]);
        kv.pooled = std::move(layer.pooled);
        kv.format = layer.format; kv.cells = layer.cells; kv.heads = g.n_head_kv; kv.head_dim = g.head_dim;
        kv.page_size = layer.page_size; kv.pooled_rows = layer.pooled_rows; kv.idx_dim = g.idx_key_dim;
        kv.dev_tag = 0;
    }
    outgoing.kv = std::move(incoming.kv);
}

bool conversation_kv_source(SessionKvSource& out, const QsaState& st, const ModelGeometry& g,
                            int64_t upto, bool index, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
    SessionKvSource s;
    s.format = l.format; s.cells = l.cells; s.heads = g.n_head_kv; s.head_dim = g.head_dim;
    s.page_size = l.page_size; s.pooled_rows = l.pooled_rows; s.idx_dim = g.idx_key_dim;
    s.sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const auto src = pools(st);
    const auto sizes = s.sizes;
    auto why = std::make_shared<std::string>();
    s.read = [src, sizes, why](size_t part, size_t offset, void* dst, size_t n) {
        if (part >= 5 || offset > sizes[part] || n > sizes[part] - offset) { *why = "K/V read out of range"; return false; }
        if (n == 0) return true;
        return transfer(dst, src[part] ? static_cast<const uint8_t*>(src[part]) + offset : nullptr, n, *why);
    };
    s.error = [why] { return *why; };
    out = std::move(s);
    return true;
}

bool conversation_kv_verify(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                            int64_t upto, bool index, uint64_t& fingerprint, std::string& error) {
    conversation_park_join();
    if (!conversation_kv_validate(image, st, g, upto, index, error)) return false;
    if (!image.host_payload_ready()) {
        error = "conversation snapshot: cannot verify failed K/V host transfer";
        return false;
    }
    // Read-only validation of a long prompt used to submit one D2H
    // transfer + wait for every 64 KiB. Match the HIP VMM/bounce granule
    // instead: at most 2 MiB reusable scratch, no full KV duplicate.
    constexpr size_t kVerifyChunk=2u<<20;
    std::array<uint8_t,65536> fallback;
    thread_local std::unique_ptr<uint8_t[]> scratch;
    uint8_t* buffer=nullptr;
    size_t buffer_bytes=0;
    uint64_t hash=1469598103934665603ull;
    auto compare_bytes=[&](const uint8_t* actual,const uint8_t* expected,size_t n,bool include_hash) {
        if(std::memcmp(actual,expected,n)!=0) {
            error="conversation snapshot: restored K/V bytes differ";
            return false;
        }
        if(include_hash) for(size_t i=0;i<n;++i){hash^=actual[i];hash*=1099511628211ull;}
        return true;
    };
    auto compare=[&](const void* source,const uint8_t* expected,size_t bytes,bool include_hash,bool cpu=false) {
        if(!bytes) return true;
        if(!source || !expected) {error="conversation snapshot: missing verification buffer";return false;}
        if(!cpu && !buffer) {
            if(!scratch) scratch.reset(new(std::nothrow) uint8_t[kVerifyChunk]);
            buffer=scratch?scratch.get():fallback.data();
            buffer_bytes=scratch?kVerifyChunk:fallback.size();
        }
        const auto* src=static_cast<const uint8_t*>(source);
        for(size_t offset=0;offset<bytes;) {
            size_t n=(std::min)(cpu?kVerifyChunk:buffer_bytes,bytes-offset);
#if defined(STRATA_USE_HIP)
            // The bounce mechanism already splits at 2 MiB VMM boundaries.
            // Use the same boundary here so a read-back chunk incurs only
            // one driver submission rather than a hidden extra split.
            if(!cpu) n=(std::min)(n,kVerifyChunk-(reinterpret_cast<uintptr_t>(src+offset)&(kVerifyChunk-1)));
#endif
            const uint8_t* actual=src+offset;
            if(!cpu) {
                if(!transfer(buffer,actual,n,error)) return false;
                actual=buffer;
            }
            if(!compare_bytes(actual,expected+offset,n,include_hash)) return false;
            core::progress_beat();
            offset+=n;
        }
        return true;
    };
    const std::array<const ConversationBuffer*,5> saved={&image.k,&image.v,&image.k_scale,&image.v_scale,&image.pooled};
    const auto authoritative=pools(st);
    const std::array<size_t,5> sizes={image.k.size(),image.v.size(),image.k_scale.size(),image.v_scale.size(),image.pooled.size()};
    std::array<uint8_t*,4> cpu_parts{};
    // The four streamed planes are authoritative in registered host RAM.
    // Use the same verified alias translation as save/restore, never cast
    // an unproved GPU alias to a CPU pointer. One device fence establishes
    // visibility before the CPU reads them.
    const bool cpu_direct=park_host_memcpy_on() &&
        std::any_of(sizes.begin(),sizes.begin()+4,[](size_t n){return n!=0;}) &&
        host_parts(st,authoritative,sizes,cpu_parts);
    if(cpu_direct) {
        const auto rc=cudaDeviceSynchronize();
        if(rc!=cudaSuccess) {
            error=std::string("conversation snapshot: verification visibility: ")+cudaGetErrorString(rc);
            return false;
        }
    }
    for(size_t i=0;i<saved.size();++i) {
        if(saved[i]->empty()) continue;
        const bool cpu=cpu_direct && i<cpu_parts.size();
        const void* base=cpu?cpu_parts[i]:authoritative[i];
        if(!saved[i]->visit(0,saved[i]->size(),[&](const uint8_t* p,size_t n,size_t at) {
                const void* src=base?static_cast<const uint8_t*>(base)+at:nullptr;
                return compare(src,p,n,true,cpu);
            })) return false;
    }
    if (st.kv_mode == 2 && image.cells > 0) {
        if (image.page_size <= 0 || st.n_slots <= 0) {
            error = "conversation snapshot: invalid paged K/V geometry";
            return false;
        }
        const auto resident = pools(st, true);
        const int64_t end = image.cells / image.page_size;
        if (end > 0) {
            for (size_t i = 0; i < 4; ++i) {
                if (saved[i]->empty()) continue;
                if (saved[i]->size() % size_t(end) != 0) return false;
                const size_t page_bytes = saved[i]->size() / size_t(end);
                if (!kv_ring_verify_spans(end, st.n_slots, [&](int64_t page, int64_t slot, int64_t rows) {
                        const size_t start = size_t(page) * page_bytes;
                        const size_t physical = size_t(slot) * page_bytes;
                        return saved[i]->visit(start, size_t(rows) * page_bytes, [&](const uint8_t* p, size_t n, size_t at) {
                            const size_t offset = physical + (at - start);
                            const void* res_ptr = resident[i] ? static_cast<const uint8_t*>(resident[i]) + offset : nullptr;
                            return compare(res_ptr, p, n, false);
                        });
                    })) return false;
            }
        }
    }
    if (!::strata::gfx1101::ext_wave5::is_kv_content_hash(hash)) hash = 1ULL;
    fingerprint = hash;
    return true;
}

void conversation_park_join() {
    ParkAsync& a = park_async();
    std::lock_guard<std::mutex> lk(a.mu);
    if (a.pending.valid()) {
        const auto pending = std::move(a.pending);
        try {
            const auto e = static_cast<cudaError_t>(pending.get());
            if (e != cudaSuccess)
                std::fprintf(stderr, "strata: STRATA_PARK_ASYNC: a parked K/V copy failed (%s)\n", cudaGetErrorString(e));
        } catch (...) {
            std::fprintf(stderr, "strata: STRATA_PARK_ASYNC: a parked K/V worker failed\n");
        }
    }
}

void conversation_kv_save_trace(double& attrs_ms, double& resize_ms, double& copy_ms) {
    const KvSaveTrace& t = kv_save_trace();
    attrs_ms = t.attrs; resize_ms = t.resize; copy_ms = t.copy;
}

long conversation_kv_save_trace_faults() { return kv_save_trace().resize_faults; }

bool conversation_park_async_enabled() { return park_async_on(); }

bool conversation_park_async_begin(size_t need) {
    if (park_trace_on()) kv_save_trace() = {};   // (the sums cover this park's saves)
    conversation_park_join();   // (the stage is reused)
    ParkAsync& a = park_async();
    a.active = false;
    a.items.clear();
    a.used = 0;
    a.slot = nullptr;
    a.slot_tag = 0;
    if (!park_async_on() || need == 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    // STRATA_PARK_VRAM_MIB: a slot of the whole K/V instead of the stage, while the budget allows - taken before the
    // stage would be re-allocated, so a growing conversation's park pays no cudaFree (a device sync) when it gets one
    const char* why = "";
    a.slot = vram_kv_take(need, dev, why);
    a.slot_tag = a.slot != nullptr ? a.slot->tag : 0;
    if (park_trace() && park_vram_budget() != 0) {
        if (a.slot != nullptr)
            std::fprintf(stderr, "strata parktrace: kv slot %zu MB tag %llu\n", need >> 20, (unsigned long long) a.slot_tag);
        else
            std::fprintf(stderr, "strata parktrace: kv slot: none (%s)\n", why);
    }
    if (a.stage != nullptr && ((a.slot == nullptr && a.cap < need) || a.dev != dev)) {
        const int cur = dev;
        (void) cudaSetDevice(a.dev); (void) cudaFree(a.stage); (void) cudaSetDevice(cur);
        a.stage = nullptr; a.cap = 0;
    }
    if (a.stream != nullptr && a.dev != dev) {
        const int cur = dev;
        auto check=[&](cudaError_t e) { if(e!=cudaSuccess) exit_device_error("conversation park device handoff",cudaGetErrorString(e)); };
        check(cudaSetDevice(a.dev));
        for(auto& event:a.done) if(event) { check(cudaEventDestroy(event));event=nullptr; }
        check(cudaStreamDestroy(a.stream));
        check(cudaFreeHost(a.host[0]));check(cudaFreeHost(a.host[1]));check(cudaSetDevice(cur));
        a.stream = nullptr; a.host[0] = a.host[1] = nullptr;
    }
    a.dev = dev;
    if (a.stream == nullptr &&
        (cudaStreamCreateWithFlags(&a.stream, cudaStreamNonBlocking) != cudaSuccess ||
         cudaMallocHost(&a.host[0], kParkPiece) != cudaSuccess || cudaMallocHost(&a.host[1], kParkPiece) != cudaSuccess ||
         cudaEventCreateWithFlags(&a.done[0],cudaEventDisableTiming|cudaEventBlockingSync)!=cudaSuccess ||
         cudaEventCreateWithFlags(&a.done[1],cudaEventDisableTiming|cudaEventBlockingSync)!=cudaSuccess ||
         !a.stream || !a.host[0] || !a.host[1] || !a.done[0] || !a.done[1])) {
        for(auto& event:a.done) if(event) { (void)cudaEventDestroy(event);event=nullptr; }
        if (a.host[0]) (void) cudaFreeHost(a.host[0]);
        if (a.host[1]) (void) cudaFreeHost(a.host[1]);
        if (a.stream) (void) cudaStreamDestroy(a.stream);
        a.stream = nullptr; a.host[0] = a.host[1] = nullptr;
        (void) cudaGetLastError();
        if (a.slot != nullptr) { vram_kv_release(*a.slot); a.slot = nullptr; a.slot_tag = 0; }   // (STRATA_PARK_VRAM_MIB)
        return false;
    }
    if (a.slot != nullptr) {   // STRATA_PARK_VRAM_MIB: the slot stands in for the stage this park
        a.active = true;
        return true;
    }
    if (a.stage == nullptr) {
        // rounded up to 64 MiB: the next parks of a growing conversation reuse it instead of re-allocating (a cudaFree
        // synchronizes the device, and the checkpoint DMA is in flight at this point)
        constexpr size_t kStageAlign = (size_t) 64 << 20;
        constexpr size_t kFreeHeadroom = (size_t) 3 << 29;
        if (need > (std::numeric_limits<size_t>::max)() - (kStageAlign - 1)) return false;
        const size_t want = (need + (kStageAlign - 1)) & ~(kStageAlign - 1);
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess || fr < kFreeHeadroom || fr - kFreeHeadroom < want ||
            cudaMalloc((void**) &a.stage, want) != cudaSuccess) {
            a.stage = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        a.cap = want;
    }
    a.active = true;
    return true;
}

void conversation_park_async_abandon() {
    ParkAsync& a = park_async();
    if (!a.active) return;
    a.active = false;
    a.items.clear();
    // Do not release a stage/slot to another park until all its queued
    // D2D writes have completed, even on an error-abandoned capture.
    conversation_detail::drain_existing_copy_stream("conversation park abandon DMA receipt");
    (void) cudaGetLastError();
    if (a.slot != nullptr) { vram_kv_release(*a.slot); a.slot = nullptr; a.slot_tag = 0; }   // (STRATA_PARK_VRAM_MIB)
}

bool conversation_park_async_launch(std::shared_future<int>& completion, std::string& error) {
    completion = {};
    ParkAsync& a = park_async();
    if (!a.active) return true;
    a.active = false;
    cudaStream_t s = nullptr;
    cudaError_t e = conversation_detail::existing_private_stream(s);
    if(e!=cudaSuccess) exit_device_error("conversation park stage receipt",cudaGetErrorString(e));
    if(!s && !a.items.empty()) exit_device_error("conversation park stage receipt","missing stream for queued stage copies");
    if(s) {
        e=stream_sync_if_busy(s); // normal completion retains query-first path
        if(e!=cudaSuccess) {
            // A failed query/wait is not completion. Only a successful
            // drain permits releasing the stage or slot on this error.
            conversation_detail::require_copy_stream_complete(s,"conversation park stage failure cleanup");
            a.items.clear();
            if(a.slot!=nullptr) {vram_kv_release(*a.slot);a.slot=nullptr;a.slot_tag=0;}
            error=std::string("conversation snapshot stage: ")+cudaGetErrorString(e);
            return false;
        }
    }
    // STRATA_PARK_VRAM_MIB: the host copies read the slot; it stays until the image and its K/V layers go (their tokens)
    const uint8_t* stage = a.slot != nullptr ? static_cast<const uint8_t*>(a.slot->p) : a.stage;
    a.slot = nullptr;
    if (a.items.empty()) return true;
    if (stage == nullptr) {
        a.items.clear();
        error = "conversation snapshot stage: missing stage buffer";
        return false;
    }
    std::vector<ParkAsync::Item> items;
    items.swap(a.items);
    void* host[2] = {a.host[0], a.host[1]};
    cudaStream_t st = a.stream;
    const int dev = a.dev;
    std::lock_guard<std::mutex> lk(a.mu);
    // two pinned pieces in turn: the next piece's DMA runs while this one is copied into its segment
    const std::array<cudaEvent_t,2> done{a.done[0],a.done[1]};
    auto copy = [items = std::move(items), stage, h0 = host[0], h1 = host[1], st, dev,done] {
        void* host[2] = {h0, h1};
        conversation_detail::background_thread_placement();
        cudaError_t e = cudaSetDevice(dev);
        if(e!=cudaSuccess) return static_cast<int>(e); // no DMA was submitted by this worker
        struct Piece { uint8_t* dst; size_t n; };
        Piece held[2] = {{nullptr, 0}, {nullptr, 0}};
        int b = 0;
        auto land = [&](int k) {
            if (held[k].dst == nullptr || e != cudaSuccess) return;
            e = event_sync_if_busy(done[k]);
            if (e == cudaSuccess) std::memcpy(held[k].dst, host[k], held[k].n);
            held[k] = {nullptr, 0};
        };
        for (const auto& it : items) {
            if (it.n == 0) continue;
            for (size_t o = 0; e == cudaSuccess && o < it.n; o += kParkPiece) {
                const size_t n = std::min(kParkPiece, it.n - o);
                land(b);
                if (e == cudaSuccess) e = cudaMemcpyAsync(host[b], stage + it.at + o, n, cudaMemcpyDeviceToHost, st);
                if (e == cudaSuccess) e = cudaEventRecord(done[b], st);
                if (e == cudaSuccess) held[b] = {it.dst + o, n};
                b ^= 1;
            }
        }
        land(b);
        land(b ^ 1);
        if (e != cudaSuccess)
            conversation_detail::require_copy_stream_complete(st,"conversation park worker failure cleanup");
        // Each event is waited before reuse, and the worker is joined
        // before another park. Retain the event pair for the lifetime of
        // the stream rather than creating/destroying it on every park.
        return static_cast<int>(e);
    };
    try {
        a.pending = std::async(std::launch::async, std::move(copy)).share();
        completion = a.pending;
    } catch (const std::exception&) {
        conversation_park_slot_release(a.slot_tag);
        a.slot_tag = 0;
        error = "conversation snapshot: cannot start background K/V transfer";
        return false;
    }
    return true;
}

uint64_t conversation_park_slot_tag() { return park_async().slot_tag; }

void conversation_park_slot_release(uint64_t tag) {
    if (!::strata::gfx1101::ext_wave5::is_kv_content_hash(tag)) return;
    for (auto& s : vram_kv().slots)
        if (s->tag == tag) { vram_kv_release(*s); return; }
}

size_t conversation_park_vram_release_all() {
    if (park_vram_budget() == 0) return 0;   // off: nothing was taken, and the stage stays as it was
    conversation_park_join();   // the background copy may be reading a slot or the stage
    ParkAsync& a = park_async();
    VramKv& v = vram_kv();
    size_t freed = 0;
    size_t w = 0;
    for (size_t r = 0; r < v.slots.size(); ++r) {
        if (a.active && v.slots[r].get() == a.slot) {   // a park in progress keeps its own
            if (w != r) v.slots[w] = std::move(v.slots[r]);
            ++w;
            continue;
        }
        freed = (v.slots[r]->cap > SIZE_MAX - freed) ? SIZE_MAX : (freed + v.slots[r]->cap);
        vram_kv_free(*v.slots[r]);
    }
    v.slots.resize(w);
    if (a.stage != nullptr && !a.active) {
        int cur = a.dev;
        (void) cudaGetDevice(&cur);
        if (cur != a.dev) (void) cudaSetDevice(a.dev);
        (void) cudaFree(a.stage);
        if (cur != a.dev) (void) cudaSetDevice(cur);
        (void) cudaGetLastError();
        freed = (a.cap > SIZE_MAX - freed) ? SIZE_MAX : (freed + a.cap);
        a.stage = nullptr; a.cap = 0;
    }
    return freed;
}

void conversation_park_join_for(const SavedConversation& image) {
    if (image.kv.empty()) return;
    if (park_trace() && park_vram_budget() != 0) {
        size_t hits = 0;
        for (const auto& k : image.kv) hits += vram_kv_find(k.dev_tag) != nullptr ? 1 : 0;
        std::fprintf(stderr, "strata parktrace: kv restore: %zu of %zu layers from the slot\n", hits, image.kv.size());
        if (hits < image.kv.size()) conversation_park_join();
        return;
    }
    for (const auto& k : image.kv) {
        if (vram_kv_find(k.dev_tag) == nullptr) {
            conversation_park_join();
            return;
        }
    }
}
