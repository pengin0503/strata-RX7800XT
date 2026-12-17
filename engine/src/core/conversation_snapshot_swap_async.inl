// Included inside namespace strata::core from conversation_snapshot.cpp
namespace {
std::array<ConversationBuffer*, 5> swap_buffers(ConversationKv& kv) {
    return {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled};
}

bool swap_range(const void* p, size_t n) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    return n == 0 || (p != nullptr && n <= UINTPTR_MAX - a);
}

bool swap_overlap(const void* a, size_t an, const void* b, size_t bn) {
    if (!an || !bn) return false;
    const uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return (x < y) ? (an > y - x) : (bn > x - y);
}

// Check full allocated segment capacities, not merely the currently used bytes.
// Device aliases are compared in their own address space; they may have the
// same numeric value as their corresponding CPU mapping on a UVA platform.
bool swap_ranges_valid(const ConversationSwapPlan& plan, const uint8_t* scratch, size_t scratch_bytes,
                       std::string& error) {
    auto bad = [&] { error = "conversation swap: overlapping or invalid address range"; return false; };
    if (scratch_bytes && !swap_range(scratch, scratch_bytes)) return bad();
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        const auto& x = plan.layers[l];
        const auto xd = pools(*x.state);
        for (size_t p = 0; p < 5; ++p) {
            const size_t n = std::max(x.active_bytes[p], x.incoming_bytes[p]);
            if (!swap_range(xd[p], n) || (p < 4 && !swap_range(x.active[p], n))) return bad();
            if (scratch_bytes && (swap_overlap(xd[p], n, scratch, scratch_bytes) ||
                                  (p < 4 && swap_overlap(x.active[p], n, scratch, scratch_bytes)))) return bad();
            for (size_t m = 0; m < plan.layers.size(); ++m) {
                const auto& y = plan.layers[m];
                const auto yd = pools(*y.state);
                for (size_t q = 0; q < 5; ++q) {
                    const size_t z = std::max(y.active_bytes[q], y.incoming_bytes[q]);
                    if ((l != m || p != q) && swap_overlap(xd[p], n, yd[q], z)) return bad();
                    if (p < 4 && q < 4 && (l != m || p != q) &&
                        swap_overlap(x.active[p], n, y.active[q], z)) return bad();
                    if (p < 4 && q == 4 && swap_overlap(x.active[p], n, yd[q], z)) return bad();
                }
            }
        }
    }
    // Include the new outgoing pooled buffers as well as every incoming part.
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        const auto xb = swap_buffers(*plan.layers[l].image);
        for (size_t p = 0; p < 6; ++p) {
            const ConversationBuffer& a = p == 5 ? plan.layers[l].pooled : *xb[p];
            if (!a.visit_allocations([&](const uint8_t* ap, size_t an, size_t ai) {
                strata::core::progress_beat();
                if (!swap_range(ap, an) || swap_overlap(ap, an, scratch, scratch_bytes)) return false;
                for (size_t m = 0; m < plan.layers.size(); ++m) {
                    const auto& y = plan.layers[m];
                    const auto yd = pools(*y.state);
                    const auto yb = swap_buffers(*y.image);
                    for (size_t q = 0; q < 5; ++q) {
                        const size_t n = std::max(y.active_bytes[q], y.incoming_bytes[q]);
                        if (swap_overlap(ap, an, yd[q], n) ||
                            (q < 4 && swap_overlap(ap, an, y.active[q], n))) return false;
                    }
                    for (size_t q = 0; q < 6; ++q) {
                        const ConversationBuffer& b = q == 5 ? y.pooled : *yb[q];
                        if (!b.visit_allocations([&](const uint8_t* bp, size_t bn, size_t bi) {
                            if (!swap_range(bp, bn)) return false;
                            return (l == m && p == q && ai == bi) || !swap_overlap(ap, an, bp, bn);
                        })) return false;
                    }
                }
                return true;
            })) return bad();
        }
    }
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
        void* target = pools(*layer.state)[4];
        if (!layer.image->pooled.visit(0, layer.incoming_bytes[4], [&](const uint8_t* p, size_t n, size_t at) {
                return transfer(target ? static_cast<uint8_t*>(target) + at : nullptr, p, n, error);
            }) || !refresh_residency(*layer.state, g, incoming_tokens, error)) return false;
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
    std::array<uint8_t, 65536> buffer;
    uint64_t hash = 1469598103934665603ull;
    auto compare = [&](const void* device, const uint8_t* expected, size_t bytes, bool include_hash) {
        if (bytes > 0 && (device == nullptr || expected == nullptr)) {
            error = "conversation snapshot: missing verification buffer";
            return false;
        }
        for (size_t offset = 0; offset < bytes;) {
            const size_t n = std::min(buffer.size(), bytes - offset);
            if (!transfer(buffer.data(), static_cast<const uint8_t*>(device) + offset, n, error)) return false;
            if (std::memcmp(buffer.data(), expected + offset, n) != 0) {
                error = "conversation snapshot: restored K/V bytes differ";
                return false;
            }
            if (include_hash) for (size_t i = 0; i < n; ++i) { hash ^= buffer[i]; hash *= 1099511628211ull; }
            offset += n;
        }
        return true;
    };
    const std::array<const ConversationBuffer*, 5> saved = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const auto authoritative = pools(st);
    for (size_t i = 0; i < saved.size(); ++i)
        if (!saved[i]->visit(0, saved[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                const void* dev_ptr = authoritative[i] ? static_cast<const uint8_t*>(authoritative[i]) + at : nullptr;
                return compare(dev_ptr, p, n, true);
            })) return false;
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
        (void) cudaSetDevice(a.dev); (void) cudaStreamDestroy(a.stream);
        (void) cudaFreeHost(a.host[0]); (void) cudaFreeHost(a.host[1]); (void) cudaSetDevice(cur);
        a.stream = nullptr; a.host[0] = a.host[1] = nullptr;
    }
    a.dev = dev;
    if (a.stream == nullptr &&
        (cudaStreamCreateWithFlags(&a.stream, cudaStreamNonBlocking) != cudaSuccess ||
         cudaMallocHost(&a.host[0], kParkPiece) != cudaSuccess || cudaMallocHost(&a.host[1], kParkPiece) != cudaSuccess)) {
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
    cudaStream_t s = nullptr;
    if (conversation_detail::private_stream(s) == cudaSuccess) (void) cudaStreamSynchronize(s);   // nothing reads the stage after
    (void) cudaGetLastError();
    if (a.slot != nullptr) { vram_kv_release(*a.slot); a.slot = nullptr; a.slot_tag = 0; }   // (STRATA_PARK_VRAM_MIB)
}

bool conversation_park_async_launch(std::shared_future<int>& completion, std::string& error) {
    completion = {};
    ParkAsync& a = park_async();
    if (!a.active) return true;
    a.active = false;
    cudaStream_t s = nullptr;
    cudaError_t e = conversation_detail::private_stream(s);
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);   // the device-to-device copies into the stage
    if (e != cudaSuccess) {
        a.items.clear();
        if (a.slot != nullptr) { vram_kv_release(*a.slot); a.slot = nullptr; a.slot_tag = 0; }   // (STRATA_PARK_VRAM_MIB)
        error = std::string("conversation snapshot stage: ") + cudaGetErrorString(e);
        return false;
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
    auto copy = [items = std::move(items), stage, h0 = host[0], h1 = host[1], st, dev] {
        void* host[2] = {h0, h1};
        conversation_detail::background_thread_placement();
        cudaEvent_t done[2] = {nullptr, nullptr};
        cudaError_t e = cudaSetDevice(dev);
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&done[0], cudaEventDisableTiming | cudaEventBlockingSync);
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&done[1], cudaEventDisableTiming | cudaEventBlockingSync);
        struct Piece { uint8_t* dst; size_t n; };
        Piece held[2] = {{nullptr, 0}, {nullptr, 0}};
        int b = 0;
        auto land = [&](int k) {
            if (held[k].dst == nullptr || e != cudaSuccess) return;
            e = cudaEventSynchronize(done[k]);
            if (e == cudaSuccess) std::memcpy(held[k].dst, host[k], held[k].n);
            held[k] = {nullptr, 0};
        };
        for (const auto& it : items)
            for (size_t o = 0; e == cudaSuccess && o < it.n; o += kParkPiece) {
                const size_t n = std::min(kParkPiece, it.n - o);
                land(b);
                if (e == cudaSuccess) e = cudaMemcpyAsync(host[b], stage + it.at + o, n, cudaMemcpyDeviceToHost, st);
                if (e == cudaSuccess) e = cudaEventRecord(done[b], st);
                if (e == cudaSuccess) held[b] = {it.dst + o, n};
                b ^= 1;
            }
        land(b);
        land(b ^ 1);
        if (e != cudaSuccess) (void) cudaStreamSynchronize(st);
        for (cudaEvent_t d : done) if (d) (void) cudaEventDestroy(d);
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
    if (tag == 0) return;
    for (auto& s : vram_kv().slots)
        if (s->tag == tag) { vram_kv_release(*s); return; }
}

size_t conversation_park_vram_release_all() {
    if (park_vram_budget() == 0) return 0;   // off: nothing was taken, and the stage stays as it was
    conversation_park_join();   // the background copy may be reading a slot or the stage
    ParkAsync& a = park_async();
    VramKv& v = vram_kv();
    size_t freed = 0;
    for (size_t i = 0; i < v.slots.size();) {
        if (a.active && v.slots[i].get() == a.slot) { ++i; continue; }   // a park in progress keeps its own
        freed += v.slots[i]->cap;
        vram_kv_free(*v.slots[i]);
        v.slots.erase(v.slots.begin() + (std::ptrdiff_t) i);
    }
    if (a.stage != nullptr && !a.active) {
        int cur = a.dev;
        (void) cudaGetDevice(&cur);
        if (cur != a.dev) (void) cudaSetDevice(a.dev);
        (void) cudaFree(a.stage);
        if (cur != a.dev) (void) cudaSetDevice(cur);
        (void) cudaGetLastError();
        freed += a.cap;
        a.stage = nullptr; a.cap = 0;
    }
    return freed;
}

void conversation_park_join_for(const SavedConversation& image) {
    size_t hits = 0;
    for (const auto& k : image.kv) hits += vram_kv_find(k.dev_tag) != nullptr ? 1 : 0;
    if (park_trace() && park_vram_budget() != 0)
        std::fprintf(stderr, "strata parktrace: kv restore: %zu of %zu layers from the slot\n", hits, image.kv.size());
    if (hits < image.kv.size()) conversation_park_join();
}

