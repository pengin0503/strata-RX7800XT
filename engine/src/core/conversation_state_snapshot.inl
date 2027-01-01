// Included inside namespace strata::core from conversation_state.cpp
namespace {
bool swap_env_disabled() noexcept {
    const bool cached = []() noexcept {
        static constexpr const char* kVars[] = {
            "STRATA_PARK_ASYNC",
            "STRATA_CKPT_ASYNC",
            "STRATA_SNAPSHOT_VERIFY",
            "STRATA_SNAPSHOT_FULL_CAPTURE",
            "STRATA_CKPT_REREAD",
        };
        for (const char* name : kVars)
            if (std::getenv(name) != nullptr) return true;
        return false;
    }();
    return cached;
}
} // namespace

namespace {
// Metadata + a single allocation peak calculation per layer. Retained
// buffers can be priced directly: do not estimate fresh, subtract that
// estimate, then recompute the peak for the same live K/V layout.
bool snapshot_estimate(const ConversationKvReuse* reuse, const ConversationView& view, const SessionState& ss,
                       const ModelGeometry& g, const QsaState* draft, size_t& bytes, std::string& error,
                       const std::vector<ConversationCheckpoint>* moved = nullptr) {
    bytes = 0;
    ConversationStateSizes z;
    if (!view_validate(view, ss, g, z, error)) return false;
    size_t count = view.checkpoints.size();
    if (moved && !add(count, moved->size())) return fail(error, "checkpoint directory overflow");
    const size_t qsa = owned_qsa(ss), nlayers = qsa + (draft ? 1 : 0);
    const int64_t upto = (int64_t) view.ids.size(); // view_validate bounds this by signed max_cells
    const bool retained = reuse && !reuse->kv.empty();
    if (retained && (reuse->kv.size() != nlayers || reuse->unchanged_tokens < 0 ||
                     reuse->unchanged_tokens > reuse->captured_tokens || reuse->unchanged_tokens > upto))
        return fail(error, "invalid retained K/V prefix");

    size_t ids = 0, images = 0, checkpoints = 0, layers = 0, tails = 0, dead = 0, positions = 0;
    if (!product(ids, {view.ids.size(), sizeof(int32_t)}) ||
        !product(images, {view.images.size(), sizeof(ConversationImageKey)}) ||
        !product(checkpoints, {count, sizeof(ConversationCheckpoint)}) ||
        !product(layers, {retained ? reuse->kv.capacity() : nlayers, sizeof(ConversationKv)}) ||
        !product(tails, {qsa, z.tail}) || !product(dead, {qsa, z.dead}) ||
        !product(positions, {qsa, z.block_pos})) return fail(error, "snapshot metadata byte count overflow");
    for (size_t n : {ids, images, checkpoints, layers, tails, dead, positions, z.gdn, ss.ple_hist ? z.ple : 0})
        if (!add(bytes, n)) return fail(error, "snapshot byte count overflow");
    for (const auto& c : view.checkpoints)
        if (!metadata_bytes(c, bytes)) return fail(error, "checkpoint byte count overflow");
    if (moved) for (const auto& c : *moved) {
        if (!checkpoint_in_view(c, view, ss, z, error)) return false;
        // A moved checkpoint transfers its actual allocated capacity rather
        // than a fresh copy's logical size.
        if (!add(bytes, c.bytes())) return fail(error, "moved checkpoint byte count overflow");
    }

    const ConversationKv empty;
    for (size_t i = 0; i < nlayers; ++i) {
        const bool index = i < qsa;
        const auto& st = index ? owned(ss, i) : *draft;
        if (retained) {
            if (!conversation_kv_validate(reuse->kv[i], st, g, reuse->captured_tokens, index, error)) return false;
            if (reuse->unchanged_tokens && !reuse->kv[i].host_payload_ready())
                return fail(error, "retained K/V host transfer failed");
        }
        size_t n = 0;
        std::string why;
        if (!conversation_kv_capture_bytes(retained ? reuse->kv[i] : empty, st, g, upto, index, n, why) ||
            !n || !add(bytes, n)) {
            const std::string what = std::string("invalid or overflowing K/V byte estimate (") +
                                     (index ? "layer " + std::to_string(i) : std::string("the draft part")) +
                                     (why.empty() ? std::string() : ": " + why) + ")";
            return fail(error, what.c_str());
        }
    }
    return true;
}
} // namespace

bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& ss,
                                 const ModelGeometry& g, const QsaState* draft, size_t& bytes, std::string& error) {
    return snapshot_estimate(nullptr, view, ss, g, draft, bytes, error);
}

bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& ss, const ModelGeometry& g,
                                         const QsaState* draft, size_t& bytes, std::string& error) {
    return snapshot_estimate(&reuse, view, ss, g, draft, bytes, error);
}

// (conversation_snapshot.cpp) STRATA_PARK_TRACE: conversation_kv_save's time since the park's begin, by part (ms)
void conversation_kv_save_trace(double& attrs_ms, double& resize_ms, double& copy_ms);
long conversation_kv_save_trace_faults();   // (E1) minor faults of the K/V buffer resizes of this park's saves

bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view,
                                const SessionState& ss, const ModelGeometry& g,
                                const QsaState* draft, std::string& error,
                                ConversationKvReuse reuse, size_t* reused_bytes,
                                std::vector<ConversationCheckpoint>* storage,
                                std::vector<ConversationCheckpoint>* moved) {
    const bool ptr = park_trace_on();
    using Clock = std::chrono::steady_clock;
    auto maybe_now = [ptr]() -> Clock::time_point { return ptr ? Clock::now() : Clock::time_point{}; };
    auto ms = elapsed_ms;
    const auto pj = maybe_now();
    // Individual running checkpoints join their own payloads when copied.
    conversation_park_join();                // the previous park's K/V DMA
    const auto p0 = maybe_now();
    size_t estimate = 0;
    if (!snapshot_estimate(&reuse, view, ss, g, draft, estimate, error, moved) || !sync(error)) return false;
    // Build into a new object so a failure cannot publish a partial snapshot.
    SavedConversation captured;
    captured.geometry = geometry_key(g);
    captured.layer_lo = ss.layer_lo; captured.layer_hi = ss.layer_hi;
    if (storage != nullptr && !storage->empty()) {   // the running state into a dropped checkpoint's vectors
        captured.live = std::move(storage->back());
        storage->pop_back();
        captured.live.stage_parts.clear();
        captured.live.used = 0;
        captured.live.pinned = false;
        captured.live.plan = {};
    }
    captured.live.ids = view.ids; captured.live.imgs = view.images;
    const auto p1 = maybe_now();
    const long cf0 = ptr ? conversation_trace::thread_minflt() : 0;
    captured.cvec = view.cvec; captured.checkpoints = conversation_detail::copy_checkpoints_beating(view.checkpoints, storage, moved ? moved->size() : 0);
    const long ck_faults = ptr ? conversation_trace::thread_minflt() - cf0 : 0;
    if (ptr)   // (E1: where each copied checkpoint's running state went: faults of the whole copy, address, heap or mapping)
        for (const auto& c : captured.checkpoints)
            std::fprintf(stderr, "strata parktrace: ckpt copy gdn %zu MB at %p (%s)\n", c.gdn.size() >> 20,
                         (const void*) c.gdn.data(), conversation_trace::where(c.gdn.data()));
    const auto p2 = maybe_now();
    const int64_t unchanged = reuse.kv.empty() ? 0 : reuse.unchanged_tokens;
    captured.kv = std::move(reuse.kv);
    const size_t layers = owned_qsa(ss);
    captured.kv.resize(layers + (draft ? 1 : 0));
    // STRATA_PARK_VRAM_MIB: the retained layers' tokens go now (joined above, so no wait): held past the launch below,
    // their replacement would join the copy just launched
    for (auto& k : captured.kv) k.pending.reset();
    bool live_staged = false;
    const bool live_saved = checkpoint_save(captured.live, ss, g, error, live_staged);
    // STRATA_CKPT_ASYNC: the running state lands in live.gdn after the save returns; the image waits for that copy
    // before the vector is freed (an eviction within the copy's ~70 ms), as `pending` does for the K/V.  The join is
    // selective: a no-op once the copy has landed or another checkpoint's is in flight.
    static char kPendingSentinel = 0;
    if (live_staged) {
        const void* dst = captured.live.gdn.data();
        struct LiveJoinGuard {
            const void* dst;
            bool armed = true;
            ~LiveJoinGuard() { if (armed) conversation_checkpoint_join(dst); }
        } live_guard{dst};
        captured.live_pending=std::make_shared<LiveSnapshotCompletion>(dst,&conversation_checkpoint_join);
        live_guard.armed = false;
    }
    if (!live_saved) return false;
    const auto p3 = maybe_now();
    const int64_t upto = (int64_t) view.ids.size();
    // STRATA_PARK_ASYNC / STRATA_PARK_VRAM_MIB: size the VRAM stage by device-resident bytes only.
    // Under streamed KV (kv_mode != 0), parts 0..3 live in st.host.* and are never staged in VRAM;
    // only part 4 (idx_pooled, or 0 for the draft layer) is device-resident, avoiding ~9x VRAM over-reservation.
    size_t kv_need = 0;
    auto stage_bytes = [&](const QsaState& q, bool idx) {
        std::array<uint64_t,5> parts{};
        if (!conversation_kv_part_sizes(q,g,upto,idx,parts,error)) return false;
        // A device stage holds wire payload, not host segment directories,
        // allocator growth headroom, or the authoritative host planes.
        for (size_t i=(q.kv_mode==0?0u:4u);i<parts.size();++i)
            if (parts[i]>SIZE_MAX || !add(kv_need,size_t(parts[i])))
                return fail(error,"staging K/V byte count overflow");
        return true;
    };
    if (conversation_park_async_enabled()) {
        for (size_t j=0;j<layers;++j) if (!stage_bytes(owned(ss,j),true)) return false;
        if (draft && !stage_bytes(*draft,false)) return false;
    }
    const bool staged = conversation_park_async_begin(kv_need);
    const auto p4 = maybe_now();
    struct Abandon { bool on; ~Abandon() { if (on) conversation_park_async_abandon(); } } abandon{staged};
    double kv_max = 0, kv_sum = 0;   // (STRATA_PARK_TRACE: the per-layer save time)
    const long kf0 = ptr ? conversation_trace::thread_minflt() : 0;
    for (size_t j = 0; j < layers; ++j) {
        const auto k0 = maybe_now();
        if (!conversation_kv_save(captured.kv[j], owned(ss, j), g, upto, true, error,
                                  unchanged, reused_bytes)) return false;
        if (ptr) {
            const double kt = ms(k0, Clock::now());
            kv_sum += kt; kv_max = (std::max)(kv_max, kt);
        }
    }
    const long kv_faults_total = ptr ? conversation_trace::thread_minflt() - kf0 : 0;
    if (ptr) {
        size_t kvb = 0;
        for (const auto& k : captured.kv) kvb += k.bytes();
        double attrs_ms = 0, resize_ms = 0, copy_ms = 0;
        conversation_kv_save_trace(attrs_ms, resize_ms, copy_ms);   // (the main layers' saves above)
        std::fprintf(stderr, "strata parktrace: joins %.1f ms, sync %.1f ms, %zu checkpoints copied %.1f ms, live state %.1f ms, "
                             "begin %.1f ms, K/V %zu MB %.1f ms (layer max %.2f, sum %.2f; attrs %.2f, resize %.2f, copy %.2f)\n",
                     ms(pj, p0), ms(p0, p1), captured.checkpoints.size(), ms(p1, p2), ms(p2, p3), ms(p3, p4), kvb >> 20,
                     ms(p4, Clock::now()), kv_max, kv_sum, attrs_ms, resize_ms, copy_ms);
        static const bool thp_said = [] {
            std::fprintf(stderr, "strata parktrace: THP enabled %s; defrag %s; page size %ld; sbrk end %p\n",
                         conversation_trace::sys_line("/sys/kernel/mm/transparent_hugepage/enabled").c_str(),
                         conversation_trace::sys_line("/sys/kernel/mm/transparent_hugepage/defrag").c_str(),
                         conversation_trace::page_size(), conversation_trace::brk_end());
            return true;
        }();
        (void) thp_said;
        // E1: page faults per phase (a 4 KiB first touch = 1, a 2 MiB huge page = 1).  (Not AnonHugePages: reading /proc/self/smaps_rollup
        // walks the 47 GB expert mapping and costs ~0.5 s a read, which the first E1 job (e1, 11-11) put inside the park's own times.)
        std::fprintf(stderr, "strata parktrace: faults: checkpoint copies %ld, K/V resize %ld (copy phase included in the layer loop: %ld)\n",
                     ck_faults, conversation_kv_save_trace_faults(), kv_faults_total);
        if (!captured.kv.empty()) {
            const auto& k0 = captured.kv.front();
            std::fprintf(stderr, "strata parktrace: K/V layer 0 buffers (bytes): k %zu v %zu k_scale %zu v_scale %zu pooled %zu; %zu layers; "
                                 "segment %zu MiB\n", k0.k.size(), k0.v.size(), k0.k_scale.size(), k0.v_scale.size(), k0.pooled.size(),
                         captured.kv.size(), ConversationBuffer::segment_bytes >> 20);
        }
    }
    // The draft's final cell may not have been computed when the output cap was
    // reached. Refresh that page even when the main prefix continued unchanged.
    if (draft && !conversation_kv_save(captured.kv.back(), *draft, g, upto, false, error,
                                       (std::max<int64_t>)(0, unchanged - 1), reused_bytes)) return false;
    abandon.on = false;
    std::shared_future<int> completion;
    if (staged && !conversation_park_async_launch(completion, error)) return false;
    if (staged) {
        // STRATA_PARK_VRAM_MIB: the image's slot goes with the image, after the copy that reads it; each K/V layer
        // carries a token of its own too (the layers outlive the image when they are retained for the next park, and
        // the copy fills their buffers), including ordinary staging without a VRAM slot.
        const uint64_t slot = conversation_park_slot_tag();
        struct ParkTokGuard {
            uint64_t slot;
            bool armed = true;
            ~ParkTokGuard() {
                if (armed) {
                    conversation_park_join();
                    conversation_park_slot_release(slot);
                }
            }
        } tok_guard{slot};
        auto tok = std::shared_ptr<void>(&kPendingSentinel, [slot](void*) {
            conversation_park_join();
            conversation_park_slot_release(slot);
        });
        captured.pending = tok;
        for (auto& k : captured.kv) {
            k.host_transfer = completion;
            k.pending = tok;
        }
        tok_guard.armed = false;
    }
    // Last, nonthrowing commit. A late copy or staging/allocation failure
    // cannot consume the caller's running checkpoints.
    if (moved) {
        for (auto& c : *moved) captured.checkpoints.push_back(std::move(c));
        moved->clear();
    }
    image = std::move(captured);
    return true;
}

bool conversation_snapshot_sources(SavedConversation& meta, std::vector<SessionKvSource>& sources,
                                   const ConversationView& view, const SessionState& ss, const ModelGeometry& g,
                                   const QsaState* draft, std::string& error) {
    ConversationStateSizes z;
    if (!view_validate(view, ss, g, z, error) || !sync(error)) return false;
    SavedConversation captured;
    captured.geometry = geometry_key(g);
    captured.layer_lo = ss.layer_lo; captured.layer_hi = ss.layer_hi;
    captured.live.ids = view.ids; captured.live.imgs = view.images;
    captured.cvec = view.cvec; captured.checkpoints = conversation_detail::copy_checkpoints_beating(view.checkpoints);
    if (!conversation_checkpoint_save(captured.live, ss, g, error)) return false;
    // STRATA_CKPT_ASYNC: the caller writes `meta` to the session file at once, so the running state's copy lands first
    captured.live.wait_gdn();
    const int64_t upto = (int64_t) view.ids.size();
    const size_t layers = owned_qsa(ss);
    std::vector<SessionKvSource> out(layers + (draft ? 1 : 0));
    for (size_t j = 0; j < layers; ++j)
        if (!conversation_kv_source(out[j], owned(ss, j), g, upto, true, error)) return false;
    if (draft && !conversation_kv_source(out.back(), *draft, g, upto, false, error)) return false;
    meta = std::move(captured);
    sources = std::move(out);
    return true;
}

bool conversation_session_read_limits(SessionReadLimits& limits, const SessionState& ss, const ModelGeometry& g,
                                      const QsaState* draft, uint64_t max_tokens, uint64_t max_checkpoints,
                                      std::string& error) {
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    if (ss.max_cells < 0) return fail(error, "invalid session cells");
    uint64_t tokens = (std::min<uint64_t>)(max_tokens, (uint64_t) ss.max_cells);
    const size_t layers = owned_qsa(ss);
    if (layers && !ss.qsa_states) return fail(error, "invalid session running-state targets");
    // Token IDs are read before individual K/V parts. A page-rounded byte
    // limit may fit one extra logical token, or a later layer may be smaller.
    const auto shape = strata::kernels::qsa_real_shapes();
    if (shape.page_size <= 0 || (layers && g.has_indexer() && shape.idx_block <= 0))
        return fail(error, "invalid K/V page/index geometry");
    const auto saturated_mul = [](uint64_t a, uint64_t b) {
        return b && a > UINT64_MAX / b ? UINT64_MAX : a * b;
    };
    const auto bound = [&](const QsaState& st, bool index) {
        if (st.max_cells < 0 || st.n_pages < 0 || (index && st.idx_pooled_rows < 0)) return false;
        tokens = (std::min<uint64_t>)(tokens, (uint64_t) st.max_cells);
        // A logical max_cells alone does not guarantee that the final
        // rounded page or the indexer's moving spare row has storage.
        tokens = std::min(tokens, saturated_mul((uint64_t) st.n_pages, (uint64_t) shape.page_size));
        if (index) {
            const uint64_t extent = saturated_mul((uint64_t) st.idx_pooled_rows, (uint64_t) shape.idx_block);
            tokens = std::min(tokens, extent == 0 ? 0 : extent - 1);
        }
        return true;
    };
    for (size_t j = 0; j < layers; ++j)
        if (!bound(owned(ss, j), g.has_indexer())) return fail(error, "invalid QSA context capacity");
    if (draft && !bound(*draft, false)) return fail(error, "invalid draft context capacity");
    size_t tails = 0, dead = 0, block_pos = 0;
    if (!product(tails, {layers, z.tail}) || !product(dead, {layers, z.dead}) ||
        !product(block_pos, {layers, z.block_pos})) return fail(error, "indexer byte count overflow");
    SessionReadLimits l = limits;   // keeps the caller's admit / progress / max_file_bytes
    l.max_tokens = tokens;
    l.max_checkpoints = max_checkpoints;
    l.max_kv_layers = layers + (draft ? 1 : 0);
    l.geometry = geometry_key(g);
    l.layer_range = std::make_pair(ss.layer_lo, ss.layer_hi);
    l.max_state_bytes = {z.gdn, ss.ple_hist ? z.ple : 0, tails, dead, block_pos};
    l.max_kv_bytes.assign(l.max_kv_layers, {});
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = owned(ss, j);
        if (!conversation_kv_part_sizes(st, g, (int64_t) tokens, true, l.max_kv_bytes[j], error)) return false;
    }
    if (draft) {
        if (!conversation_kv_part_sizes(*draft, g, (int64_t) tokens, false, l.max_kv_bytes.back(), error)) return false;
    }
    limits = std::move(l);
    return true;
}

bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& ss,
                                    const ModelGeometry& g, const QsaState* draft, std::string& error) {
    if (!image.live.stage_parts.empty())
        return fail(error, "a running checkpoint's stage parts belong in the stage images, not in live.stage_parts");
    if (image.geometry != geometry_key(g)) return fail(error, "incompatible runtime geometry");
    // an image holds exactly one carve's running state and K/V: same layer range or nothing
    if (image.layer_lo != ss.layer_lo || image.layer_hi != ss.layer_hi)
        return fail(error, "snapshot from another session layer range");
    const ConversationView view{image.live.ids, image.live.imgs, image.checkpoints, image.cvec};
    ConversationStateSizes z;
    if (!view_validate(view, ss, g, z, error) || !checkpoint_payload(image.live, ss, z, error,true)) return false;
    const size_t layers = owned_qsa(ss);
    if (image.kv.size() != layers + (draft ? 1 : 0)) return fail(error, "invalid K/V layer count");
    const int64_t upto = (int64_t) image.live.ids.size();
    for (size_t j = 0; j < layers; ++j)
        if (!conversation_kv_validate(image.kv[j], owned(ss, j), g, upto, true, error)) return false;
    if (draft && !conversation_kv_validate(image.kv.back(), *draft, g, upto, false, error)) return false;
    for (const auto& kv : image.kv)
        if (!conversation_kv_available(kv, error)) return false;
    return true;
}

bool conversation_copy_stream_ready(int device) { return conversation_detail::copy_stream_ready(device); }

bool conversation_snapshot_swap_prepare(ConversationSwapPlan& plan, SavedConversation& incoming,
                                        const ConversationView& active, const SessionState& ss,
                                        const ModelGeometry& g, const QsaState* draft, size_t block_bytes,
                                        std::string& error) {
    error.clear();
    plan = {};
    // The background park join reports a failed copy only in the log.  Do not
    // destructively exchange an image that could have been filled that way.
    if (!block_bytes || incoming.pending || incoming.live_pending || !incoming.stage_images.empty() ||
        incoming.live.dev_tag) return false;
    for (const auto& c : incoming.checkpoints) if (c.dev_tag) return false;
    for (const auto& c : active.checkpoints) if (c.dev_tag) return false;
    if (swap_env_disabled()) return false;
    size_t image_bytes = 0;
    if (!conversation_snapshot_validate(incoming, ss, g, draft, error) ||
        !conversation_snapshot_bytes(active, ss, g, draft, image_bytes, error) ||
        !conversation_kv_swap_prepare(plan, incoming, ss, g, draft, (int64_t) active.ids.size(), error)) return false;

    size_t shared = 0, directory = 0;
    if (!product(shared, {incoming.kv.capacity(), sizeof(ConversationKv)}) ||
        !product(directory, {incoming.kv.capacity() - incoming.kv.size(), sizeof(ConversationKv)}) ||
        !add(image_bytes, directory)) return fail(error, "swap directory byte count overflow");
    const size_t qsa_layers = owned_qsa(ss);
    for (size_t j = 0; j < plan.layers.size(); ++j) {
        auto& layer = plan.layers[j];
        const size_t fresh = conversation_kv_bytes(*layer.state, g, (int64_t) active.ids.size(), j < qsa_layers);
        if (!fresh || fresh > image_bytes) return fail(error, "invalid swap K/V estimate");
        image_bytes -= fresh;
        const std::array<ConversationBuffer*, 4> buffers = {
            &layer.image->k, &layer.image->v, &layer.image->k_scale, &layer.image->v_scale};
        for (size_t i = 0; i < buffers.size(); ++i) {
            const size_t peak = buffers[i]->allocation_peak((std::max)(layer.active_bytes[i], layer.incoming_bytes[i]));
            if (peak == SIZE_MAX || !add(image_bytes, peak) || !add(shared, buffers[i]->bytes()))
                return fail(error, "swap K/V byte count overflow");
        }
        const size_t pooled = layer.pooled.allocation_peak(layer.active_bytes[4]);
        if (pooled == SIZE_MAX || !add(image_bytes, pooled)) return fail(error, "swap index byte count overflow");
    }
    const size_t incoming_bytes = incoming.bytes();
    if (shared > incoming_bytes || shared > image_bytes) return fail(error, "invalid shared swap capacity");
    plan.image_bytes = image_bytes;
    plan.held_bytes = incoming_bytes - shared; // B's state and device-index image, not its shared K/V
    plan.additional_bytes = image_bytes - shared;
    size_t plan_bytes = 0;
    if (!product(plan_bytes, {plan.layers.capacity(), sizeof(ConversationKvSwapLayer)}) ||
        !add(plan.additional_bytes, plan_bytes) || !add(plan.additional_bytes, block_bytes))
        return fail(error, "swap working byte count overflow");
    return true;
}

ConversationSwap conversation_snapshot_swap(ConversationSwapPlan& plan, SavedConversation& incoming,
                                            SavedConversation& outgoing, const ConversationView& active,
                                            SessionState& ss, const ModelGeometry& g, size_t block_bytes,
                                            const std::function<bool(size_t, size_t)>& ready, std::string& error) {
    if (!block_bytes) return ConversationSwap::unavailable;
    bool written = false;
    try {
        conversation_checkpoint_join(nullptr);
        conversation_park_join();
        if (!sync(error)) return ConversationSwap::transfer_failed;
        SavedConversation captured;
        captured.geometry = geometry_key(g);
        captured.layer_lo = ss.layer_lo; captured.layer_hi = ss.layer_hi;
        captured.cvec = active.cvec;
        captured.live.ids = conversation_detail::copy_beating(active.ids);
        captured.live.imgs = conversation_detail::copy_beating(active.images);
        captured.checkpoints = conversation_detail::copy_checkpoints_beating(active.checkpoints);
        bool staged = false;
        if (!checkpoint_save(captured.live, ss, g, error, staged) || staged) {
            if (staged) conversation_checkpoint_join(captured.live.gdn.data());
            return ConversationSwap::transfer_failed;
        }
        std::unique_ptr<uint8_t[]> scratch(new uint8_t[block_bytes]);
        struct RollbackGuard {
            ConversationSwapPlan& plan;
            bool& written;
            bool armed = true;
            ~RollbackGuard() { if (armed && !written) conversation_kv_swap_rollback(plan); }
        } rollback{plan, written};
        bool transfer_failed = false;
        if (!conversation_kv_swap_reserve(plan, scratch.get(), block_bytes, transfer_failed, error))
            return transfer_failed ? ConversationSwap::transfer_failed : ConversationSwap::unavailable;
        size_t shared = 0, actual = captured.bytes();
        if (!product(shared, {incoming.kv.capacity(), sizeof(ConversationKv)}))
            return ConversationSwap::unavailable;
        for (const auto& layer : plan.layers) {
            for (const ConversationBuffer* b : {&layer.image->k, &layer.image->v,
                                                 &layer.image->k_scale, &layer.image->v_scale})
                if (!add(shared, b->bytes())) return ConversationSwap::unavailable;
            if (!add(actual, layer.pooled.bytes())) return ConversationSwap::unavailable;
        }
        // Captured state and the used pooled indices have already been copied;
        // reserve counted scratch, growth and unused pooled capacity separately.
        const size_t held = incoming.bytes();
        if (shared > held || !add(actual, shared) || !ready || !ready(actual, held - shared))
            return ConversationSwap::unavailable;
        if (!sync(error)) return ConversationSwap::transfer_failed;
        if (!conversation_kv_swap_exchange(plan, g, (int64_t) incoming.live.ids.size(),
                                           scratch.get(), block_bytes, written, error))
            return written ? ConversationSwap::transfer_failed : ConversationSwap::unavailable;
        rollback.armed = false;
        if (!conversation_checkpoint_restore(incoming.live, ss, g, error)) return ConversationSwap::transfer_failed;
        conversation_kv_swap_publish(plan, incoming, captured, g);
        outgoing = std::move(captured);
        return ConversationSwap::swapped;
    } catch (const std::bad_alloc&) {
        return written ? ConversationSwap::transfer_failed : ConversationSwap::unavailable;
    }
}

ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& ss,
                                                   const ModelGeometry& g, const QsaState* draft, std::string& error) {
    join_snapshot_transfers(image,true);   // (STRATA_PARK_VRAM_MIB: no wait when the K/V comes from its slot)
    if (!conversation_snapshot_validate(image, ss, g, draft, error)) return ConversationRestore::invalid;
    if (!sync(error)) return ConversationRestore::transfer_failed;
    const int64_t upto = (int64_t) image.live.ids.size();
    const size_t layers = owned_qsa(ss);
    // No change to the admitted layouts or transferred bytes. Opt-in until
    // measured on real hardware: one stage-wide private-stream completion
    // instead of one host wait per K/V layer. The guard covers a late layer
    // error as well as exceptions, before any borrowed image can be freed.
    PrivateStreamGuard guard;
    const bool queued = (layers || draft) && ::strata::platform::env_bool("STRATA_KV_RESTORE_QUEUED", false);
    guard.armed = queued;
    bool host_batch = false;
    if (queued && ::strata::platform::env_bool("STRATA_KV_RESTORE_HOST_BATCH", false) &&
        !conversation_kv_restore_host_batch(image,ss,g,draft,upto,upto,host_batch,error))
        return ConversationRestore::transfer_failed;
    if (!host_batch) {
        for (size_t j = 0; j < layers; ++j)
            if (!conversation_kv_restore(image.kv[j], owned(ss, j), g, upto, true, error, queued))
                return ConversationRestore::transfer_failed;
        if (draft && !conversation_kv_restore(image.kv.back(), *draft, g, upto, false, error, queued))
            return ConversationRestore::transfer_failed;
    }
    if (queued && !sync_private_stream(error)) return ConversationRestore::transfer_failed;
    guard.armed = false;
    if (!conversation_checkpoint_restore(image.live, ss, g, error)) return ConversationRestore::transfer_failed;
    return ConversationRestore::restored;
}

bool conversation_snapshot_sources(SavedConversation& meta, std::vector<SessionKvSource>& sources,
                                   const ConversationView& view, const SessionState& ss, const ModelGeometry& g,
                                   const QsaState& draft, std::string& error) {
    return conversation_snapshot_sources(meta, sources, view, ss, g, &draft, error);
}
bool conversation_session_read_limits(SessionReadLimits& limits, const SessionState& ss, const ModelGeometry& g,
                                      const QsaState& draft, uint64_t max_tokens, uint64_t max_checkpoints,
                                      std::string& error) {
    return conversation_session_read_limits(limits, ss, g, &draft, max_tokens, max_checkpoints, error);
}

// the draft layer's K/V included (the stage that owns the draft head, or no layer split)
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& ss, const ModelGeometry& g,
                                 const QsaState& draft, size_t& bytes, std::string& error) {
    return conversation_snapshot_bytes(view, ss, g, &draft, bytes, error);
}
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& ss, const ModelGeometry& g, const QsaState& draft,
                                         size_t& bytes, std::string& error) {
    return conversation_snapshot_capture_bytes(reuse, view, ss, g, &draft, bytes, error);
}
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view, const SessionState& ss,
                                const ModelGeometry& g, const QsaState& draft, std::string& error,
                                ConversationKvReuse reuse, size_t* reused_bytes) {
    return conversation_snapshot_save(image, view, ss, g, &draft, error, std::move(reuse), reused_bytes);
}
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& ss, const ModelGeometry& g,
                                    const QsaState& draft, std::string& error) {
    // the whole-session form: a layer split's image (stage images) is restored stage by stage, never through here
    if (!image.stage_images.empty()) return fail(error, "a layer split's image restored as a single session");
    return conversation_snapshot_validate(image, ss, g, &draft, error);
}
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& ss,
                                                   const ModelGeometry& g, const QsaState& draft, std::string& error) {
    // This convenience API means a whole session. Stage-by-stage callers
    // deliberately use the nullable pointer overload on their owned carve.
    if (!image.stage_images.empty()) {
        fail(error,"a layer split's image restored as a single session");
        return ConversationRestore::invalid;
    }
    return conversation_snapshot_restore(image, ss, g, &draft, error);
}
ConversationRestore conversation_snapshot_restore_prefix(const SavedConversation& image, int64_t upto,
                                                          SessionState& ss, const ModelGeometry& g,
                                                          const QsaState& draft, std::string& error) {
    return conversation_snapshot_restore_prefix(image, upto, ss, g, &draft, error);
}
ConversationRestore conversation_snapshot_restore_prefix(const SavedConversation& image, int64_t upto,
                                                          SessionState& ss, const ModelGeometry& g,
                                                          const QsaState* draft, std::string& error) {
    // a layer split's image (stage images) is restored stage by stage, never in part
    if (!image.stage_images.empty()) {
        fail(error, "a layer split's image restored as a single session");
        return ConversationRestore::invalid;
    }
    const int64_t captured = (int64_t) image.live.ids.size();
    if (upto < 1 || upto > captured) {
        fail(error, "the borrowed prefix is not inside the parked conversation");
        return ConversationRestore::invalid;
    }
    if (!conversation_snapshot_validate(image, ss, g, draft, error)) return ConversationRestore::invalid;
    join_snapshot_transfers(image,false);
    if (!sync(error)) return ConversationRestore::transfer_failed;
    const size_t layers = owned_qsa(ss);
    PrivateStreamGuard guard;
    const bool queued = (layers || draft) && ::strata::platform::env_bool("STRATA_KV_RESTORE_QUEUED", false);
    guard.armed = queued;
    bool host_batch = false;
    if (queued && ::strata::platform::env_bool("STRATA_KV_RESTORE_HOST_BATCH", false) &&
        !conversation_kv_restore_host_batch(image,ss,g,draft,captured,upto,host_batch,error))
        return ConversationRestore::transfer_failed;
    if (!host_batch) {
        for (size_t j = 0; j < layers; ++j)
            if (!conversation_kv_restore_prefix(image.kv[j], owned(ss, j), g, captured, upto, true, error, queued))
                return ConversationRestore::transfer_failed;
        if (draft && !conversation_kv_restore_prefix(image.kv.back(), *draft, g, captured, upto, false, error, queued))
            return ConversationRestore::transfer_failed;
    }
    if (queued && !sync_private_stream(error)) return ConversationRestore::transfer_failed;
    guard.armed = false;
    return ConversationRestore::restored;
}
