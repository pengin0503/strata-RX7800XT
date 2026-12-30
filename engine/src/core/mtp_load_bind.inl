// Included by mtp.cpp inside namespace strata::core.

namespace {
// Query-before-Synchronize helpers: avoid blocking driver wait when stream/event is already complete.
inline cudaError_t mtp_stream_sync_status(cudaStream_t stream) noexcept {
    const cudaError_t q = cudaStreamQuery(stream);
    if (q == cudaSuccess) return cudaSuccess;
    if (q != cudaErrorNotReady) return q;
    return cudaStreamSynchronize(stream);
}
inline bool mtp_stream_sync(cudaStream_t stream) noexcept {
    return mtp_stream_sync_status(stream) == cudaSuccess;
}
inline bool mtp_event_sync(cudaEvent_t ev) noexcept {
    const cudaError_t q = cudaEventQuery(ev);
    if (q == cudaSuccess) return true;
    if (q != cudaErrorNotReady) return false;
    return cudaEventSynchronize(ev) == cudaSuccess;
}
}  // namespace

// --mtp-q4: each live Q8_0 projection as Q4_0 (ggml's reference quantizer), in one device buffer
bool MtpDrafter::make_q4_dense(const uint8_t* blob, std::string& err) {
#ifdef STRATA_MTP_Q4
    uint64_t total = 0;
    size_t max_cols = 0;
    // Convert live Q8_0 projections only. The dense attention drafter
    // never consumes sparse indexer tensors in historical sidecars.
    for (size_t i = 0; i < kMtpDenseQ8Count; ++i) {
        const auto& t = dense_plan_.slots[i];
        if (t.rows < 0 || t.cols < 0 || (t.cols % 32) != 0) {
            err = "mtp: --mtp-q4 invalid projection shape";
            return false;
        }
        q4_off_[i] = total;
        max_cols = std::max<size_t>(max_cols, (size_t) t.cols);
        const uint64_t out_row = (uint64_t(t.cols) / 32) * 18;
        if (out_row > 0 && uint64_t(t.rows) > (uint64_t(SIZE_MAX) - 255ull) / out_row) {
            err = "mtp: --mtp-q4 projection size overflow";
            return false;
        }
        const uint64_t bytes = uint64_t(t.rows) * out_row;
        const uint64_t aligned = (bytes + 255) & ~255ull;
        if (aligned > uint64_t(SIZE_MAX) - total) {
            err = "mtp: --mtp-q4 total size overflow";
            return false;
        }
        total += aligned;
    }
    if (total == 0) return true;
    if (blob == nullptr) { err = "mtp: --mtp-q4 missing dense source buffer"; return false; }
    std::vector<uint8_t> host((size_t) total);
    std::vector<float> row;
    row.reserve(max_cols);
    for (size_t i = 0; i < kMtpDenseQ8Count; ++i) {
        const auto& t = dense_plan_.slots[i];
        row.resize((size_t) t.cols);
        const uint64_t in_row = (uint64_t) (t.cols / 32) * 34, out_row = (uint64_t) (t.cols / 32) * 18;
        for (int r = 0; r < t.rows; ++r) {
            if (!mtp_to_float(GGML_Q8_0, blob + t.off + (uint64_t) r * in_row, row.data(), t.cols)) {
                err = "mtp: --mtp-q4 cannot read a Q8_0 projection";
                return false;
            }
            mtp_quant_q4_0(row.data(), host.data() + q4_off_[i] + (uint64_t) r * out_row, t.cols);
        }
    }
    if (cudaMalloc((void**) &dense4_, (size_t) total) != cudaSuccess) {
        (void) cudaGetLastError();
        dense4_ = nullptr;
        err = "mtp: the Q4_0 projections do not fit";
        return false;
    }
    if (cudaMemcpyAsync(dense4_, host.data(), (size_t) total, cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
        !mtp_stream_sync(cs_)) {
        (void) cudaGetLastError();
        (void) cudaFree(dense4_);
        dense4_ = nullptr;
        err = "mtp: --mtp-q4 upload failed";
        return false;
    }
    vram_ += total;
    std::fprintf(stderr, "strata mtp: --mtp-q4: %zu projections as Q4_0 (%.1f MiB)\n", kMtpDenseQ8Count, (double) total / 1048576.0);
    return true;
#else
    (void) blob;
    err = "mtp: --mtp-q4 needs a build with native experts (ggml)";
    return false;
#endif
}

// --mtp-q4: the draft head's subset rows as Q4_0 (dequantized from the main head's format)
bool MtpDrafter::make_q4_head(std::string& err, bool packed) {
#ifdef STRATA_MTP_Q4
    const int64_t N = g_->n_embd;
    if (N <= 0 || N % 32 != 0) { err = "mtp: --mtp-q4 cannot read the head's format"; return false; }
    const size_t in_row = head_->row_bytes(), out_row = (size_t) (N / 32) * 18;
    namespace pack = strata::kernels::mtp_q4_packed;
    const int64_t chunk = packed ? pack::gather_rows_per_chunk(n_dvocab_, in_row) : n_dvocab_;
    if (n_dvocab_ <= 0 || chunk <= 0 || in_row == 0 || (size_t) n_dvocab_ > SIZE_MAX / (std::max)(in_row, out_row)) {
        err = "mtp: invalid draft head shape";
        return false;
    }
    // The generic host buffer mirrors the device allocation: one array
    // with enough room for either representation, not both. The packed
    // path instead reuses a small scratch buffer for each native gather.
    std::vector<uint8_t> dst((size_t) n_dvocab_ * (packed ? out_row : (std::max)(in_row, out_row)));
    std::vector<uint8_t> scratch(packed ? (size_t) chunk * in_row : 0);
    auto* src = packed ? scratch.data() : dst.data();
    std::vector<float> row((size_t) N);
    std::vector<uint8_t> q4(packed ? out_row : 0);
    // The distillation format is canonical Q4_0. Optionally repack only
    // after recording or validating the sidecar against the canonical base.
    const bool distill = mtp_distill::capture_path() || mtp_distill::head_path();
    const bool pack_now = packed && !distill;
    for (int64_t first = 0; first < n_dvocab_; first += chunk) {
        const int64_t count = (std::min)(chunk, n_dvocab_ - first);
        // Packed: dhead_ is sized for Q4 only, not the wider source. Reuse it
        // for each native gather, then upload the final packed rows once.
        if (packed)
            strata::kernels::gather_rows(static_cast<const uint8_t*>(head_->weights()), in_row, dvocab_ + first,
                                         count, dhead_, cs_);
        if (count > 0 &&
            (cudaMemcpyAsync(src, dhead_, (size_t) count * in_row, cudaMemcpyDeviceToHost, cs_) != cudaSuccess ||
             !mtp_stream_sync(cs_))) {
            (void) cudaGetLastError();
            err = "mtp: reading the draft head";
            return false;
        }
        // Decode the entire row before overwriting it. Walk backwards when
        // expanding in place (e.g. IQ4_XS), forwards when shrinking (Q6_K).
        for (int64_t i = 0; i < count; ++i) {
            const int64_t r = !packed && out_row > in_row ? count - 1 - i : i;
            auto* target = dst.data() + (size_t) (first + r) * out_row;
            const auto* source = src + (size_t) r * in_row;
            if (!mtp_to_float(head_->type(), source, row.data(), N)) { err = "mtp: --mtp-q4 cannot read the head's format"; return false; }
            mtp_quant_q4_0(row.data(), pack_now ? q4.data() : target, N);
            if (pack_now) pack::pack_row(q4.data(), target);
        }
    }
    dst.resize((size_t) n_dvocab_ * out_row);
    if (distill) {
        const auto h = mtp_distill::header((int) N, (int) n_vocab_, dvocab_host_, dst);
        if (const auto* out = mtp_distill::capture_path()) {
            if (!mtp_distill::capture().open(out, h, dvocab_host_, dst, err)) return false;
            std::fprintf(stderr, "strata mtp: capturing draft input and teacher logits (serial windows only)\n");
        } else {
            size_t modified = 0;
            if (!mtp_distill::load(mtp_distill::head_path(), h, dst, err, &modified)) return false;
            std::fprintf(stderr, "strata mtp: loaded distilled Q4_0 draft head (%zu rows, %zu/%zu scales updated, %s)\n",
                         dvocab_host_.size(), modified, dst.size() / 18, packed ? "packing Wave32" : "canonical Q4_0");
        }
        if (packed) {
            for (size_t off = 0; off < dst.size(); off += out_row) {
                std::memcpy(q4.data(), dst.data() + off, out_row);
                pack::pack_row(q4.data(), dst.data() + off);
            }
        }
    }
    if (!dst.empty() &&
        (cudaMemcpyAsync(dhead_, dst.data(), dst.size(), cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
         !mtp_stream_sync(cs_))) {
        (void) cudaGetLastError();
        err = "mtp: writing the draft head";
        return false;
    }
    dhead_type_ = GGML_Q4_0;
    dhead_q4_packed_ = packed;
    std::fprintf(stderr, "strata mtp: --mtp-q4: draft head over %lld tokens as Q4_0%s (%.1f MiB read per step, was %.1f)\n",
                 (long long) n_dvocab_, packed ? " packed Wave32" : "", (double) dst.size() / 1048576.0,
                 (double) n_dvocab_ * in_row / 1048576.0);
    return true;
#else
    (void) packed;
    err = "mtp: --mtp-q4 needs a build with native experts (ggml)";
    return false;
#endif
}

void MtpDrafter::project_draft_head(int width, int rows, int cols, void* stream) {
#if defined(STRATA_USE_HIP)
    if (dhead_q4_packed_) {
        strata::kernels::mtp_q4_packed::project(dhead_, xq_, head_logits_, rows, cols, stream);
        return;
    }
#endif
    const bool sub = dhead_ != nullptr;
    strata::kernels::native_mmvq(sub ? dhead_type_ : head_->type(), sub ? dhead_ : head_->weights(),
                                 xq_, head_logits_, width, rows, cols, stream);
}

bool MtpDrafter::load(const std::string& rt_dir, const ModelGeometry& g, SessionState& ss, int max_t, std::string& err,
                      int64_t window, const MtpDrafter* shared) {
#if defined(STRATA_GPU_METAL)
    (void) window; (void) shared;
    g_ = &g;
    ss_ = &ss;
    max_t_ = max_t;
    if (!strata::metal_engine::mtp_load(rt_dir, max_t, err)) return false;
    strata::metal_engine::mtp_bind_state(st_);
    return true;
#endif
    if (shared == this || cs_ || dense_ || experts_) {
        err = "mtp: load requires a fresh drafter and a distinct weight owner";
        return false;
    }
    if (cudaGetDevice(&device_) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "mtp: cannot select the drafter device";
        return false;
    }
    g_ = &g;
    ss_ = &ss;
    if (ple_ss_ == nullptr) ple_ss_ = &ss;
    max_t_ = max_t;
    rt_dir_ = rt_dir;
    // (the draft layer's kernels - the resident grouping, the grouped experts, the fused reads - are built for the narrow window)
    if (max_t < 1 || max_t > strata::kernels::kVerifyNarrowT) { err = "mtp: max_t out of range"; return false; }
    // A fresh load invalidates the image even if the allocator returns the
    // same numeric address. No other decode writer changes the expert weights.
    experts_snapshot_.invalidate();
    experts_snapshot_reported_ = false;
    if (shared != nullptr) {
        if (shared->device_ != device_ || shared->g_ != &g || shared->dense_ == nullptr ||
            shared->experts_ == nullptr || shared->rt_dir_ != rt_dir) {
            err = "mtp: incompatible shared weights";
            return false;
        }
        // --batch-mtp creates fresh slots, so borrow the owner's selected
        // projection image and normalization policy as well as the Q8 originals.
        q4_ = shared->q4_;
        q4_head_ = shared->q4_head_;
        hnorm_stream_ = shared->hnorm_stream_;
        dense4_ = shared->dense4_;
        q4_off_ = shared->q4_off_;
        dense_ = shared->dense_;
        experts_ = shared->experts_;
        native_experts_ = shared->native_experts_;
        expert_layout_ = shared->expert_layout_;
        expert_blob_bytes_ = shared->expert_blob_bytes_;
        dense_plan_ = shared->dense_plan_;
        dense_bytes_ = shared->dense_bytes_;
        owns_weights_ = false;
        owns_draft_head_ = false;
    }

#if defined(STRATA_USE_HIP)
    // Lazy single-query device properties cache for cold load() (avoids redundant driver queries).
    bool dev_prop_queried = false, dev_prop_ok = false;
    cudaDeviceProp dev_prop{};
    auto get_dev_prop = [&]() -> const cudaDeviceProp* {
        if (!dev_prop_queried) {
            dev_prop_queried = true;
            dev_prop_ok = cudaGetDeviceProperties(&dev_prop, device_) == cudaSuccess;
            if (!dev_prop_ok) (void) cudaGetLastError();
        }
        return dev_prop_ok ? &dev_prop : nullptr;
    };
#endif

    // Create the drafter's non-blocking stream up front so weight uploads, state zeroing,
    // and arena initialization run asynchronously on cs_ without stalling unrelated streams.
    bool prio = false;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    const bool hi_prio = env_flag_nonzero("STRATA_MTP_PRIORITY", true);
    int prio_lo = 0, prio_hi = 0;
    if (force_on_ && hi_prio && cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi) == cudaSuccess)
        prio = cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, prio_hi) == cudaSuccess;
    (void) cudaGetLastError();
#endif
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    // STRATA_MTP_HIP_PRIO (default on gfx1200/gfx1201, =1 opt-in on gfx1101, =0 off): draft stream at highest priority.
    {
        static strata::core::PerDeviceFlag<> gfx12_dev;
        const int prio_env = env_tristate_int("STRATA_MTP_HIP_PRIO");
        int prio_dev = device_;
        const bool hip_prio = prio_env >= 0
            ? (prio_env != 0)
            : gfx12_dev.get(prio_dev, [&](int d) {
                  if (d == device_) {
                      const cudaDeviceProp* p = get_dev_prop();
                      return p != nullptr && strata::kernels::gfx_arch_is_gfx12(p->gcnArchName);
                  }
                  cudaDeviceProp prop{};
                  return cudaGetDeviceProperties(&prop, d) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(prop.gcnArchName);
              });
        int lo = 0, hi = 0;
        if (hip_prio && hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess)
            prio = hipStreamCreateWithPriority(&cs_, hipStreamNonBlocking, hi) == hipSuccess;
        (void) cudaGetLastError();
    }
#endif
    if (!prio && cudaStreamCreateWithFlags(&cs_, cudaStreamNonBlocking) != cudaSuccess) { err = "mtp: stream"; return false; }
#if !defined(STRATA_USE_HIP)
    if (cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&sh_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&sh_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "mtp: streams";
        return false;
    }
#else
    // HIP keeps the shared expert on cs_; gfx103x creates side_ by default, STRATA_MTP_SIDE_STREAM=1 / =0 forces either.
    {
        const int side_env = env_tristate_int("STRATA_MTP_SIDE_STREAM");
        bool on = false;
        if (side_env >= 0) {
            on = (side_env != 0);
        } else if (const cudaDeviceProp* p = get_dev_prop()) {
            on = std::strncmp(p->gcnArchName, "gfx103", 6) == 0;
        }
        if (on && cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking) != cudaSuccess) {
            err = "mtp: streams";
            return false;
        }
    }
#endif

    // Loader fix (0.1.15+loaderfix.2): the two reads below are the whole "drafter files" cost; reporting
    // them apart from the rest of the stage is what makes the next regression visible.
    const auto t_files = std::chrono::steady_clock::now();
    // The existing expert upload owns two 16 MiB slots. An opt-in dense
    // upload can borrow them first, with the same peak pinned allocation.
    struct PinnedStage {
        uint8_t* ptr = nullptr;
        cudaEvent_t ev[2] = {};
        void release() {
            for (auto& e : ev) if (e) { (void)cudaEventDestroy(e); e = nullptr; }
            if (ptr) { (void)cudaFreeHost(ptr); ptr = nullptr; }
        }
        ~PinnedStage() { release(); }
        bool init() {
            if (ptr) return true;
            if (cudaHostAlloc((void**)&ptr, 2 * mtp_dense_io::kWindowBytes, cudaHostAllocDefault) == cudaSuccess &&
                cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) == cudaSuccess) return true;
            (void)cudaGetLastError();
            release();
            return false;
        }
        bool upload(FILE* f, size_t bytes, uint8_t* base, cudaStream_t stream, std::string& err,
                    const char* label, const mtp_dense_io::DenseRanges* ranges = nullptr) {
            auto wait = [&](int slot) { return mtp_event_sync(ev[slot]); };
            auto push = [&](int slot, uint8_t* src, size_t off, size_t n, bool record) {
                if (n == 0) return !record || cudaEventRecord(ev[slot], stream) == cudaSuccess;
                return cudaMemcpyAsync(base + off, src, n, cudaMemcpyHostToDevice, stream) == cudaSuccess &&
                       (!record || cudaEventRecord(ev[slot], stream) == cudaSuccess);
            };
            auto drain = [&] { return mtp_stream_sync(stream); };
            if (mtp_dense_io::upload_pair(f, bytes, ptr, mtp_dense_io::kWindowBytes,
                                          wait, push, drain, err, label, ranges)) return true;
            (void)cudaGetLastError();
            return false;
        }
    } stage;
    // ---- the index and the dense weights
    if (shared == nullptr) {
        std::ifstream idx(rt_dir + "/dense.txt");
        if (!idx) { err = "mtp: cannot open " + rt_dir + "/dense.txt (run tools/mtp_rt.py)"; return false; }
        std::vector<Tensor> tensors;
        tensors.reserve(32);
        if (!mtp_dense_io::read_dense_index(idx, tensors, err)) return false;
        // Size/validate and read the same opened file, even if its directory entry is replaced.
        FileCloser dense_file{std::fopen((rt_dir + "/dense.bin").c_str(), "rb")};
        uint64_t dense_bytes = 0;
        if (!dense_file.f || !opened_file_size(dense_file.f, dense_bytes)) {
            err = "mtp: cannot read dense.bin";
            return false;
        }
        const MtpDenseGeometry shape{g.n_embd, g.n_head, g.n_head_kv, g.head_dim, g.hc, g.hc_lr, g.n_ff, g.n_expert};
        if (!mtp_dense_io::validate(tensors, dense_bytes, err) ||
            !resolve_mtp_dense(tensors, shape, dense_plan_, err)) return false;
        const uint64_t file_bytes = dense_bytes;
        mtp_dense_io::DenseRanges ranges;
        const mtp_dense_io::DenseRanges* live = nullptr;
        bool pipeline = false;
#if defined(__linux__) && defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        pipeline = !q4_ && env_flag_1("STRATA_MTP_DENSE_PIPELINE");
        if (env_flag_1("STRATA_MTP_DENSE_LIVE")) {
            if (!ranges.compact(dense_plan_, file_bytes)) {
                err = "mtp: invalid live dense ranges"; return false;
            }
            live = &ranges;
            dense_bytes = ranges.bytes;
        }
#endif
        if (dense_bytes == 0 || dense_bytes > SIZE_MAX) {
            err = "mtp: invalid dense weights size";
            return false;
        }
        dense_bytes_ = dense_bytes;
        const cudaError_t alloc = cudaMalloc((void**) &dense_, (size_t) dense_bytes);
        if (alloc != cudaSuccess) {
            size_t free_bytes = 0, total_bytes = 0;
            const cudaError_t info = cudaMemGetInfo(&free_bytes, &total_bytes);
            err = "mtp: dense weights allocation failed (" + std::string(cudaGetErrorString(alloc)) +
                  "), requested " + std::to_string(dense_bytes >> 20) + " MiB, GPU free " +
                  (info == cudaSuccess ? std::to_string(free_bytes >> 20) + " MiB" : "unknown");
            return false;
        }
        const bool bounded_dense = !q4_ && env_flag_1("STRATA_MTP_DENSE_STREAM");
        const bool paired = pipeline && stage.init();
        // The Q4 projection converter still consumes all nine live Q8
        // matrices. Keep their full (possibly rebased) image in that case.
        std::unique_ptr<uint8_t[]> blob(bounded_dense || pipeline ? nullptr : new (std::nothrow) uint8_t[(size_t) dense_bytes]);
        if (!bounded_dense && !pipeline && !blob) {
            (void) cudaFree(dense_);
            dense_ = nullptr;
            dense_bytes_ = 0;
            err = "mtp: dense staging allocation failed";
            return false;
        }
#if !defined(_WIN32)
        uint64_t hint = bounded_dense || pipeline ? std::min<uint64_t>(dense_bytes, mtp_dense_io::kWindowBytes)
                                                 : dense_bytes;
        if (live) {
            for (size_t i = 0; i < live->count && hint; ++i) {
                const auto& s = live->spans[i];
                const size_t n = std::min<uint64_t>(s.bytes, hint);
                strata::platform::advise_willneed(fileno(dense_file.f), s.source, n);
                hint -= n;
            }
        } else {
            strata::platform::advise_willneed(fileno(dense_file.f), 0, hint);
        }
#endif
        if (paired) {
            if (!stage.upload(dense_file.f, (size_t)dense_bytes, dense_, cs_, err, "dense.bin", live)) {
                (void) cudaFree(dense_);
                dense_ = nullptr;
                dense_bytes_ = 0;
                return false;
            }
        } else {
            // Synchronous completion before reusing or releasing pageable storage.
            auto upload = [&](const void* src, size_t off, size_t n) {
                if (n == 0) return true;
                if (cudaMemcpyAsync(dense_ + off, src, n, cudaMemcpyHostToDevice, cs_) == cudaSuccess &&
                    mtp_stream_sync(cs_)) return true;
                (void) cudaGetLastError();
                return false;
            };
            if (!mtp_dense_io::read_chunks(dense_file.f, (size_t) dense_bytes, blob.get(), upload, err,
                                           mtp_dense_io::kWindowBytes, live)) {
                (void) cudaFree(dense_);
                dense_ = nullptr;
                dense_bytes_ = 0;
                return false;
            }
        }
        if (pipeline || live)
            std::fprintf(stderr, "strata mtp: dense upload paired=%d live=%d file=%llu resident=%llu spans=%zu\n",
                         int(paired), int(live != nullptr), (unsigned long long)file_bytes,
                         (unsigned long long)dense_bytes, live ? live->count : size_t{1});
        vram_ += dense_bytes;
        if (q4_ && !make_q4_dense(blob.get(), err)) return false;
    }
    // ---- the 512 routed experts, one blob each (legacy S2 Q2_0 unless rt_dir/experts.txt declares native GGUF)
    if (shared == nullptr) {
        native_experts_ = false;
        expert_layout_ = strata::kernels::NativeExpertLayout{};
        expert_blob_bytes_ = strata::kernels::cpu::BLOB;
        if (std::ifstream em(rt_dir + "/experts.txt"); em) {
            mtp_dense_io::ExpertIndex index;
            if (!mtp_dense_io::read_expert_index(em, index, err)) return false;
            const auto& [fmt, gu_type, d_type, f_ne, f_embd, f_ff, f_blob] = index;
            if (fmt == "native") {
                if ((f_ne > 0 && f_ne != g.n_expert) || (f_embd > 0 && f_embd != g.n_embd) || (f_ff > 0 && f_ff != g.n_ff)) {
                    err = "mtp: experts.txt geometry does not match the model";
                    return false;
                }
                if (!strata::kernels::native_expert_supported(gu_type, d_type, g.n_embd, g.n_ff)) {
                    err = "mtp: unsupported native expert format (gu_type=" + std::to_string(gu_type) +
                          ", d_type=" + std::to_string(d_type) + ")";
                    return false;
                }
                expert_layout_ = strata::kernels::native_expert_layout(gu_type, d_type, g.n_embd, g.n_ff);
                if (f_blob > 0 && f_blob != expert_layout_.bytes) {
                    err = "mtp: experts.txt blob_bytes (" + std::to_string(f_blob) + ") does not match layout (" +
                          std::to_string(expert_layout_.bytes) + ")";
                    return false;
                }
                native_experts_ = true;
                expert_blob_bytes_ = expert_layout_.bytes;
            }
        }
        if (g.n_expert <= 0 || !expert_blob_bytes_ || uint64_t(g.n_expert) > SIZE_MAX / expert_blob_bytes_) {
            err = "mtp: invalid expert upload size"; return false;
        }
        const uint64_t bytes = (uint64_t) g.n_expert * expert_blob_bytes_;
        FileCloser closer{std::fopen((rt_dir + "/experts.bin").c_str(), "rb")};
        FILE* f = closer.f;
        uint64_t actual_bytes = 0;
        if (!f || !opened_file_size(f, actual_bytes)) { err = "mtp: cannot open experts.bin"; return false; }
        if (actual_bytes != bytes) {
            err = "mtp: experts.bin size mismatch (got " + std::to_string(actual_bytes) + " B, expected " +
                  std::to_string(bytes) + " B" + (native_experts_ ? "" : "; missing experts.txt?") + ")";
            return false;
        }
        if (cudaMalloc((void**) &experts_, bytes) != cudaSuccess) { err = "mtp: the 512 experts do not fit in VRAM"; return false; }
#if !defined(_WIN32)
#if defined(POSIX_FADV_SEQUENTIAL)
        (void) posix_fadvise(fileno(f), 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
        strata::platform::advise_willneed(fileno(f), 0, bytes);
#endif
        if (stage.init()) {
            if (!stage.upload(f, (size_t)bytes, experts_, cs_, err, "experts.bin")) {
                (void) cudaFree(experts_);
                experts_ = nullptr;
                return false;
            }
            stage.release();  // free the pin budget before the draft KV window
        } else {
            const size_t cap = std::min<size_t>(bytes, 2 * mtp_dense_io::kWindowBytes);
            std::unique_ptr<uint8_t[]> chunk(new (std::nothrow) uint8_t[cap]);
            if (!chunk) {
                (void) cudaFree(experts_);
                experts_ = nullptr;
                err = "mtp: experts staging allocation failed";
                return false;
            }
            mtp_dense_io::Reader reader(f, nullptr);
            for (size_t off = 0; off < bytes;) {
                const size_t n = (std::min)(cap, size_t(bytes - off));
                if (!reader.read(chunk.get(), n)) {
                    (void) cudaFree(experts_);
                    experts_ = nullptr;
                    err = "mtp: experts.bin is truncated";
                    return false;
                }
                if (n > 0 &&
                    (cudaMemcpyAsync(experts_ + off, chunk.get(), n, cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
                     !mtp_stream_sync(cs_))) {
                    (void) cudaGetLastError();
                    (void) cudaFree(experts_);
                    experts_ = nullptr;
                    err = "mtp: experts.bin upload failed";
                    return false;
                }
                off += n;
            }
        }
        vram_ += bytes;
    }
    // STRATA_MTP_Q8_SM60=1: opt-in dynamic env toggle preserved for compatibility.
    if (shared == nullptr && dense4_ == nullptr && mtp_q8_sm60()) {
        int packed = 0;
        uint64_t packed_bytes = 0;
        for (size_t i = 0; i < kMtpDenseQ8Count; ++i) {
            const auto& t = dense_plan_.slots[i];
            if (strata::kernels::native_q8_0_sm60_pack_quiet(dense_ + t.off, t.cols, t.rows,
                                                           ("MTP " + std::string(kMtpDenseNames[i])).c_str())) {
                ++packed;
                packed_bytes += t.bytes;
            }
        }
        vram_ += packed_bytes;
        if (packed > 0)
            std::fprintf(stderr, "strata mtp: %d of %zu projections on the Q8_0 packed GEMV (STRATA_MTP_Q8_SM60=1, %.1f "
                                 "MiB more VRAM)\n", packed, kMtpDenseQ8Count,
                         (double) packed_bytes / 1048576.0);
    }

    // ---- the layer's own K/V (dense attention: no indexer state is read)
    const strata::kernels::QsaShapes s = shapes_of(g);
    const int64_t max_cells = ss.qsa_states[ss.qsa_primary()].max_cells;
    // KV streaming: the drafter only reads its last `window` cells, so with streaming on its K/V is a ring of the
    // window (plus the cells a round writes ahead of its queries) over a host copy, refilled on a resume. The host copy
    // is pinned after the expert arena has pinned what it could: if it does not fit, the K/V stays whole in VRAM.
    // A7 (#10588): window disabled / >= max_cells keeps the drafter fully resident (-1), never 0 (= main-layer
    // paged KV streaming mode 1, which the drafter never resolves and would attend blind over unmapped pages).
    int64_t ring = (window > 0 && window < max_cells) ? window + 4 * (int64_t) max_t + 64 : -1;
    // K8V4 never applies to the drafter: its own attention paths (below, and verify.cpp) handle whole formats
    // only, whatever ring shape it takes (0, a window, or the -1 fully-resident fallback).
    uint64_t sb = 0;
    {
        struct KvFmtGuard {
            bool hybrid = qsa_kv_hybrid();
            bool int8 = qsa_kv_int8();
            bool q4 = qsa_kv_q4();
            ~KvFmtGuard() {
                qsa_set_kv_int8(int8);
                qsa_set_kv_hybrid(hybrid);
                qsa_set_kv_q4(q4);
            }
        } kv_guard;
        qsa_set_kv_hybrid(false);
        if (env_flag_1("STRATA_DRAFT_KV_FP16")) {
            qsa_set_kv_int8(false);  // Phase H opt-in: preserve 16-bit draft KV for higher acceptance (ΔKLD=0)
            qsa_set_kv_q4(false);
        } else if (kv_guard.hybrid) {
            qsa_set_kv_int8(true);   // the drafter under --kv k8v4: plain INT8
        }
        sb = mtp_kv_state_bytes(g, max_cells, ring);
        if (sb == 0 || sb > SIZE_MAX) { err = "mtp: invalid K/V state size"; return false; }
        if (cudaMalloc(&state_arena_, sb) != cudaSuccess) { err = "mtp: the K/V state does not fit"; return false; }
        if (mtp_kv_state_init(g, max_cells, state_arena_, st_, ss.qsa_states[ss.qsa_primary()], ring) == 0) {
            if (st_.kv_mode == 0) {
                (void) cudaFree(state_arena_);
                state_arena_ = nullptr;
                err = "mtp: state init failed";
                return false;
            }
            std::fprintf(stderr, "strata mtp: no pinned RAM left for the draft layer's K/V copy; keeping it in VRAM\n");
            cudaGetLastError();
            cudaFree(state_arena_);
            state_arena_ = nullptr;
            st_ = QsaState{};
            ring = -1;   // fully resident
            sb = mtp_kv_state_bytes(g, max_cells, ring);
            if (sb == 0 || sb > SIZE_MAX) { err = "mtp: invalid K/V state size"; return false; }
            if (cudaMalloc(&state_arena_, sb) != cudaSuccess) { err = "mtp: the K/V state does not fit"; return false; }
            if (mtp_kv_state_init(g, max_cells, state_arena_, st_, ss.qsa_states[ss.qsa_primary()], ring) == 0) {
                (void) cudaFree(state_arena_);
                state_arena_ = nullptr;
                err = "mtp: state init failed";
                return false;
            }
        }
    }
    qsa_state_zero(st_, g, cs_);
    vram_ += sb;

    // ---- buffers
    window_ = (window > 0 && window < max_cells) ? window : 0;
    if (floor_on_ && !mapped(64, (void**) &h_floor_, (void**) &m_floor_)) { err = "mtp: the window floor does not fit"; return false; }
    cap_ = (((window_ > 0 ? window_ : max_cells) + 63) / 64) * 64;
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);
    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
#if defined(STRATA_USE_HIP)
    if (const char* flag = std::getenv("STRATA_MTP_DIRECT_ROWS"); flag && flag[0] == '1') {
        const cudaDeviceProp* prop = (N == 2048 && HC == 4) ? get_dev_prop() : nullptr;
        direct_rows_ = prop != nullptr &&
            MtpRowFlow::eligible(flag, prop->gcnArchName, prop->warpSize, native_experts_, shared != nullptr,
                                 force_on_, mtp_catchup_all());
    }
#endif
#if defined(STRATA_USE_HIP) && defined(__linux__) && !defined(STRATA_HIP_GFX906)
    const auto packet = mtp_front_trial(std::getenv("STRATA_MTP_PREFILL_PACKET"));
    if (packet != MtpFrontTrial::None && N == 2048 && HC == 4 && NH == 16 && NKV == 2 &&
        T >= 2 && T <= 8 && max_cells <= INT32_MAX - 16 && g.n_layers == 40 &&
        native_experts_ && !shared && !force_on_ && !env_flag_1("STRATA_MTP_PROFILE")) {
        if (const cudaDeviceProp* p = get_dev_prop();
            p != nullptr && p->warpSize == 32 && strata::kernels::gfx_arch_is(p->gcnArchName, "gfx1101")) {
            prefill_packet_mode_ = packet;
            prefill_packet_probe_ = env_flag_1("STRATA_AB_DECODE_PROBE");
        }
    }
    if (direct_rows_ && T >= 2 && T <= 8 && NH >= 1 && NH <= 64 &&
        max_cells <= INT32_MAX - 16 && !force_on_) {
        serial_meta_mode_ = mtp_front_trial(std::getenv("STRATA_MTP_SERIAL_META"));
        const char* copies = std::getenv("STRATA_MTP_MULTI_COPY");
        // copy_nodes is calibrated against one combined copy per legacy
        // graph. No measurement receipt for the separate-copy diagnostic.
        serial_meta_probe_ = serial_meta_mode_ != MtpFrontTrial::None && env_flag_1("STRATA_AB_DECODE_PROBE") &&
                            !(copies && copies[0] == '0');
    }
    if (N == 2048 && HC == 4 && !direct_rows_ &&
        mtp_front_trial(std::getenv("STRATA_MTP_RETAIN_SERIAL_TAIL")) == MtpFrontTrial::Candidate) {
        if (const cudaDeviceProp* prop = get_dev_prop()) {
            retain_serial_tail_ = MtpRowFlow::eligible("1", prop->gcnArchName, prop->warpSize,
                native_experts_, shared != nullptr, force_on_, mtp_catchup_all());
        }
    }
#endif
    const uint64_t R2 = 2 * T;   // step/pos rows: T catch-up rows + up to T-2 chain steps
    bool ok = mapped(T * 4 + 64, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(R2 * 4 * 4 + 64, (void**) &h_step_, (void**) &m_step_) &&
              mapped(R2 * NH * 4 + 64, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped(64, (void**) &h_row_, (void**) &m_row_) &&
              mapped(T * 4 + 64, (void**) &h_out_, (void**) &m_out_) &&
              mapped(T * 4 + 64, (void**) &h_prob_, (void**) &m_prob_) &&
              (!force_on_ || mapped(64, (void**) &h_force_, (void**) &m_force_));
    if (!ok) { err = "mtp: mapped staging failed"; return false; }
    if (h_force_ != nullptr) for (int j = 0; j < 16; ++j) h_force_[j] = -1;
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(R2 * 4); pos_ = b.take<int32_t>(R2 * NH); row_ = b.take<int32_t>(4);
        ident_ = b.take<int32_t>(T * (uint64_t) cap_);
        Rin_ = b.take<float>(T * HC * N); R_ = b.take<float>(T * HC * N);
        emb_ = b.take<float>(T * N); en_ = b.take<float>(T * N); e2_ = b.take<float>(T * N);
        hn_ = b.take<float>(T * HC * N); h2_ = b.take<float>(T * HC * N);
        mixed_ = b.take<float>(T * N); inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); bo_ = b.take<float>(T * N);
        xn_ = b.take<float>(T * HC * N);
        xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes((int) (NH * HD), 8));
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>((uint64_t) attn_scratch_floats_);   // the full layer runs one row at a time
        logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); y_ = b.take<float>(T * N);
        sample_ = b.take<float>(T * N);
        {
            const strata::kernels::GrShapes gsh{g.n_embd, g.hc, g.hc_lr};
            uint8_t* gr_mem = b.take<uint8_t>(strata::kernels::gr_workspace_bytes(gsh));
            if (gr_mem != nullptr) strata::kernels::gr_workspace_init(gsh, gr_mem, own_gr_);
        }
        hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        grp_ptr_ = b.take<unsigned long long>(T * K); grp_start_ = b.take<int32_t>(T * K + 1);
        grp_counts_ = b.take<int32_t>(4);
        hit_xq_ = b.take<uint8_t>(native_experts_ ? (uint64_t) strata::kernels::native_q8_1_bytes((int) N, (int) T)
                                                  : T * (N / 32) * 34);
        hit_xs_ = native_experts_ ? nullptr : b.take<float>(T * (N / 32));
        hit_scratch_ = b.take<uint8_t>(
            native_experts_ ? (uint64_t) strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff)
                            : strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff));
        sh_scratch_ = (float*) b.take<uint8_t>(strata::kernels::shared_expert_scratch_bytes(g.n_ff));
        x_bf16_ = b.take<uint16_t>(N);
        out_ids_ = b.take<int32_t>(T + 4);
        probs_ = b.take<float>(T + 4);
        arg_scratch_ = b.take<uint8_t>(std::max(strata::kernels::argmax_rows_scratch_bytes((int) T),
                                                strata::kernels::draft_head2_scratch_bytes((int) T)));
        top_scratch_ = b.take<uint8_t>(strata::kernels::row_top_prob_scratch_bytes((int) T));
        dummy_inj_ = b.take<float>(HC);
    };
    Bump count;
    carve(count);
    if (count.overflow || count.used == 0 || count.used > SIZE_MAX) { err = "mtp: invalid drafter buffer size"; return false; }
    if (cudaMalloc(&arena_, count.used) != cudaSuccess) { (void) cudaGetLastError(); err = "mtp: buffers do not fit"; return false; }
    if (count.used > 0 && cudaMemsetAsync(arena_, 0, count.used, cs_) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFree(arena_);
        arena_ = nullptr;
        err = "mtp: cannot initialize drafter buffers";
        return false;
    }
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    if (real.overflow) {
        (void) mtp_stream_sync(cs_);
        (void) cudaFree(arena_);
        arena_ = nullptr;
        err = "mtp: drafter buffer layout overflow";
        return false;
    }
    vram_ += count.used;
    if (T > 0 && cap_ > 0) {
        if ((uint64_t) cap_ > (uint64_t(SIZE_MAX) / sizeof(int32_t)) / T) {
            err = "mtp: ident buffer size overflow";
            return false;
        }
        std::vector<int32_t> id((size_t) (T * (uint64_t) cap_));
        for (int64_t i = 0; i < cap_; ++i) id[(size_t) i] = (int32_t) i;
        const size_t row_bytes = (size_t) cap_ * sizeof(int32_t);
        for (uint64_t t = 1; t < T; ++t)
            std::memcpy(id.data() + (size_t) (t * (uint64_t) cap_), id.data(), row_bytes);
        if (!id.empty() &&
            (cudaMemcpyAsync(ident_, id.data(), id.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
             !mtp_stream_sync(cs_))) {
            (void) cudaGetLastError();
            err = "mtp: ident buffer upload failed";
            return false;
        }
    }
    const double files_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_files).count();
    if (shared != nullptr) {
        std::fprintf(stderr, "strata mtp: shared draft weights, %.0f MiB of private state and buffers\n",
                     (double) vram_ / 1048576.0);
    } else {
        const double exp_bytes_d = (double) g.n_expert * (double) expert_blob_bytes_;
        const std::string fmt_desc = native_experts_
            ? std::string("native ") + mtp_ggml_type_name(expert_layout_.gu_type) + "/" + mtp_ggml_type_name(expert_layout_.d_type)
            : std::string("Q2_0 S2");
        std::fprintf(stderr, "strata mtp: draft layer loaded (%s), %.0f MiB of VRAM (experts %.0f, dense %.0f), files read in %.2f s (%.0f MiB/s)\n",
                     fmt_desc.c_str(), (double) vram_ / 1048576.0, exp_bytes_d / 1048576.0,
                     (double) dense_bytes_ / 1048576.0, files_s,
                     files_s > 0 ? (exp_bytes_d + (double) dense_bytes_) / 1048576.0 / files_s : 0.0);
    }
    return true;
}

namespace {
bool full_head_env() { return env_flag_1("STRATA_MTP_FULL_HEAD"); }
#if defined(STRATA_USE_HIP) && defined(STRATA_MTP_Q4)
bool mtp_q4_packed_eligible(int device, int64_t n_embd, int64_t n_ids, int64_t row_bytes, bool single_dev) {
    const char* flag = std::getenv("STRATA_MTP_Q4_PACKED");
    if (flag == nullptr || *flag == '\0') return false;
    if (single_dev) {
        if (std::strcmp(flag, "1") != 0) return false;
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev != 1) { (void) cudaGetLastError(); return false; }
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return strata::kernels::mtp_q4_packed::eligible(flag, prop.gcnArchName, prop.warpSize, n_embd, n_ids, row_bytes);
}
#endif
}  // namespace

bool MtpDrafter::top2_env() { return env_flag_1("STRATA_MTP_TOP2"); }

// STRATA_MTP_TOP2=1 (a diagnostic for tree drafts): draft j's runner-up under the draft layer, from the head logits
// the step just wrote (row 0), on the host.  Slow; only for measuring what a second branch would have caught.
void MtpDrafter::record_top2(int j) {
    const int64_t nv = dhead_ != nullptr ? n_dvocab_ : n_vocab_;
    if ((int) top2_.size() < max_t_) top2_.assign((size_t) max_t_, -1);
    if (j < 0 || j >= max_t_) return;
    if (nv <= 0 || head_logits_ == nullptr || (uint64_t) nv > SIZE_MAX / sizeof(float)) {
        top2_[(size_t) j] = -1;
        return;
    }
    if ((int64_t) lg_host_.size() < nv) lg_host_.resize((size_t) nv);
    if (cudaMemcpyAsync(lg_host_.data(), head_logits_, (size_t) nv * sizeof(float), cudaMemcpyDeviceToHost, cs_) != cudaSuccess ||
        !mtp_stream_sync(cs_)) {
        (void) cudaGetLastError();
        top2_[(size_t) j] = -1;
        return;
    }
    int64_t b1 = -1, b2 = -1;
    for (int64_t i = 0; i < nv; ++i) {
        const float v = lg_host_[(size_t) i];
        if (std::isnan(v)) continue;
        if (b1 < 0 || v > lg_host_[(size_t) b1]) { b2 = b1; b1 = i; }
        else if (b2 < 0 || v > lg_host_[(size_t) b2]) b2 = i;
    }
    top2_[(size_t) j] = b2 < 0 ? -1 : dhead_ != nullptr ? mtp_host_token(host_vocab(), b2) : (int32_t) b2;
}

// ---- the prompt room (see the header): the 512 experts leave the device while a prompt is read, and come back
uint64_t MtpDrafter::experts_bytes() const {
    if (!owns_weights_ || g_ == nullptr || experts_ == nullptr) return 0;   // a shared drafter's experts are the owner's
    if (g_->n_expert <= 0 || expert_blob_bytes_ == 0 ||
        (uint64_t) g_->n_expert > UINT64_MAX / expert_blob_bytes_) return 0;
    return (uint64_t) g_->n_expert * expert_blob_bytes_;
}

bool MtpDrafter::experts_lend(std::string& err) {
    const uint64_t bytes = experts_bytes();
    if (bytes == 0) { err = "mtp: the 512 experts are not this drafter's to lend"; return false; }
    if (experts_lent_) return true;
    const OnDevice on_device(device_);
    if (!idle(err)) return false;
    if (chain_live_) { err = "mtp: a chain is in flight"; return false; }
    if (experts_host_ == nullptr) {
        if (bytes > SIZE_MAX) {
            err = "mtp: expert snapshot size overflow";
            return false;
        }
        // taken once and kept: the room opens and closes around every long prompt, and a second read of experts.bin
        // (675 MiB) per prompt is what this avoids
        if (cudaMallocHost(&experts_host_, (size_t) bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "mtp: the 512 experts have no room in pinned host memory (they stay the decode's)";
            return false;
        }
        experts_host_bytes_ = bytes;
    }
    if (experts_host_bytes_ != bytes) {
        err = "mtp: the prompt room's pinned snapshot has the wrong expert size";
        return false;
    }
    bool reuse = false;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    reuse = env_flag_1("STRATA_MTP_ROOM_REUSE_SNAPSHOT");
#endif
    // The room overwrites the device allocation while borrowed; only the
    // initial upload and a successful reclaim write the immutable bank back.
    // Keep the existing idle/chain checks even when no fresh DMA is needed.
    const auto snapshot = experts_snapshot_.ensure(reuse, experts_, bytes, [&] {
        if (cudaMemcpyAsync(experts_host_, experts_, (size_t) bytes, cudaMemcpyDeviceToHost, cs_) == cudaSuccess &&
            mtp_stream_sync(cs_)) return true;
        (void) cudaGetLastError();
        return false;
    });
    if (snapshot == MtpExpertSnapshot::Failed) {
        err = "mtp: copying the 512 experts to host memory failed (they stay the decode's)";
        return false;
    }
    if (snapshot == MtpExpertSnapshot::Reused && !experts_snapshot_reported_) {
        std::fprintf(stderr, "strata mtp: reused prompt room expert snapshot bytes=%llu\n",
                     (unsigned long long) bytes);
        experts_snapshot_reported_ = true;
    }
    experts_lent_ = true;
    return true;
}

bool MtpDrafter::experts_reclaim(std::string& err) {
    if (!experts_lent_) return true;
    const OnDevice on_device(device_);
    if (!idle(err)) return false;
    // IN PLACE: the address is the one the round and step graphs were captured with, so there is nothing to drop
    if (experts_host_bytes_ > 0 &&
        (cudaMemcpyAsync(experts_, experts_host_, (size_t) experts_host_bytes_, cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
         !mtp_stream_sync(cs_))) {
        (void) cudaGetLastError();
        err = "mtp: copying the 512 experts back failed";
        return false;
    }
    experts_lent_ = false;
    return true;
}

uint64_t MtpDrafter::bind_bytes(uint64_t head_row_bytes, int64_t n_vocab) const {
    // Keep full headroom until bind validates the actual subset and owner.
    uint64_t bytes = head_logits_ ? 0 : mtp_logits_bytes(max_t_, n_vocab, 0, false);
    uint64_t vsize = 0;
    if (dhead_ == nullptr && owns_draft_head_ && !full_head_env() &&
        file_size_bytes(vocab_file(), vsize) && vsize >= 4 && vsize % 4 == 0) {
        const int64_t n_ids = (int64_t) (vsize / 4);
        if (n_ids > 0 && (n_vocab <= 0 || n_ids <= n_vocab)) {
            int64_t row_cap = strata::core::mtp_draft_head_row_cap((int64_t) head_row_bytes,
                                                                    g_ ? g_->n_embd : 0, q4_head_);
#if defined(STRATA_USE_HIP) && defined(STRATA_MTP_Q4)
            if (q4_head_ && g_ != nullptr && device_ >= 0 &&
                mtp_q4_packed_eligible(device_, g_->n_embd, n_ids, (int64_t) head_row_bytes, true)) {
                row_cap = strata::kernels::mtp_q4_packed::row_bytes;
            }
#endif
            if (row_cap > 0 && (uint64_t) n_ids <= (UINT64_MAX - vsize) / (uint64_t) row_cap) {
                const uint64_t add = (uint64_t) n_ids * (uint64_t) row_cap + vsize;
                bytes = add > UINT64_MAX - bytes ? UINT64_MAX : bytes + add;
            }
        }
    }
    // coupled draft sampling (STRATA_SPEC_COUPLED=1 only): an upper bound - the id -> subset map, the penalty ring,
    // the split scratch (64 lists of 64 entries at most) and the parameters
    if (coupled_draft_env() && cparams_ == nullptr && n_vocab > 0)
        bytes += (uint64_t) n_vocab * 4 + (uint64_t) (kCoupledHistCap + max_t_) * 4 + 64ull * 64ull * 8ull + 4096;
    return bytes;
}

bool MtpDrafter::draft_head_view(const NativeHead* head, const std::string& vocab_path, DraftHeadView& out) const {
    if (head == nullptr || head != head_ || dhead_ == nullptr || dvocab_ == nullptr || !owns_draft_head_ || !dhead_plain_) return false;
    if (dhead_type_ != head->type() || vocab_path != vocab_file()) return false;
    if (head->device() >= 0 && head->device() != device_) return false;
    if (dvocab_host_.size() != (size_t) n_dvocab_) return false;
    out.rows = dhead_;
    out.vocab_dev = dvocab_;
    out.vocab_host = &dvocab_host_;
    out.n = n_dvocab_;
    out.type = dhead_type_;
    return true;
}

bool MtpDrafter::setup_coupled(std::string& err, const MtpDrafter* shared) {
    const int64_t nv = dhead_ != nullptr ? n_dvocab_ : n_vocab_;
    const size_t scratch = strata::kernels::coupled_draft_scratch_bytes((int) nv);
    if (scratch == 0) {
        std::fprintf(stderr, "strata mtp: STRATA_SPEC_COUPLED: %lld draft logits are too wide for the coupled sampler; "
                             "argmax drafts\n", (long long) nv);
        return true;
    }
    if (max_t_ < 0 || (size_t) (kCoupledHistCap + max_t_) > SIZE_MAX / sizeof(int32_t)) {
        err = "mtp: coupled draft ring size overflow";
        return false;
    }
    const size_t ring = (size_t) (kCoupledHistCap + max_t_) * sizeof(int32_t);
    auto rollback_coupled = [&]() {
        if (cs_ && cring_) (void) mtp_stream_sync(cs_);
        (void) cudaGetLastError();
        if (dinv_ && !borrowed_inverse_) (void) cudaFree(dinv_);
        dinv_ = nullptr;
        borrowed_inverse_ = false;
        if (h_q_) strata::core::host_free_guarded(h_q_);
        h_q_ = nullptr; m_q_ = nullptr;
        if (h_chist_) strata::core::host_free_guarded(h_chist_);
        h_chist_ = nullptr; m_chist_ = nullptr;
        if (h_cparams_) strata::core::host_free_guarded(h_cparams_);
        h_cparams_ = nullptr; m_cparams_ = nullptr;
        if (cscratch_) (void) cudaFree(cscratch_);
        cscratch_ = nullptr;
        if (cring_) (void) cudaFree(cring_);
        cring_ = nullptr;
        if (cparams_) (void) cudaFree(cparams_);
        cparams_ = nullptr;
    };
    if (cudaMalloc((void**) &cparams_, sizeof(strata::kernels::SamplerParams)) != cudaSuccess ||
        cudaMalloc((void**) &cring_, ring) != cudaSuccess || cudaMalloc(&cscratch_, scratch) != cudaSuccess ||
        !mapped(sizeof(strata::kernels::SamplerParams), (void**) &h_cparams_, (void**) &m_cparams_) ||
        !mapped((size_t) kCoupledHistCap * sizeof(int32_t), (void**) &h_chist_, (void**) &m_chist_)) {
        rollback_coupled();
        err = "mtp: the coupled draft sampler's buffers do not fit";
        return false;
    }
    if (spec_prob_env()) {
        if ((size_t) max_t_ > SIZE_MAX / ((size_t) kSpecQStride * sizeof(int32_t)) ||
            !mapped((size_t) max_t_ * (size_t) kSpecQStride * sizeof(int32_t), (void**) &h_q_, (void**) &m_q_)) {
            rollback_coupled();
            err = "mtp: the draft distributions' buffer do not fit";
            return false;
        }
    }
    if (ring > 0 && cudaMemsetAsync(cring_, 0xff, ring, cs_) != cudaSuccess) {   // -1: no token
        rollback_coupled();
        err = "mtp: cannot initialize the coupled draft history";
        return false;
    }
    std::fill(h_chist_, h_chist_ + kCoupledHistCap, -1);
    // Only the immutable inverse may be borrowed. Ring, history, logits,
    // scratch and parameters are still private to each slot. The owner
    // synchronized its upload before setting coupled_ok_.
    if (dhead_ && shared && shared->coupled_ok_ && shared->dinv_) {
        dinv_ = shared->dinv_;
        borrowed_inverse_ = true;
    }
    if (dhead_ && !borrowed_inverse_) {
        const auto inv = mtp_inverse_vocab(host_vocab(), n_vocab_);
        if (inv.empty() || int64_t(host_vocab().size()) != n_dvocab_ ||
            inv.size() > SIZE_MAX / sizeof(int32_t)) {
            rollback_coupled();
            err = "mtp: invalid coupled draft vocabulary";
            return false;
        }
        const size_t inv_bytes = inv.size() * sizeof(int32_t);
        if (cudaMalloc((void**) &dinv_, inv_bytes) != cudaSuccess) {
            rollback_coupled();
            err = "mtp: the coupled draft sampler's token map does not fit";
            return false;
        }
        cudaError_t st = cudaMemcpyAsync(dinv_, inv.data(), inv_bytes, cudaMemcpyHostToDevice, cs_);
        if (st == cudaSuccess) st = mtp_stream_sync_status(cs_);
        if (st != cudaSuccess) {
            err = std::string("mtp: coupled setup: ") + cudaGetErrorString(st);
            rollback_coupled();
            return false;
        }
        vram_ += inv_bytes;
    } else {
        const cudaError_t st = mtp_stream_sync_status(cs_);
        if (st != cudaSuccess) {
            err = std::string("mtp: coupled setup: ") + cudaGetErrorString(st);
            rollback_coupled();
            return false;
        }
    }
    vram_ += sizeof(strata::kernels::SamplerParams) + ring + scratch;
    coupled_ok_ = true;
    if (spec_prob_env())
        std::fprintf(stderr, "strata mtp: probabilistic draft acceptance on (STRATA_SPEC_PROB): sampled requests draft by "
                             "sampling the draft head's distribution over %lld tokens; %s\n", (long long) nv,
                     spec_gate_pick()
                         ? "pick gate: masked mu offers, min(1, p/mu) acceptance and (p-mu)+ rejection/NULL residuals"
                         : "top gate (compatibility): q offers, min(1, p/q) acceptance and (p-q)+ rejection residuals");
    else
        std::fprintf(stderr, "strata mtp: coupled draft sampling on (STRATA_SPEC_COUPLED): sampled requests draft with the "
                             "target's chain and Philox draw over %lld tokens\n", (long long) nv);
    return true;
}

void MtpDrafter::set_draft_sampling(const strata::kernels::SamplerParams& sp) {
    coupled_active_ = coupled_ok_ && !sp.greedy && sp.temperature > 0.0f && sp.temperature >= spec_min_temp();
    if (!coupled_active_) return;
    *h_cparams_ = sp;   // read by the next round graph (after the previous one has synced)
    std::fill(h_chist_, h_chist_ + kCoupledHistCap, -1);
}

void MtpDrafter::set_draft_history(const int32_t* tail, int64_t n_tail, int32_t next) {
    if (!coupled_active_) return;
    const int h = coupled_hist_len(h_cparams_->penalty_last_n, kCoupledHistCap);
    coupled_hist_base(tail, n_tail, next, h, h_chist_ + (kCoupledHistCap - h));
}

namespace {
// #474: what to change when the draft head's token subset does not fit the VRAM left - a smaller subset that setup
// ships (data/draft_vocab_*.bin; their token counts below), and how to pick it.  The start used to stop at "the draft
// head does not fit" with no hint.  Text only, after the failure: nothing changes for a start that fits.
void draft_head_hint(int64_t n_tokens, int64_t row_bytes) {
    size_t free_b = 0, total_b = 0;
    const bool have_free = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
    auto mib = [&](int64_t n) { return ((double) n * (double) row_bytes) / 1048576.0; };
    std::string free_s;
    if (have_free) {
        char b[64];
        std::snprintf(b, sizeof(b), " and %.0f MiB is free", (double) free_b / 1048576.0);
        free_s = b;
    }
    std::fprintf(stderr, "strata mtp: the draft head over %lld tokens needs %.0f MiB of VRAM%s.\n",
                 (long long) n_tokens, mib(n_tokens), free_s.c_str());
    struct Subset { const char* name; int64_t tokens; const char* what; };
    static const Subset smaller[] = {{"cyrillic", 58963, "English, code and the Cyrillic script"},
                                     {"arabic", 49318, "English, code and the Arabic script"},
                                     {"en", 40525, "English and code"}};
    std::string opts;
    for (const Subset& s : smaller)
        if (s.tokens < n_tokens) {
            char b[160];
            std::snprintf(b, sizeof(b), "%s--draft-vocab %s (%s, ~%.0f MiB)", opts.empty() ? "" : " or ", s.name,
                          s.what, mib(s.tokens));
            opts += b;
        }
    if (!opts.empty())
        std::fprintf(stderr, "strata mtp: hint: a smaller draft vocabulary needs less VRAM: %s. Start once with it - "
                             "./setup.sh --draft-vocab en - and the model "
                             "keeps it (\"draft_vocab\" in its strata-*.json config); or a smaller --context in "
                             "setup.\n",
                     opts.c_str());
    else
        std::fprintf(stderr, "strata mtp: hint: this is already the smallest shipped draft vocabulary: a smaller "
                             "--context (or closing what else uses the GPU) leaves it room.\n");
}
}  // namespace

bool MtpDrafter::bind(const WeightTable& wt, const NativeHead* head, const float* window_R, std::string& err,
                      const MtpDrafter* shared) {
#if defined(STRATA_GPU_METAL)
    (void) wt; (void) head; (void) window_R; (void) err; (void) shared;
    return true;
#endif
    const OnDevice on_device(device_);
    wt_ = &wt;
    head_ = head;
    window_R_ = window_R;
    const WeightRef* wo = wt.find("output.weight");
    if (!wo) { err = "mtp: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;
    if (n_vocab_ <= 0 || n_vocab_ > INT32_MAX) { err = "mtp: invalid full vocabulary size"; return false; }
    if (head == nullptr || !head->loaded()) { err = "mtp: the draft layer needs the native head (--native)"; return false; }
    const char* compact_flag = std::getenv("STRATA_MTP_COMPACT_BIND");
    const auto compact_trial = mtp_front_trial(compact_flag);
    const bool compact = compact_flag && compact_flag[0] == '1';
    auto reserve_logits = [&](int64_t subset) {
        const uint64_t bytes = mtp_logits_bytes(max_t_, n_vocab_, subset, compact);
        if (!bytes || (head_logits_ && bytes > head_logits_bytes_)) {
            err = "mtp: invalid or growing draft logits layout";
            return false;   // never move a buffer already captured by graphs
        }
        if (head_logits_) return true;
        if (cudaMalloc((void**) &head_logits_, (size_t) bytes) != cudaSuccess) {
            err = "mtp: the draft logits do not fit";
            return false;
        }
        head_logits_bytes_ = bytes;
        vram_ += bytes;
        return true;
    };
    if (!compact && !reserve_logits(0)) return false;
    const bool full_head = full_head_env();
    const bool has_distill_capture = mtp_distill::capture_path() != nullptr;
    const bool has_distill_head = mtp_distill::head_path() != nullptr;
    if (has_distill_capture || has_distill_head) {
        if (!q4_head_ || full_head || head->is_split() || head->device() != device_ ||
            (has_distill_capture && (has_distill_head || shared || max_t_ != 2))) {
            err = "mtp distill: use a same-device --mtp-q4 head subset; capture requires --spec 2 and no sidecar";
            return false;
        }
    }
    if (shared != nullptr) {
        if (shared == this || shared->head_ != head || shared->device_ != device_ ||
            shared->n_vocab_ != n_vocab_) {
            err = "mtp: incompatible shared draft head";
            return false;
        }
        dhead_ = shared->dhead_;
        dhead_q4_packed_ = shared->dhead_q4_packed_;
        dhead_type_ = shared->dhead_type_;   // the subset's type (the main head's, or Q4_0): -1 failed every --batch-mtp step
        dvocab_ = shared->dvocab_;
        borrowed_vocab_ = &shared->host_vocab();
        n_dvocab_ = shared->n_dvocab_;
        owns_draft_head_ = false;
    }
    // the draft head's token subset, when tools/draft_vocab.py wrote one
    if (dhead_ == nullptr && shared == nullptr && !full_head) {
        std::vector<int32_t> ids;
        const auto span = read_vocab(vocab_file(), n_vocab_, ids);
        if (span == MtpVocabSpan::too_large) {
            err = "mtp: draft vocabulary has more rows than the full vocabulary";
            return false;  // reject before allocating, reading or advising this file
        }
        if (span == MtpVocabSpan::valid) {
            const int64_t n_ids = int64_t(ids.size());
            const size_t vocab_bytes = ids.size() * sizeof(int32_t);
            bool ids_valid = n_ids > 0 && n_ids <= n_vocab_;
            for (int64_t i = 0; ids_valid && i < n_ids; ++i) {
                if (ids[(size_t) i] < 0 || ids[(size_t) i] >= n_vocab_) ids_valid = false;
            }
            if (!ids_valid) {
                err = "mtp: draft vocab contains out-of-range token IDs";
                return false;
            }
            n_dvocab_ = n_ids;
            const int64_t row_bytes = (int64_t) head->row_bytes();   // a vocabulary row of the native head
            // #5841: --mtp-q4 head/all rewrites the subset as Q4_0 rows in place; a head in IQ4_XS has the narrower row, so the buffer takes the wider one
            bool packed = false;
#if defined(STRATA_USE_HIP) && defined(STRATA_MTP_Q4)
            // For an already-Q4_0 head the generic conversion can requantize the original codes.
            if (q4_head_ && head->type() != GGML_Q4_0 && !head->is_split() && head->device() == device_) {
                packed = mtp_q4_packed_eligible(device_, g_->n_embd, n_dvocab_, row_bytes, false);
            }
#endif
            const int64_t head_cap = packed ? strata::kernels::mtp_q4_packed::row_bytes
                                            : strata::core::mtp_draft_head_row_cap(row_bytes, g_->n_embd, q4_head_);
            if (row_bytes <= 0 || head_cap <= 0 || n_dvocab_ > INT64_MAX / (std::max)(row_bytes, head_cap) ||
                uint64_t(n_dvocab_) > (SIZE_MAX - vocab_bytes - 15u) / uint64_t(std::max(row_bytes, head_cap))) {
                err = "mtp: invalid draft head row span";
                return false;
            }
            if (cudaMalloc((void**) &dvocab_, vocab_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                dvocab_ = nullptr;
                err = "mtp: the draft head does not fit";
                draft_head_hint(n_dvocab_, row_bytes);
                return false;
            }
            if (cudaMalloc((void**) &dhead_, (size_t) (n_dvocab_ * head_cap)) != cudaSuccess) {
                (void) cudaGetLastError();
                (void) cudaFree(dvocab_);
                dvocab_ = nullptr;
                dhead_ = nullptr;
                err = "mtp: the draft head does not fit";
                draft_head_hint(n_dvocab_, row_bytes);
                return false;
            }
            dvocab_host_ = std::move(ids);   // retain upload source through every failure path
            auto rollback_draft_head = [&]() {
                (void) mtp_stream_sync(cs_);
                (void) cudaGetLastError();
                if (dhead_) (void) cudaFree(dhead_);
                if (dvocab_) (void) cudaFree(dvocab_);
                dhead_ = nullptr;
                dvocab_ = nullptr;
                dvocab_host_.clear();
                n_dvocab_ = 0;
                dhead_type_ = -1;
                dhead_plain_ = false;
                dhead_q4_packed_ = false;
            };
            if (vocab_bytes > 0 &&
                cudaMemcpyAsync(dvocab_, dvocab_host_.data(), vocab_bytes, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
                rollback_draft_head();
                err = "mtp: draft vocab upload failed";
                return false;
            }
            const int head_dev = head->device();
            if (head_dev >= 0 && head_dev != device_) {
                // the main head is on another card (the drafter on the first stage of a layer split, 0.1.44): the rows are
                // gathered where the head is and the subset copied over once
                const size_t tmp_bytes = (size_t) (n_dvocab_ * row_bytes);
                const size_t tmp_aligned = (tmp_bytes + 15u) & ~size_t(15u);
                uint8_t* head_buf = nullptr;
                bool ok_x = true;
                {
                    const OnDevice on_head(head_dev);
                    cudaStream_t hs = nullptr;
                    ok_x = cudaStreamCreateWithFlags(&hs, cudaStreamNonBlocking) == cudaSuccess &&
                           cudaMalloc((void**) &head_buf, tmp_aligned + vocab_bytes) == cudaSuccess &&
                           (vocab_bytes == 0 ||
                            cudaMemcpyAsync(head_buf + tmp_aligned, dvocab_host_.data(), vocab_bytes, cudaMemcpyHostToDevice, hs) == cudaSuccess);
                    if (ok_x) {
                        strata::kernels::gather_rows((const uint8_t*) head->weights(), row_bytes,
                                                     reinterpret_cast<const int32_t*>(head_buf + tmp_aligned),
                                                     n_dvocab_, head_buf, hs);
                        ok_x = mtp_stream_sync(hs);
                    }
                    if (hs != nullptr) (void) cudaStreamDestroy(hs);
                }
                ok_x = ok_x &&
                       (tmp_bytes == 0 ||
                        cudaMemcpyPeerAsync(dhead_, device_, head_buf, head_dev, tmp_bytes, cs_) == cudaSuccess) &&
                       mtp_stream_sync(cs_);
                {
                    const OnDevice on_head(head_dev);
                    if (head_buf) cudaFree(head_buf);
                }
                if (!ok_x) {
                    (void) mtp_stream_sync(cs_);
                    rollback_draft_head();
                    err = "mtp: the draft head's rows could not be copied from the head's card";
                    return false;
                }
            } else if (!packed) {
                strata::kernels::gather_rows((const uint8_t*) head->weights(), row_bytes, dvocab_, n_dvocab_, dhead_, cs_);
                if (!mtp_stream_sync(cs_)) {
                    rollback_draft_head();
                    err = "mtp: gathering the draft head failed";
                    return false;
                }
            }
            dhead_type_ = head->type();
            dhead_plain_ = !q4_head_;
            if (q4_head_ && !make_q4_head(err, packed)) {
                rollback_draft_head();
                return false;
            }
            vram_ += (uint64_t) (n_dvocab_ * head_cap) + vocab_bytes;
            std::fprintf(stderr, "strata mtp: draft head over %lld tokens (%.1f MiB)\n", (long long) n_dvocab_,
                         (double) (n_dvocab_ * head_cap) / 1048576.0);
            if (dhead_type_ == 14 && (row_bytes % 210) == 0 && strata::kernels::native_q6_k_packed_enabled() &&
                strata::kernels::native_q6_k_pack(dhead_, (int) (row_bytes / 210) * 256, (int) n_dvocab_,
                                                  "MTP draft head")) {   // STRATA_Q6_PACKED=1
                dhead_plain_ = false;
            }
            // STRATA_MTP_Q8_SM60=1: opt-in dynamic env toggle preserved for compatibility.
            if (dhead_type_ == GGML_Q8_0 && owns_draft_head_ && mtp_q8_sm60() && row_bytes == g_->n_embd / 32 * 34 &&
                strata::kernels::native_q8_0_sm60_pack_in_place(dhead_, (int) g_->n_embd, (int) n_dvocab_,
                                                                "MTP draft head"))
            {
                dhead_plain_ = false;
                std::fprintf(stderr, "strata mtp: the draft head on the Q8_0 packed GEMV (STRATA_MTP_Q8_SM60=1)\n");
            }
        }
    }
    if ((has_distill_capture || has_distill_head) && (dhead_ == nullptr || dhead_type_ != GGML_Q4_0)) {
        err = "mtp distill: a Q4_0 draft subset is required";
        return false;
    }
    if (q4_head_ && dhead_ == nullptr) {
        // (#4333: a warning, not a refusal - the setup config of some machines passes --mtp-q4 all, and a pack without a subset
        // used to start; drafting then runs over the full head, as it always did)
        std::fprintf(stderr, "strata mtp: --mtp-q4 head/all has no effect: it requantizes the draft head's subset, and none is installed "
                             "(rt/draft_vocab.bin or --mtp-draft-vocab FILE is absent or empty, or STRATA_MTP_FULL_HEAD=1 excludes it); "
                             "drafting runs over the full head. Install a subset (tools/draft_vocab.py) to use it\n");
    }
    if (compact && !reserve_logits(dhead_ ? n_dvocab_ : 0)) return false;
    if (coupled_draft_env() && cparams_ == nullptr && !setup_coupled(err, compact ? shared : nullptr)) return false;
    const auto probe = mtp_front_trial(std::getenv("STRATA_AB_DECODE_PROBE"));
    if (probe == MtpFrontTrial::Candidate && !compact_bind_reported_ && compact_trial != MtpFrontTrial::None) {
        const uint64_t expected = mtp_logits_bytes(max_t_, n_vocab_, dhead_ ? n_dvocab_ : 0, compact);
        if (expected && expected == head_logits_bytes_) {
            std::fprintf(stderr, "strata mtp: compact bind mode=%d rows=%lld logits=%llu borrowed_inverse=%d\n",
                         int(compact), (long long) (dhead_ ? n_dvocab_ : n_vocab_),
                         (unsigned long long) head_logits_bytes_, int(borrowed_inverse_));
            compact_bind_reported_ = true;
        }
    } else if (compact && probe != MtpFrontTrial::Candidate) {
        std::fprintf(stderr, "strata mtp: compact bind rows=%lld logits=%llu borrowed_inverse=%d\n",
                     (long long) (dhead_ ? n_dvocab_ : n_vocab_), (unsigned long long) head_logits_bytes_,
                     int(borrowed_inverse_));
    }
#if defined(STRATA_USE_HIP) && defined(__linux__) && !defined(STRATA_HIP_GFX906)
    if (const auto trial = mtp_front_trial(std::getenv("STRATA_MTP_SHARE_Q81"));
        probe == MtpFrontTrial::Candidate && trial != MtpFrontTrial::None) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device_) != cudaSuccess) {
            (void) cudaGetLastError();
        } else if (prop.warpSize == 32 && strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1101")) {
            shared_q81_requested_ = trial;
        }
    }
#endif
    return true;
}
