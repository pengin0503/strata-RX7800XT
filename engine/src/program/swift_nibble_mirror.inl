// Included in generate.cpp, single-device setup before cache sizing and graph
// capture. Never substitute converted bytes into a raw cache. A mirror is
// immutable by expert ID, even across prefill loans, eviction or a slot swap.
// Supports legacy single-layer full mirroring (276 MiB) and opt-in hot-expert
// subset / multi-layer budget-capped mirroring via:
//   STRATA_HIP_NIBBLE_BUDGET_MIB  - strict total MiB cap across mirrored layers
//   STRATA_HIP_NIBBLE_LAYERS      - comma-separated layer IDs/ranges (e.g. "0-3,8")
//   STRATA_HIP_NIBBLE_HOT_EXPERTS - comma-separated hot expert IDs/ranges
//   STRATA_HIP_NIBBLE_MAX_EXPERTS - max mirrored experts per layer (1..256)
struct SwiftNibbleMirror {
    struct DeviceBytes {
        uint8_t* p = nullptr;
        DeviceBytes() = default;
        DeviceBytes(const DeviceBytes&) = delete;
        DeviceBytes& operator=(const DeviceBytes&) = delete;
        DeviceBytes(DeviceBytes&& o) noexcept : p(o.p) { o.p = nullptr; }
        DeviceBytes& operator=(DeviceBytes&& o) noexcept {
            if (this != &o) {
                if (p) (void) cudaFree(p);
                p = o.p;
                o.p = nullptr;
            }
            return *this;
        }
        ~DeviceBytes() { if (p) (void) cudaFree(p); }
        cudaError_t alloc(size_t bytes) { return cudaMalloc((void**) &p, bytes); }
    };
    std::vector<DeviceBytes> layer_buffers;

    ~SwiftNibbleMirror() {
        bool any = false;
        for (const auto& b : layer_buffers) {
            if (b.p) { any = true; break; }
        }
        if (any) {
            (void) cudaDeviceSynchronize();
            strata::core::swift_nibble::clear_all();
        }
    }

    bool init(int layer, strata::core::ExpertSource& src, int reserve_mib, std::string& why) {
        namespace m = strata::core::swift_nibble;
        namespace k = strata::kernels;
        auto fail = [&](const std::string& msg) { why = msg; return false; };
        const auto& lay = k::cpu::expert_layout();
        if (!lay.native || lay.n_layers != m::kLayers || lay.n_expert != m::kExperts || layer < 0 ||
            layer >= (int) lay.fmt.size()) return fail("requires a valid q4_lite layer (0..39, 256 experts)");

        const auto bp = m::plan_budget(layer,
                                       std::getenv("STRATA_HIP_NIBBLE_LAYERS"),
                                       std::getenv("STRATA_HIP_NIBBLE_BUDGET_MIB"),
                                       std::getenv("STRATA_HIP_NIBBLE_HOT_EXPERTS"),
                                       std::getenv("STRATA_HIP_NIBBLE_MAX_EXPERTS"));
        if (!bp.ok || bp.layers.empty() || bp.experts_per_layer.empty())
            return fail("invalid STRATA_HIP_NIBBLE_{LAYERS,BUDGET_MIB,HOT_EXPERTS,MAX_EXPERTS} configuration");

        std::vector<strata::core::nibble::LayerVram> v_plans;
        std::vector<k::NativeExpertLayout> raw_plans;
        v_plans.reserve(bp.layers.size());
        raw_plans.reserve(bp.layers.size());
        size_t max_raw_bytes = 0, max_slot_bytes = 0;
        for (int l : bp.layers) {
            if (l < 0 || l >= (int) lay.fmt.size()) return fail("mirrored layer out of range");
            const auto& f = lay.fmt[(size_t) l];
            const auto v = m::plan(f);
            if (!v.on || !k::native_expert_nib_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff))
                return fail("requires native IQ3_XXS/IQ3_S/IQ2_S gate/up, 2048x512, no Hadamard or NVFP4 tail");
            const auto raw = k::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
            if (raw.bytes != v.raw_bytes || raw.down_off != v.raw_down_off || raw.up_off != v.raw_up_off ||
                raw.gu_row != v.raw_gu_row || lay.blob_bytes(l) != v.raw_bytes)
                return fail("raw slot and packed layer disagree");
            if (v.raw_bytes > max_raw_bytes) max_raw_bytes = v.raw_bytes;
            if (v.slot_bytes > max_slot_bytes) max_slot_bytes = v.slot_bytes;
            v_plans.push_back(v);
            raw_plans.push_back(raw);
        }

#define SWIFT_TRY(expr) do { const auto rc = (cudaError_t) (expr); if (rc != cudaSuccess) \
    return fail(std::string(#expr) + ": " + cudaGetErrorString(rc)); } while (0)
        int dev = -1;
        cudaDeviceProp prop{};
        SWIFT_TRY(cudaGetDevice(&dev));
        SWIFT_TRY(cudaGetDeviceProperties(&prop, dev));
        if (dev != 0 || std::strncmp(prop.gcnArchName, "gfx1101", 7) ||
            (prop.gcnArchName[7] && prop.gcnArchName[7] != ':') || prop.warpSize != 32)
            return fail("requires device 0 gfx1101 wave32");

        strata::core::nibble::LayerVram v_bound = v_plans[0];
        v_bound.raw_bytes = max_raw_bytes;
        v_bound.slot_bytes = max_slot_bytes;
        const size_t required_room_bytes = bp.subset_mode ? bp.total_bytes : m::kMirrorBytes;
        if (!m::has_room_for(strata::core::device_free_bytes(), reserve_mib, required_room_bytes, v_bound))
            return fail("not enough VRAM for requested mirror budget + 16 MiB startup workspace + configured reserve");

        SWIFT_TRY(nib::prepare(nullptr));
        const size_t per_layer_alloc = m::mirror_alloc_bytes((int) bp.experts_per_layer.size());
        layer_buffers.clear();
        layer_buffers.resize(bp.layers.size());
        for (size_t li = 0; li < bp.layers.size(); ++li) {
            SWIFT_TRY(layer_buffers[li].alloc(per_layer_alloc));
        }

        // Compare actual paired experts with a permuted plan so a sorted/unsorted
        // index mix-up is caught before enabling any live graph. No sample output
        // or mismatched mirror ever becomes part of a user request.
        constexpr int cap = 4;
        constexpr size_t out_bytes = cap * 2048 * sizeof(float);
        constexpr size_t hq_bytes = cap * 16 * 36;  // 512/32 Q8_1 blocks per entry
        constexpr size_t hq_off = 3 * cap * 512 * sizeof(float);
        constexpr size_t x_bytes = 2 * 64 * 36;
        DeviceBytes stage, slot, meta, x, scratch, output;
        SWIFT_TRY(stage.alloc(2 * max_raw_bytes));
        SWIFT_TRY(slot.alloc(2 * max_slot_bytes));
        SWIFT_TRY(meta.alloc(256));
        SWIFT_TRY(x.alloc(x_bytes));
        SWIFT_TRY(scratch.alloc(k::native_expert_scratch_bytes(cap, 512)));
        SWIFT_TRY(output.alloc(out_bytes));
        auto* sp = reinterpret_cast<unsigned long long*>(meta.p);
        auto* rp = sp + 2;
        auto* bad = rp + 2;
        auto* count = reinterpret_cast<int32_t*>(bad + 1);
        auto* start = count + 1;
        auto* dst = start + 3;
        auto* tok = dst + cap;
        auto* ids = tok + cap;
        const int32_t plan_meta[] = {2, 0, 2, 4, 1, 3, 0, 2, 0, 1, 0, 1};
        SWIFT_TRY(cudaMemcpy(count, plan_meta, sizeof plan_meta, cudaMemcpyHostToDevice));
        // Balanced +/- integer pairs: exactly zero q8_1 sum, finite FP16 d.
        std::array<uint8_t, x_bytes> activation{};
        for (size_t b = 0; b < 128; ++b) {
            uint8_t* q = activation.data() + 36 * b;
            q[1] = 0x20;   // fp16 2^-7
            for (int j = 0; j < 16; ++j) {
                const int a = 1 + (int) ((b * 97 + j * 13 + b * j) % 127);
                q[4 + j * 2] = (uint8_t) a;
                q[5 + j * 2] = (uint8_t) -a;
            }
        }
        SWIFT_TRY(cudaMemcpy(x.p, activation.data(), x_bytes, cudaMemcpyHostToDevice));
        std::vector<uint8_t> result[2] = {std::vector<uint8_t>(out_bytes + hq_bytes),
                                          std::vector<uint8_t>(out_bytes + hq_bytes)};

        m::MirrorHeader hdr{};
        m::init_header(hdr, bp.experts_per_layer);

        // Find one unmirrored expert ID (if in subset mode) to verify mixed mirrored + raw fallback.
        int fallback_expert = -1;
        if (bp.experts_per_layer.size() < (size_t) m::kExperts) {
            for (int e = 0; e < m::kExperts; ++e) {
                if (hdr.slot_of[e] < 0) { fallback_expert = e; break; }
            }
        }

        for (size_t li = 0; li < bp.layers.size(); ++li) {
            const int l = bp.layers[li];
            const auto& v = v_plans[li];
            const auto& raw = raw_plans[li];
            uint8_t* mirror_base = layer_buffers[li].p;
            SWIFT_TRY(cudaMemcpy(mirror_base, &hdr, sizeof(hdr), cudaMemcpyHostToDevice));

            const unsigned long long ptrs[] = {
                (uintptr_t) slot.p, (uintptr_t) (slot.p + v.slot_bytes),
                (uintptr_t) stage.p, (uintptr_t) (stage.p + v.raw_bytes), 0};
            SWIFT_TRY(cudaMemcpy(sp, ptrs, sizeof ptrs, cudaMemcpyHostToDevice));

            const size_t n_mirrored = bp.experts_per_layer.size();
            for (size_t si = 0; si < n_mirrored; si += 2) {
                const int e0 = bp.experts_per_layer[si];
                const bool has_pair = (si + 1 < n_mirrored);
                const int e1 = has_pair ? bp.experts_per_layer[si + 1] : e0;
                const int pair_e[2] = {e0, e1};
                for (int j = 0; j < 2; ++j) {
                    const uint8_t* b = src.blob_stable(l, pair_e[j]);
                    if (!b) return fail("unavailable raw expert " + std::to_string(pair_e[j]));
                    SWIFT_TRY(cudaMemcpy(stage.p + j * v.raw_bytes, b, v.raw_bytes, cudaMemcpyHostToDevice));
                }
                SWIFT_TRY(nib::transcode(v, stage.p, 2, sp, bad, nullptr));
                for (int j = 0; j < 2; ++j) {
                    uint8_t* cvt = slot.p + j * v.slot_bytes;
                    SWIFT_TRY(cudaMemcpy(cvt + v.down_off, stage.p + j * v.raw_bytes + v.raw_down_off,
                                         v.down_bytes, cudaMemcpyDeviceToDevice));
                    if (j == 0 || has_pair) {
                        const size_t slot_idx = si + (size_t) j;
                        SWIFT_TRY(cudaMemcpy(mirror_base + m::kMirrorHeaderBytes + slot_idx * nib::kGuBytes,
                                             cvt, nib::kGuBytes, cudaMemcpyDeviceToDevice));
                    }
                }
                SWIFT_TRY(nib::check_gguf(v, stage.p, 2, sp, bad, nullptr));
                unsigned long long errors = 0;
                SWIFT_TRY(cudaMemcpy(&errors, bad, sizeof errors, cudaMemcpyDeviceToHost));
                if (errors) return fail("GGUF round-trip mismatch at layer " + std::to_string(l) +
                                        " expert " + std::to_string(e0));
                const int32_t routing[] = {e1, e0, e1, e0};
                SWIFT_TRY(cudaMemcpy(ids, routing, sizeof routing, cudaMemcpyHostToDevice));
                for (int arm = 0; arm < 2; ++arm) {
                    auto L = raw;
                    if (arm) {
                        L.gu_nib = true;
                        L.gu_mirror = mirror_base;
                        L.gu_ids = ids;
                        L.gu_dst = dst;
                    }
                    SWIFT_TRY(cudaMemset(scratch.p, arm ? 0x00 : 0xff, k::native_expert_scratch_bytes(cap, 512)));
                    SWIFT_TRY(cudaMemset(output.p, arm ? 0x00 : 0xff, out_bytes));
                    k::native_expert_grouped(L, rp, start, count, dst, tok, cap, cap, x.p, scratch.p,
                                             reinterpret_cast<float*>(output.p), nullptr);
                    SWIFT_TRY(cudaMemcpy(result[arm].data(), output.p, out_bytes, cudaMemcpyDeviceToHost));
                    SWIFT_TRY(cudaMemcpy(result[arm].data() + out_bytes, scratch.p + hq_off, hq_bytes, cudaMemcpyDeviceToHost));
                }
                // Matching NaNs are not evidence of a valid computation.
                for (size_t i = 0; i < out_bytes; i += sizeof(float)) {
                    float val;
                    std::memcpy(&val, result[0].data() + i, sizeof val);
                    if (!std::isfinite(val)) return fail("non-finite raw reference at layer " + std::to_string(l) +
                                                         " expert " + std::to_string(e0));
                }
                if (result[0] != result[1]) return fail("grouped hq/output mismatch at layer " + std::to_string(l) +
                                                        " expert " + std::to_string(e0));
            }

            // Subset mode: verify a mixed mirrored + unmirrored group executes raw fallback bit-for-bit.
            if (fallback_expert >= 0) {
                const int e_mir = bp.experts_per_layer[0];
                const int e_raw = fallback_expert;
                const int pair_e[2] = {e_mir, e_raw};
                for (int j = 0; j < 2; ++j) {
                    const uint8_t* b = src.blob_stable(l, pair_e[j]);
                    if (!b) return fail("unavailable raw fallback expert " + std::to_string(pair_e[j]));
                    SWIFT_TRY(cudaMemcpy(stage.p + j * v.raw_bytes, b, v.raw_bytes, cudaMemcpyHostToDevice));
                }
                const int32_t routing[] = {e_raw, e_mir, e_raw, e_mir};
                SWIFT_TRY(cudaMemcpy(ids, routing, sizeof routing, cudaMemcpyHostToDevice));
                for (int arm = 0; arm < 2; ++arm) {
                    auto L = raw;
                    if (arm) {
                        L.gu_nib = true;
                        L.gu_mirror = mirror_base;
                        L.gu_ids = ids;
                        L.gu_dst = dst;
                    }
                    SWIFT_TRY(cudaMemset(scratch.p, arm ? 0x00 : 0xff, k::native_expert_scratch_bytes(cap, 512)));
                    SWIFT_TRY(cudaMemset(output.p, arm ? 0x00 : 0xff, out_bytes));
                    k::native_expert_grouped(L, rp, start, count, dst, tok, cap, cap, x.p, scratch.p,
                                             reinterpret_cast<float*>(output.p), nullptr);
                    SWIFT_TRY(cudaMemcpy(result[arm].data(), output.p, out_bytes, cudaMemcpyDeviceToHost));
                    SWIFT_TRY(cudaMemcpy(result[arm].data() + out_bytes, scratch.p + hq_off, hq_bytes, cudaMemcpyDeviceToHost));
                }
                if (result[0] != result[1]) return fail("mixed mirrored/raw fallback mismatch at layer " + std::to_string(l));
            }
        }
#undef SWIFT_TRY
        m::clear_all();
        for (size_t li = 0; li < bp.layers.size(); ++li) {
            m::publish_layer(bp.layers[li], layer_buffers[li].p);
        }
        if (bp.subset_mode) {
            std::fprintf(stderr, "strata: Swift nibble subset mirror active: %zu layer(s), %zu hot experts/layer, %.1f MiB total\n",
                         bp.layers.size(), bp.experts_per_layer.size(),
                         static_cast<double>(bp.total_bytes) / (1024.0 * 1024.0));
        }
        return true;
    }
};
