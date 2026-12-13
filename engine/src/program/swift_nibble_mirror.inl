// Included in generate.cpp, single-device setup before cache sizing and graph
// capture. Never substitute converted bytes into a raw cache. A mirror is
// immutable by expert ID, even across prefill loans, eviction or a slot swap.
struct SwiftNibbleMirror {
    struct DeviceBytes {
        uint8_t* p = nullptr;
        DeviceBytes() = default;
        DeviceBytes(const DeviceBytes&) = delete;
        DeviceBytes& operator=(const DeviceBytes&) = delete;
        ~DeviceBytes() { if (p) (void) cudaFree(p); }
        cudaError_t alloc(size_t bytes) { return cudaMalloc((void**) &p, bytes); }
    } codes;

    ~SwiftNibbleMirror() {
        if (codes.p) {
            (void) cudaDeviceSynchronize();
            strata::core::swift_nibble::publish(-1, nullptr);
        }
    }

    bool init(int layer, strata::core::ExpertSource& src, int reserve_mib, std::string& why) {
        namespace m = strata::core::swift_nibble;
        namespace k = strata::kernels;
        auto fail = [&](const std::string& msg) { why = msg; return false; };
        const auto& lay = k::cpu::expert_layout();
        if (!lay.native || lay.n_layers != 40 || lay.n_expert != m::kExperts || layer < 0 ||
            layer >= (int) lay.fmt.size()) return fail("requires a valid q4_lite layer (0..39, 256 experts)");
        const auto& f = lay.fmt[(size_t) layer];
        const auto v = m::plan(f);
        if (!v.on || !k::native_expert_nib_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff))
            return fail("requires native IQ3_XXS/IQ3_S/IQ2_S gate/up, 2048x512, no Hadamard or NVFP4 tail");
        const auto raw = k::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
        if (raw.bytes != v.raw_bytes || raw.down_off != v.raw_down_off || raw.up_off != v.raw_up_off ||
            raw.gu_row != v.raw_gu_row || lay.blob_bytes(layer) != v.raw_bytes)
            return fail("raw slot and packed layer disagree");
#define SWIFT_TRY(expr) do { const auto rc = (cudaError_t) (expr); if (rc != cudaSuccess) \
    return fail(std::string(#expr) + ": " + cudaGetErrorString(rc)); } while (0)
        int dev = -1;
        cudaDeviceProp prop{};
        SWIFT_TRY(cudaGetDevice(&dev));
        SWIFT_TRY(cudaGetDeviceProperties(&prop, dev));
        if (dev != 0 || std::strncmp(prop.gcnArchName, "gfx1101", 7) ||
            (prop.gcnArchName[7] && prop.gcnArchName[7] != ':') || prop.warpSize != 32)
            return fail("requires device 0 gfx1101 wave32");
        if (!m::has_room(strata::core::device_free_bytes(), reserve_mib, v))
            return fail("not enough VRAM for 276 MiB mirror + 16 MiB startup workspace + configured reserve");
        SWIFT_TRY(nib::prepare(nullptr));
        SWIFT_TRY(codes.alloc(m::kMirrorBytes));

        // Compare actual paired experts with a permuted plan so a sorted/unsorted
        // index mix-up is caught before enabling any live graph. No sample output
        // or mismatched mirror ever becomes part of a user request.
        constexpr int cap = 4;
        constexpr size_t out_bytes = cap * 2048 * sizeof(float);
        constexpr size_t hq_bytes = cap * 16 * 36;  // 512/32 Q8_1 blocks per entry
        constexpr size_t hq_off = 3 * cap * 512 * sizeof(float);
        constexpr size_t x_bytes = 2 * 64 * 36;
        DeviceBytes stage, slot, meta, x, scratch, output;
        SWIFT_TRY(stage.alloc(2 * v.raw_bytes));
        SWIFT_TRY(slot.alloc(2 * v.slot_bytes));
        SWIFT_TRY(meta.alloc(256));
        SWIFT_TRY(x.alloc(x_bytes));
        SWIFT_TRY(scratch.alloc(k::native_expert_scratch_bytes(cap, f.n_ff)));
        SWIFT_TRY(output.alloc(out_bytes));
        auto* sp = reinterpret_cast<unsigned long long*>(meta.p);
        auto* rp = sp + 2;
        auto* bad = rp + 2;
        auto* count = reinterpret_cast<int32_t*>(bad + 1);
        auto* start = count + 1;
        auto* dst = start + 3;
        auto* tok = dst + cap;
        auto* ids = tok + cap;
        const unsigned long long ptrs[] = {
            (uintptr_t) slot.p, (uintptr_t) (slot.p + v.slot_bytes),
            (uintptr_t) stage.p, (uintptr_t) (stage.p + v.raw_bytes), 0};
        SWIFT_TRY(cudaMemcpy(sp, ptrs, sizeof ptrs, cudaMemcpyHostToDevice));
        const int32_t plan[] = {2, 0, 2, 4, 1, 3, 0, 2, 0, 1, 0, 1};
        SWIFT_TRY(cudaMemcpy(count, plan, sizeof plan, cudaMemcpyHostToDevice));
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
        for (int e = 0; e < m::kExperts; e += 2) {
            for (int j = 0; j < 2; ++j) {
                const uint8_t* b = src.blob_stable(layer, e + j);
                if (!b) return fail("unavailable raw expert " + std::to_string(e + j));
                SWIFT_TRY(cudaMemcpy(stage.p + j * v.raw_bytes, b, v.raw_bytes, cudaMemcpyHostToDevice));
            }
            SWIFT_TRY(nib::transcode(v, stage.p, 2, sp, bad, nullptr));
            for (int j = 0; j < 2; ++j) {
                uint8_t* cvt = slot.p + j * v.slot_bytes;
                SWIFT_TRY(cudaMemcpy(cvt + v.down_off, stage.p + j * v.raw_bytes + v.raw_down_off,
                                     v.down_bytes, cudaMemcpyDeviceToDevice));
                SWIFT_TRY(cudaMemcpy(codes.p + (size_t) (e + j) * nib::kGuBytes, cvt,
                                     nib::kGuBytes, cudaMemcpyDeviceToDevice));
            }
            SWIFT_TRY(nib::check_gguf(v, stage.p, 2, sp, bad, nullptr));
            unsigned long long errors = 0;
            SWIFT_TRY(cudaMemcpy(&errors, bad, sizeof errors, cudaMemcpyDeviceToHost));
            if (errors) return fail("GGUF round-trip mismatch at expert pair " + std::to_string(e));
            const int32_t routing[] = {e + 1, e, e + 1, e};
            SWIFT_TRY(cudaMemcpy(ids, routing, sizeof routing, cudaMemcpyHostToDevice));
            for (int arm = 0; arm < 2; ++arm) {
                auto L = raw;
                if (arm) {
                    L.gu_nib = true;
                    L.gu_mirror = codes.p;
                    L.gu_ids = ids;
                    L.gu_dst = dst;
                }
                SWIFT_TRY(cudaMemset(scratch.p, arm ? 0x00 : 0xff, k::native_expert_scratch_bytes(cap, f.n_ff)));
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
                if (!std::isfinite(val)) return fail("non-finite raw reference at expert pair " + std::to_string(e));
            }
            if (result[0] != result[1]) return fail("grouped hq/output mismatch at expert pair " + std::to_string(e));
        }
#undef SWIFT_TRY
        m::publish(layer, codes.p);
        return true;
    }
};
