// engine/src/prefill/prefill_run_moe_router.inl - MoE router projection, debug hooks, shared expert, and fused-layout setup for Prefill::run_impl.
                    // ======================= MoE =======================
                    const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                                          *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                                          *wsg = need(v, "ffn_gate_shexp.weight", err),
                                          *wsu = need(v, "ffn_up_shexp.weight", err),
                                          *wsd = need(v, "ffn_down_shexp.weight", err);
                    if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
                    // #136: STRATA_PF_FUSED=1 - the Q2_0 pack's experts on the fused int8 kernels (moe_fused.hpp),
                    // grouped on the GPU: no host sync.  Only where every expert's place is known before the routing -
                    // the streamed walk, in which every non-resident expert of the layer comes through the ring in id
                    // order - and where the MMQ buffers exist: they hold the fused path's own (the per-token int8
                    // activations in Xq, the int8 H in H, the grouping tables in GU).  Chunks below stream_all_min()
                    // keep MMQ; without the variable nothing here runs.  A native pack's layer takes the native kernels
                    // (moe_fused_iq.hpp) where they cover its two formats, else MMQ (or the FP16 path: IQ1_M).
                    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
                    // APR (prism.hadamard): folded gate/up take H (s * x), folded down H (s * h), on the FP16 and MMQ
                    // paths and on the multi-GPU prompt paths (the peer, the layer split's helper: MMQ); the fused
                    // kernels do not rotate (and have no trellis types), so a folded layer takes MMQ instead
                    const bool had_gu = lay.native && lay.fmt[(size_t) l].had_gu;
                    const bool had_d = lay.native && lay.fmt[(size_t) l].had_d;
                    const bool use_mmq = mmq_plan().any && mmq_plan().layer[(size_t) l];
                    // STRATA_EXPERT_NIBBLE=1: a layer whose gate/up experts are 4-bit codes in their slots is gathered
                    // for MMQ as the GGUF blocks rebuilt from them (core::nibble::gather_gguf); every other expert path
                    // reads GGUF blocks in the slot, so it stops there instead (never a wrong answer)
#if STRATA_EXPERT_NIBBLE_BUILT   // every guard of this switch is compiled out of the other builds
                    const core::nibble::LayerVram& nib_l = core::nibble::layer(l);
#endif
                    const int had_block = lay.native ? lay.fmt[(size_t) l].had_block : 0;
                    const float* had_sx = had_gu ? m.had_sx[(size_t) l] : nullptr;   // resolved in init
                    const float* had_sh = had_d ? m.had_sh[(size_t) l] : nullptr;
                    const int mmq_gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42;
                    const int mmq_dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
                    // --peer-device with MMQ: MMQ only, whether or not the peer took the prompt path (set_peer can decline), as
                    // fused_ring() sized the ring and the buffers for it.  Without MMQ the share is always declined: the
                    // kernels the walk picks without the flag, in MMQ's buffer layout (own_only_line.hpp peer_keeps_mmq)
                    const bool no_peer = !m.pp && !strata::prefill::peer_keeps_mmq(core::peer_portable(), kPfOwnOnlyBuild);
                    const bool fused_only = mmq_plan().any && mmq_plan().fo[(size_t) l];
                    // a Hadamard-folded layer (APR / Gyro) on the fused kernels: only the trellis pairs (CUDA, STRATA_PF_FUSED_TQ=1: native_supported
                    // answers for them only with it), block 128: the gate/up input rotated into m.Xr as the MMQ path does, the down input
                    // rotated inside experts_native (fused::set_down_rotation); every other folded layer keeps MMQ
                    const bool fold_ok = had_block == 128 && ((mmq_gt == 145 && mmq_dt == 146) || (mmq_gt == 144 && mmq_dt == 144)) &&
                                         (!had_gu || m.Xr != nullptr);
                    const bool fused_nat = (use_mmq || fused_only) && stream_all && no_peer && lay.native && ((!had_gu && !had_d) || fold_ok) &&
                                           fused::native_supported(mmq_gt, mmq_dt);
#if defined(STRATA_PF_OWN_ONLY)
                    const bool fused_l = ((use_mmq || fused_only) && stream_all && no_peer && !lay.native && fused::enabled()) || fused_nat;
#else
                    const bool fused_l = (use_mmq && stream_all && no_peer && !lay.native && fused::enabled()) || fused_nat;
#endif
                    // If a future dispatch change introduces a consumer of the
                    // omitted FP32 image, fail before reading an earlier half's data.
                    if (swift_ffn_without_f32 && stream_all && !fused_nat) {
                        err = "prefill: Swift streamed FP16 MoE route changed after HC";
                        return false;
                    }
                    // The host grouping synchronizes this stream before reading its mapped IDs.
                    // Fused grouping and hook consumers still need the original device buffer.
                    int direct_ids = -1;
                    int32_t* router_ids = m.ids;
#if defined(STRATA_USE_HIP) && defined(__linux__)
                    if (run_moe_direct_ids >= 0 &&
                        moe_direct_ids_eligible(T, (int64_t) (m.grp_tk / K), (int) m.g->n_expert, (int) K,
                                                 moe_metadata_gfx1101(), m.grp_host && m.grp_dev, fused_l,
                                                 run_dbg_feat_path || run_dbg_route_ovr_path)) {
                        direct_ids = run_moe_direct_ids;
                        if (direct_ids == 1) router_ids = m.grp_dev;
                    }
#endif
                    pt.mark(kPfRouter, cs);
                    if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, ProjectionName(v, "ffn_gate_inp.weight"), err, 0, m.mixed_bf_lo)) return false;
                    // m.ids and the direct mapped view retain their original capacities.
                    // Freeze the representation through grouping, including both tile policies.
#if defined(STRATA_USE_HIP) && defined(__linux__)
                    const bool byte_eligible = swift_moe_byte_ids(T, swift_gfx, byte_gfx, fused_l,
                                                                  direct_ids == 1, byte_observer, byte_peer);
                    const bool byte_ids = byte_eligible && byte_request == 1;
                    if (byte_ids)
                        moe_route_swift_bytes(m.logits, reinterpret_cast<uint8_t*>(router_ids), m.w, T, run_moe_wave8, m.cs);
                    else
#else
                    constexpr bool byte_ids = false;
#endif
                        route(m.logits, router_ids, m.w, T, m.g->n_expert, m.cs);
#if defined(STRATA_USE_HIP) && defined(__linux__)
                    if (byte_eligible && kv_compare_chunks)
                        std::fprintf(stderr, "strata prefill: Swift ID8 mode=%d path=%s layer=%lld pos=%lld rows=%lld wave8=%d\n",
                                     byte_request, fused_l ? "fused" : "mapped", (long long) l, (long long) p0,
                                     (long long) T, int(run_moe_wave8));
#endif
                    // RESEARCH HOOK (141-research, opt-in, never on by default): STRATA_DBG_FEAT=<file> dumps, per MoE layer and chunk,
                    // the routed ids + weights (and for the layers in STRATA_DBG_FEAT_LAYERS the router-input hidden state, bf16);
                    // STRATA_DBG_ROUTE_OVERRIDE=<file> replaces the routing of the layers listed in that file with the file's ids + weights.
                    {
                        const char* feat_path = run_dbg_feat_path;
                        const char* ovr_path = run_dbg_route_ovr_path;
                        if (feat_path != nullptr || ovr_path != nullptr) {
                            static std::FILE* ff = feat_path ? std::fopen(feat_path, "wb") : nullptr;
                            static const std::vector<bool> featl = [] {
                                std::vector<bool> r(64, false);
                                const char* e = std::getenv("STRATA_DBG_FEAT_LAYERS");
                                std::string s = e ? e : "3,4,15,16,27,28,39,40";
                                size_t i = 0;
                                while (i < s.size()) { size_t j = s.find(',', i); if (j == std::string::npos) j = s.size(); const std::string tok = s.substr(i, j - i); errno = 0; char* end = nullptr; const long v = std::strtol(tok.c_str(), &end, 10); if (end != tok.c_str() && errno != ERANGE && v >= 0 && v < 64) r[(size_t) v] = true; i = j + 1; }
                                return r;
                            }();
                            static int64_t posl[64] = {};
                            struct Ovr { std::vector<int32_t> ids; std::vector<float> w; };
                            static std::map<std::pair<int32_t, int32_t>, Ovr> ovr = [] {
                                std::map<std::pair<int32_t, int32_t>, Ovr> mp;
                                const char* p = env_cfg::dbg_route_override_path();
                                std::FILE* f = p ? std::fopen(p, "rb") : nullptr;
                                if (f == nullptr) return mp;
                                int32_t h[3];
                                while (std::fread(h, 4, 3, f) == 3) {
                                    if (h[2] < 0 || (size_t) h[2] > std::numeric_limits<size_t>::max() / (size_t) K) break;
                                    const size_t n_ent = (size_t) h[2] * (size_t) K;
                                    Ovr o; o.ids.resize(n_ent); o.w.resize(n_ent);
                                    if (std::fread(o.ids.data(), 4, o.ids.size(), f) != o.ids.size()) break;
                                    if (std::fread(o.w.data(), 4, o.w.size(), f) != o.w.size()) break;
                                    mp[{h[0], h[1]}] = std::move(o);
                                }
                                std::fclose(f);
                                std::fprintf(stderr, "route override: %zu records\n", mp.size());
                                return mp;
                            }();
                            const int32_t pos = (int32_t) posl[l & 63];
                            posl[l & 63] += T;
                            if (!pf_copy_ok(cudaStreamSynchronize((cudaStream_t) m.cs), err, "router debug sync")) return false;
                            if (ff != nullptr) {
                                std::vector<int32_t> hid((size_t) T * K); std::vector<float> hw((size_t) T * K);
                                if (!pf_copy_ok(cudaMemcpy(hid.data(), m.ids, hid.size() * 4, cudaMemcpyDeviceToHost), err, "router debug ids download") ||
                                    !pf_copy_ok(cudaMemcpy(hw.data(), m.w, hw.size() * 4, cudaMemcpyDeviceToHost), err, "router debug weights download"))
                                    return false;
                                std::vector<uint16_t> ids16(hid.size()), w16(hw.size());
                                for (size_t i = 0; i < hid.size(); ++i) {
                                    ids16[i] = (uint16_t) hid[i];
                                    uint32_t b = 0;
                                    std::memcpy(&b, &hw[i], sizeof(b));
                                    w16[i] = (b & 0x7fffffffu) > 0x7f800000u ? (uint16_t) ((b >> 16) | 64u) : (uint16_t) ((b + 0x8000u) >> 16);
                                }
                                const int32_t hd[4] = {(int32_t) l, pos, (int32_t) T, featl[(size_t) (l & 63)] ? 1 : 0};
                                bool wr_ok = std::fwrite(hd, 4, 4, ff) == 4 &&
                                             std::fwrite(ids16.data(), 2, ids16.size(), ff) == ids16.size() &&
                                             std::fwrite(w16.data(), 2, w16.size(), ff) == w16.size();   // bf16 weights
                                if (wr_ok && hd[3]) {
                                    std::vector<uint16_t> hx((size_t) T * N);
                                    if (!pf_copy_ok(cudaMemcpy(hx.data(), m.mixed_bf, hx.size() * 2, cudaMemcpyDeviceToHost), err, "router debug features download"))
                                        return false;
                                    wr_ok = std::fwrite(hx.data(), 2, hx.size(), ff) == hx.size();
                                }
                                (void) wr_ok;
                            }
                            auto it = ovr.find({(int32_t) l, pos});
                            if (it != ovr.end() && (int64_t) it->second.ids.size() == T * K) {
                                if (!pf_copy_ok(cudaMemcpy(m.ids, it->second.ids.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice), err, "router override ids upload") ||
                                    !pf_copy_ok(cudaMemcpy(m.w, it->second.w.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice), err, "router override weights upload"))
                                    return false;
                            }
                        }
                    }
                    // the shared expert and its scalar gate
                    auto shared_expert = [&]() -> bool {
                        if (!native_shared_gate_up(m.gemm, wsg, wsu, m.mixed_h, m.sgate, m.sup, m.sh_h,
                                                   T, v, m.cs, err, l, p0)) return false;
                        if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, ProjectionName(v, "ffn_down_shexp.weight"), err)) return false;
                        if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
                        m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
                        if (m.mixed_bf_lo) m.gemm.bf16(m.mixed_bf_lo, (const uint16_t*) wgi->data, m.sg, T, 1, N, 0, 1.0f);
                        return true;
                    };
                    // Only the router needs to finish before readback. Queue the shared expert afterwards
                    // so it can overlap CPU grouping and the routed-only path's initial expert uploads.
                    const bool defer_shared = !stream_all && run_stream_ahead;
                    if (!defer_shared && !shared_expert()) return false;
                    bool dm16_used = false;   // STRATA_PF_DM16: this layer's down rows are FP16 (fused::dm_f16_used() after the experts)
                    bool fz_staged_l = false;   // P4-SMALL: this staged chunk's groups ran on the fused kernels (GU / H hold their tables and int8 rows)
                    if (m.group_cap > 0 && (fused_l || !use_mmq)) {   // GU / H / Hq are one group's size
                        err = "prefill: STRATA_PF_GROUP_SCRATCH needs MMQ on every layer (a layer took the fused or FP16 path)";
                        return false;
                    }
                    // #583 / #954: the fused layout's GU/H/Xq hold the grouping tables and the int8 rows, sized for
                    // stream_all_min() - 1 tokens of MMQ's rows, so a layer that takes MMQ or the FP16 path at the FULL
                    // chunk would write T*K rows into a (stream_all_min() - 1)*K-row buffer: an illegal access, or a kernel
                    // that never returns (the first ck() to see it is `prefill mmq: iota`, one prompt later).  fused_layout()
                    // and fused_ring() keep the shrink and this decision in step; this is the backstop for anything that
                    // drifts: a clear error, never a hang.
                    // STRATA_DBG_FORCE_SLOW_LAYER=1 (a test of the backstop): layer 0 counts as one the fused path does not take
                    const bool force_slow = run_force_slow_layer;
                    if ((!fused_l || (force_slow && l == 0)) && m.fused_bufs && T >= stream_all_min()) {
                        err = "prefill: the fused layout's MoE buffers are too small for layer " + std::to_string(l) +
                              "'s expert path at a chunk of " + std::to_string(T) + " tokens";
                        return false;
                    }
                    size_t n_order = 0;                   // the routed experts (the debug report; unknown when fused)
                    bool peer_now = false;                // multi-GPU: the peer computed rows of this layer (MMQ path only)
                    // set_cpu_pool: this layer's CPU experts (rows [T * K - rows_cpu, T * K) of Dm), computed on a thread
                    // that reads on_cpu: declared first, so the future (which waits for the thread) goes first
                    on_cpu.clear();
                    cpu_blob.clear();   // the CPU experts' blobs, taken on this thread (the source is not thread-safe)
                    double cpu_ms = 0;                    // the thread's time (the measured share)
                    std::future<bool> cpu_fut;
                    bool cpu_x_async = false;
                    int64_t rows_cpu = 0, n_cpu = 0, n_stream = 0, cpu_at = 0;   // cpu_at: the CPU's first row of Dm
                    bool cpu_arm = true;                  // auto: this layer may share (false: the arm without)
                    int cpu_set = -1;                     // auto: the wall events' set, -1 when not measured
                    bool cpu_cold = false;                // auto: one-time costs in the window (no reading)
#if STRATA_EXPERT_NIBBLE_BUILT
                    if (fused_l && nib_l.on) core::nibble::fatal(l, "the prompt path's fused experts", "they read GGUF blocks");
#endif
