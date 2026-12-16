// Included by mtp.cpp inside namespace strata::core.

// STRATA_MTP_PROFILE=1 (measurement only): GPU stamps between the draft layer's stages in the round graph and in every
// step graph (each stamp is one more node, so the totals run a little high); the per-stage averages are printed every
// 300 rounds with STRATA_DRAFT_TIMING's line.  Off: no stamp is recorded and nothing changes.
namespace {
constexpr int kMpSlots = 24;
constexpr int kMpGraphs = 17;   // the round graph (0) and the steps 1..16
const char* const kMpNames[kMpSlots] = {"-", "embed+fc_emb", "hnorm+fc_hidden+add", "hc-read attn", "k/v+append",
                                        "q+norm-rope", "attention", "gate+o_proj", "hc-read mlp", "router",
                                        "experts", "shared", "combine+write", "hc-read mixer", "head gemv",
                                        "argmax+prob", "select", "", "", "", "", "", "", ""};
struct MtpProf {
    bool on = false;
    unsigned long long* d = nullptr;
    std::vector<unsigned long long> h;
    int base = -1;   // the graph being captured (-1: none, no stamps)
    double sum[2][kMpSlots] = {};
    int64_t n[2] = {0, 0};
    MtpProf() = default;
    void init() {
        const char* e = std::getenv("STRATA_MTP_PROFILE");
        on = e != nullptr && e[0] == '1';
        if (!on || d != nullptr) return;
        if (cudaMalloc((void**) &d, (size_t) kMpSlots * kMpGraphs * 8) != cudaSuccess) { on = false; d = nullptr; (void) cudaGetLastError(); return; }
        if (cudaMemset(d, 0, (size_t) kMpSlots * kMpGraphs * 8) != cudaSuccess) {
            (void) cudaFree(d);
            d = nullptr;
            on = false;
            (void) cudaGetLastError();
            return;
        }
        h.assign((size_t) kMpSlots * kMpGraphs, 0);
    }
    void stamp(int i, cudaStream_t cs) const {
        if (on && d != nullptr && base >= 0) strata::kernels::gpu_stamp(d, base * kMpSlots + i, cs);
    }
    void collect(int n_steps_run) {   // after the round's sync: the round graph and steps 1..n_steps_run-1
        if (!on || d == nullptr) return;
        if (cudaMemcpy(h.data(), d, h.size() * 8, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        for (int gi = 0; gi < n_steps_run && gi < kMpGraphs; ++gi) {
            const unsigned long long* s = h.data() + (size_t) gi * kMpSlots;
            const int k = gi == 0 ? 0 : 1;
            unsigned long long prev = s[0];
            if (prev == 0) continue;
            for (int i = 1; i < kMpSlots; ++i) {
                if (s[i] == 0 || s[i] < prev) continue;
                sum[k][i] += (double) (s[i] - prev);
                prev = s[i];
            }
            ++n[k];
        }
    }
    void report() {
        for (int k = 0; k < 2; ++k) {
            if (n[k] == 0) continue;
            std::string out;
            char b[96];
            double tot = 0;
            for (int i = 1; i < kMpSlots; ++i) {
                if (sum[k][i] <= 0) continue;
                tot += sum[k][i];
                std::snprintf(b, sizeof b, " %s %.3f", kMpNames[i], sum[k][i] / 1e6 / (double) n[k]);
                out += b;
            }
            std::fprintf(stderr, "strata mtp profile (%s, ms per graph over %lld):%s | total %.3f\n", k == 0 ? "round" : "step",
                         (long long) n[k], out.c_str(), tot / 1e6 / (double) n[k]);
            for (double& x : sum[k]) x = 0;
            n[k] = 0;
        }
    }
};
MtpProf g_mp;

// STRATA_VERIFY_NODES=1 also lists the draft graphs' nodes (kernel names on ROCm HIP Linux and CUDA)
void mtp_list_nodes(cudaGraph_t graph, const char* what) {
#if defined(STRATA_USE_HIP)
    if (std::getenv("STRATA_VERIFY_NODES") == nullptr || graph == nullptr) return;
    size_t nn = 0;
    if (hipGraphGetNodes(graph, nullptr, &nn) != hipSuccess) return;
    std::vector<hipGraphNode_t> nodes(nn);
    if (nn > 0 && hipGraphGetNodes(graph, nodes.data(), &nn) != hipSuccess) return;
    std::vector<std::pair<std::string, int>> kinds;
    for (hipGraphNode_t nd : nodes) {
        hipGraphNodeType ty{};
        if (hipGraphNodeGetType(nd, &ty) != hipSuccess) continue;
        std::string name = "type" + std::to_string((int) ty);
        if (ty == hipGraphNodeTypeKernel) {
            hipKernelNodeParams kp{};
            if (hipGraphKernelNodeGetParams(nd, &kp) == hipSuccess && kp.func != nullptr) {
                const char* fn = hipKernelNameRefByPtr(kp.func, nullptr);
                if (fn != nullptr) name = fn;
            }
        }
        bool found = false;
        for (auto& k : kinds)
            if (k.first == name) { ++k.second; found = true; break; }
        if (!found) kinds.push_back({name, 1});
    }
    std::fprintf(stderr, "strata mtp: the %s graph has %zu nodes:", what, nn);
    for (auto& k : kinds) std::fprintf(stderr, "\n %4d x %.110s", k.second, k.first.c_str());
    std::fprintf(stderr, "\n");
#elif !defined(STRATA_GPU_METAL)
    if (std::getenv("STRATA_VERIFY_NODES") == nullptr || graph == nullptr) return;
    size_t nn = 0;
    if (cudaGraphGetNodes(graph, nullptr, &nn) != cudaSuccess) return;
    std::vector<cudaGraphNode_t> nodes(nn);
    if (nn > 0 && cudaGraphGetNodes(graph, nodes.data(), &nn) != cudaSuccess) return;
    std::vector<std::pair<std::string, int>> kinds;
    for (cudaGraphNode_t nd : nodes) {
        cudaGraphNodeType ty{};
        if (cudaGraphNodeGetType(nd, &ty) != cudaSuccess) continue;
        std::string name = "type" + std::to_string((int) ty);
        if (ty == cudaGraphNodeTypeKernel) {
            cudaKernelNodeParams kp{};
            if (cudaGraphKernelNodeGetParams(nd, &kp) == cudaSuccess && kp.func != nullptr) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030
                const char* fn = nullptr;
                if (cudaFuncGetName(&fn, kp.func) == cudaSuccess && fn != nullptr) name = fn;
#endif
            }
        } else if (ty == cudaGraphNodeTypeMemcpy) {
            name = "memcpy";
        } else if (ty == cudaGraphNodeTypeMemset) {
            name = "memset";
        }
        bool found = false;
        for (auto& k : kinds)
            if (k.first == name) { ++k.second; found = true; break; }
        if (!found) kinds.push_back({name, 1});
    }
    std::fprintf(stderr, "strata mtp: the %s graph has %zu nodes:", what, nn);
    for (auto& k : kinds) std::fprintf(stderr, "\n %4d x %.110s", k.second, k.first.c_str());
    std::fprintf(stderr, "\n");
#else
    (void) graph;
    (void) what;
#endif
}

bool mtp_qfuse_hc_on() {
    // Only STRATA_QFUSE_HC (evaluated dynamically): gfx1101 keeps separate quantize unless explicitly enabled.
    if (const char* v = std::getenv("STRATA_QFUSE_HC")) return std::atoi(v) != 0;
#if defined(STRATA_USE_HIP)
    static std::atomic<int> per_dev[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int st = per_dev[dev].load(std::memory_order_relaxed);
    if (st == 0) {
        cudaDeviceProp p{};
        st = (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
              strata::kernels::gfx_arch_is_gfx12(p.gcnArchName)) ? 2 : 1;
        per_dev[dev].store(st, std::memory_order_relaxed);
    }
    return st == 2;
#else
    return false;
#endif
}

bool mtp_head_mix_multi_on() {
    return strata::core::resolve_fusion_flag("STRATA_HEAD_MIX_MULTI", /*fallback_mega_fuse=*/true);
}
}  // namespace

// The baseline UC16 BF16 reader admits the comparison. Neither mode
// changes the ordinary MTP graphs or the default batched prompt path.
MtpFrontTrial MtpDrafter::kv_only_trial() const {
#if defined(STRATA_USE_HIP) && defined(__linux__) && !defined(STRATA_HIP_GFX906)
    const auto trial = mtp_front_trial(std::getenv("STRATA_MTP_KV_ONLY_NO_INJECT"));
    if (trial != MtpFrontTrial::None && g_->n_embd == 2048 && g_->hc == 4 && g_->hc_lr == 256 &&
        strata::kernels::rdna_gr_up_exact_q8_supported(true))
        return trial;
#endif
    return MtpFrontTrial::None;
}

bool MtpDrafter::record_front(int T, int row0, const float* residual, cudaStream_t cs, std::string& err,
                              bool omit_injection, MtpFrontTrial* qkv_trial, bool* query_ready) {
    using namespace strata::kernels;
    if (g_ == nullptr || wt_ == nullptr || T < 1 || T > kFusedGrMaxT || row0 < 0 || !residual) {
        err = "mtp: record_front arguments out of range";
        return false;
    }
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const QsaShapes s = shapes_of(g);
    const int32_t* step = step_ + row0 * 4;
    const int32_t* pos = pos_ + row0 * NH;
    // --mtp-q4: each projection's format and weights for this pass (Q8_0 unless the Q4_0 copies exist)
    int wt_fc_embedding, wt_fc_hidden;
    const void* wp_fc_embedding = wq("fc_embedding.weight", wt_fc_embedding);
    const void* wp_fc_hidden = wq("fc_hidden.weight", wt_fc_hidden);
    try {
        // ---- the two input branches
        const WeightRef* we = wt_->find("token_embd.weight");
        if (!we) { err = "mtp: token_embd.weight is missing"; return false; }
        g_mp.stamp(0, cs);
        if (const NativeEmbed* ne = native_embed()) {   // plan v0.3 P6: the GGUF-form table
            ne->gather_dev(tok_, T, emb_, cs);
        } else {
            if (we->code_bits <= 0 || we->code_bits > 8 || (8 / we->code_bits) == 0 || we->group_elems <= 0) {
                err = "mtp: invalid token_embd quantization parameters";
                return false;
            }
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            embedding_gather_dev(codes, scales, offsets, tok_, T, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                 (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), emb_, cs);
        }
        native_qsa_rms_norm_weighted(emb_, f32("pre_fc_norm_embedding.weight"), en_, (int) N, T, EPS, cs);
        native_quantize_q8_1(en_, xq_, (int) N, T, cs);
        native_mmvq(wt_fc_embedding, wp_fc_embedding, xq_, e2_, (int) N, (int) N, T, cs);
        g_mp.stamp(1, cs);
        if (hnorm_stream_)   // --mtp-hnorm stream: one RMS per stream, each scaled by its slice of the weight
            native_qsa_rms_norm_grouped(residual, f32("pre_fc_norm_hidden.weight"), hn_, (int) N, (int) HC, (int) (T * HC), EPS, cs);
        else
            native_qsa_rms_norm_weighted(residual, f32("pre_fc_norm_hidden.weight"), hn_, (int) (HC * N), T, EPS, cs);
        for (int c0 = 0; c0 < T * HC; c0 += 8) {
            const int nc = (int) std::min<int64_t>(8, T * HC - c0);
            native_quantize_q8_1(hn_ + (size_t) c0 * N, xq_, (int) N, nc, cs);
            native_mmvq(wt_fc_hidden, wp_fc_hidden, xq_, h2_ + (size_t) c0 * N, (int) N, (int) N, nc, cs);
        }
        add_streams_broadcast(h2_, e2_, R_, N, (int) HC, T, cs);
        g_mp.stamp(2, cs);
        // ---- the attention hyper-connection
        const bool qfuse_hc = mtp_qfuse_hc_on();
        bool q8_attn = false;
        {
            const float* w_attn_norm = f32("attn_hyper_connection.hc_norm.weight");
            const uint16_t* w_attn_down = bf16("attn_hyper_connection.input_mix_weight_down.weight");
            const uint16_t* w_attn_up = bf16("attn_hyper_connection.input_mix_weight_up.weight");
            // Only explicit K/V-only captures omit this side output.
            // Keep the tensor lookup/check even when its data is not used.
            const uint16_t* w_attn_inj = bf16("attn_hyper_connection.block_inject_weight.weight");
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = w_attn_norm;
                fa[t].w_down = w_attn_down;
                fa[t].w_up = w_attn_up;
                fa[t].w_inject = omit_injection ? nullptr : w_attn_inj;
                fa[t].eps = EPS; fa[t].lo = lo_ + (size_t) t * (size_t) g.hc_lr; fa[t].rs = rs_ + (size_t) t * (size_t) HC;
                fa[t].inject_out = omit_injection ? nullptr : inj_ + (size_t) t * (size_t) HC;
                fa[t].mixed = mixed_ + (size_t) t * (size_t) N;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_attn = fused_gr_read_multi(fa, T, xn_, cs);
        }
        g_mp.stamp(3, cs);
        // ---- attention: K/V into the layer's own cache
        if (!q8_attn) native_quantize_q8_1(mixed_, xq_, (int) N, T, cs);
        const bool projected_query = project_kv(T, cs, qkv_trial);
        if (query_ready) *query_ready = projected_query;
        // #783 PR-d (stuchapin909): the T tokens' K norm, K/V rotation and K/V append each run once over all T rows
        // (every row is independent; the rope keeps its per-token positions). STRATA_NO_BATCH_KV_STEP=1 appends per token.
        const char* no_batch_kv_env = std::getenv("STRATA_NO_BATCH_KV_STEP");
        const bool no_batch_kv = no_batch_kv_env != nullptr && no_batch_kv_env[0] != '\0' && no_batch_kv_env[0] != '0';
        prepare_heads(HeadKind::Key, T, pos, nullptr, cs);
        // stored in the state's own format (#293 appended rotated INT8 K/V as Q4_0, into pools INT8 never has)
        if (!no_batch_kv && st_.kv_q4)
            kv_append_q4_steps(st_.k_q4, st_.v_q4, st_.page_table, step, 4, T, kcur_, vcur_, s, cs, &st_.host);
        else if (!no_batch_kv && st_.kv_int8)
            kv_append_q8_steps(st_.k_q, st_.v_q, st_.k_scale, st_.v_scale, st_.page_table, step, 4, kcur_, vcur_,
                               (int) (NKV * HD), T, s, cs, &st_.host);
        else
            for (int t = 0; t < T; ++t) {
                if (st_.kv_q4)
                    kv_append_q4_step(st_.k_q4, st_.v_q4, st_.page_table, step + t * 4, kcur_ + t * NKV * HD,
                                      vcur_ + t * NKV * HD, s, cs, &st_.host);
                else if (st_.kv_int8)
                    kv_append_q8_step(st_.k_q, st_.v_q, st_.k_scale, st_.v_scale, st_.page_table, step + t * 4,
                                      kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st_.host);
                else
                    kv_append_step(st_.k_pool, st_.v_pool, st_.page_table, step + t * 4, kcur_ + t * NKV * HD,
                                   vcur_ + t * NKV * HD, s, cs, &st_.host);
            }
        g_mp.stamp(4, cs);
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

bool MtpDrafter::project_kv(int tokens, cudaStream_t cs, MtpFrontTrial* qkv_trial) {
    using namespace strata::kernels;
    const int width = (int) g_->n_embd;
    const int rows = (int) (g_->n_head_kv * g_->head_dim);
    NativeMmvqProjection kv[3] = {{0, rows, nullptr, kcur_}, {0, rows, nullptr, vcur_}, {}};
    kv[0].weights = wq("self_attn.k_proj.weight", kv[0].type);
    kv[1].weights = wq("self_attn.v_proj.weight", kv[1].type);
    unsigned done = 0;
#if defined(STRATA_USE_HIP) && defined(__linux__) && !defined(STRATA_HIP_GFX906)
    if (qkv_trial && tokens == 1) {
        const auto mode = mtp_front_trial(std::getenv("STRATA_MTP_FUSE_QKV"));
        cudaDeviceProp props{};
        if (mode != MtpFrontTrial::None && cudaGetDeviceProperties(&props, device_) == cudaSuccess &&
            props.warpSize == 32 && gfx_arch_is(props.gcnArchName, "gfx1101")) {
            kv[2].rows = (int) (g_->n_head * 2 * g_->head_dim);
            kv[2].y = qfull_;
            kv[2].weights = wq("self_attn.q_proj.weight", kv[2].type);
            if (mtp_qkv_shape(tokens, width, rows, kv[2].rows, kv[0].type, kv[1].type, kv[2].type)) {
                if (mode == MtpFrontTrial::Candidate) done = native_mmvq_fused(kv, 3, xq_, width, 1, cs);
                if (mode == MtpFrontTrial::Reference || done == 7u) *qkv_trial = mode;
            }
        }
    }
#else
    (void) qkv_trial;
#endif
    if (tokens > 1 && kv[0].type == kv[1].type) done = native_mmvq_fused(kv, 2, xq_, width, tokens, cs);
    mtp_unfused_projections(done, 2, [&](int i) {
        native_mmvq(kv[i].type, kv[i].weights, xq_, kv[i].y, width, rows, tokens, cs);
    });
    // No query is marked ready unless its own projection was dispatched.
    return mtp_qkv_ready(done);
}

// Single-session and slot batches have the same projection layout. Only the
// fallback RoPE tables and the subsequent KV append depend on slot ownership.
void MtpDrafter::prepare_heads(HeadKind kind, int tokens, const int32_t* positions,
                                QsaState* const* states, cudaStream_t cs) {
    using namespace strata::kernels;
    const bool query = kind == HeadKind::Query;
    const int pitch = (int) g_->n_head;
    const int heads = query ? pitch : (int) g_->n_head_kv;
    const int dim = (int) g_->head_dim, rot = (int) shapes_of(*g_).n_rot;
    const int rows = tokens * heads;
    float* dst = query ? qcur_ : kcur_;
    const float* gamma = f32(query ? "self_attn.q_norm.weight" : "self_attn.k_norm.weight");
    const bool native = native_rope_enabled();
    if (native && native_norm_rope_usable(dim, rot)) {
        const RopePositionLayout layout = tokens > 1 && heads != pitch
            ? RopePositionLayout{heads, pitch} : RopePositionLayout{};
        native_qsa_rms_norm_rope(query ? qfull_ : dst, query ? 2 * dim : dim, gamma, dst,
                                 rows, dim, rot, EPS, rope_scaling(), positions, cs, layout);
    } else {
        if (query) {
            const size_t bytes = (size_t) dim * sizeof(float);
            if (cudaMemcpy2DAsync(dst, bytes, qfull_, 2 * bytes, bytes, rows, cudaMemcpyDeviceToDevice, cs) != cudaSuccess)
                throw std::runtime_error("Q/gate split failed");
        }
        native_qsa_rms_norm_weighted(dst, gamma, dst, dim, rows, EPS, cs);
        if (native && heads == pitch) {
            native_rope_apply(dst, dst, rows, dim, rot, rope_scaling(), positions, cs);
        } else {
            for (int t = 0; t < tokens; ++t) {
                float* row = dst + (size_t) t * heads * dim;
                const int32_t* pos = positions + (size_t) t * pitch;
                if (native) native_rope_apply(row, row, heads, dim, rot, rope_scaling(), pos, cs);
                else {
                    const auto& state = states ? *states[t] : st_;
                    if (!state.cos_tab || !state.sin_tab)
                        throw std::runtime_error("legacy MTP RoPE needs a session angle table");
                    rope_neox_apply(row, row, heads, dim, rot, state.cos_tab, state.sin_tab, pos, cs);
                }
            }
        }
    }
    if (st_.kv_rot) {
        fwht256_inplace_cuda(dst, rows, cs);
        if (!query) fwht256_inplace_cuda(vcur_, rows, cs);
    }
}

void MtpDrafter::project_attention_output(int tokens, cudaStream_t cs) {
    using namespace strata::kernels;
    const int heads = (int) g_->n_head, dim = (int) g_->head_dim;
    int type;
    const void* weights = wq("self_attn.o_proj.weight", type);
    if (!try_qsa_gate_q8_1(attn_, qfull_, attn32_, xq_, heads, dim, tokens, cs)) {
        native_qsa_gate_apply(attn_, qfull_, attn32_, tokens * heads, dim, cs);
        native_quantize_q8_1(attn32_, xq_, heads * dim, tokens, cs);
    }
    native_mmvq(type, weights, xq_, bo_, heads * dim, (int) g_->n_embd, tokens, cs);
}

bool MtpDrafter::record_rest(int step_row, MtpRowFlow flow, cudaStream_t cs, std::string& err, bool query_ready,
                             MtpFrontTrial* shared_q81, bool* published) {
    using namespace strata::kernels;
    if (g_ == nullptr || ss_ == nullptr || wt_ == nullptr || step_row < 0) {
        err = "mtp: record_rest arguments out of range";
        return false;
    }
    if (!decode_ready(err)) return false;   // this is the 512 experts' only reader
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = 1;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, NH = g.n_head, HD = g.head_dim;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const int32_t* step = step_ + step_row * 4;
    const int32_t* pos = pos_ + step_row * NH;
    // --mtp-q4: the q and o projections' format and weights (Q8_0 unless the Q4_0 copies exist)
    try {
        // ---- dense attention over every cell
        // The front's K/V append has finished. Q consumes the selected
        // packed row before the output projection reuses xq_ as scratch.
        const size_t selected = flow.front_row();
        const auto* q_input = xq_ + selected * native_q8_1_bytes((int) N);
        if (!query_ready) {
            int wt_q_proj;
            const void* wp_q_proj = wq("self_attn.q_proj.weight", wt_q_proj);
            native_mmvq(wt_q_proj, wp_q_proj, q_input, qfull_, (int) N, (int) (NH * 2 * HD), T, cs);
        }
        prepare_heads(HeadKind::Query, T, pos, nullptr, cs);
        g_mp.stamp(5, cs);
        const QsaAttnPools pools = qsa_attn_pools(st_);
        if (floor_on_ && m_floor_ != nullptr)   // KVA: the window (or every cell) from the first real draft cell on
            window_ids_floor(const_cast<int32_t*>(step), T, window_ > 0 ? (int) window_ : 0x7fffffff, ident_, cap_, m_floor_, cs);
        else if (window_ > 0) window_ids(const_cast<int32_t*>(step), T, (int) window_, ident_, cap_, cs);
        // STRATA_QSA_SPLIT_ATTN=1: the draft layer's attention over its window, split the same way
        const bool split_attn = strata::core::resolve_fusion_flag("STRATA_QSA_SPLIT_ATTN", /*fallback_mega_fuse=*/true);
        if (!(split_attn && qsa_decode_attn_split(qcur_, pools, ident_, step, cap_, s, attn_scratch_, (uint64_t) attn_scratch_floats_, attn_, T, cs)) &&
            !try_mtp_attn_live_chunks(qcur_, pools, ident_, step, cap_, s, attn_scratch_, attn_, cs))
            qsa_decode_attn_batch(qcur_, pools, ident_, step, cap_, s, attn_scratch_, attn_, T, cs);
        if (st_.kv_rot) fwht256_inplace_cuda(attn_, (int64_t) T * NH, cs);
        g_mp.stamp(6, cs);
        project_attention_output(T, cs);
        g_mp.stamp(7, cs);
        // ---- the MLP hyper-connection (the attention write folded in)
        const bool qfuse_hc = mtp_qfuse_hc_on();
        bool q8_mlp = false;
        {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                // The HC write gathers the accepted residual into output
                // row zero instead of needing a standalone row copy.
                fa[t].R = R_ + selected * HC * N; fa[t].R_out = R_; fa[t].apply = true;
                fa[t].bo_prev = bo_; fa[t].inj_prev = inj_ + selected * HC;
                fa[t].w_norm = f32("mlp_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16("mlp_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16("mlp_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("mlp_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj2_ + t * HC; fa[t].mixed = mixed_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = (native_experts_ ? hit_xq_ : xq_) + (size_t) t * (N / 32) * 36;
            }
            q8_mlp = fused_gr_read_multi(fa, T, xn_, cs);
        }
        g_mp.stamp(8, cs);
        // ---- MoE: router, the 512 resident experts, the shared expert (on a branch beside them on CUDA), the
        // combine, the write
        NativeSharedWeights nsw;
        nsw.gate_data = wq("mlp.shared_expert.gate_proj.weight", nsw.gate_type);
        nsw.up_data = wq("mlp.shared_expert.up_proj.weight", nsw.up_type);
        nsw.down_data = wq("mlp.shared_expert.down_proj.weight", nsw.down_type);
        nsw.q8_1 = xq_;   // the routed experts read hit_xq_
        if (q8_mlp && T == 1) nsw.x_q8_1 = native_experts_ ? hit_xq_ : xq_;
        const SForm none{};
        const bool need_bf16_x = !shared_expert_native_bf16_enabled();
        const char* fuse_head_gr_env = std::getenv("STRATA_FUSE_HEAD_GR");
        const bool fuse_head_gr = fuse_head_gr_env != nullptr && std::atoi(fuse_head_gr_env) != 0;
        const bool head_mix_multi_on = mtp_head_mix_multi_on();
        // the shared expert only reads mixed_ / xq_ and writes shared_: a branch beside the router and the routed
        // experts, joined before the combine (CUDA; HIP keeps one stream: STRATA_MTP_SHARED_BRANCH=0 does too)
        const bool branch_on = [&]() -> bool {
            if (side_ == nullptr || sh_fork_ == nullptr || sh_join_ == nullptr) return false;
            const char* v = std::getenv("STRATA_MTP_SHARED_BRANCH");
            return v != nullptr && std::atoi(v) != 0;
        }();
        cudaStream_t sh_cs = cs;
        if (branch_on) {
            if (cudaEventRecord(sh_fork_, cs) != cudaSuccess || cudaStreamWaitEvent(side_, sh_fork_, 0) != cudaSuccess) {
                err = "mtp: the shared expert's branch";
                return false;
            }
            sh_cs = side_;
        }
        auto shared_rows = [&]() {
            for (int t = 0; t < T; ++t) {
                if (need_bf16_x) f32_to_bf16_bulk(mixed_ + t * N, x_bf16_, N, sh_cs);
                shared_expert(nullptr, nullptr, x_bf16_, none, nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr,
                              none, nullptr, nullptr, nullptr, bf16("mlp.shared_expert_gate.weight"), sh_scratch_,
                              shared_ + t * N, N, g.n_ff, 32, sh_cs, mixed_ + t * N, &nsw);
            }
        };
        if (branch_on) {
            shared_rows();
            if (cudaEventRecord(sh_join_, side_) != cudaSuccess) { err = "mtp: the shared expert's branch"; return false; }
        }
        // #783 PR-c (stuchapin909): a multi-token window routes in two launches (one router GEMV reading the weight once,
        // one top-10 over all rows - each row bitwise the single-token call) and combines in one
        if (T > 1 && native_router_enabled() && g.n_expert == 512 && K == 10) {
            bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert, (int) N, (int) g.n_expert, T, cs);
            native_router_top10_multi(logits_, ids_, w_, T, cs);
        } else {
        for (int t = 0; t < T; ++t) {
            bf16_gemv_fp32_mmvf(mixed_ + t * N, bf16("mlp.gate.weight"), logits_ + t * g.n_expert, (int) N, (int) g.n_expert, cs);
            if (native_router_enabled() && g.n_expert == 512 && K == 10) native_router_top10(logits_ + t * g.n_expert, ids_ + t * K, w_ + t * K, cs);
            else router_top10(logits_ + t * g.n_expert, 1, (int) g.n_expert, (int) K, ids_ + t * K, w_ + t * K, cs);
        }
        }
        if (rr_res_ != nullptr && rr_margin_ > 0.0f && g.n_expert == 512 && K == 10) {
            try {
                native_route_resident(logits_, ids_, w_, rr_res_, T, rr_margin_, rr_lo_, rr_hi_, nullptr, cs);
            } catch (const std::exception& e) { err = std::string("mtp route-resident: ") + e.what(); return false; }
        }
        g_mp.stamp(9, cs);
        if (native_experts_) {
            moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) expert_layout_.bytes, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            if (!q8_mlp) native_quantize_q8_1(mixed_, hit_xq_, (int) N, T, cs);
            native_expert_grouped(expert_layout_, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_,
                                  (int64_t) T * K, (int64_t) T * K, hit_xq_, hit_scratch_, parts_, cs);
        } else {
            moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) strata::kernels::cpu::BLOB, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) T * N, cs);
            moe_grouped_s2(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) T * K, (int64_t) T * K, hit_xq_,
                           hit_xs_, hit_scratch_, parts_, cs);
        }
        g_mp.stamp(10, cs);
        if (branch_on) {
            if (cudaStreamWaitEvent(cs, sh_join_, 0) != cudaSuccess) { err = "mtp: the shared expert's join"; return false; }
        } else {
            // The native routed path already quantized this exact mixed_
            // vector. Its read-only input is live on this stream; an early
            // side-branch must never consume this step's not-yet-made input.
            const char* mode = std::getenv("STRATA_MTP_SHARE_Q81");
            if (flow.reuse_q8(native_experts_, branch_on)) nsw.x_q8_1 = hit_xq_;
            else if (mtp_reuse_routed_q81(mode, native_experts_, q8_mlp, branch_on)) {
                nsw.x_q8_1 = hit_xq_;
                strata::dispatch::note("mtp: shared routed Q8_1 serial");
            }
            shared_rows();
#if defined(STRATA_USE_HIP) && defined(__linux__) && !defined(STRATA_HIP_GFX906)
            if (shared_q81) {
                const bool known_projection = N == 2048 && nsw.gate_type == 8 && nsw.up_type == 8 &&
                    nsw.down_type == 8 && nsw.gate_data && nsw.up_data && nsw.down_data && hit_xq_;
                *shared_q81 = mtp_shared_q81_mode(mode, native_experts_, q8_mlp, branch_on, flow.direct, known_projection);
            }
#else
            (void) shared_q81;
#endif
        }
        g_mp.stamp(11, cs);
        const char* no_multi_gr_env = std::getenv("STRATA_NO_MULTI_GR");
        const bool no_multi_gr = no_multi_gr_env != nullptr && no_multi_gr_env[0] != '\0' && no_multi_gr_env[0] != '0';
        for (int t = 0; t < T; ++t) {
            if (!(T > 1 && native_moe_combine_enabled())) {
                if (native_moe_combine_enabled())
                    native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
                else
                    moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
            }
            if (!fuse_head_gr && no_multi_gr)
                gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
        }
        if (T > 1 && native_moe_combine_enabled())
            native_moe_combine_multi(parts_, w_, shared_, y_, N, K, T, cs);
        // #783 PR-g (stuchapin909): the T residual writes in one launch (each token's R, block output and injection are
        // its own, so doing them after the loop changes nothing)
        if (!fuse_head_gr && !no_multi_gr)
            gr_write_multi(R_, y_, inj2_, gs, R_, T, cs);
        g_mp.stamp(12, cs);
        // ---- the final mixer and the main model's head
        bool q8_head = false;
        if (fuse_head_gr) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = y_ + t * N; fa[t].inj_prev = inj2_ + t * HC;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].w_inject = nullptr;
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = dummy_inj_; fa[t].mixed = sample_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_head = fused_gr_read_multi(fa, T, xn_, cs);
        } else if (head_mix_multi_on) {
            // the window's rows in one read (STRATA_HEAD_MIX_MULTI=0 keeps gr_read per row): bitwise the same sums
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC; fa[t].mixed = sample_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_head = fused_gr_read_multi(fa, T, xn_, cs);
        } else {
            for (int t = 0; t < T; ++t)
                gr_read(R_ + (size_t) t * HC * N, f32("hyper_connection_mixer.hc_norm.weight"),
                        bf16("hyper_connection_mixer.input_mix_weight_down.weight"),
                        bf16("hyper_connection_mixer.input_mix_weight_up.weight"), nullptr, EPS, gs, own_gr_,
                        sample_ + t * N, dummy_inj_, cs);
        }
        g_mp.stamp(13, cs);
        if (!q8_head) native_quantize_q8_1(sample_, xq_, (int) N, T, cs);
        const bool sub = dhead_ != nullptr;
        if (!sub && head_ == nullptr) { err = "mtp: head weights missing"; return false; }
        const int64_t nv = sub ? n_dvocab_ : n_vocab_;
#if defined(STRATA_USE_HIP)
        if (dhead_q4_packed_ && !coupled_rec_ && !top2_env() && mtp_q4_fused_argmax_on()) {
            const char* order_flag = std::getenv("STRATA_MTP_Q4_ORDERED");
            const bool ordered = mtp_q4_packed::ordered_eligible(order_flag, (int) nv, T);
            if (ordered) {
                mtp_q4_packed::project_ordered_argmax_prob(dhead_, xq_, (int) nv, dvocab_,
                                                           head_logits_, out_ids_, probs_, cs);
            } else {
                mtp_q4_packed::project_argmax_prob(dhead_, xq_, (int) nv, T, sub ? dvocab_ : nullptr,
                                                  arg_scratch_, out_ids_, probs_, cs);
            }
            if (order_flag && (ordered || std::strcmp(order_flag, "0") == 0)) {
                // Selection at enqueue/capture, not evidence of completed drafts.
                static const int marker = std::fprintf(stderr, "strata mtp: packed Wave32 %s projection rows=%d\n",
                                                        ordered ? "ordered" : "fused", (int) nv);
                (void) marker;
            }
            g_mp.stamp(14, cs);
            g_mp.stamp(15, cs);
            return true;
        }
#endif
        project_draft_head((int) N, (int) nv, T, cs);
        g_mp.stamp(14, cs);
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        if (draft_ids_only()) {
            draft_mapped_argmax(head_logits_, T, (int) nv, dvocab_, arg_scratch_, out_ids_, cs);
            g_mp.stamp(15, cs);
            return true;
        }
#endif
        if (coupled_rec_) {
            // coupled draft sampling: the target's chain and Philox draw for the row that will verify this draft
            // (counter = this cell + 1, from its step record), penalties over the ring; T == 1 (full layer)
            if (m_q_ != nullptr)   // STRATA_SPEC_PROB: a draw from q with its own stream, and q's list for the verifier
                spec_draft_sample(head_logits_, (int) nv, sub ? dvocab_ : nullptr, sub ? dinv_ : nullptr, (int) n_vocab_,
                                  cparams_, cring_, kCoupledHistCap, coupled_j_, step, cscratch_, out_ids_, probs_, m_q_,
                                  spec_gate_pick(), spec_draft_temp_scale(), cs);
            else
                coupled_draft_sample(head_logits_, (int) nv, sub ? dvocab_ : nullptr, sub ? dinv_ : nullptr, (int) n_vocab_,
                                     cparams_, cring_, kCoupledHistCap, coupled_j_, step, cscratch_, out_ids_, probs_, cs);
            return true;
        }
        const char* qwen4_dh2_env = std::getenv("STRATA_QWEN4_DRAFT_HEAD2");
        const bool qwen4_draft_head2 = qwen4_dh2_env != nullptr && qwen4_dh2_env[0] == '1' && qwen4_dh2_env[1] == '\0';
        if (qwen4_draft_head2 && !coupled_rec_) {
            draft_head2_argmax_prob(head_logits_, T, (int) nv, sub ? dvocab_ : nullptr, arg_scratch_, out_ids_, probs_, cs);
        } else {
            if (argmax_rows_wanted()) {
                argmax_rows(head_logits_, T, (int) nv, arg_scratch_, out_ids_, cs);
            } else {
                SamplerParams sp;
                sp.greedy = true;
                sp.temperature = 0.0f;
                sample_tokens(head_logits_, T, (int) nv, nullptr, 0, sp, out_ids_, cs);
            }
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
            // Existing joined pairs already require a safe split-probability
            // route. The standalone experiment admits only a valid local
            // argmax and the same split subset reduction; no penalty or
            // distribution consumer may replace it.
            const bool serial_publish = flow.retain_tail && published && sub && dvocab_ &&
                !top2_env() && !mtp_distill::capture_path() && argmax_rows_wanted() && multi_block_head_ops();
            if (flow.pair_slot >= 0 && (!flow.retain_tail || serial_publish)) {
                draft_top_prob_publish(head_logits_, (int) nv, out_ids_, dvocab_, top_scratch_, tok_,
                                       m_out_ + flow.pair_slot, m_prob_ + flow.pair_slot, cs);
                if (published) *published = true;
            } else
#else
            (void) published;
#endif
                draft_top_prob(head_logits_, T, (int) nv, out_ids_, sub ? dvocab_ : nullptr, probs_, top_scratch_, cs);
        }
        g_mp.stamp(15, cs);
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

