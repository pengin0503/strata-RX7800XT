// Included by engine/src/core/layer.cpp inside namespace strata::core.
// Declared here because `qsa_layer` is defined above `block_layer_pre`, where the body lives.  The dump buffer
// is a plain host pointer and the copy is a graph node of whichever layer's capture is running, so the helper
// needs nothing from the layer it is called for beyond its index.
static void dump_slot(float* dump, const ModelGeometry& g, int64_t layer, const float* src, uint64_t off,
                      uint64_t n, void* stream);
bool qsa_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos, int32_t pos_base,               const QsaState& st, const QsaBuffers& b, const float* x, float* out, void* stream,               std::string& err, float* dump) {    using namespace strata::kernels;    const QsaShapes s = qsa_shapes(g);    const LayerView v(tables, layer);    const int64_t n_kv = pos + 1;    if (!x || !out || g.n_embd <= 0 || g.n_head <= 0 || g.n_head_kv <= 0 || g.head_dim <= 0) {        err = "qsa_layer: invalid input/output pointers or geometry";        return false;    }    /* P7 audit: RoPE reads cos/sin row pos_base + pos, and the table holds max_cells rows. */    if (st.max_cells <= 0 || pos < 0 || pos >= st.max_cells || pos_base < 0 || (int64_t) pos_base >= st.max_cells - pos) {        err = "qsa_layer: position is outside the RoPE table (" + std::to_string((long long) st.max_cells) + " rows)";        return false;    }    const int64_t cap = qsa_selection_width(kTopkMaxCells, s);
const bool nat_qsa = native_qsa_enabled();
const bool nat_rope = native_rope_enabled();
const auto rscale = rope_scaling();
const auto normalize_rotate = [&](float* data, const WeightRef* norm, int rows, int cols,
                                  const float* q_gate = nullptr) {
    try {
        if (nat_qsa && nat_rope && native_norm_rope_usable(cols, (int) s.n_rot)) {
            // Read the query half of each Q|gate row directly. The gate stays
            // intact for the output projection. K and index queries run in place.
            native_qsa_rms_norm_rope(q_gate ? q_gate : data, q_gate ? 2 * cols : cols,
                                     (const float*) norm->data, data, rows, cols, (int) s.n_rot,
                                     RMS_EPS, rscale, st.pos_dev, stream);
            return true;
        }
        if (q_gate) {
            const size_t bytes = (size_t) cols * sizeof(float);
            if (cudaMemcpy2DAsync(data, bytes, q_gate, 2 * bytes, bytes, rows, cudaMemcpyDeviceToDevice,
                                  (cudaStream_t) stream) != cudaSuccess) {
                err = "qsa_layer: the q/gate split failed";
                return false;
            }
        }
        if (nat_qsa) native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, RMS_EPS, stream);
        else rms_norm_weighted(data, (const float*) norm->data, rows, cols, RMS_EPS, stream);
        if (nat_rope) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rscale, st.pos_dev, stream);
        else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, st.pos_dev, stream);
        return true;
    } catch (const std::exception& error) {
        err = v.name("qsa_norm_rope") + ": " + error.what();
        return false;
    }
};
// ---- resolve every tensor by name, and REFUSE rather than reading a null.  `check_layer` has already
// asserted the shapes at load time; a missing name here is a wiring mistake.
const WeightRef* w_idxk = v.get("indexer.k_proj.weight");    const WeightRef* w_attnq = v.get("attn_q.weight");    const WeightRef* w_attnk = v.get("attn_k.weight");    const WeightRef* w_attnv = v.get("attn_v.weight");    const WeightRef* w_attno = v.get("attn_output.weight");    const WeightRef* w_idxq = v.get("indexer.q_proj.weight");    const WeightRef* w_qn = v.get("attn_q_norm.weight");    const WeightRef* w_kn = v.get("attn_k_norm.weight");    const WeightRef* w_iqn = v.get("indexer.q_norm.weight");    const WeightRef* w_ikn = v.get("indexer.k_norm.weight");    const char* missing = !w_idxk ? "indexer.k_proj.weight" : !w_attnq ? "attn_q.weight"                          : !w_attnk ? "attn_k.weight" : !w_attnv ? "attn_v.weight"                          : !w_attno ? "attn_output.weight" : !w_idxq ? "indexer.q_proj.weight"                          : !w_qn ? "attn_q_norm.weight" : !w_kn ? "attn_k_norm.weight"                          : !w_iqn ? "indexer.q_norm.weight" : !w_ikn ? "indexer.k_norm.weight" : nullptr;    if (missing) { err = v.name(missing) + " is missing"; return false; }    if (!w_idxk->data || !w_idxq->data || !w_qn->data || !w_kn->data || !w_iqn->data || !w_ikn->data) {        err = v.name("qsa_layer") + ": null weight data pointer";        return false;    }    if (!st.host_step || !st.host_pos || !st.step || !st.pos_dev) {        err = v.name("qsa_layer") + ": null step/pos state buffer";        return false;    }
// THE TWO BF16 PROJECTIONS: the arena holds them re-rounded to 2 B/elem, which is what `bf16_gemv` wants.
// Reading one as f32 would walk 2x its length inside the arena without faulting.
if (w_idxk->kind != WeightKind::Bf16InF32 || w_idxq->kind != WeightKind::Bf16InF32) {        err = v.name("indexer.*_proj.weight") + " must be engine form 1 (bf16); they are " +              std::to_string((int) w_idxk->kind) + " and " + std::to_string((int) w_idxq->kind);        return false;    }
// ---- 1. activation formats: launch only what this layer's weights actually consume
if (!w_attnk->native_data || !w_attnv->native_data || !w_attnq->native_data) {
    const bool need_q8_0 = (!w_attnk->native_data && (w_attnk->code_bits == 2 || !w_attnk->wants_q8k())) ||
                           (!w_attnv->native_data && (w_attnv->code_bits == 2 || !w_attnv->wants_q8k())) ||
                           (!w_attnq->native_data && (w_attnq->code_bits == 2 || !w_attnq->wants_q8k()));
    const bool need_q8_k = (!w_attnk->native_data && w_attnk->code_bits != 2 && w_attnk->wants_q8k()) ||
                           (!w_attnv->native_data && w_attnv->code_bits != 2 && w_attnv->wants_q8k()) ||
                           (!w_attnq->native_data && w_attnq->code_bits != 2 && w_attnq->wants_q8k());
    if (need_q8_k) quantize_q8_K(x, b.x_q8k, g.n_embd, stream);
    if (need_q8_0) quantize_q8_0(x, b.x_q8_0, g.n_embd, stream);
}
if (!native_bf16_projections) f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
// ---- 2. the step state: ONE H2D carries every per-token count the kernels need.  Nothing below passes a
// per-token scalar as an argument, which is what keeps this layer capturable.
//
// THE SOURCES ARE `st.host_step`/`st.host_pos`, WHICH LIVE AS LONG AS THE STATE DOES.  A stack array or a
// local vector here would be captured as a dangling POINTER and replayed as garbage - see the note in
// `layer.hpp`.  That is a silent failure, not a fault: the copy succeeds, the counts are wrong, and the
// token that comes out is plausible.
{
    const strata::kernels::QsaTokenLayout token(g.n_head);
    qsa_step_fill(st.host_step, pos, s);
    for (int64_t h = 0; h < g.n_head; ++h) st.host_pos[h] = (int32_t) (pos_base + pos);
    int32_t* mapped = nullptr;
    if (g_publish_kernel && cudaHostGetDevicePointer((void**) &mapped, st.host_pos, 0) == cudaSuccess) {
        strata::kernels::copy_i32_from_mapped(st.pos_dev, mapped, token.words, stream);
    } else {
        if (g_publish_kernel) (void) cudaGetLastError();
        if (cudaMemcpyAsync(st.pos_dev, st.host_pos, token.words * sizeof(int32_t), cudaMemcpyHostToDevice,
                            (cudaStream_t) stream) != cudaSuccess) {
            err = "qsa_layer: the step-state upload failed";
            return false;
        }
    }
}
// ---- 3. the indexer's RAW key
project_bf16(x, b.x_bf16, (const uint16_t*) w_idxk->data, b.idx_raw, g.n_embd, g.idx_key_dim, false, stream);
// ---- 4. K and V, in Q8_K, then norm and rotate K only
SForm f_k, f_v, f_o, f_q;    if (!sform_of(*w_attnk, f_k, {v, "attn_k.weight"}, err)) return false;    if (!sform_of(*w_attnv, f_v, {v, "attn_v.weight"}, err)) return false;    if (!sform_of(*w_attno, f_o, {v, "attn_output.weight"}, err)) return false;    if (!sform_of(*w_attnq, f_q, {v, "attn_q.weight"}, err)) return false;    Planes p_k, p_v, p_o, p_q;    if (!plane_ptrs(*w_attnk, {v, "attn_k.weight"}, p_k, err)) return false;    if (!plane_ptrs(*w_attnv, {v, "attn_v.weight"}, p_v, err)) return false;    if (!plane_ptrs(*w_attno, {v, "attn_output.weight"}, p_o, err)) return false;    if (!plane_ptrs(*w_attnq, {v, "attn_q.weight"}, p_q, err)) return false;
// k and v, with the activation THIS layer's tensors ask for.  Both are K-quants in every QSA layer of this
// artifact, but the dispatch is here for the same reason it is in `gdn_layer`: the pack decides per tensor,
// and "it happens to be uniform here" is the assumption that was wrong for `attn_q`.
if (!gemv_quantized(*w_attnk, p_k, f_k, b.x_q8_0, b.x_q8k, b.kcur, g.n_embd, g.n_head_kv * g.head_dim,                        {v, "attn_k.weight"}, stream, err, x)) return false;
    if (!gemv_quantized(*w_attnv, p_v, f_v, b.x_q8_0, b.x_q8k, b.vcur, g.n_embd, g.n_head_kv * g.head_dim,                        {v, "attn_v.weight"}, stream, err, x, w_attnk->native_data && w_attnv->native_data)) return false;    dump_slot(dump, g, layer, b.vcur,                            (uint64_t) 2 * g.n_embd + 2 * g.hc + (uint64_t) g.n_head * g.head_dim,                            (uint64_t) g.n_head_kv * g.head_dim, stream);
    if (!normalize_rotate(b.kcur, w_kn, (int) g.n_head_kv, (int) g.head_dim)) return false;
// ---- 5. into the cache, and the indexer's append (which pools AND rotates on a block completion).
// EVERY ENTRY POINT FROM HERE ON IS THE CAPTURABLE ONE: the per-token counts come from `st.step` and every
// launch is sized from a capacity in `st`/`b`, so this sequence can be captured and replayed.  The
// host-scalar wrappers would be correct here today and silently wrong in a graph.
if (st.kv_hybrid) {
    // K8V4: V is always rotated (kv_q4.hpp's H); with opt-in STRATA_KV_ROT=1 (default off, dKLD=0.0 when off),
    // K and Q are also Hadamard-rotated (<Hq, Hk> = <q, k>) before INT8 K quantization, and the output - a mix
    // of rotated values - is rotated back after attention. Each append/gather call folds the unused half's lanes
    // onto the used pool (a bit-identical duplicate write), so no kernel variants exist.
    // Streamed (--kv-resident), each half also writes its part of the host copy (kv_hybrid_*_half).
    if (st.kv_rot || g_kv_int8_rot)
        strata::kernels::fwht256_inplace_cuda(b.kcur, g.n_head_kv, stream);
    strata::kernels::fwht256_inplace_cuda(b.vcur, g.n_head_kv, stream);
    const strata::kernels::KvHostPools hk = strata::kernels::kv_hybrid_k_half(st.host),
                                       hv = strata::kernels::kv_hybrid_v_half(st.host);
    const bool mirror = st.host.present();
    kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, st.step, b.kcur, b.kcur, s, stream,
                      mirror ? &hk : nullptr);
    strata::kernels::kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, st.step, b.vcur, b.vcur, s, stream,
                                       mirror ? &hv : nullptr);
} else {
if (st.kv_rot) {   // rotated K and V (kv_q4.hpp): Q4_0, and INT8 with STRATA_KV_ROT=1
    strata::kernels::fwht256_inplace_cuda(b.kcur, g.n_head_kv, stream);
    strata::kernels::fwht256_inplace_cuda(b.vcur, g.n_head_kv, stream);
}
if (st.kv_q4) {
    strata::kernels::kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, st.step, b.kcur, b.vcur, s, stream, &st.host);
} else if (st.kv_int8) kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, st.step, b.kcur, b.vcur, s, stream, &st.host);    else kv_append_step(st.k_pool, st.v_pool, st.page_table, st.step, b.kcur, b.vcur, s, stream, &st.host); } /* not K8V4 */    {        const uint64_t nvk = (uint64_t) g.n_head_kv * g.head_dim;        const uint64_t base = (uint64_t) 2 * g.n_embd + 2 * g.hc + (uint64_t) g.n_head * g.head_dim + 2 * nvk + 8;        if (!st.kv_int8 && !st.kv_hybrid) dump_slot(dump, g, layer, (const float*) st.k_pool, base, nvk / 2, stream);        if (!st.kv_int8 && !st.kv_hybrid) dump_slot(dump, g, layer, (const float*) st.v_pool, base + nvk / 2, nvk / 2, stream);        dump_slot(dump, g, layer, b.vcur, base + nvk, nvk, stream);        dump_slot(dump, g, layer, b.kcur, base + 2 * nvk, nvk, stream);    }    {        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};        if (native_qsa_indexer_enabled()) {
    try {
        native_qsa_indexer_append(b.idx_raw, st.step + kStepPos, pos_base,
            (const float*) w_ikn->data, RMS_EPS, ib, s, st.max_cells, rscale, stream);
    } catch (const std::exception& error) { err = v.name("native_indexer") + ": " + error.what(); return false; }
} else indexer_key_append(b.idx_raw, st.pos_dev, pos_base, (const float*) w_ikn->data, RMS_EPS, ib, s,
                          st.cos_tab, st.sin_tab, stream);    }
// ---- 6. the query projection, and the HALF-SPLIT into q and gate.
//
// **`attn_q` IS *NOT* ALWAYS Q2_0.**  It is Q2_0 on TWO of the twelve QSA layers, Q3_K on six and IQ4_XS on
// four, and this line used to call `s2_gemv_q8` unconditionally - so TEN of the twelve layers decoded an
// S4 code plane with a Q8_0 activation.  Both are "a quantized activation", both produce a plausible
// vector, and the difference is 0.6-1.4%.
if (!gemv_quantized(*w_attnq, p_q, f_q, b.x_q8_0, b.x_q8k, b.q_full, g.n_embd, g.n_head * 2 * g.head_dim,                        {v, "attn_q.weight"}, stream, err, x, w_attnv->native_data && w_attnq->native_data)) return false;
if (!normalize_rotate(b.qcur, w_qn, (int) g.n_head, (int) g.head_dim, b.q_full)) return false;
// ---- 7. the indexer's query, then norm and rotate it
project_bf16(x, b.x_bf16, (const uint16_t*) w_idxq->data, b.q_idx, g.n_embd, g.idx_q_heads * g.idx_key_dim,
             false, stream);
if (!normalize_rotate(b.q_idx, w_iqn, (int) g.idx_q_heads, (int) g.idx_key_dim)) return false;
// ---- 8. score, select, gather, attend.  `max_blocks` and `cap` are CAPACITIES from the state, not this
// token's counts: a grid or a shared-memory size that follows the sequence length is baked into a captured
// graph, and the kernels guard for the surplus.    const
int64_t max_blocks = (st.max_cells / s.idx_block) + 2;
    if (g_fast_select) {
        // Plan v0.3 P7: block-level FP32 scores and a radix selection over blocks (qsa_select.hpp).
        qsa_block_scores(st.idx_pooled, st.idx_dead, b.q_idx, st.step, 1, max_blocks, s, b.cell_scores, stream);
        qsa_block_topk(b.cell_scores, st.step, 1, max_blocks, cap, s, b.ids, stream);
    } else {
    qsa_index_step(st.idx_pooled, b.q_idx, nullptr, s, st.step, max_blocks, b.cell_scores, stream);    topk_512_step(b.cell_scores, s, cap, st.step, b.ids, stream);
    }
    // KV streaming: every block the selection names is made resident before anything reads it
    qsa_kv_resolve(st, g, b.ids, st.step, 1, cap, stream);
    if (st.kv_rot || (st.kv_hybrid && g_kv_int8_rot)) strata::kernels::fwht256_inplace_cuda(b.qcur, g.n_head, stream);   // <Hq, Hk> = <q, k>
    if (g_fast_attn && !native_flash_attn_short && dump == nullptr) {
        const strata::kernels::QsaAttnPools pools = qsa_attn_pools(st);
        strata::kernels::qsa_decode_attn_step(b.qcur, pools, b.ids, st.step, cap, s, b.attn_scratch, b.attn, stream);
    } else {
    if (st.kv_hybrid) {
        kv_gather_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, b.ids, st.step, cap, s,
                          b.k_scratch, b.k_scratch, stream);
        strata::kernels::kv_gather_q4_step(st.v_q4, st.v_q4, st.page_table, b.ids, st.step, cap, s,
                                           b.v_scratch, b.v_scratch, stream);
    }
    else if (st.kv_q4) strata::kernels::kv_gather_q4_step(st.k_q4, st.v_q4, st.page_table, b.ids, st.step, cap, s, b.k_scratch, b.v_scratch, stream);
    else if (st.kv_int8) kv_gather_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, b.ids, st.step, cap, s,                                 b.k_scratch, b.v_scratch, stream);
    else kv_gather_step(st.k_pool, st.v_pool, st.page_table, b.ids, st.step, cap, s, b.k_scratch, b.v_scratch,                   stream);
    if (native_flash_attn_short) {
    if (st.max_cells < 1 || st.max_cells > 256 || !st.attention_status || !st.host_step) {
        err = v.name("native_flash_attn") + ": short adapter requires context <=256 and persistent status storage";
        return false;
    }
    try {
        native_flash_attn_short_step(b.qcur, b.k_scratch, b.v_scratch, st.step, cap,
            (int) st.max_cells, s, b.attn, st.attention_status, nullptr, stream);
    } catch (const std::exception& error) { err = v.name("native_flash_attn") + ": " + error.what(); return false; }
    if (cudaMemcpyAsync(st.host_step + kStepCount, st.attention_status, sizeof(int32_t),
                        cudaMemcpyDeviceToHost, (cudaStream_t) stream) != cudaSuccess) {
        err = v.name("native_flash_attn") + ": status readback failed"; return false;
    }
} else qsa_attend_step(b.qcur, b.k_scratch, b.v_scratch, st.step, cap, s, b.attn, nullptr, stream);
    }
    if (st.kv_rot || st.kv_hybrid) strata::kernels::fwht256_inplace_cuda(b.attn, g.n_head, stream);   // the output back: H is self-inverse
    dump_slot(dump, g, layer, b.attn, (uint64_t) 2 * g.n_embd + 2 * g.hc,                            (uint64_t) g.n_head * g.head_dim, stream);    {        const uint64_t vs = (uint64_t) 2 * g.n_embd + 2 * g.hc + (uint64_t) g.n_head * g.head_dim +                            (uint64_t) 2 * g.n_head_kv * g.head_dim;        dump_slot(dump, g, layer, (const float*) b.v_scratch, vs,                            (uint64_t) g.n_head_kv * g.head_dim / 2, stream);        dump_slot(dump, g, layer, (const float*) b.ids, vs + (uint64_t) g.n_head_kv * g.head_dim / 2, 4, stream);        dump_slot(dump, g, layer, (const float*) st.step,                            vs + (uint64_t) g.n_head_kv * g.head_dim / 2 + 4, 4, stream);    }
// ---- 9. Native output projection consumes the gate directly in Q8_1.
bool packed_gate = false;
try {
    if (nat_qsa) {
        if (w_attno->native_data && w_attno->ne0 == g.n_head * g.head_dim && w_attno->ne1 == g.n_embd)
            packed_gate = try_qsa_gate_q8_1(b.attn, b.q_full, b.attn32, w_attno->native_q8_1,
                                            (int) g.n_head, (int) g.head_dim, 1, stream);
        if (!packed_gate)
            native_qsa_gate_apply(b.attn, b.q_full, b.attn32, (int) g.n_head, (int) g.head_dim, stream);
    } else {
        qsa_gate_apply_f32(b.attn, b.q_full, s, b.attn32, stream);
    }
} catch (const std::exception& error) { err = v.name("qsa_gate") + ": " + error.what(); return false; }
if (w_attno->native_data) {
    if (!gemv_quantized(*w_attno, p_o, f_o, nullptr, b.attn_q8k, out,
                        g.n_head * g.head_dim, g.n_embd, {v, "attn_output.weight"}, stream, err,
                        b.attn32, packed_gate)) return false;
} else {
    quantize_q8_K(b.attn32, b.attn_q8k, g.n_head * g.head_dim, stream);
    s_gemv_q8k_split(b.attn_q8k, p_o.codes, p_o.scales, p_o.offset, out,
                    g.n_head * g.head_dim, g.n_embd, f_o, stream);
}
return true;
}
// ================================ THE DOORBELL ================================
namespace {}
// namespace
uint64_t doorbell_init(const ModelGeometry& g, int64_t k, Doorbell& db) {
    db = Doorbell{};
    if (g.n_embd <= 0 || k <= 0 ||
        (uint64_t) g.n_embd > (std::numeric_limits<size_t>::max)() / 8 ||
        (uint64_t) k > (std::numeric_limits<size_t>::max)() / 8) {
        return 0;
    }
    db.n_embd = g.n_embd;
    db.k = k;
    // Coalesce all 5 mapped pinned fields into a single cache-line-aligned allocation (saves 4 ROCm GPUVM mappings
    // and keeps h_seq / h_flag on separate 64-byte cache lines on Ryzen 7 9700X).
    auto align64 = [](size_t n) noexcept -> size_t { return (n + 63u) & ~size_t(63u); };
    const size_t off_x   = 0;
    const size_t off_ids = off_x + align64((size_t) g.n_embd * 4);
    const size_t off_w   = off_ids + align64((size_t) k * 4);
    const size_t off_seq = off_w + align64((size_t) k * 4);
    const size_t off_flg = off_seq + 64u;
    const size_t total   = off_flg + 64u;
    void* h_base = nullptr;
    void* d_base = nullptr;
    if (cudaHostAlloc(&h_base, total, cudaHostAllocMapped) != cudaSuccess) {
        std::fprintf(stderr, "doorbell_init: cudaHostAlloc(coalesced %zu B) failed\n", total);
        return 0;
    }
    if (cudaHostGetDevicePointer(&d_base, h_base, 0) != cudaSuccess) {
        std::fprintf(stderr, "doorbell_init: cudaHostGetDevicePointer(coalesced) failed\n");
        (void) cudaFreeHost(h_base);
        return 0;
    }
    std::memset(h_base, 0, total);
    auto* hb = static_cast<uint8_t*>(h_base);
    auto* dbp = static_cast<uint8_t*>(d_base);
    db.h_x_f = reinterpret_cast<float*>(hb + off_x);        db.d_x_f = reinterpret_cast<float*>(dbp + off_x);
    db.h_ids = reinterpret_cast<int32_t*>(hb + off_ids);    db.d_ids = reinterpret_cast<int32_t*>(dbp + off_ids);
    db.h_weights = reinterpret_cast<float*>(hb + off_w);    db.d_weights = reinterpret_cast<float*>(dbp + off_w);
    db.h_seq = reinterpret_cast<uint32_t*>(hb + off_seq);   db.d_seq = reinterpret_cast<uint32_t*>(dbp + off_seq);
    db.h_flag = reinterpret_cast<uint32_t*>(hb + off_flg);  db.d_flag = reinterpret_cast<uint32_t*>(dbp + off_flg);
    return (uint64_t) total;
}
void doorbell_free(Doorbell& db) {
    if (db.h_x_f) (void) cudaFreeHost(db.h_x_f);
    db = Doorbell{};
}
void doorbell_reset(const Doorbell& db) {
    if (db.h_seq) *db.h_seq = 0;
    if (db.h_flag) *(volatile uint32_t*) db.h_flag = 0;
}
// ================================ THE TWO ENDS OF A TOKEN ================================
bool embed_row(const WeightTable& tables, const ModelGeometry& g, int64_t token, float* out_dev,
               void* stream, std::string& err) {
    if (const NativeEmbed* ne = native_embed()) {   // plan v0.3 P6: the GGUF-form table (IQ model files)
        if (token < 0 || out_dev == nullptr) { err = "embed_row: invalid token or output"; return false; }
        ne->gather_one(token, out_dev, stream);
        return true;
    }
    const WeightRef* w = tables.find(EMBEDDING_NAME);
    if (w == nullptr) { err = "token_embd.weight is missing"; return false; }
    if (w->code_bits != 2 && w->code_bits != 4 && w->code_bits != 8) {
        err = "embed_row: token_embd.weight is not an S2/S4/S8 tensor";
        return false;
    }
    if (w->codebook_iq4nl) {
        err = "embed_row: an IQ4NL embedding is not supported";
        return false;
    }
    if (w->data == nullptr || out_dev == nullptr || w->ne0 <= 0 || w->ne1 <= 0 ||
        w->ne0 != g.n_embd || w->group_elems <= 0 ||
        w->ne0 % w->group_elems != 0 || w->ne0 % (8 / w->code_bits) != 0) {
        err = "embed_row: invalid embedding pointers, dimensions or group size";
        return false;
    }
    if (token < 0 || token >= w->ne1) {
        err = "embed_row: token " + std::to_string(token) + " is outside 0.." + std::to_string(w->ne1 - 1);
        return false;
    }

    const uint64_t row_codes = (uint64_t) (w->ne0 / (8 / w->code_bits));
    const uint64_t row_groups = (uint64_t) (w->ne0 / w->group_elems);
    const uint64_t rows = (uint64_t) w->ne1;
    // Division-based checks avoid overflow in rows * row_bytes and reject partial
    // code/group rows before any device pointer arithmetic.
    if (w->codes_bytes > w->bytes || w->scales_bytes > w->bytes - w->codes_bytes ||
        w->offset_bytes != w->bytes - w->codes_bytes - w->scales_bytes ||
        w->codes_bytes % row_codes != 0 || w->codes_bytes / row_codes != rows ||
        w->codes_bytes % alignof(float) != 0 || w->scales_bytes % sizeof(float) != 0 ||
        (w->scales_bytes / sizeof(float)) % row_groups != 0 ||
        (w->scales_bytes / sizeof(float)) / row_groups != rows ||
        w->has_offset != (w->offset_bytes != 0) ||
        (w->has_offset && w->offset_bytes != w->scales_bytes)) {
        err = "embed_row: embedding planes do not match the loaded tensor shape";
        return false;
    }

    const auto* codes = static_cast<const uint8_t*>(w->data);
    const auto* scales = reinterpret_cast<const float*>(codes + w->codes_bytes);
    const auto* offsets = w->has_offset ? reinterpret_cast<const float*>(codes + w->codes_bytes + w->scales_bytes)
                                       : nullptr;
    const uint64_t group_offset = (uint64_t) token * row_groups;
    strata::kernels::embedding_gather(codes + (uint64_t) token * row_codes, scales + group_offset,
                                       offsets ? offsets + group_offset : nullptr, w->ne0,
                                       w->code_bits, w->code_bias, w->group_elems, out_dev, stream);
    return true;
}
bool lm_head_mix(const WeightTable& tables, const ModelGeometry& g, const BlockBuffers& bb,
                 void* stream, std::string& err) {
    const WeightRef* wn = tables.find("output_hc_norm.weight");
    const WeightRef* wd = tables.find("output_hc_down.weight");
    const WeightRef* wu = tables.find("output_hc_up.weight");
    if (!wn || !wd || !wu || !wn->data || !wd->data || !wu->data || !bb.R || !bb.mixed || !bb.inject) {
        err = "lm_head: an output_hc_* weight or residual buffer is missing";
        return false;
    }
    if (wn->kind != WeightKind::F32 || wd->kind != WeightKind::Bf16InF32 ||
        wu->kind != WeightKind::Bf16InF32) {
        err = "lm_head: the output_hc_* weights have the wrong engine forms";
        return false;
    }
    const strata::kernels::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    strata::kernels::gr_read(bb.R, (const float*) wn->data, (const uint16_t*) wd->data,
                            (const uint16_t*) wu->data, nullptr, RMS_EPS, gs, bb.gr,
                            bb.mixed, bb.inject, stream);
    return true;
}

bool lm_head(const WeightTable& tables, const ModelGeometry& g, const BlockBuffers& bb,
             float* logits, void* stream, std::string& err) {
    if (!logits || g.n_embd <= 0) { err = "lm_head: invalid logits buffer or n_embd"; return false; }
    const WeightRef* wo = tables.find("output.weight");
    if (!wo) { err = "output.weight is missing"; return false; }
    strata::kernels::SForm form;
    Planes planes;
    if (!sform_of(*wo, form, "output.weight", err) ||
        !plane_ptrs(*wo, "output.weight", planes, err)) return false;
    if (g.n_embd % Q8K_ELEMS_PER_BLOCK != 0) {
        err = "lm_head: n_embd is not a multiple of 256";
        return false;
    }
    if (!lm_head_mix(tables, g, bb, stream, err)) return false;
    strata::kernels::quantize_q8_K(bb.mixed, bb.head_q8k, g.n_embd, stream);
    return gemv_quantized(*wo, planes, form, bb.head_q8k, bb.head_q8k, logits,
                          g.n_embd, wo->ne1, "output.weight", stream, err);
}
// ================================ ONE WHOLE BLOCK ================================
uint64_t block_buffers_bytes(const ModelGeometry& g) {    const strata::kernels::GrShapes s{g.n_embd, g.hc, g.hc_lr};    uint64_t n = 0;    n += (uint64_t) g.hc * g.n_embd * 4;
// R
n += (uint64_t) g.n_embd * 4;
// mixed
n += (uint64_t) g.n_embd * 4;
// block_out
n += (uint64_t) g.hc * 4;
// inject
n += (uint64_t) g.hc * 4 * 2 + 32;
// inject2, gr_rs
n += q8k_bytes(g.n_embd);
// head_q8k
n += strata::kernels::gr_workspace_bytes(s);    return align_up16(n) + 256;}
uint64_t block_buffers_init(const ModelGeometry& g, void* base, BlockBuffers& b) {    const strata::kernels::GrShapes s{g.n_embd, g.hc, g.hc_lr};    Cursor c{(uint8_t*) base};    b.R = c.take<float>((uint64_t) g.hc * g.n_embd);    b.mixed = c.take<float>((uint64_t) g.n_embd);    b.block_out = c.take<float>((uint64_t) g.n_embd);    b.inject = c.take<float>((uint64_t) g.hc);    b.inject2 = c.take<float>((uint64_t) g.hc);    b.gr_rs = c.take<float>((uint64_t) g.hc);    b.head_q8k = c.take_bytes(q8k_bytes(g.n_embd));    uint8_t* grw = c.take_bytes(strata::kernels::gr_workspace_bytes(s));    strata::kernels::gr_workspace_init(s, grw, b.gr);    return c.used;}
// ---- THE HALF-LEVEL C1 ORACLE.  `dump` is a HOST buffer of `2 * n_embd + 2 * hc + n_head * head_dim` floats
// per layer; this enqueues one slice of it as a device-to-host copy.  **IT RUNS INSIDE THE CAPTURE**, which is
// the point: the copy becomes a node of that layer's graph and replays with it, so the layer functions stay one
// function each and no per-layer plumbing reaches `generate.cpp`.  A null `dump` is the default and skips the
// enqueue entirely, so the fast path records no extra node.
uint64_t dump_stride_floats(const ModelGeometry& g) {
    // Layout per layer, all in floats:
    //   [0, 2*n_embd)                     the two halves' block_out
    //   [2*n_embd, +2*hc)                 the two halves' inject
    //   [+NH*HD)                          the QSA pre-gate attention
    //   [+2*NKV*HD)                       the QSA RAW vcur  (as floats)
    //   [+NKV*HD/2)                       the gathered v_scratch, as fp16 pairs
    //   [+4) [+4)                         ids[0..3], then step[0..3]
    //   [+NKV*HD/2)                       the v_pool prefix, as fp16 pairs
    //   [+NKV*HD)                         the post-norm POST-ROPE kcur
    // The last four are what separate a wrong projection from a wrong pool round trip.
    const uint64_t nvk = (uint64_t) g.n_head_kv * g.head_dim;
    return (uint64_t) 2 * g.n_embd + (uint64_t) 2 * g.hc + (uint64_t) g.n_head * g.head_dim + 5 * nvk + 8;
}
static void dump_slot(float* dump, const ModelGeometry& g, int64_t layer, const float* src, uint64_t off,
                      uint64_t n, void* stream) {
    if (dump == nullptr || src == nullptr || n == 0 || layer < 0) return;
    cudaMemcpyAsync(dump + (size_t) layer * dump_stride_floats(g) + off, src, n * sizeof(float),
                    cudaMemcpyDeviceToHost, (cudaStream_t) stream);
}
static void dump_half(const BlockBuffers& bb, const ModelGeometry& g, int64_t layer, const float* src,
                      uint64_t off, uint64_t n, void* stream) {
    dump_slot(bb.dump, g, layer, src, off, n, stream);
}
bool block_layer_pre(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos,                     int32_t pos_base, const GdnBuffers& gb, const QsaState& qst, const QsaBuffers& qb,                     const MoEBuffers& mb, int64_t k, const BlockBuffers& bb, void* stream, std::string& err,                     const Doorbell* db, const PleRun* ple, int half, int stage_prefix) {
    // ================================ THE PLE, AT LAYER 1 ONLY ================================
    //
    // **THIS IS THE CALL WHOSE ABSENCE FAILED GATE C1.**  Layer 1 carries the six `blk.1.ple_*` tensors and no
    // other layer does; every part of the module was built and parity-tested and none of it was reachable from
    // here.  The block's output is `hidden + gated + silu(conv)` on the RESIDUAL STACK ITSELF, so it is a
    // residual update applied BEFORE layer 1's own `gr_read` - which is what the architecture means by the
    // gathered rows arriving "before layer 2".
    //
    // **THE HASH AND THE GATHER ARE *NOT* HERE, AND THAT IS THE WHOLE REASON `ple_stage_token` EXISTS.**  Both
    // are HOST operations - the hash is 64-bit multiply/xor that `qwen4exp.cpp` says is host-side because "ggml
    // has no int64 and no xor", and the table is a host mapping.  This function is CAPTURED, so anything host
    // side in it runs ONCE, at capture time, and the graph then replays that result for every token: the engine
    // would gather the capture-time token's rows forever and produce a perfectly finite, perfectly stable,
    // completely wrong answer.  It is the same bug as the doorbell's cloned literal, and it is silent.
    //
    // So the driver calls `ple_stage_token` once per token, BEFORE the graphs, and what is captured here is only
    // the device half: `ple_block` reading `emb_dev`, and the history shift.
    const bool fused = g_fused_gr && stage_prefix == 0 && half == 0 &&
                       strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr);
    const bool run0 = stage_prefix > 0 ? (stage_prefix >= 1) : (half == 0 || half == 1);
    // layer-1's FFN write has not been applied to R yet - unless a control vector follows it, which needs R
    bool pending_ffn = fused && layer > 0 && !strata::kernels::cvec().covers(layer - 1);
    if (ple != nullptr && ple->ready() && layer == 1 && run0) {
        if (pending_ffn) {
            const strata::kernels::GrShapes gs0{g.n_embd, g.hc, g.hc_lr};
            gr_write(bb.R, bb.block_out, bb.inject2, gs0, bb.R, stream);
            pending_ffn = false;
        }
        strata::kernels::PleOut po;
        // Exports must not alias the block's internal workspace. The previous diagnostic views used a
        // different layout inside that workspace: exporting gated values overwrote normalized values
        // before the latter were copied to history. Allocate only the one export the recurrence needs.
        po.normalized = (float*) ((uint8_t*) ple->scratch + strata::kernels::ple_block_scratch_bytes());
        // `result` IS THE RESIDUAL, in place: the block computes `hidden[i] + gated[i] + conv[i]` elementwise,
        // so reading and writing `R` at the same index is well-defined.
        po.result = bb.R;
        try {
            strata::kernels::ple_block(ple->emb_dev, bb.R, ple->hist, ple->w, po, ple->scratch, stream);
        } catch (const std::exception& error) {
            err = std::string("block_layer_pre PLE: ") + error.what();
            return false;
        }

        // ---- AND THE HISTORY ADVANCES, ONCE PER TOKEN, WHICH IS WHAT MAKES IT A CONV HISTORY.
        //
        // `ple_block` deliberately does NOT write back to the history - "the caller keeps ownership of its
        // state and this stays a pure function of its inputs, which is what makes the chunked-versus-single-shot
        // property testable" - so the shift is here.  The layout is ROW-FASTEST (`hist[row + NG_HIST*channel]`,
        // from `ggml_reshape_3d(state, d_conv-1, conv_channels, n_seqs)`), so a row shift is a STRIDED copy of
        // NG_HIST-1 elements per channel and an append is a strided copy of one - not a flat memmove, which
        // would be the natural reading and would scramble the channels.
        strata::kernels::ple_history_advance(ple->hist, po.normalized, stream);
        if (cudaPeekAtLastError() != cudaSuccess) {
            err = "block_layer_pre: the PLE history shift failed";
            return false;
        }
    }
    const bool qsa = is_qsa_layer(g, layer);    const LayerView v(tables, layer);    const strata::kernels::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
// ---- the two halves' GR tensors.  Both halves have the same four names with a different prefix, and the
// prefix is the ONLY thing that distinguishes them - so it is built rather than written twice.
static constexpr const char* pre[2] = {"hc_attn_", "hc_ffn_"};
static constexpr const char* kHcNames[2][4] = {
    {"hc_attn_norm.weight", "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight"},
    {"hc_ffn_norm.weight", "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight"},
};
const WeightRef* w_norm[2];    const WeightRef* w_down[2];    const WeightRef* w_up[2];    const WeightRef* w_inject[2];    for (int h = 0; h < 2; ++h) {        w_norm[h] = v.get(kHcNames[h][0]);        w_down[h] = v.get(kHcNames[h][1]);        w_up[h] = v.get(kHcNames[h][2]);        w_inject[h] = v.get(kHcNames[h][3]);        if (!w_norm[h] || !w_down[h] || !w_up[h] || !w_inject[h]) {            err = v.name((std::string(pre[h]) + "{norm,down,up,inject}.weight").c_str()) + " is missing";            return false;        }
// The GR weights are BF16 and the arena holds them re-rounded to 2 B/elem.  `gr_read` wants exactly
// that; handing it f32 bytes would walk 2x the tensor inside the arena without faulting.
if (!w_norm[h]->data || !w_inject[h]->data || (!w_down[h]->data && !w_down[h]->hc_q8) || (!w_up[h]->data && !w_up[h]->hc_q8)) {            err = v.name(pre[h]) + "has a null weight data pointer";            return false;        }        if (w_down[h]->kind != WeightKind::Bf16InF32 || w_up[h]->kind != WeightKind::Bf16InF32 ||            w_inject[h]->kind != WeightKind::Bf16InF32 || w_norm[h]->kind != WeightKind::F32) {            err = v.name(pre[h]) + "has the wrong engine forms (norm must be F32, the other three bf16)";            return false;        }    }
// ---- half 1: the mixer
float* R = bb.R;
    // R0.11: WHICH STAGES TO RUN.  `stage_prefix == 0` means "as `half` says", so every caller that predates
    // this parameter is bit-for-bit unaffected; `stage_prefix == k` runs stages 0..k-1 and ignores `half`.
    const bool run1 = stage_prefix > 0 ? (stage_prefix >= 2) : (half == 0 || half == 1);
    const bool run2 = stage_prefix > 0 ? (stage_prefix >= 3) : (half == 0 || half == 1);
    const bool run3 = stage_prefix > 0 ? (stage_prefix >= 4) : (half == 0 || half == 2);
    const bool run4 = stage_prefix > 0 ? (stage_prefix >= 5) : (half == 0 || half == 2);        // R0.9: this is the MIXER half, and `half == 2` skips it entirely.  A `half` of 1 or 0 runs it,
    // and 0 is what every caller before this used.
    if (run0) {
st_begin(layer, 0, stream);
    if (fused) {
        strata::kernels::FusedGrArgs fa;
        fa.R = R; fa.R_out = R; fa.apply = pending_ffn; fa.bo_prev = bb.block_out; fa.inj_prev = bb.inject2;
        fa.w_norm = (const float*) w_norm[0]->data; fa.w_down = NativeDense::hc_bf16_view(*w_down[0], stream, 0, 1);
        fa.w_up = NativeDense::hc_bf16_view(*w_up[0], stream, 1, 1);
        if (!fa.w_down || !fa.w_up) { err = v.name("hc_attn_") + "view is null"; return false; }
        fa.s_down = w_down[0]->q8_scale; fa.s_up = w_up[0]->q8_scale; fa.w_inject = (const uint16_t*) w_inject[0]->data;
        fa.eps = RMS_EPS; fa.lo = bb.gr.lo; fa.rs = bb.gr_rs; fa.inject_out = bb.inject; fa.mixed = bb.mixed;
        strata::kernels::fused_gr_read(fa, stream);
    } else {
    if (w_down[0]->q8_scale || w_up[0]->q8_scale) { err = "STRATA_HC_REQ8 needs the fused hyper-connection read"; return false; }    const uint16_t* wd0 = NativeDense::hc_bf16_view(*w_down[0], stream, 0, 1);    const uint16_t* wu0 = NativeDense::hc_bf16_view(*w_up[0], stream, 1, 1);    if (!wd0 || !wu0) { err = v.name("hc_attn_") + "view is null"; return false; }    gr_read(R, (const float*) w_norm[0]->data, wd0, wu0, (const uint16_t*) w_inject[0]->data, RMS_EPS, gs, bb.gr, bb.mixed,            bb.inject, stream);
    }
    st_end(layer, 0, stream);    dump_half(bb, g, layer, bb.inject, 2 * g.n_embd, g.hc, stream);        }
    if (run1) {
    st_begin(layer, 1, stream);    if (qsa) {        if (!qsa_layer(tables, g, layer, pos, pos_base, qst, qb, bb.mixed, bb.block_out, stream, err,                            bb.dump))            return false;    } else {        if (!gdn_layer(tables, g, layer, gb, bb.mixed, bb.block_out, stream, err)) return false;    }    st_end(layer, 1, stream);    dump_half(bb, g, layer, bb.block_out, 0, g.n_embd, stream);        }
    if (run2) {
    st_begin(layer, 2, stream);    if (!fused) gr_write(R, bb.block_out, bb.inject, gs, R, stream);    st_end(layer, 2, stream);
// ---- half 2, UP TO AND INCLUDING THE ROUTER.  `gr_read` leaves the normed activation in `bb.mixed` and
// the per-stream injection in `bb.inject`, and BOTH must survive until `block_layer_post` runs - which is
// the contract the two functions have with each other and with the host loop's ordering.
    }
    // R0.9: the FFN front and the ROUTER.  It reads `bb.mixed`/`bb.inject`, which the mixer left -
    // the same contract `block_layer_post` has, and the reason the two are only meaningful in order.
    if (run3) {
st_begin(layer, 3, stream);
    if (fused) {
        strata::kernels::FusedGrArgs fa;
        fa.R = R; fa.R_out = R; fa.apply = true; fa.bo_prev = bb.block_out; fa.inj_prev = bb.inject;
        fa.w_norm = (const float*) w_norm[1]->data; fa.w_down = NativeDense::hc_bf16_view(*w_down[1], stream, 0, 1);
        fa.w_up = NativeDense::hc_bf16_view(*w_up[1], stream, 1, 1);
        if (!fa.w_down || !fa.w_up) { err = v.name("hc_ffn_") + "view is null"; return false; }
        fa.s_down = w_down[1]->q8_scale; fa.s_up = w_up[1]->q8_scale; fa.w_inject = (const uint16_t*) w_inject[1]->data;
        fa.eps = RMS_EPS; fa.lo = bb.gr.lo; fa.rs = bb.gr_rs; fa.inject_out = bb.inject2; fa.mixed = bb.mixed;
        strata::kernels::fused_gr_read(fa, stream);
    } else {
    if (w_down[1]->q8_scale || w_up[1]->q8_scale) { err = "STRATA_HC_REQ8 needs the fused hyper-connection read"; return false; }    const uint16_t* wd1 = NativeDense::hc_bf16_view(*w_down[1], stream, 0, 1);    const uint16_t* wu1 = NativeDense::hc_bf16_view(*w_up[1], stream, 1, 1);    if (!wd1 || !wu1) { err = v.name("hc_ffn_") + "view is null"; return false; }    gr_read(R, (const float*) w_norm[1]->data, wd1, wu1, (const uint16_t*) w_inject[1]->data, RMS_EPS, gs, bb.gr, bb.mixed,            bb.inject, stream);
    }
    st_end(layer, 3, stream);        }
    if (run4) {
    st_begin(layer, 4, stream);    {        const bool ok = moe_route(tables, g, layer, k, mb, bb.mixed, stream, err, db);        st_end(layer, 4, stream);        if (!ok) return false;    }
    // Plan v0.3 P3: after the ring, so the GPU computes the shared expert while the host runs the pool.
    if (g_shared_early && !moe_shared(tables, g, layer, mb, bb.mixed, stream, err)) return false;
    }
    // Every stage this call was asked to run has run.  There is no other way out: the old `return ok;`
    // lived inside the stage-4 block and restructuring that left the function with no return at all.
    return true;
}
namespace {

// Wave 2 Lane 7: lock-free std::atomic + std::strtol resolver for STRATA_GFX11_ASYNC_DMA_OVERLAP (PLE path).
// Default ON on gfx1101 (RX 7800 XT); never caches std::getenv in a static const and never uses legacy atoi.
inline int ple_parse_env_tristate_strtol(const char* name, int default_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0' || v[0] == ' ' || v[0] == '\t') return default_val;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0') return default_val;
    return parsed != 0L ? 1 : 0;
}

inline bool ple_is_gfx1101_runtime_device() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    static std::atomic<int8_t> s_arch_cache[64]{};   // 0 = unknown, 1 = other, 2 = gfx1101
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return false;
    }
    if (dev < 64) {
        const int8_t c = s_arch_cache[dev].load(std::memory_order_acquire);
        if (c != 0) return c == 2;
    }
    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const bool match = std::strstr(props.gcnArchName, "gfx1101") != nullptr;
    if (dev < 64) {
        s_arch_cache[dev].store(match ? int8_t(2) : int8_t(1), std::memory_order_release);
    }
    return match;
#else
    return false;
#endif
}

inline std::atomic<int>& ple_gfx11_async_dma_overlap_override_slot() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

inline std::atomic<int>& ple_gfx11_async_dma_overlap_last_slot() noexcept {
    static std::atomic<int> last{-1};
    return last;
}

inline bool ple_gfx11_async_dma_overlap_enabled() noexcept {
    const int ov = ple_gfx11_async_dma_overlap_override_slot().load(std::memory_order_acquire);
    if (ov >= 0) {
        ple_gfx11_async_dma_overlap_last_slot().store(ov, std::memory_order_relaxed);
        return ov != 0;
    }
    const int default_on = ple_is_gfx1101_runtime_device() ? 1 : 0;
    const int resolved = ple_parse_env_tristate_strtol("STRATA_GFX11_ASYNC_DMA_OVERLAP", default_on);
    ple_gfx11_async_dma_overlap_last_slot().store(resolved, std::memory_order_relaxed);
    return resolved != 0;
}

inline bool ple_layer_predictive_prefetch_enabled() noexcept {
    static std::atomic<int> s_last{0};
    const int resolved = ple_parse_env_tristate_strtol("STRATA_PLE_PREDICTIVE_PREFETCH", 0);
    s_last.store(resolved, std::memory_order_relaxed);
    return resolved != 0;
}

inline uint64_t ple_layer_ram_cache_mib() noexcept {
    static std::atomic<uint64_t> s_last_mib{512ull};
    constexpr uint64_t kDefaultMib = 512ull;
    constexpr uint64_t kMaxMib = 8192ull;
    const char* v = std::getenv("STRATA_PLE_RAM_CACHE_MIB");
    uint64_t resolved = kDefaultMib;
    if (v != nullptr && v[0] != '\0' && v[0] != ' ' && v[0] != '\t') {
        errno = 0;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (errno == 0 && end != v && *end == '\0' && parsed >= 0L) {
            resolved = std::min<uint64_t>(static_cast<uint64_t>(parsed), kMaxMib);
        }
    }
    // Enforce 0-SSD unintended spill under the 32 GiB DDR5 RAM envelope when unified plan is active.
    if (resolved > 0ull && strata::core::pin_budget_unified_plan_active()) {
        const uint64_t limit_b = strata::core::pin_budget_unified_pinned_limit_bytes();
        const uint64_t max_safe_mib = limit_b / 1048576ull;
        if (max_safe_mib < resolved) resolved = max_safe_mib;
    }
    s_last_mib.store(resolved, std::memory_order_relaxed);
    return resolved;
}

struct PleLayerTokenKey {
    const strata::kernels::PleTable* table = nullptr;
    uint64_t table_rows = 0ull;
    uint64_t mult0 = 0ull;
    int32_t token = 0;
    int32_t prev0 = -1;
    int32_t prev1 = -1;

    bool operator==(const PleLayerTokenKey& o) const noexcept {
        return table == o.table && table_rows == o.table_rows && mult0 == o.mult0 &&
               token == o.token && prev0 == o.prev0 && prev1 == o.prev1;
    }

    uint64_t hash() const noexcept {
        uint64_t h = reinterpret_cast<uintptr_t>(table);
        auto mix = [&](uint64_t x) noexcept {
            h ^= x + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        };
        mix(table_rows);
        mix(mult0);
        mix(static_cast<uint64_t>(static_cast<uint32_t>(token)));
        mix(static_cast<uint64_t>(static_cast<uint32_t>(prev0)));
        mix(static_cast<uint64_t>(static_cast<uint32_t>(prev1)));
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        return h;
    }
};

// Bounded 8-way set-associative RAM-first hot-token PLE cache (LRU-2 + frequency-weighted admission).
// Stores exact NG_N_EMBD floats (KLD = 0 bit-identical parity) within STRATA_PLE_RAM_CACHE_MIB.
class PleLayerRamCache {
public:
    static constexpr size_t kWays = 8u;
    static constexpr size_t kElems = static_cast<size_t>(strata::kernels::NG_N_EMBD);
    static constexpr size_t kEntryBytes = kElems * sizeof(float);

    // Single-lock hot-path lookup + in-place pending staging (reuses Pending::emb across tokens to avoid per-token
    // 10 KiB heap churn and carries budget_mib to ple_finish_token so it performs zero std::getenv calls).
    bool lookup_and_set_pending(const strata::kernels::PleTable* table, const PleLayerTokenKey& key,
                                uint64_t budget_mib) {
        std::lock_guard<std::mutex> lk(mu_);
        ensure_budget_locked_(budget_mib);
        const float* hit_src = lookup_locked_(key);
        const bool hit = (hit_src != nullptr);
        Pending* slot = nullptr;
        Pending* free_slot = nullptr;
        for (Pending& p : pending_) {
            if (p.table == table) {
                slot = &p;
                break;
            }
            if (!p.active && free_slot == nullptr) free_slot = &p;
        }
        if (slot == nullptr) slot = free_slot;
        if (slot != nullptr) {
            if (!slot->active) {
                slot->active = true;
                ++active_pending_;
                pending_count_.store(active_pending_, std::memory_order_release);
            }
            slot->table = table;
            slot->key = key;
            slot->budget_mib = budget_mib;
            slot->cache_hit = hit;
            if (hit) {
                if (slot->emb.size() != kElems) slot->emb.resize(kElems);
                std::memcpy(slot->emb.data(), hit_src, kEntryBytes);
            }
            return hit;
        }
        Pending np;
        np.table = table;
        np.key = key;
        np.budget_mib = budget_mib;
        np.active = true;
        np.cache_hit = hit;
        if (hit) {
            np.emb.resize(kElems);
            std::memcpy(np.emb.data(), hit_src, kEntryBytes);
        }
        pending_.push_back(std::move(np));
        ++active_pending_;
        pending_count_.store(active_pending_, std::memory_order_release);
        return hit;
    }

    // Direct lookup for single-call ple_stage_token (copies straight into out_emb with one lock and no Pending copy).
    bool lookup_direct(const strata::kernels::PleTable* table, const PleLayerTokenKey& key,
                       uint64_t budget_mib, float* out_emb) {
        std::lock_guard<std::mutex> lk(mu_);
        ensure_budget_locked_(budget_mib);
        for (Pending& p : pending_) {
            if (p.active && p.table == table) {
                p.active = false;
                if (active_pending_ > 0u) --active_pending_;
                pending_count_.store(active_pending_, std::memory_order_release);
                break;
            }
        }
        const float* hit_src = lookup_locked_(key);
        if (hit_src == nullptr) return false;
        if (out_emb != nullptr) std::memcpy(out_emb, hit_src, kEntryBytes);
        return true;
    }

    void admit(const PleLayerTokenKey& key, uint64_t budget_mib, const float* emb) {
        if (emb == nullptr) return;
        std::lock_guard<std::mutex> lk(mu_);
        ensure_budget_locked_(budget_mib);
        if (num_sets_ == 0u) return;
        const size_t base = static_cast<size_t>(key.hash() & (num_sets_ - 1u)) * kWays;
        const uint64_t now = ++tick_;
        size_t victim = kWays;
        uint64_t best_score = UINT64_MAX;
        uint64_t best_lru2 = UINT64_MAX;
        uint64_t best_last = UINT64_MAX;
        for (size_t w = 0u; w < kWays; ++w) {
            Slot& s = meta_[base + w];
            if (s.valid && s.key == key) {
                s.prev_tick = s.last_tick;
                s.last_tick = now;
                if (s.freq < UINT32_MAX) ++s.freq;
                std::memcpy(slab_.data() + (base + w) * kElems, emb, kEntryBytes);
                return;
            }
            if (!s.valid) {
                victim = w;
                break;
            }
            const uint64_t score = static_cast<uint64_t>(s.freq);
            if (score < best_score || (score == best_score && s.prev_tick < best_lru2) ||
                (score == best_score && s.prev_tick == best_lru2 && s.last_tick < best_last)) {
                best_score = score;
                best_lru2 = s.prev_tick;
                best_last = s.last_tick;
                victim = w;
            }
        }
        if (victim >= kWays) return;
        Slot& dst = meta_[base + victim];
        dst.valid = true;
        dst.key = key;
        dst.freq = 1u;
        dst.prev_tick = 0ull;
        dst.last_tick = now;
        std::memcpy(slab_.data() + (base + victim) * kElems, emb, kEntryBytes);
    }

    bool take_pending(const strata::kernels::PleTable* table, PleLayerTokenKey& out_key, bool& out_hit,
                      uint64_t& out_budget_mib, float* out_emb) {
        if (pending_count_.load(std::memory_order_acquire) == 0u) return false;
        std::lock_guard<std::mutex> lk(mu_);
        for (Pending& p : pending_) {
            if (p.active && p.table == table) {
                out_key = p.key;
                out_hit = p.cache_hit;
                out_budget_mib = p.budget_mib;
                if (out_hit && out_emb != nullptr && p.emb.size() == kElems) {
                    std::memcpy(out_emb, p.emb.data(), kEntryBytes);
                }
                p.active = false;
                if (active_pending_ > 0u) --active_pending_;
                pending_count_.store(active_pending_, std::memory_order_release);
                return true;
            }
        }
        return false;
    }

private:
    struct Slot {
        bool valid = false;
        PleLayerTokenKey key;
        uint32_t freq = 0u;
        uint64_t prev_tick = 0ull;
        uint64_t last_tick = 0ull;
    };

    struct Pending {
        const strata::kernels::PleTable* table = nullptr;
        PleLayerTokenKey key;
        uint64_t budget_mib = 0ull;
        bool active = false;
        bool cache_hit = false;
        std::vector<float> emb;
    };

    const float* lookup_locked_(const PleLayerTokenKey& key) {
        if (num_sets_ == 0u) return nullptr;
        const size_t base = static_cast<size_t>(key.hash() & (num_sets_ - 1u)) * kWays;
        const uint64_t now = ++tick_;
        for (size_t w = 0u; w < kWays; ++w) {
            Slot& s = meta_[base + w];
            if (s.valid && s.key == key) {
                s.prev_tick = s.last_tick;
                s.last_tick = now;
                if (s.freq < UINT32_MAX) ++s.freq;
                return slab_.data() + (base + w) * kElems;
            }
        }
        return nullptr;
    }

    void ensure_budget_locked_(uint64_t budget_mib) {
        if (budget_mib == configured_mib_) return;
        configured_mib_ = budget_mib;
        meta_.clear();
        slab_.clear();
        num_sets_ = 0u;
        if (budget_mib == 0ull) return;
        const uint64_t budget_bytes = budget_mib * 1048576ull;
        constexpr uint64_t kSlotTotalBytes = static_cast<uint64_t>(kEntryBytes + sizeof(Slot));
        const uint64_t max_entries = budget_bytes / kSlotTotalBytes;
        const uint64_t raw_sets = max_entries / kWays;
        if (raw_sets == 0ull) return;
        size_t sets = 1u;
        while ((sets << 1u) <= raw_sets && (sets << 1u) <= (1u << 16)) sets <<= 1u;
        num_sets_ = sets;
        meta_.resize(num_sets_ * kWays);
        slab_.resize(num_sets_ * kWays * kElems);
    }

    std::mutex mu_;
    uint64_t configured_mib_ = 0ull;
    size_t num_sets_ = 0u;
    uint64_t tick_ = 0ull;
    uint32_t active_pending_ = 0u;
    std::vector<Slot> meta_;
    std::vector<float> slab_;
    std::vector<Pending> pending_;
    std::atomic<uint32_t> pending_count_{0u};
};

PleLayerRamCache& ple_layer_ram_cache() {
    static PleLayerRamCache cache;
    return cache;
}

inline PleLayerTokenKey make_ple_layer_key(const PleRun& p, int32_t tok, int32_t prev0, int32_t prev1) noexcept {
    return PleLayerTokenKey{p.table, p.table->rows(), p.consts.mult[0], tok, prev0, prev1};
}

// Coalesced portable pinned staging ring for per-token PLE H2D uploads (8 x 10 KiB = 80 KiB total).
// Avoids synchronous pageable-memory staging stalls on ROCm/CUDA when callers pass a pageable emb_host,
// using non-timing events to recycle slots asynchronously without touching CUDA/HIP during static teardown.
bool ple_upload_pinned_async(float* emb_dev, const float* emb_host, void* stream, std::string& err) {
    constexpr size_t kBytes = static_cast<size_t>(strata::kernels::NG_N_EMBD) * sizeof(float);
    constexpr size_t kSlotStrideBytes = (kBytes + 63u) & ~size_t(63u);   // 64-byte cache-line aligned slots
    cudaStream_t cs = (cudaStream_t) stream;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        if (cudaMemcpyAsync(emb_dev, emb_host, kBytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            err = "ple_finish_token: the row upload failed";
            return false;
        }
        return true;
    }
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) {
        (void) cudaGetLastError();
        cur_dev = -1;
    }
    if (cur_dev >= 0) {
        struct PlePinSlot {
            float* buf = nullptr;
            cudaEvent_t ev = nullptr;
            int ev_dev = -1;
            bool in_flight = false;
        };
        struct PlePinRing {
            enum : size_t { kSlots = 8u };
            std::mutex mu;
            PlePinSlot slots[kSlots];
            cudaStream_t dma_stream = nullptr;
            int dma_dev = -1;
            size_t next = 0u;
            bool init_attempted = false;
            bool available = false;
        };
        static PlePinRing* ring = new PlePinRing();
        std::lock_guard<std::mutex> lk(ring->mu);
        if (!ring->init_attempted) {
            ring->init_attempted = true;
            void* base = nullptr;
            if (strata::core::host_alloc_guarded(&base, kSlotStrideBytes * PlePinRing::kSlots,
                                                 cudaHostAllocPortable) == cudaSuccess &&
                base != nullptr) {
                auto* bbase = static_cast<uint8_t*>(base);
                for (size_t i = 0u; i < PlePinRing::kSlots; ++i) {
                    ring->slots[i].buf = reinterpret_cast<float*>(bbase + i * kSlotStrideBytes);
                }
                ring->available = true;
            } else {
                (void) cudaGetLastError();
            }
        }
        if (ring->available) {
            PlePinSlot& s = ring->slots[ring->next];
            ring->next = (ring->next + 1u) % PlePinRing::kSlots;
            if (s.in_flight && s.ev != nullptr) {
                if (s.ev_dev == cur_dev) {
                    const cudaError_t q = cudaEventQuery(s.ev);
                    if (q == cudaErrorNotReady) {
                        (void) cudaEventSynchronize(s.ev);
                    } else if (q != cudaSuccess) {
                        (void) cudaGetLastError();
                        (void) cudaEventSynchronize(s.ev);
                    }
                } else {
                    if (cudaSetDevice(s.ev_dev) == cudaSuccess) {
                        (void) cudaEventSynchronize(s.ev);
                        (void) cudaEventDestroy(s.ev);
                    }
                    s.ev = nullptr;
                    s.ev_dev = -1;
                    (void) cudaSetDevice(cur_dev);
                    (void) cudaGetLastError();
                }
                s.in_flight = false;
            }
            if (s.ev != nullptr && s.ev_dev != cur_dev) {
                if (cudaSetDevice(s.ev_dev) == cudaSuccess) {
                    (void) cudaEventDestroy(s.ev);
                }
                s.ev = nullptr;
                s.ev_dev = -1;
                (void) cudaSetDevice(cur_dev);
                (void) cudaGetLastError();
            }
            if (s.ev == nullptr) {
                if (cudaEventCreateWithFlags(&s.ev, cudaEventDisableTiming) == cudaSuccess) {
                    s.ev_dev = cur_dev;
                } else {
                    (void) cudaGetLastError();
                    s.ev = nullptr;
                    s.ev_dev = -1;
                }
            }
            const bool use_async_dma = ple_gfx11_async_dma_overlap_enabled();
            cudaStream_t copy_stream = cs;
            if (use_async_dma) {
                if (ring->dma_stream != nullptr && ring->dma_dev != cur_dev) {
                    if (cudaSetDevice(ring->dma_dev) == cudaSuccess) {
                        (void) cudaStreamSynchronize(ring->dma_stream);
                        (void) cudaStreamDestroy(ring->dma_stream);
                    }
                    ring->dma_stream = nullptr;
                    ring->dma_dev = -1;
                    (void) cudaSetDevice(cur_dev);
                    (void) cudaGetLastError();
                }
                if (ring->dma_stream == nullptr) {
                    if (cudaStreamCreateWithFlags(&ring->dma_stream, cudaStreamNonBlocking) == cudaSuccess) {
                        ring->dma_dev = cur_dev;
                    } else {
                        (void) cudaGetLastError();
                        ring->dma_stream = nullptr;
                        ring->dma_dev = -1;
                    }
                }
                if (ring->dma_stream != nullptr) copy_stream = ring->dma_stream;
            }
            if (s.ev != nullptr) {
                std::memcpy(s.buf, emb_host, kBytes);
                if (cudaMemcpyAsync(emb_dev, s.buf, kBytes, cudaMemcpyHostToDevice, copy_stream) != cudaSuccess) {
                    err = "ple_finish_token: the row upload failed";
                    return false;
                }
                if (cudaEventRecord(s.ev, copy_stream) == cudaSuccess) {
                    s.in_flight = true;
                    if (copy_stream != cs) {
                        // Overlap PLE H2D DMA with layer L GPU compute; compute stream waits only on the DMA event.
                        if (cudaStreamWaitEvent(cs, s.ev, 0) != cudaSuccess) {
                            (void) cudaGetLastError();
                            (void) cudaEventSynchronize(s.ev);
                            s.in_flight = false;
                        }
                    }
                } else {
                    (void) cudaGetLastError();
                    (void) cudaStreamSynchronize(copy_stream);
                }
                return true;
            }
        }
    }
    if (cudaMemcpyAsync(emb_dev, emb_host, kBytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
        err = "ple_finish_token: the row upload failed";
        return false;
    }
    return true;
}

// Batched async PCIe/DMA prefetch for PLE Q8_0 rows (up to PLE_N_HEADS = 16 rows x 170 B = 2720 B per token)
// coalesced into a 64-byte-aligned pinned staging buffer to overlap with layer L GPU compute.
bool ple_prefetch_q8_rows_async(const uint8_t* const* row_ptrs, size_t n_rows, void* dst_dev,
                                void* compute_stream, std::string& err) {
    if (!ple_gfx11_async_dma_overlap_enabled() || row_ptrs == nullptr || dst_dev == nullptr || n_rows == 0u) {
        return false;
    }
    constexpr size_t kRowBytes = strata::core::kPleQ8_0HeadRowBytes;
    constexpr size_t kMaxRows = static_cast<size_t>(strata::kernels::PLE_N_HEADS);
    constexpr size_t kStageBytes = ((kMaxRows * kRowBytes) + 63u) & ~size_t(63u);
    const size_t count = std::min(n_rows, kMaxRows);
    const size_t total_bytes = count * kRowBytes;
    cudaStream_t cs = (cudaStream_t) compute_stream;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    struct PleQ8BatchRing {
        std::mutex mu;
        uint8_t* stage = nullptr;
        cudaStream_t dma_stream = nullptr;
        cudaEvent_t ev = nullptr;
        int dev = -1;
        bool init_attempted = false;
        bool in_flight = false;
    };
    static PleQ8BatchRing* batch = new PleQ8BatchRing();
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    std::lock_guard<std::mutex> lk(batch->mu);
    if (!batch->init_attempted) {
        batch->init_attempted = true;
        void* p = nullptr;
        if (strata::core::host_alloc_guarded(&p, kStageBytes, cudaHostAllocPortable) == cudaSuccess && p != nullptr) {
            batch->stage = static_cast<uint8_t*>(p);
        } else {
            (void) cudaGetLastError();
        }
    }
    if (batch->stage == nullptr) return false;
    if (batch->in_flight && batch->ev != nullptr) {
        if (batch->dev == cur_dev) {
            if (cudaEventQuery(batch->ev) == cudaErrorNotReady) (void) cudaEventSynchronize(batch->ev);
        } else if (cudaSetDevice(batch->dev) == cudaSuccess) {
            (void) cudaEventSynchronize(batch->ev);
            (void) cudaEventDestroy(batch->ev);
            if (batch->dma_stream != nullptr) (void) cudaStreamDestroy(batch->dma_stream);
            batch->ev = nullptr;
            batch->dma_stream = nullptr;
            (void) cudaSetDevice(cur_dev);
        }
        batch->in_flight = false;
    }
    if (batch->dma_stream == nullptr) {
        if (cudaStreamCreateWithFlags(&batch->dma_stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        batch->dev = cur_dev;
    }
    if (batch->ev == nullptr) {
        if (cudaEventCreateWithFlags(&batch->ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    for (size_t i = 0u; i < count; ++i) {
        if (row_ptrs[i] != nullptr) {
            std::memcpy(batch->stage + i * kRowBytes, row_ptrs[i], kRowBytes);
        } else {
            std::memset(batch->stage + i * kRowBytes, 0, kRowBytes);
        }
    }
    if (cudaMemcpyAsync(dst_dev, batch->stage, total_bytes, cudaMemcpyHostToDevice, batch->dma_stream) != cudaSuccess) {
        err = "ple_prefetch_q8_rows_async: batched Q8_0 H2D upload failed";
        return false;
    }
    if (cudaEventRecord(batch->ev, batch->dma_stream) == cudaSuccess) {
        batch->in_flight = true;
        if (cs != nullptr && cudaStreamWaitEvent(cs, batch->ev, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaEventSynchronize(batch->ev);
            batch->in_flight = false;
        }
    } else {
        (void) cudaGetLastError();
        (void) cudaStreamSynchronize(batch->dma_stream);
    }
    return true;
}

}  // namespace

bool ple_issue_token(const PleRun& p, std::string& err) {
    if (!p.ready()) { err = "ple_issue_token: the PLE run is not ready"; return false; }
    bool recorded_pending = false;
    if (ple_layer_predictive_prefetch_enabled()) {
        const uint64_t cache_mib = ple_layer_ram_cache_mib();
        if (cache_mib > 0ull) {
            const PleLayerTokenKey key = make_ple_layer_key(p, p.token[0], p.prev[0], p.prev[1]);
            if (ple_layer_ram_cache().lookup_and_set_pending(p.table, key, cache_mib)) {
                return true;
            }
            recorded_pending = true;
        }
    }
    uint32_t rows[strata::kernels::PLE_N_HEADS];
    strata::kernels::ngram_rows(p.token, p.prev, 1, p.consts, rows);
    if (!p.table->issue(rows)) {
        if (recorded_pending) {
            PleLayerTokenKey unused_key;
            bool unused_hit = false;
            uint64_t unused_budget = 0ull;
            (void) ple_layer_ram_cache().take_pending(p.table, unused_key, unused_hit, unused_budget, nullptr);
        }
        err = "ple_issue_token: the previous token's rows were never collected";
        return false;
    }
    return true;
}

bool ple_finish_token(const PleRun& p, void* stream, std::string& err) {
    if (!p.ready()) { err = "ple_finish_token: the PLE run is not ready"; return false; }
    PleLayerTokenKey pending_key;
    bool was_hit = false;
    uint64_t pending_budget_mib = 0ull;
    const bool had_pending =
        ple_layer_ram_cache().take_pending(p.table, pending_key, was_hit, pending_budget_mib, p.emb_host);
    if (!had_pending || !was_hit) {
        if (!p.table->collect(p.emb_host, err)) { err = "ple_finish_token: " + err; return false; }
        if (had_pending && pending_budget_mib > 0ull) {
            ple_layer_ram_cache().admit(pending_key, pending_budget_mib, p.emb_host);
        }
    }
    return ple_upload_pinned_async(p.emb_dev, p.emb_host, stream, err);
}

bool ple_stage_token(const PleRun& p, void* stream, std::string& err) {
    if (!p.ready()) { err = "ple_issue_token: the PLE run is not ready"; return false; }
    const uint64_t cache_mib = ple_layer_predictive_prefetch_enabled() ? ple_layer_ram_cache_mib() : 0ull;
    PleLayerTokenKey key;
    if (cache_mib > 0ull) {
        key = make_ple_layer_key(p, p.token[0], p.prev[0], p.prev[1]);
        if (ple_layer_ram_cache().lookup_direct(p.table, key, cache_mib, p.emb_host)) {
            return ple_upload_pinned_async(p.emb_dev, p.emb_host, stream, err);
        }
    }
    uint32_t rows[strata::kernels::PLE_N_HEADS];
    strata::kernels::ngram_rows(p.token, p.prev, 1, p.consts, rows);
    if (!p.table->issue(rows)) {
        err = "ple_issue_token: the previous token's rows were never collected";
        return false;
    }
    if (!p.table->collect(p.emb_host, err)) {
        err = "ple_finish_token: " + err;
        return false;
    }
    if (cache_mib > 0ull) {
        ple_layer_ram_cache().admit(key, cache_mib, p.emb_host);
    }
    return ple_upload_pinned_async(p.emb_dev, p.emb_host, stream, err);
}

uint64_t ple_run_scratch_bytes() {
    // Internal workspace followed by a disjoint normalized export used for the next history row.
    return strata::kernels::ple_block_scratch_bytes() + strata::kernels::NG_HC_DIM * sizeof(float);
}

bool block_layer_post(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k,                      const MoEBuffers& mb, const BlockBuffers& bb, const float* parts, void* stream,                      std::string& err) {    if (!parts || !bb.R || !bb.block_out) { err = "block_layer_post: null residual or parts buffer"; return false; }    const strata::kernels::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
// `bb.mixed` and `bb.inject` are what `block_layer_pre` left, and NOTHING between the two calls may touch
// them - that is what makes `post[l]` safe to launch after the host has run the pool.
st_begin(layer, 5, stream);
    if (g_shared_early ? !moe_combine_parts(g, layer, k, mb, parts, bb.block_out, stream, err)
                       : !moe_finish(tables, g, layer, k, mb, bb.mixed, parts, bb.block_out, stream, err)) return false;
    st_end(layer, 5, stream);    dump_half(bb, g, layer, bb.block_out, (uint64_t) g.n_embd, g.n_embd, stream);    dump_half(bb, g, layer, bb.inject, (uint64_t) 2 * g.n_embd + g.hc, g.hc, stream);    st_begin(layer, 6, stream);
    const bool steer = strata::kernels::cvec().covers(layer);   // --control-vector-scaled: after this write
    try {
        if (!(g_fused_gr && strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr))) {
            gr_write(bb.R, bb.block_out, bb.inject, gs, bb.R, stream);
            if (steer) strata::kernels::cvec_apply(bb.R, layer, 1, g.hc * g.n_embd, nullptr, 0, nullptr, 0, false, stream);
        } else if (layer == g.n_layers - 1) {
            gr_write(bb.R, bb.block_out, bb.inject2, gs, bb.R, stream);   // materialise R for the head
            if (steer) strata::kernels::cvec_apply(bb.R, layer, 1, g.hc * g.n_embd, nullptr, 0, nullptr, 0, false, stream);
        } else if (steer) {
            // the write the next layer's fused read would have folded, then the vector
            strata::kernels::cvec_apply(bb.R, layer, 1, g.hc * g.n_embd, bb.block_out, g.n_embd, bb.inject2, g.hc,
                                        true, stream);
        }
    } catch (const std::exception& e) {
        err = std::string("block_layer_post: ") + e.what();
        return false;
    }
    st_end(layer, 6, stream);    return true;}
bool block_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos, int32_t pos_base,                 const GdnBuffers& gb, const QsaState& qst, const QsaBuffers& qb, const MoEBuffers& mb,                 int64_t k, const BlockBuffers& bb, const float* parts, void* stream, std::string& err,                 const Doorbell* db, const PleRun* ple) {
// The two halves back to back.  `parts` must be THIS layer's experts and must be ready before the call -
// which holds for `session_token`, where the caller supplies them, and does NOT hold for a host loop that
// has only just seen the router.  That is why the captured path calls the halves separately.
if (!block_layer_pre(tables, g, layer, pos, pos_base, gb, qst, qb, mb, k, bb, stream, err, db, ple))        return false;    return block_layer_post(tables, g, layer, k, mb, bb, parts, stream, err);}
