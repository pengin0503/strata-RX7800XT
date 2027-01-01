// Included by q36_engine.cu inside anonymous namespace.
// ------------------------------------------------------------------------------------------------ the model
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

struct Mat {
    const uint8_t* d = nullptr;   // device, GGUF blocks
    int type = -1;
    int n_in = 0, n_out = 0;
};

struct Layer {
    bool attn = false;
    const float *attn_norm = nullptr, *post_norm = nullptr;
    // GDN
    Mat qkv, zg, ssm_out;
    const float *alpha = nullptr, *beta = nullptr, *dt = nullptr, *ssm_a = nullptr, *conv = nullptr, *ssm_norm = nullptr;
    // attention
    Mat wq, wk, wv, wo;
    const float *q_norm = nullptr, *k_norm = nullptr;
    // MoE
    const float* router = nullptr;   // [n_expert][N] f32
    float* router_ext = nullptr;     // the same with the shared expert's gate row appended: [n_expert + 1][N]
    Mat sh_gate, sh_up, sh_down;
    const float* sh_gate_inp = nullptr;   // [N]
    K::NativeExpertLayout L;
    uint8_t* blobs = nullptr;   // n_expert blobs, `stride` bytes apart (L.bytes rounded up to whole blocks of every
    size_t stride = 0;          // part's type, so MMQ can step over them by blocks), then kMmqTail zero bytes
                                // (hybrid mode: n_slots slots, see place_experts)
    // the GGUF's expert tensors (the mapped file stays open): place_experts builds the blobs from them
    const uint8_t *src_g = nullptr, *src_u = nullptr, *src_d = nullptr;
    size_t src_gsz = 0, src_dsz = 0;
    uint8_t* hblobs = nullptr;  // hybrid mode: every expert's blob in host memory, `stride` apart
    int n_slots = 0;            // hybrid mode: the experts resident in VRAM
};

struct Model {
    strata::core::ModelGeometry g;
    std::shared_ptr<strata::GgufModel> file;   // kept mapped: the experts are placed after the engine's buffers
    bool hybrid = false;                       // not every expert fits in VRAM: slots + the CPU pool
    // the packed Q8_0 decode copies (gguf weights, packed copy, bytes): given back when that lets every expert fit
    std::vector<std::tuple<const uint8_t*, uint8_t*, size_t>> packed;
    // the GGUF-native MTP block (blk.<n_layers>, loaded with --mtp): eh_proj over [enorm(e) | hnorm(h)], then an
    // attention + MoE layer, shared_head_norm, the main head
    bool has_mtp = false;
    Layer mtp;
    Mat eh_proj;
    const float *mtp_enorm = nullptr, *mtp_hnorm = nullptr, *mtp_shnorm = nullptr;
    int64_t top_k = 8;
    float eps = 1e-6f, rope_base = 1e7f;
    int n_rot = 64;
    std::vector<Layer> layers;
    const float* out_norm = nullptr;
    Mat head;
    const uint8_t* embd = nullptr;
    K::EmbeddingRowPlan embd_plan;
    int embd_type = -1;
};

constexpr size_t kMmqTail = 4096;
size_t gcd_sz(size_t a, size_t b) { return b ? gcd_sz(b, a % b) : a; }
size_t lcm_sz(size_t a, size_t b) { return (a == 0 || b == 0) ? 0 : (a / gcd_sz(a, b) * b); }
size_t block_bytes(int type) {
    int be = 0, bb = 0;
    return strata::block_geometry((uint32_t) type, be, bb) ? (size_t) bb : 1;
}   // zeroed bytes after the last expert (MMQ reads a little past a matrix)

template<bool Half>
__global__ void q36_typed_embedding_rows(const uint8_t* table, size_t pitch, const int32_t* tokens,
                                         int cols, int64_t vocab, float* out) {
    const size_t col = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const int tok = tokens[blockIdx.y];
    if (col < size_t(cols)) out[size_t(blockIdx.y)*cols+col] = (tok>=0 && tok<vocab)
        ? K::typed_embedding_value(table+size_t(tok)*pitch,col,Half) : 0.0f;
}
void q36_gather_rows(const Model& m, const int32_t* tokens, int64_t rows, int cols, float* out,
                     cudaStream_t stream) {
    if (m.embd_plan.route == K::EmbeddingRowRoute::QuantBlock) {
        K::iq_embed_rows(m.embd_type, m.embd, m.embd_plan.pitch, tokens, rows, cols, out, stream);
        return;
    }
    // All physical types are bound before any CUDA allocation; retain device-token
    // lookup during graph replay instead of a host token readback.
    for (int64_t start=0; start<rows;) {
        const unsigned count=unsigned(std::min<int64_t>(rows-start,65535)); // grid.y dimension
        const dim3 grid((unsigned(cols)+255)/256,count);
        if (m.embd_plan.route==K::EmbeddingRowRoute::F32)
            q36_typed_embedding_rows<false><<<grid,256,0,stream>>>(m.embd,m.embd_plan.pitch,tokens+start,cols,m.g.n_vocab,out+size_t(start)*cols);
        else
            q36_typed_embedding_rows<true><<<grid,256,0,stream>>>(m.embd,m.embd_plan.pitch,tokens+start,cols,m.g.n_vocab,out+size_t(start)*cols);
        CK(cudaGetLastError());
        start+=count;
    }
}

inline float bf16_to_f32(uint16_t b) { return ::strata::kernels::f32_from_bf16(b); }

// IEEE binary16 -> f32. Uses F16C hardware instruction on Zen 5 / x86_64 when available; exact bit-twiddling fallback otherwise.
inline float f16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return ::strata::kernels::f32_from_f16(h);
#endif
}

/// A tensor as f32 on the device (F32 uploaded directly without host copy; BF16 / F16 / Q8_0 widened with Zen 5 AVX-512 / F16C when available).
float* upload_f32(const strata::TensorInfo& t, const uint8_t* src) {
    const size_t n = (size_t) t.elements();
    if (n > SIZE_MAX / 4) {
        std::fprintf(stderr, "strata-q36: upload_f32 size overflow (%zu elements)\n", n);
        std::exit(1);
    }
    float* d = nullptr;
    CK(cudaMalloc(&d, n * 4));
    if (t.type == 0) {
        // Direct H2D from read-only mmap'd GGUF without intermediate host allocation or memcpy.
        CK(cudaMemcpy(d, src, n * 4, cudaMemcpyHostToDevice));
        return d;
    }
    static thread_local std::vector<float> h;
    h.resize(n);
    if (t.type == 30) {
        size_t i = 0;
#if defined(__AVX512F__)
        for (; i + 16 <= n; i += 16) {
            const __m256i v16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2 * i));
            const __m512i v32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16);
            _mm512_storeu_ps(h.data() + i, _mm512_castsi512_ps(v32));
        }
#elif defined(__AVX2__)
        for (; i + 8 <= n; i += 8) {
            const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 2 * i));
            const __m256i v32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16);
            _mm256_storeu_ps(h.data() + i, _mm256_castsi256_ps(v32));
        }
#endif
        for (; i < n; ++i) h[i] = bf16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    } else if (t.type == 1) {   // F16
        size_t i = 0;
#if defined(__AVX512F__)
        for (; i + 16 <= n; i += 16) {
            const __m256i v16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2 * i));
            _mm512_storeu_ps(h.data() + i, _mm512_cvtph_ps(v16));
        }
#elif defined(__F16C__) && defined(__AVX__)
        for (; i + 8 <= n; i += 8) {
            const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 2 * i));
            _mm256_storeu_ps(h.data() + i, _mm256_cvtph_ps(v16));
        }
#endif
        for (; i < n; ++i) h[i] = f16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    } else if (t.type == 8 && n % 32 == 0) {
        // Q8_0 (the Q8_0 file stores ssm_alpha / ssm_beta so): blocks of an fp16 scale and 32 int8, widened here
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* q = src + b * 34;
            const float d_sc = f16_to_f32((uint16_t) (q[0] | (q[1] << 8)));
#if defined(__AVX512F__)
            const __m512 vd = _mm512_set1_ps(d_sc);
            const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 2));
            const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 18));
            _mm512_storeu_ps(h.data() + b * 32, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), vd));
            _mm512_storeu_ps(h.data() + b * 32 + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), vd));
#else
            for (int j = 0; j < 32; ++j) h[b * 32 + j] = d_sc * (float) (int8_t) q[2 + j];
#endif
        }
    } else if (((t.type >= 11 && t.type <= 14) || t.type == 23) && n % 256 == 0) {
        // Q3_K..Q6_K, IQ4_XS (mixed GGUFs store ssm_alpha / ssm_beta so): 256-value super-blocks
        static const struct { void (*f)(const uint8_t*, float*); size_t bytes; } kq[] = {
            {strata::dequantize_q3_K, 110}, {strata::dequantize_q4_K, 144}, {strata::dequantize_q5_K, 176},
            {strata::dequantize_q6_K, 210}, {strata::dequantize_iq4_xs, 136}};
        const auto& k = kq[t.type == 23 ? 4 : t.type - 11];
        for (size_t b = 0; b < n / 256; ++b) k.f(src + b * k.bytes, h.data() + b * 256);
    } else {
        std::fprintf(stderr, "strata-q36: %s is %s, expected F32, BF16, F16, Q8_0, Q3_K..Q6_K or IQ4_XS\n", t.name.c_str(), t.type_name());
        std::exit(1);
    }
    CK(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice));
    return d;
}

bool load(const std::string& path, Model& m, std::string& err, bool want_mtp) {
    const auto t0 = Clock::now();
    m.file = std::make_shared<strata::GgufModel>(strata::GgufModel::open(path));
    const strata::GgufModel& gm = *m.file;
    if (!strata::core::geometry_from_gguf(gm.meta(), m.g, m.top_k, err)) return false;
    if (m.g.family != strata::ModelFamily::Qwen35Moe) {
        err = "strata-q36 runs Qwen3.6-35B-A3B (qwen35moe) files only";
        return false;
    }
    size_t checked = 0;
    if (!strata::core::check_gguf_layout(gm, m.g, err, &checked)) return false;
    const auto& g = m.g;
    if (g.head_dim != 256 || g.ssm_state_size != 128 || g.ssm_d_conv != 4 || g.n_expert > 512 || m.top_k > 15) {
        err = "a geometry this driver's kernels do not take (head 256, state 128, conv 4, <= 512 experts, top-k <= 15)";
        return false;
    }
    size_t embedding_shard=0;
    const auto* embedding=gm.find("token_embd.weight",&embedding_shard);
    if (!embedding || !(m.embd_plan=K::resolve_embedding_rows(int(embedding->type),g.n_embd,g.n_vocab,
                                                              strata::tensor_wire_payload_bytes(*embedding)))) {
        err="token_embd.weight has no compatible row reader on the Q36 GPU path";
        return false;
    }
    const std::string p = "qwen35moe.";
    if (const strata::MetaValue* v = gm.meta().get(p + "attention.layer_norm_rms_epsilon")) m.eps = (float) v->num();
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.freq_base")) m.rope_base = (float) v->num();
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.dimension_count")) m.n_rot = (int) v->u;
    uint64_t bytes = 0;
    std::vector<uint8_t> pack_scratch;   // reused across Q8_0 matrices to avoid repeated load-time allocations
    auto find = [&](const std::string& name, size_t& s) -> const strata::TensorInfo* {
        const strata::TensorInfo* t = gm.find(name, &s);
        if (!t) {
            std::fprintf(stderr, "strata-q36: missing %s\n", name.c_str());
            std::exit(1);
        }
        return t;
    };
    auto f32 = [&](const std::string& name) -> const float* {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        bytes += t->elements() * 4;
        return upload_f32(*t, gm.shard(s).tensor_data(*t));
    };
    auto mat = [&](const std::string& name) -> Mat {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        Mat w;
        w.type = (int) t->type;
        w.n_in = (int) t->shape[0];
        w.n_out = (int) t->shape[1];
        if (!K::native_mmvq_supported(w.type)) {
            std::fprintf(stderr, "strata-q36: %s is %s, which the native MMVQ does not take\n", name.c_str(), t->type_name());
            std::exit(1);
        }
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
        bytes += nb;
        w.d = d;
        // STRATA_Q8_PACKED (on by default here): the lossless qs / d plane copy the Q8_0 decode kernels read instead,
        // bitwise the same outputs
        if (w.type == 8 && K::native_q8_0_packed_enabled() && K::native_q8_0_packed_eligible(w.n_in, w.n_out)) {
            pack_scratch.resize(nb);
            K::native_q8_0_pack_host(gm.shard(s).tensor_data(*t), pack_scratch.data(), w.n_in, w.n_out);
            uint8_t* pd = nullptr;
            CK(cudaMalloc(&pd, nb));
            CK(cudaMemcpy(pd, pack_scratch.data(), nb, cudaMemcpyHostToDevice));
            K::native_q8_0_packed_register(d, pd, w.n_in, w.n_out);
            m.packed.emplace_back(d, pd, (size_t) nb);
            bytes += nb;
        }
        return w;
    };
    auto L = [](int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; };
    m.layers.resize((size_t) g.n_layers);
    // the MTP block whenever the file has one, with or without drafts (--mtp): the VRAM it takes is then the same
    // either way, so the hybrid mode's slot tables - and with them the greedy text - do not depend on --mtp
    (void) want_mtp;
    m.has_mtp = g.n_mtp_layers > 0;
    for (int64_t l = 0; l < g.n_layers + (m.has_mtp ? 1 : 0); ++l) {
        const bool is_mtp = l == g.n_layers;
        Layer& y = is_mtp ? m.mtp : m.layers[(size_t) l];
        y.attn = is_mtp || strata::core::is_qsa_layer(g, l);
        y.attn_norm = f32(L(l, "attn_norm.weight"));
        y.post_norm = f32(L(l, "post_attention_norm.weight"));
        if (!y.attn) {
            y.qkv = mat(L(l, "attn_qkv.weight"));
            y.zg = mat(L(l, "attn_gate.weight"));
            y.ssm_out = mat(L(l, "ssm_out.weight"));
            y.alpha = f32(L(l, "ssm_alpha.weight"));
            y.beta = f32(L(l, "ssm_beta.weight"));
            y.dt = f32(L(l, "ssm_dt.bias"));
            y.ssm_a = f32(L(l, "ssm_a"));
            y.conv = f32(L(l, "ssm_conv1d.weight"));
            y.ssm_norm = f32(L(l, "ssm_norm.weight"));
        } else {
            y.wq = mat(L(l, "attn_q.weight"));
            y.wk = mat(L(l, "attn_k.weight"));
            y.wv = mat(L(l, "attn_v.weight"));
            y.wo = mat(L(l, "attn_output.weight"));
            y.q_norm = f32(L(l, "attn_q_norm.weight"));
            y.k_norm = f32(L(l, "attn_k_norm.weight"));
        }
        y.router = f32(L(l, "ffn_gate_inp.weight"));
        y.sh_gate = mat(L(l, "ffn_gate_shexp.weight"));
        y.sh_up = mat(L(l, "ffn_up_shexp.weight"));
        y.sh_down = mat(L(l, "ffn_down_shexp.weight"));
        y.sh_gate_inp = f32(L(l, "ffn_gate_inp_shexp.weight"));
        CK(cudaMalloc(&y.router_ext, (size_t) (g.n_expert + 1) * g.n_embd * 4));
        CK(cudaMemcpy(y.router_ext, y.router, (size_t) g.n_expert * g.n_embd * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(y.router_ext + (size_t) g.n_expert * g.n_embd, y.sh_gate_inp, (size_t) g.n_embd * 4,
                      cudaMemcpyDeviceToDevice));
        bytes += (size_t) (g.n_expert + 1) * g.n_embd * 4;
        // the routed experts: [gate | up | down] per expert, the native expert layout
        size_t sg = 0, su = 0, sd = 0;
        const strata::TensorInfo* tg = find(L(l, "ffn_gate_exps.weight"), sg);
        const strata::TensorInfo* tu = find(L(l, "ffn_up_exps.weight"), su);
        const strata::TensorInfo* td = find(L(l, "ffn_down_exps.weight"), sd);
        if (tg->type != tu->type) {
            err = L(l, "ffn_gate_exps / ffn_up_exps differ in type");
            return false;
        }
        if (!K::native_expert_supported((int) tg->type, (int) td->type, g.n_embd, g.n_ff)) {
            err = L(l, "experts are ") + tg->type_name() + "/" + td->type_name() + ", which the native expert kernels " +
                  "do not take (build with -DSTRATA_Q6K_EXPERTS=ON for Q6_K)";
            return false;
        }
        y.L = K::native_expert_layout((int) tg->type, (int) td->type, g.n_embd, g.n_ff);
        const size_t gsz = (size_t) g.n_ff * y.L.gu_row, dsz = (size_t) g.n_embd * y.L.d_row;
        // a stride in whole blocks of both parts' types (MMQ steps over the experts by blocks), 16-byte aligned
        const size_t al = lcm_sz(lcm_sz(block_bytes(y.L.gu_type), block_bytes(y.L.d_type)), 16);
        y.stride = (y.L.bytes + al - 1) / al * al;
        y.src_g = gm.shard(sg).tensor_data(*tg);
        y.src_u = gm.shard(su).tensor_data(*tu);
        y.src_d = gm.shard(sd).tensor_data(*td);
        y.src_gsz = gsz;
        y.src_dsz = dsz;
    }
    if (m.has_mtp) {
        const int64_t l = g.n_layers;
        m.eh_proj = mat(L(l, "nextn.eh_proj.weight"));
        m.mtp_enorm = f32(L(l, "nextn.enorm.weight"));
        m.mtp_hnorm = f32(L(l, "nextn.hnorm.weight"));
        m.mtp_shnorm = f32(L(l, "nextn.shared_head_norm.weight"));
    }
    m.out_norm = f32("output_norm.weight");
    m.head = mat("output.weight");
    {
        const auto s = embedding_shard;
        const auto* t = embedding;
        m.embd_type = (int) t->type;
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
        m.embd = d;
        bytes += nb;
    }
    std::fprintf(stderr, "strata-q36: %s: %zu tensors (layout checked), %.2f GiB on the GPU in %.1f s (the routed "
                 "experts are placed after the engine's buffers)\n", path.c_str(), checked, (double) bytes / (1 << 30),
                 ms_since(t0) / 1000.0);
    return true;
}

/// Expert e of layer L as its native blob [gate | up | down] (L.L.bytes) at dst (host memory).
inline void expert_blob(const Layer& L, int64_t e, uint8_t* __restrict__ dst) {
    const size_t ge = (size_t) e * L.src_gsz;
    const size_t de = (size_t) e * L.src_dsz;
    std::memcpy(dst, L.src_g + ge, L.src_gsz);
    std::memcpy(dst + L.L.up_off, L.src_u + ge, L.src_gsz);
    std::memcpy(dst + L.L.down_off, L.src_d + de, L.src_dsz);
}

// ------------------------------------------------------------------------------------------------ the engine
float* dalloc(size_t n) {
    float* p = nullptr;
    CK(cudaMalloc(&p, n * 4));
    CK(cudaMemset(p, 0, n * 4));
    return p;
}
template <class T> T* dalloc_t(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

/// A picture in a prompt: its first cell, its rows, and the hash the conversation cache compares it by.
struct ImgKey {
    int64_t cell = 0, n = 0;
    uint64_t hash = 0;
    bool operator==(const ImgKey& o) const noexcept { return cell == o.cell && n == o.n && hash == o.hash; }
};
