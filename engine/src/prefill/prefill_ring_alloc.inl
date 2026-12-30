// engine/src/prefill/prefill_ring_alloc.inl - Ring sizing, VRAM cap, bf16x2/handoff-pipe/HC/QSA flags, and bump Alloc.
namespace {
int g_ring_override = 0;   // #340: set by a layer split (Prefill::set_ring_override); 0 = the rule below
// #583 (0.1.39b): the auto chunk scan's byte-budget ring (Prefill::set_ring_budget), for requests whose chunk is above
// g_ring_small_max - the chunk 0.1.39's rule would have picked.  A prompt that fits that chunk keeps 0.1.39's ring:
// on one chunk the smaller ring only slowed it (RTX 5070, 4K prompts: Coder -15%, IQ3_S -5%, IQ3_XXS -2%).
int g_ring_budget = 0;
int64_t g_ring_small_max = 0;
// #136: the fused experts (STRATA_PF_FUSED=1) launch on a batch of a layer's streamed experts at once, so the ring
// should hold a whole layer's (~460 of 512 on Q2_0): with 384 slots a layer's last batch waits for slots its own
// first batch frees.  Measured on the 5070, Q2_0, the 4K / 32K code-agent prompts (one run each): fused at 384 slots
// +5% / +3% over MMQ, at 512 +19-22% / +11-12% (MMQ itself at 512: -2% / -1%).  P3: with the fused path's smaller
// buffers (moe_bufs) 1024 slots - two layers' experts - fit too; 2 pairs each, prompt tok/s at 512 / 1024 slots: 4K
// 1,512 / 1,605, 32K 2,485 / 2,660 (both chunk 8192), 128K with KV streaming 2,346 / 2,392 (the chunk falls from
// 8192 to 6144, but more experts stay resident).  A native pack likewise when the native kernels (moe_fused_iq.hpp)
// take any of its layers: IQ2_XS, 4K / 32K, their first version at 384 slots -3% / -6% against MMQ, at 512 +8% / 0%.
inline bool fused_ring() {
    if (const int ov = strata::prefill::pf_fused_override().load(std::memory_order_relaxed); ov == 0 || ov == strata::prefill::kPfFusedKernelsOnly)
        return false;   // the small-card prompt path decided on MMQ's layout
    if (core::peer_portable()) return false;   // multi-GPU: --peer-device keeps the MMQ path and its buffer sizes
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    // the Q2_0 pack: fused::enabled().  A native pack: native_supported() alone - it implies enabled() wherever the Q2_0
    // kernels exist, and on gfx12 (the native kernels only) enabled() is false while the native layers do run fused.
    if (!lay.native) return fused::enabled();
    // EVERY layer: fused_layout() shrinks the MoE buffers to the fused path's needs, so a layer the native kernels do
    // not cover (Unsloth UD-IQ4_XS's Q8_0 down projections) would run MMQ in them at the full chunk and overflow them
    // (garbage, an illegal memory access or a hung prompt on gfx1151).  A pack with such a layer keeps MMQ's buffers;
    // its covered layers still take the fused kernels.
    // PER DEVICE: native_supported() asks the CURRENT device (the SM count and compute capability of moe_fused_iq.cu's
    // dev_info()), so on a layer split over unlike cards the answer differs by stage: an 84-SM 5080 takes the fused
    // kernels at 12.0, a 70-SM 5070 Ti beside it does not.  Cached as one global bool, the answer came from whichever
    // card happened to be current at the first call: on a split whose first stage was the 5080 the MoE buffers were
    // shrunk for every stage, and each 5070 Ti stage then failed every chunk >= stream_all_min() with "Prefill: the
    // fused layout's MoE buffers are too small for layer 25's expert path at a chunk of 8192 tokens" (measured
    // 2026-10-26, 2x 5080 + 2x 5070 Ti, --layer-split 12,25,37 - layer 25 opens the first 5070 Ti stage).  Atomic
    // because the batch-slot threads read this too; a lost race recomputes the same per-device answer.
    static std::atomic<int8_t> per_dev[32];   // 0 unknown, 1 every layer covered on this device, 2 not
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) { (void) cudaGetLastError(); dev = 0; }
    const int8_t known = per_dev[dev].load(std::memory_order_relaxed);
    if (known != 0) return known == 1;
    bool all = !lay.fmt.empty();
    for (const auto& f : lay.fmt)
        if (!fused::native_supported(f.gu_type, f.d_type)) { all = false; break; }
    per_dev[dev].store(all ? 1 : 2, std::memory_order_relaxed);
    return all;
}
// the largest ring: 512 slots; 1024 with the Q2_0 pack's fused experts (P3's smaller buffers, measured there) - the
// native packs' fused layers were measured at 512
inline int ring_cap() { return fused_ring() && !strata::kernels::cpu::expert_layout().native ? RING_MAX : 512; }
// The ring's budget in bytes: the measured slot counts above, at the blob size they were measured with.  It is
// bytes and not slots because a slot is one whole blob and the blob is the pack's - see the note above.
inline constexpr uint64_t Q2_0_BLOB = 1382400ull;   // the blob of the pack the ring was tuned on
inline uint64_t ring_bytes() {
    const uint64_t slots = fused_ring() ? 1024ull : 384ull;   // #136: a fused ring holds two layers' experts
    return (g_pinned_share >= 0.9 ? slots : slots / 4) * Q2_0_BLOB;
}
// ...and what that buys on THIS pack, never past ring_cap(): the slot count `init` lays out, and what the auto
// chunk scan treats as a full ring.  A pack whose blobs are larger than Q2_0's gets fewer slots for the same
// bytes, which is the point - the ring competes with the expert cache for the same VRAM.
// 0.1.39b: on by default (#583); STRATA_RING_BYTES=0 restores 0.1.39's ring, loan and auto chunk list.  It moves the
// prompt path's loan on a native pack (fewer ring slots, the rest kept as cache slots, a larger auto chunk), so a long
// prompt's experts are read through a different mix of resident and streamed groups and its bits differ from 0.1.39's
// (RTX 5070, IQ3_XXS, 32K prompt: +14% to +26%; teacher-forced against the FP16 prompt path in the same band).
// #1454: `bo` shares `emb`'s storage (carve), which frees T * N floats per chunk.  The planner keeps counting them by
// default, so the auto chunk and the borrowed cache slots (and with them the prompt path's bits) are exactly 0.1.40.3's;
// STRATA_EMB_REUSE_ACCOUNT=1 lets it use the saved bytes: a larger chunk or more borrowed slots where VRAM is the limit
// (RTX 3060, IQ3_XXS: chunk 6400 -> 6656, prompt +3.9%), with other rounding in the prompt path.
inline bool emb_reuse_account() {
    const char* v = std::getenv("STRATA_EMB_REUSE_ACCOUNT");
    return v != nullptr && v[0] == '1';
}
inline bool ring_bytes_on() {
    const char* v = std::getenv("STRATA_RING_BYTES");
    return v == nullptr || v[0] != '0';
}
// Wave S7 (opt-in, default OFF, ΔKLD=0.0 when unset):
// STRATA_PF_VRAM_CAP_MIB=<MiB> caps total prefill VRAM (chunk buffers + KV staging + expert staging ring)
// so 128K-256K prefill bounds chunk size T and staging ring slots instead of evicting the MoE expert cache
// (e.g. STRATA_PF_VRAM_CAP_MIB=2048 on RX 7800 XT 16 GB).
inline uint64_t pf_vram_cap_bytes() {
    const char* e = std::getenv("STRATA_PF_VRAM_CAP_MIB");
    if (e == nullptr || e[0] == '\0') return 0;
    errno = 0;
    char* end = nullptr;
    const long long mib = std::strtoll(e, &end, 10);
    if (end == e || errno == ERANGE || mib <= 0) return 0;
    const uint64_t bytes = (uint64_t) std::min<long long>(mib, 1ll << 34) << 20;
    static std::atomic<uint64_t> last_logged{0};
    if (last_logged.exchange(bytes, std::memory_order_relaxed) != bytes) {
        std::fprintf(stderr,
                     "strata prefill: STRATA_PF_VRAM_CAP_MIB=%lld MiB active "
                     "(bounding chunk size T and staging ring slots)\n",
                     (long long) (bytes >> 20));
    }
    return bytes;
}
// Max staging ring slots permitted under STRATA_PF_VRAM_CAP_MIB: reserve at most 1/4 of the cap for the
// staging ring so chunk buffers + KV staging retain headroom; returns 0 when unset (default OFF).
inline int pf_vram_cap_ring_slots() {
    const uint64_t cap = pf_vram_cap_bytes();
    if (cap == 0) return 0;
    const int64_t per = MAXBLOB();
    const int hi = ring_cap();
    if (per <= 0) return hi;
    const int64_t n = (int64_t) ((cap / 4) / (uint64_t) per);
    return (int) std::max<int64_t>(16, std::min<int64_t>(n, hi));
}
inline int ring_budget_slots() {
    const int64_t per = MAXBLOB();
    const int64_t n = per > 0 ? (int64_t) (ring_bytes() / (uint64_t) per) : 0;
    const int cap = ring_cap();
    int r = (int) (n <= 0 ? 0 : (n > cap ? cap : n));
    if (const int vcap = pf_vram_cap_ring_slots(); vcap > 0 && r > vcap) r = vcap;
    return r;
}
inline int ring_slots(size_t T) {
    const char* const v = std::getenv("STRATA_PREFILL_RING");
    const bool has_v = v != nullptr && v[0] != '\0';
#if defined(STRATA_USE_HIP)
    // S6: with the matrix-core attention (the gfx12 default since 148-amd; STRATA_HIP_WMMA=1 or auto elsewhere / forced, on a card that
    // has it) a 96-slot ring: measured with it, 9070 XT 4K prompts 718 -> 1,211 tok/s (16K 1,949 -> 2,032), R9700 4K 2,426 -> 2,483 (16K the same)
    const bool wmma = strata::kernels::qsa_prompt_attn_matrix_cores_requested();
    if (!has_v && g_ring_override <= 0 && wmma) {
        if ((int64_t) T < stream_all_min()) return STAGE;
        // R9700 (gfx1201) 11-03, IQ3_S fused kernels and UD-Q4_K_XL MMQ: a layer's streamed experts want a deeper ring than 96 at chunks
        // up to 8K tokens (ring 256 / 192 / 96, 3 rounds x 2 reps interleaved, prompt tok/s: 4K +12.5% / +11.8% / base, 8K +2.4% / +4.4% /
        // base; UD-Q4 ring 192: 4K +6.9%, 8K +9.5%, 20K +4.0%), while at 16K chunks the extra loan only costs (32K prompt: 256 -0.4%,
        // 192 -1.3%).  The ring is staging depth only; capped at ~800 MiB of blobs (UD-Q4's 3.99 MB blobs: 200 slots).
        // STRATA_PREFILL_RING=96 restores the old value; so does STRATA_GFX12_RING=0.
        // gfx12 only: the ring was measured on an R9700.  The Strix Halo (gfx1151) also runs the matrix-core attention by default on Windows and keeps 96, as in 0.2.10
        // (STRATA_HIP_WMMA=1 on it made the branch above true, and this depth with it).
        const char* gfx12_e = std::getenv("STRATA_GFX12_RING");
        const bool deeper = !(gfx12_e != nullptr && gfx12_e[0] == '0') && strata::kernels::qsa_prompt_attn_matrix_cores_gfx12();
        int r_wmma = 96;
        if (deeper && (int64_t) T < 12288) {
            const int64_t per = MAXBLOB();
            const int cap = per > 0 ? (int) std::max<int64_t>(96, (int64_t) ((800ull << 20) / (uint64_t) per)) : 96;
            r_wmma = std::min(cap, (int64_t) T <= 6144 ? 256 : 192);
        }
        if (const int vcap = pf_vram_cap_ring_slots(); vcap > 0 && r_wmma > vcap) r_wmma = vcap;
        return r_wmma;
    }
#endif
    // the byte budget as this pack's slots: 1024 fused / 384 not on Q2_0, fewer on a pack with bigger blobs.  The
    // unpinned arm stays a slot count (96): it was measured where the host copies are the limit, and there the ring
    // is not what is competing for VRAM.
    // 0.1.39's ring (1024 fused / 384 pinned, 96 when a large share goes through host copies), and the #583 byte
    // budget the auto scan chose for chunks past the size 0.1.39's rule would have picked (set_ring_budget)
    const auto parse_ring_int = [](const char* s, int fallback) -> int {
        if (!s || !s[0]) return fallback;
        errno = 0;
        char* end = nullptr;
        long val = std::strtol(s, &end, 10);
        if (end == s || errno == ERANGE) return fallback;
        if (val < INT_MIN) return INT_MIN;
        if (val > INT_MAX) return INT_MAX;
        return static_cast<int>(val);
    };
    const int pinned_ring = g_pinned_share >= 0.9 ? (fused_ring() ? 1024 : 384) : 96;
    const bool budget = ring_bytes_on() && g_ring_budget > 0 && (int64_t) T > g_ring_small_max;
    const int r = has_v ? parse_ring_int(v, 0) : g_ring_override > 0 ? g_ring_override : budget ? g_ring_budget : pinned_ring;
    if (has_v && r == STAGE) return STAGE; // Explicit opt-in to routed-only staging, including large chunks.
    int big = r < 16 ? 16 : r > ring_cap() ? ring_cap() : r;
    if (!has_v) {
        if (const int vcap = pf_vram_cap_ring_slots(); vcap > 0 && big > vcap) big = vcap;
    }
    return (int64_t) T >= stream_all_min() ? big : STAGE;
}
// The staging buffers a layout holds: the ring, and at least STAGE_GRP for the staged walk's grouped gather.  Counted
// and taken through this one place, so the bytes the prompt path borrows cover every buffer it writes.
inline int stage_slots(size_t T) { return std::max(ring_slots(T), STAGE_GRP); }
constexpr int DQ = 8;              // dequantized-expert ring (FP16 gate/up + down; Wave 4D-1 grouped PFG batching)
// The BF16-weight projections (hyper-connection, SSM alpha/beta, indexer, router, shared gate, PLE key/value) take
// BF16 activations here and FP32 ones in decode. STRATA_PREFILL_BF16X2=1 adds each activation's BF16 remainder as a
// second GEMM (Y = W.hi + W.lo, ~16 mantissa bits): a router that picks its top 10 from the same x decode would.
// 2 = all but the hyper-connection's; 1 = the hyper-connection's too (its activations are 10240 wide and its up
// projection writes as much: slower); 0 (the default: opt-in, it changes the prompt path's numbers) = off.
// `f16_io`: the stage's FP16 prompt path (Prefill::init decides it once per stage, on the stage's own device): FP16
// activations carry 11 mantissa bits, so the BF16 low part does not apply there.
inline int ring_parse_env_int(const char* name, int fallback) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return fallback;
    errno = 0;
    char* end = nullptr;
    long val = std::strtol(e, &end, 10);
    if (end == e || errno == ERANGE) return fallback;
    if (val < INT_MIN) return INT_MIN;
    if (val > INT_MAX) return INT_MAX;
    return static_cast<int>(val);
}
inline int bf16x2_mode(bool f16_io) {
    if (f16_io) return 0;
    return ring_parse_env_int("STRATA_PREFILL_BF16X2", 0);
}
inline bool bf16x2(bool f16_io) { return bf16x2_mode(f16_io) != 0; }
// STRATA_HANDOFF_PIPE=P (opt-in, 2..16; unset/0/1 = the one copy): a layer split hands a chunk's rows on in P row pieces.
// The stage records an event when its chunk's work is done and one after each piece's copy into the pinned hand-off
// buffer, waits on the host only for the first (what on_stage_chunk's checkpoint parts and the error check need), and
// starts the next stage at once: that stage's upload of piece i waits on piece i's event on the GPU, so its uploads
// overlap the remaining downloads (separate PCIe links; the 3090s here have no P2P) and the thread start is hidden
// behind them.  The same bytes land in the same rows before the next stage's first kernel: exact.  No device memory;
// the events and the existing two pinned buffers per stage only.
static constexpr int kHandPiecesMax = 16;
static int handoff_pipe_pieces() {
    const int p = ring_parse_env_int("STRATA_HANDOFF_PIPE", 0);
    return p >= 2 ? std::min(p, kHandPiecesMax) : 0;
}
// rows [r0, r0 + nr) of piece i of a T-row chunk in P pieces (the same split on both sides of a hand-off)
static void handoff_piece(int64_t T, int P, int i, int64_t& r0, int64_t& nr) {
    if (P <= 0 || T <= 0 || i < 0) { r0 = 0; nr = 0; return; }
    const int64_t per = (T - 1) / P + 1;
    r0 = std::min<int64_t>(T, (int64_t) i * per);
    nr = std::min<int64_t>(T, r0 + per) - r0;
}
// STRATA_HANDOFF_PIPE: the next stage's chunks run on one thread of the stage's own, started once and pinned once
// (std::async started a thread per chunk: ~1 ms from the hand-off to the next stage's first call, measured with nsys).
// The futures are the same (run_impl's result, or what it threw), so the chain's waits do not change.
// (STRATA_HANDOFF_PIPE_WORKER=0: a thread per chunk again, for an A/B of the two halves.)
static bool handoff_pipe_worker() {
    const bool v = ring_parse_env_int("STRATA_HANDOFF_PIPE_WORKER", 1) != 0;
    return handoff_pipe_pieces() > 0 && v;
}
struct HandWorker {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::packaged_task<bool()>> jobs;
    bool stop = false;
    std::thread th;
    HandWorker() {
        th = std::thread([this] {
            strata::platform::name_this_thread("strata-hand");
            strata::aux_cpus::pin_current_thread();
            for (;;) {
                std::packaged_task<bool()> job;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [this] { return stop || !jobs.empty(); });
                    if (jobs.empty()) return;   // stopped, and every job taken has run (no broken promise)
                    job = std::move(jobs.front());
                    jobs.pop_front();
                }
                job();
            }
        });
    }
    std::future<bool> submit(std::packaged_task<bool()> job) {
        std::future<bool> f = job.get_future();
        {
            std::lock_guard<std::mutex> lk(mu);
            jobs.push_back(std::move(job));
        }
        cv.notify_one();
        return f;
    }
    ~HandWorker() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_one();
        if (th.joinable()) th.join();
    }
};

// S23 (opt-in STRATA_HC_UPMIX=1): the hyper-connection read's up projection and gr_mix_r as one kernel (gr_upmix: gfx11,
// and CUDA sm_80+ on chunks of 33+ tokens - there, with CUDA 13.3 on an RTX 5090, cuBLAS's up GEMM sums K in the fused
// kernel's order and the read is the default pair's bits: gr_upmix_parity, STRATA_HC_UPMIX_CHECK);
// STRATA_HC_UPMIX_CHECK=N also runs the default pair on the first N reads and reports the difference of `mixed`
static int64_t pf_switch_min_t() {   // S23: STRATA_PF_SWITCH_MIN_T=N - the rounding-level prompt switches only on chunks of
    // N or more tokens (shorter prompts keep the default numerics, and their outputs; the switches pay on long ones)
    const char* e = std::getenv("STRATA_PF_SWITCH_MIN_T");
    if (e == nullptr || e[0] == '\0') return 0;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(e, &end, 10);
    if (end == e || errno == ERANGE) return 0;
    return (int64_t) v;
}
// STRATA_PF_DM16 (gfx11, the F16 fused expert kernels): the down rows go to the combine as FP16 instead of FP32 (half the bytes written and read)
inline bool pf_dm16() {
    const char* e = std::getenv("STRATA_PF_DM16");
    return e != nullptr && e[0] == '1';
}
inline bool hc_upmix() {
    const char* e = std::getenv("STRATA_HC_UPMIX");
    return e != nullptr && e[0] == '1';
}
// CUDA: the fused read only on chunks of 33+ tokens - below that cuBLAS's up GEMM takes another kernel, rounding-level
// apart, so short chunks keep the default pair
inline int64_t hc_upmix_min_t() {
#if defined(__HIPCC__)
    return 0;
#else
    return 33;
#endif
}
inline bool bf16x2_hc(bool f16_io) { return bf16x2_mode(f16_io) == 1; }
// S23 (opt-in STRATA_CVEC_FUSE=1): a steered layer's FFN write + control vector + the next half's norm in one pass
// over R (gr_write_cvec_norm_rs; bitwise the gr_write + cvec_apply + gr_norm_rs it replaces)
// S23 (opt-in STRATA_PF_HCDOWN=1, on chunks of STRATA_PF_SWITCH_MIN_T+ tokens): the hyper-connection read's down and
// inject projections as one WMMA GEMM over xn16 (strata_pf_hcdown_bf16), xn16 written with token stride
// 10240 + 64.  Rounding-level (another k order than hipBLASLt): quality-gated.
inline bool pf_hcdown() {
    const char* e = std::getenv("STRATA_PF_HCDOWN");
    return e && e[0] == '1';
}
constexpr int64_t XN_PAD = 64;
// S (opt-in STRATA_HCD_EXACT=1, on chunks of STRATA_PF_SWITCH_MIN_T+ tokens): the HC down projection by a WMMA kernel with
// hipBLASLt's own k order (bitwise: strata_pf_hcdown_exact_bf16), xn16 written with token stride 10240 + 64 (the inject
// projection stays on hipBLASLt, reading that stride)
inline bool hcd_exact() {
    const char* e = std::getenv("STRATA_HCD_EXACT");
    return e && e[0] == '1';
}
// Phase B1 (opt-in STRATA_PF_HC_FUSE=1, default OFF): fuses HC read into 2 RDNA3 WMMA/LDS passes:
//   Pass 1: strata_pf_hcdown_silu_bf16 (down + SiLU + act16 pack + inject, eliminating FP32 `lo` round-trip & `gr_silu`)
//   Pass 2: gr_upmix (up + mix, eliminating FP32 `gated` round-trip).
inline bool pf_hc_fuse() {
    const char* e = std::getenv("STRATA_PF_HC_FUSE");
    return e && e[0] == '1';
}
inline bool hc_pad() { return pf_hcdown() || hcd_exact() || pf_hc_fuse(); }
// STRATA_QSA_FUSE_NR (default on, =0 runs rms_rows + rope [+ split_q] as separate kernels): the QSA layer's K, query and
// indexer-query norm + rotary in one pass each (strata::prefill::rms_rope_rows; the same bits as the chain it replaces).
// STRATA_QSA_FUSE_GATE (default on, =0 keeps the separate gate_attn pass): the attention output gate sigmoid(gate) * O in the
// epilogue of the matrix-core prompt attention (qsa_prompt_attn_batch_gated; the same bits as gate_attn).  Only where that
// kernel runs and the output is not rotated back (kv_rot / hybrid K8V4 rotate it before the gate).
inline bool qsa_fuse_gate() {
    const char* e = std::getenv("STRATA_QSA_FUSE_GATE");
    return !(e != nullptr && e[0] == '0');
}
inline bool qsa_fuse_nr() {
    const char* e = std::getenv("STRATA_QSA_FUSE_NR");
    return !(e != nullptr && e[0] == '0');
}
inline bool cvec_fuse() {
    const char* e = std::getenv("STRATA_CVEC_FUSE");
    return e && e[0] == '1';
}
// S23 (opt-in STRATA_PF_PAD=1 with STRATA_PF_GEMM=1): the FP16 activations of the two K 6144 projections (ssm_out's
// y_h, attn_output's attn_h) with row stride 6144 + 64, so the GEMM's rows do not camp on the memory channels (the
// 4 KB-multiple stride; Gemm::native pads the weight the same way).  Same bits.
inline bool pf_pad() {
    const char* p = std::getenv("STRATA_PF_PAD");
    const char* g = std::getenv("STRATA_PF_GEMM");
    if (!(p && p[0] == '1' && g && g[0] == '1')) return false;
    // The padded stride pays only for strata_pf_gemm_f16_ld, which is built for the gfx11 matrix cores.  On another
    // card nothing takes a padded X (it used to end the engine: "a padded X ... needs STRATA_PF_PAD's path", #1237):
    // do not pad, and say so once.
    if (!strata_pf_padded_gemm_available()) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "prefill gemm: STRATA_PF_PAD needs the padded gfx11 product, which this card does not run; "
                                 "not padding\n");
        }
        return false;
    }
    return true;
}
constexpr int64_t ZV_PAD = 64;

// F-1: STRATA_GR_UNFUSED=1 keeps the FP32 copy of the normalized rows (gr_norm + gr_mix), the A/B arm
inline bool gr_unfused() {
    const char* e = std::getenv("STRATA_GR_UNFUSED");
    return e && e[0] == '1';
}

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// STRATA_PF_ALLOC_TRACE=1 (diagnostic, no behaviour change; round 0216): the free-memory figure (cudaMemGetInfo) around the prompt path's
// allocations, against what the code asked for, to see what `bytes_needed` does not count (RESULTS-STRIX2.md).
inline bool pf_alloc_trace() {
    const char* e = std::getenv("STRATA_PF_ALLOC_TRACE");
    return e != nullptr && e[0] == '1';
}
inline int64_t pf_free_mib() {
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) { (void) cudaGetLastError(); return 0; }
    return (int64_t) (f >> 20);
}
// one line: the free figure now, its drop since the last mark, and what the code itself asked for in between (MiB)
inline void pf_mark(const char* what, int64_t& last, uint64_t asked_bytes = 0) {
    if (!pf_alloc_trace()) return;
    const int64_t now = pf_free_mib();
    std::fprintf(stderr, "prefill alloc trace: %-44s free %7lld MiB, dropped %7lld MiB, asked %7lld MiB\n", what, (long long) now,
                 (long long) (last - now), (long long) (asked_bytes >> 20));
    last = now;
}

// Either cudaMalloc (owned, freed with the object) or a bump allocation from a borrowed region; with no base and
// no region it only counts, which is how `bytes_needed` sizes the region.
struct Alloc {
    uint64_t tr_asked = 0, tr_n = 0;   ///< STRATA_PF_ALLOC_TRACE: the cudaMalloc takes' sizes, and how far the free figure fell over them
    int64_t tr_drop = 0;
    uint8_t* base = nullptr;
    uint64_t cap = 0, used = 0;
    uint64_t failed_bytes = 0;          ///< the take that could not be allocated; the failure message names it
    uint64_t granule = 0;               ///< count_only: each take rounds up to this (cudaMalloc's 2 MiB pages: owned buffers)
    uint64_t planned_bytes = 0;         ///< X10: cumulative bytes of the count_only estimate pass
    bool plan_mismatch = false;         ///< X10: stop shrinking once actual allocation exceeds the plan
    bool count_only = false;
    bool spill = false, spilled = false;
    std::vector<void*>* owned = nullptr;
    template <typename T> T* take(size_t n, bool& ok) {
        // X10 (upstream workspace_plan.hpp, default OFF via STRATA_PF_WORKSPACE_GUARD=1):
        // checked count * sizeof(T), 256 B alignment, 2 MiB count_only granule,
        // add/cap overflow and estimate-vs-actual mismatch (stop shrinking on mismatch).
        if (::strata::prefill::workspace_plan_guard_enabled()) {
            const uint64_t cap_check = count_only ? cap : (base != nullptr ? cap : ~uint64_t(0));
            const auto chk = ::strata::prefill::checked_take_bytes(
                (uint64_t) n, sizeof(T), used, cap_check, count_only ? granule : 0);
            if (!chk.ok || plan_mismatch) {
                if (!chk.ok && planned_bytes > 0 && !count_only) plan_mismatch = true;
                ok = false;
                failed_bytes = chk.failed_bytes ? chk.failed_bytes : chk.bytes;
                return nullptr;
            }
            if (count_only) {
                used = chk.next_used;
                planned_bytes = used;
                return nullptr;
            }
            if (planned_bytes > 0 && chk.next_used > planned_bytes) {
                plan_mismatch = true;
                ok = false;
                failed_bytes = chk.bytes;
                return nullptr;
            }
        }
        constexpr uint64_t kMaxBytes = ~uint64_t(0) - 511ull;
        if ((uint64_t) n > kMaxBytes / sizeof(T)) { ok = false; failed_bytes = ~uint64_t(0); return nullptr; }
        uint64_t bytes = ((uint64_t) n * sizeof(T) + 256ull + 255ull) & ~255ull;
        if (count_only) {
            if (granule > 0) {
                if (bytes > ~uint64_t(0) - (granule - 1)) { ok = false; failed_bytes = bytes; return nullptr; }
                bytes = (bytes + granule - 1) / granule * granule;
            }
            if (used > ~uint64_t(0) - bytes) { ok = false; failed_bytes = bytes; return nullptr; }
            used += bytes;
            return nullptr;
        }
        if (base != nullptr && !spilled && bytes <= cap && used <= cap - bytes) {
            T* p = (T*) (base + used);
            used += bytes;
            return p;
        }
        if ((base != nullptr && !spill) || owned == nullptr) { ok = false; failed_bytes = bytes; return nullptr; }
        void* p = nullptr;
        const int64_t tr0 = pf_alloc_trace() ? pf_free_mib() : 0;
        if (cudaMalloc(&p, bytes) != cudaSuccess) { (void) cudaGetLastError(); ok = false; failed_bytes = bytes; return nullptr; }
        if (pf_alloc_trace()) { tr_drop += tr0 - pf_free_mib(); tr_asked += bytes; ++tr_n; }
        spilled = true;
        owned->push_back(p);
        used += bytes;
        return (T*) p;
    }
};

}  // namespace

// Step 4 of the prompt-speed plan: the experts the arena could not pin (a third of the streamed ones on IQ3_S) are
// copied into pinned buffers by these threads, ahead of the launches.  Copied in line by the launching thread they
// left the GPU without queued work while each ~2 MB memcpy ran (~15 s of a 32K prompt on IQ3_S).  Job j - a layer's
// j-th unpinned expert, in launch order - lands in host buffer j % kRing, which is free again once the DMA of job
// j - kRing (recorded by the launching thread, `issued`) is done.
