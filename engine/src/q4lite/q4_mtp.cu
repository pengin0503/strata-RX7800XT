// src/q4lite/q4_mtp.cu - see q4_mtp.hpp.  The MTP layer on plain fp32 weights (BF16 on file, widened at load), the routed experts through KEXP's kernels (the sidecar's own
// Section 3 / 4, layer_base 0), the attention through q4_attn (own KV cache and indexer state), and the greedy speculative loop.
#include "q4_mtp.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/core/format_agnostic_opt.hpp"
#include "strata/core/phase_sampling.hpp"
#include "strata/spec/mtp_cum_window.hpp"
#include "strata/spec/window_rule.hpp"
#include "../spec/swift_spec_unified_dispatch.hpp"

#include "q4_attn.hpp"
#include "q4_elastic.hpp"
#include "q4_glue.hpp"
#include "q4_kv_elastic.hpp"
#include "q4_moe.hpp"
#include "q4_spec.hpp"
#include "ling32_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "q4_env.hpp"
#include "q4_mtp_reserve.hpp"
#include <cstring>
#include <functional>
#include <initializer_list>
#include <map>
#include <random>
#include <utility>

#include "q4_mtp_kernels.cuh"

namespace strata::q4lite {

// ------------------------------------------------------------------------------------------------ graph-based speculative cycle
void Q4Mtp::set_graphs(bool on) { p_->use_graphs = on; }
void Q4Mtp::set_head_rows(int n) { p_->head_rows = n; }
void Q4Mtp::set_subset_active(bool on) { p_->subset_active = on; }
bool Q4Mtp::elastic_kv_enabled() const { return p_->use_kv_el; }
bool Q4Mtp::ensure_kv(int need_cells, std::string& err) { return p_->ensure_kv(need_cells, err); }
void Q4Mtp::set_kv_chunk_source(ChunkPool* src) { if (p_->use_kv_el) p_->kv_el.set_source(src); }

bool Q4Mtp::load_screen(const Q4File& f, std::string& err) {
    Impl& I = *p_;
    const TensorInfo* ti = f.man().find2("top64k_screen_ids_i32");
    const TensorInfo* th = f.man().find2("dfly_screen_head_s4k");
    if (!ti || !th) { err = "the target file has no Section 2 screen head (top64k_screen_ids_i32 / dfly_screen_head_s4k)"; return false; }
    if (ti->bytes == 0 || (ti->bytes % 4) != 0) { err = "screen head: invalid top64k_screen_ids_i32 byte size"; return false; }
    if (ti->bytes / 4 > static_cast<uint64_t>(std::numeric_limits<int>::max())) { err = "screen head: row count overflows int"; return false; }
    const int rows = static_cast<int>(ti->bytes / 4);
    if (static_cast<uint64_t>(rows) * (I.c.D / 256) * sk_bytes(4) != th->bytes) { err = "screen head: byte count does not match [rows, D] S4_K"; return false; }
    auto cleanup_screen = [&]() {
        if (I.screen_buf) { cudaFree(I.screen_buf); I.screen_buf = nullptr; }
        if (I.d_screen_idx) { cudaFree(I.d_screen_idx); I.d_screen_idx = nullptr; }
        if (I.d_screen_ids) { cudaFree(I.d_screen_ids); I.d_screen_ids = nullptr; }
        I.use_screen = false;
        I.screen_rows = 0;
    };
    if (I.screen_buf || I.d_screen_idx || I.d_screen_ids) {
        if (I.s) (void)cudaStreamSynchronize(I.s);
        cleanup_screen();
    }
    std::vector<uint8_t> raw;
    if (!f.read_tensor(*ti, 2, raw, err)) return false;
    if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_screen_ids), raw.size()), "screen ids", err) ||
        !cu_ok(cudaMemcpyAsync(I.d_screen_ids, raw.data(), raw.size(), cudaMemcpyHostToDevice, I.s), "screen ids H2D", err) ||
        !cu_ok(cudaStreamSynchronize(I.s), "screen ids sync", err) ||
        !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_screen_idx), 8), "screen idx", err)) {
        cleanup_screen();
        return false;
    }
    if (!f.read_tensor(*th, 2, raw, err)) { cleanup_screen(); return false; }
    if (!cu_ok(cudaMalloc(&I.screen_buf, raw.size()), "screen head", err) ||
        !cu_ok(cudaMemcpyAsync(I.screen_buf, raw.data(), raw.size(), cudaMemcpyHostToDevice, I.s), "screen head H2D", err) ||
        !cu_ok(cudaStreamSynchronize(I.s), "screen head sync", err)) {
        cleanup_screen();
        return false;
    }
    I.screen.p = static_cast<const uint8_t*>(I.screen_buf);
    I.screen.code = 4;
    I.screen.rows = rows;
    I.screen.cols = I.c.D;
    I.screen_rows = rows;
    I.use_screen = true;
    return true;
}

bool Q4Mtp::spec_init(int K, std::string& err) {
    Impl& I = *p_;
    if (!I.arena) { err = "Q4Mtp::spec_init before init"; return false; }
    if (K < 1 || K > 8) { err = "spec_init: 1 <= K <= 8"; return false; }
    const auto plan = strata::spec::PingPongGraphDepthPlan::build(
        static_cast<uint32_t>(K > 7 ? 7 : K), I.use_graphs);
    if (!plan.is_valid()) { err = "spec_init: invalid ping-pong graph depth plan"; return false; }
    I.K = K;
    return true;
}

// d1 (host) is the first draft of the next window whose first position is pn; chains the draft steps 2..K from the drafter's Rsel.  drafts[0..K-1] out.
bool Q4Mtp::spec_prime(int pn, int d1, int* drafts, std::string& err) {
    if (!drafts) { err = "spec_prime: null drafts"; return false; }
    Impl& I = *p_;
    cudaStream_t s = I.s;
    const int run_k = std::max(1, std::min(I.K, I.max_ctx - pn + 1));
    if (run_k > 1 && !I.ensure_kv(pn + run_k - 1, err)) return false;
    const bool legacy_scalar_h2d = env_starts_one("STRATA_Q4_SPEC_SCALAR_LEGACY_H2D");
    if (!legacy_scalar_h2d) {
        // Wave 8: coalesce 3 tiny stack-sourced 4B H2D DMA copies into 1 kernarg launch (bit-identical)
        gpu::spec_prime_init(I.d_conf, I.d_pn, I.d_dr, 1.0f, pn, d1, s);
    } else {
        const int hp[2] = {pn, d1};
        const float one = 1.0f;   // the first draft's confidence is not computed by the eager step that made it
        if (!cu_ok(cudaMemcpyAsync(I.d_conf, &one, sizeof(float), cudaMemcpyHostToDevice, s), "conf H2D", err)) return false;
        if (!cu_ok(cudaMemcpyAsync(I.d_pn, &hp[0], sizeof(int), cudaMemcpyHostToDevice, s), "pn H2D", err) || !cu_ok(cudaMemcpyAsync(I.d_dr, &hp[1], sizeof(int), cudaMemcpyHostToDevice, s), "d1 H2D", err))
            return false;
    }
    I.reset_round_env();
    for (int j = 1; j < run_k; ++j)
        if (!I.draft_step(j, err)) return false;
    gpu::pack_report(I.d_pn, I.d_pn, I.d_dr, I.d_conf, I.d_report, s);   // (keep / am slots unused here)
    if (!cu_ok(cudaMemcpyAsync(I.h_report, I.d_report, 40 * sizeof(int), cudaMemcpyDeviceToHost, s), "report D2H", err) || !cu_ok(cudaStreamSynchronize(s), "spec_prime", err)) return false;
    I.h_ids_inflight = false;
    for (int j = 0; j < run_k; ++j) drafts[j] = I.h_report[17 + j];
    for (int j = run_k; j < I.K; ++j) drafts[j] = d1;
    return true;
}

template <class BodyFn>
bool Q4Mtp::Impl::run_graph(cudaGraphExec_t& ge, int& state, BodyFn&& body_fn, std::string& err) {
    if (state == 0 || !use_graphs) {   // first call: eagerly (kernel warm-up)
        const bool ok = body_fn(s);
        if (ok && use_graphs) state = 1;
        return ok;
    }
    if (state == 1) {
        if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "MTP graph begin", err)) return false;
        const bool bok = body_fn(s);
        cudaGraph_t g = nullptr;
        cudaError_t e = cudaStreamEndCapture(s, &g);
        if (!bok || e != cudaSuccess || !g) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("MTP graph end: ") + cudaGetErrorString(e); else if (bok) err = "MTP graph end: null graph"; return false; }
        if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
        e = cudaGraphInstantiate(&ge, g, 0);
        cudaGraphDestroy(g);
        if (e != cudaSuccess) { ge = nullptr; err = std::string("MTP graph instantiate: ") + cudaGetErrorString(e); return false; }
        state = 2;
    }
    return cu_ok(cudaGraphLaunch(ge, s), "MTP graph launch", err);
}

// draft step j (1-based, j >= 1): Rsel + the token d_dr[j - 1] at position (next window start) - 1 + j -> d_dr[j]; graph-captured after one eager call
bool Q4Mtp::Impl::draft_step(int j, std::string& err) {
    auto launch = [&](cudaStream_t st) -> bool {
        gpu::scalar_sum(d_pos, d_pn, nullptr, j - 1, st);
        attn_win_set_pos_dev(as, win, d_pos, 0, 1, st);
        auto nosec = [](const char*) {};
        conf_dst = d_conf + j;
        return body(1, Rsel, d_dr + (j - 1), 1, 0, nullptr, d_dr + j, nosec, err);
    };
    return run_graph(gstep[j], gstate_step[j], launch, err);
}

bool Q4Mtp::set_tail(int T, std::string& err) {
    Impl& I = *p_;
    if (!I.arena) { err = "Q4Mtp::set_tail before init"; return false; }
    if (T < 0 || T > 8) { err = "--mtp-tail: 0..8"; return false; }
    const bool tight = I.vram_tight || q4_mtp_vram_tight_enabled();
    const auto mtp_budget = strata::spec::plan_partial_mtp_for_vram(
        tight ? (16ULL * strata::spec::kBytesPerGiB) : strata::spec::kFullMtpVramThresholdBytes);
    const int need_cap = (T > 0) ? ((tight && mtp_budget.use_partial_mtp) ? T : 8) : 0;
    if (I.tail != T || (need_cap > I.tail_cap) || (T == 0 && tight && I.d_Rtail != nullptr)) {
        if (I.s) (void)cudaStreamSynchronize(I.s);
        for (int n = 0; n < 17; ++n) {
            if (I.gref_t[n]) { cudaGraphExecDestroy(I.gref_t[n]); I.gref_t[n] = nullptr; }
            I.gstate_ref_t[n] = 0;
        }
    }
    if (T == 0 && tight && I.d_Rtail != nullptr) {
        cudaFree(I.d_Rtail);
        I.d_Rtail = nullptr;
        I.tail_cap = 0;
    } else if (T > 0 && (I.d_Rtail == nullptr || need_cap > I.tail_cap)) {
        if (I.d_Rtail != nullptr) {
            cudaFree(I.d_Rtail);
            I.d_Rtail = nullptr;
            I.tail_cap = 0;
        }
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_Rtail), static_cast<size_t>(need_cap) * I.c.hcD() * sizeof(float)), "MTP tail rows", err)) return false;
        I.tail_cap = need_cap;
    }
    I.tail = T;
    return true;
}

// after eng.spec_launch(window of N = K + 1 tokens): the refresh window with the TRUE residuals of the kept rows (the drafter's KV; draft 1 of the next round from its last
// row), the draft steps 2..K, and the report [keep, argmax rows, drafts] -> rep[16] (host, one sync)
bool Q4Mtp::spec_enqueue_wait(const Q4Engine::SpecDev& sd, int N, int* rep, std::string& err) {
    Impl& I = *p_;
    cudaStream_t s = I.s;
    if (N < 2 || N > 16) { err = "spec: window size out of range (2..16)"; return false; }   // N = K + 1 for MTP windows; host-drafted windows (--lookup) are 2..16 wide
    I.reset_round_env();
    auto refresh = [&](cudaStream_t st) -> bool {
        gpu::build_refresh_ids(sd.ids, sd.am, sd.keep, N, I.d_ids, st);
        attn_win_set_pos_dev(I.as, I.win, sd.p0, 0, N, st);
        auto nosec = [](const char*) {};
        I.conf_dst = I.d_conf;
        if (!I.body(N, sd.R, I.d_ids, 2, 0, sd.keep, I.d_dr, nosec, err)) return false;
        gpu::scalar_sum(I.d_pn, sd.p0, sd.keep, 0, st);   // the next window starts here
        return true;
    };
    // --mtp-tail T: the last T kept rows only (one drafter pass of T rows however wide the window is; the drafter's KV has gaps where earlier kept rows were not fed)
    auto refresh_tail = [&](cudaStream_t st) -> bool {
        const int HD = I.c.hcD();
        gpu::tail_prep(sd.ids, sd.am, sd.keep, sd.R, N, I.tail, HD, sd.p0, I.d_ids, I.d_Rtail, I.d_aux, st);
        attn_win_set_pos_dev(I.as, I.win, I.d_aux, 0, I.tail, st);
        auto nosec = [](const char*) {};
        I.conf_dst = I.d_conf;
        if (!I.body(I.tail, I.d_Rtail, I.d_ids, 2, 0, I.d_aux + 1, I.d_dr, nosec, err)) return false;
        gpu::scalar_sum(I.d_pn, sd.p0, sd.keep, 0, st);   // the next window starts here
        return true;
    };
    if (I.tail > 0 && N > I.tail) {
        if (!I.run_graph(I.gref_t[N], I.gstate_ref_t[N], refresh_tail, err)) return false;
    } else if (!I.run_graph(I.gref[N], I.gstate_ref[N], refresh, err)) return false;
    for (int j = 1; j < I.K; ++j)
        if (!I.draft_step(j, err)) return false;
    gpu::pack_report(sd.keep, sd.am, I.d_dr, I.d_conf, I.d_report, s);
    if (!cu_ok(cudaMemcpyAsync(I.h_report, I.d_report, 40 * sizeof(int), cudaMemcpyDeviceToHost, s), "report D2H", err) || !cu_ok(cudaStreamSynchronize(s), "spec round", err)) return false;
    I.h_ids_inflight = false;
    const uint32_t keep_u = I.h_report[0] > 0 ? static_cast<uint32_t>(I.h_report[0]) : 0u;
    (void)strata::spec::unified_dispatch::Spec0236Context::should_skip_rollback(keep_u, static_cast<uint32_t>(N));
    std::memcpy(rep, I.h_report, 40 * sizeof(int));
    return true;
}

// ------------------------------------------------------------------------------------------------ speculative SAMPLING helpers
namespace {
struct Dist {
    int n = 0;
    int idx[64];
    double pr[64];   // normalised after the cuts
    double prob_of(int t) const { for (int i = 0; i < n; ++i) if (idx[i] == t) return pr[i]; return 0.0; }
    int draw(std::mt19937_64& rng, int skip = -1) const {   // sample, optionally with token `skip` removed (the residual after a rejected draft)
        if (n <= 0) return 0;
        double z = 0;
        for (int i = 0; i < n; ++i) if (idx[i] != skip) z += pr[i];
        if (z <= 0) return idx[0];
        double r = std::uniform_real_distribution<double>(0, z)(rng);
        int last = idx[0];
        for (int i = 0; i < n; ++i) {
            if (idx[i] == skip) continue;
            last = idx[i];
            r -= pr[i];
            if (r <= 0) return idx[i];
        }
        return last;
    }
};

inline bool spec_sample_legacy_enabled() { return env_is_one("STRATA_Q4_SPEC_SAMPLE_LEGACY"); }

void finalize_dist(const float* val, int n, const SpecSampling& q, Dist& d, float eff_temp) {
    if (n <= 0) { d.n = 1; d.idx[0] = 0; d.pr[0] = 1.0; return; }
    double z = 0;
    for (int i = 0; i < n; ++i) { d.pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / eff_temp); z += d.pr[i]; }
    if (!(z > 0.0)) {
        d.n = 1; d.pr[0] = 1.0;
        return;
    }
    int cut = n;
    if (q.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && d.pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0;
    if (q.top_p < 1.0f) for (int i = 0; i < cut; ++i) { acc += d.pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += d.pr[i];
    if (!(zc > 0.0)) {
        d.n = 1; d.pr[0] = 1.0;
        return;
    }
    for (int i = 0; i < cut; ++i) d.pr[i] /= zc;
    d.n = cut;
}

void make_dist_from_logits(const float* lg, int V, const SpecSampling& q, Dist& d, float eff_temp) {
    if (!lg || V <= 0) { d.n = 1; d.idx[0] = 0; d.pr[0] = 1.0; return; }
    if (!(eff_temp > 0.0f) || !std::isfinite(eff_temp)) {
        int best = 0;
        float best_v = -INFINITY;
        bool have = false;
        for (int i = 0; i < V; ++i) {
            const float x = lg[i];
            if (std::isnan(x)) continue;
            if (!have || x > best_v) { best = i; best_v = x; have = true; }
        }
        d.n = 1; d.idx[0] = best; d.pr[0] = 1.0;
        return;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    float val[64]{};
    int n = 0;
    for (int i = 0; i < V; ++i) {
        const float x = lg[i];
        if (std::isnan(x)) continue;
        if (n == K && !(x > val[K - 1])) continue;
        int p = (n < K) ? n++ : (K - 1);
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; d.idx[p] = d.idx[p - 1]; --p; }
        val[p] = x;
        d.idx[p] = i;
    }
    if (n == 0) { d.n = 1; d.idx[0] = 0; d.pr[0] = 1.0; return; }
    finalize_dist(val, n, q, d, eff_temp);
}

// the candidate distribution the serve's pick() draws from (same tie rules, same cuts); greedy: a point mass on the first maximum.  lg_in is not modified (penalties work on a copy).
void make_dist(const float* lg_in, int V, const SpecSampling& q, const std::vector<int>& seq, std::vector<float>& copy, std::vector<int>& scratch, Dist& d, float eff_temp_override = -1.0f) {
    const float eff_temp = (eff_temp_override >= 0.0f) ? eff_temp_override : q.temperature;
    const float* lg = lg_in;
    if (q.has_penalty() && q.pen_last_n != 0) {
        copy.assign(lg_in, lg_in + V);
        apply_penalties(copy.data(), V, q, seq, scratch);
        lg = copy.data();
    }
    make_dist_from_logits(lg, V, q, d, eff_temp);
}

// Wave 9 zero-copy variant: applies penalties in-place on caller-owned logits buffer using (seq, extra_drafts) directly without copying seq or V-length logits.
void make_dist_inplace(float* lg_mut, int V, const SpecSampling& q, const int* seq_data, int seq_n, const int* extra_data, int extra_n, std::vector<int>& scratch, Dist& d, float eff_temp_override = -1.0f) {
    const float eff_temp = (eff_temp_override >= 0.0f) ? eff_temp_override : q.temperature;
    if (q.has_penalty() && q.pen_last_n != 0) {
        apply_pen_window(lg_mut, V, q, seq_data, seq_n, extra_data, extra_n, scratch);
    }
    make_dist_from_logits(lg_mut, V, q, d, eff_temp);
}

void make_dist_filtered(const gpu::FilteredLogitsRow& row, const SpecSampling& q, Dist& d, float eff_temp_override = -1.0f) {
    const float eff_temp = (eff_temp_override >= 0.0f) ? eff_temp_override : q.temperature;
    const int cnt = row.count;
    if (cnt <= 0) { d.n = 1; d.idx[0] = 0; d.pr[0] = 1.0; return; }
    if (!(eff_temp > 0.0f) || !std::isfinite(eff_temp)) {
        int best_id = 0;
        float best_v = -INFINITY;
        bool have = false;
        for (int i = 0; i < cnt; ++i) {
            const float v = row.vals[i];
            if (std::isnan(v)) continue;
            const int id = row.ids[i];
            if (!have || v > best_v || (v == best_v && id < best_id)) { best_v = v; best_id = id; have = true; }
        }
        d.n = 1; d.idx[0] = best_id; d.pr[0] = 1.0;
        return;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    float val[64]{};
    int n = 0;
    for (int i = 0; i < cnt; ++i) {
        const float x = row.vals[i];
        if (std::isnan(x)) continue;
        const int id = row.ids[i];
        if (n == K && (x < val[n - 1] || (x == val[n - 1] && id >= d.idx[n - 1]))) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && (val[p - 1] < x || (val[p - 1] == x && d.idx[p - 1] > id))) {
            val[p] = val[p - 1];
            d.idx[p] = d.idx[p - 1];
            --p;
        }
        val[p] = x;
        d.idx[p] = id;
    }
    if (n == 0) { d.n = 1; d.idx[0] = 0; d.pr[0] = 1.0; return; }
    finalize_dist(val, n, q, d, eff_temp);
}
}  // namespace


// ------------------------------------------------------------------------------------------------ the decoder (CLI and serve)
SpecDecoder::SpecDecoder(Q4Engine& e, Q4Mtp& m, int K) : eng_(e), mtp_(m), K_(K) {}

void SpecDecoder::reset() {
    mtp_.reset();
    mtp_pos_ = 0;
}

void SpecDecoder::resume_at(int start) {
    // the drafter's KV pool keeps the old rows of positions < start (dense attention reads them); a gap (a few plain-decoded tokens) only costs draft quality, so nothing is cleared
    if (start == 0) reset();
    else mtp_pos_ = start;
}

bool SpecDecoder::chunk(const int* ids, int n, int done, int next_tok, std::string& err) {
    if (!ids || n <= 0) { err = "spec: empty chunk"; return false; }
    nt_buf_.resize(static_cast<size_t>(n));
    if (n > 1) std::memcpy(nt_buf_.data(), ids + 1, static_cast<size_t>(n - 1) * sizeof(int));
    nt_buf_[n - 1] = next_tok;
    if (!mtp_.step(eng_.streams_dev(), nt_buf_.data(), n, done, nullptr, err)) return false;
    mtp_pos_ = done + n;
    return true;
}

bool SpecDecoder::start(const int* ids, int n, int done, int first_tok, std::string& err) {
    if (!ids || n <= 0) { err = "spec: empty start"; return false; }
    nt_buf_.resize(static_cast<size_t>(n));
    if (n > 1) std::memcpy(nt_buf_.data(), ids + 1, static_cast<size_t>(n - 1) * sizeof(int));
    nt_buf_[n - 1] = first_tok;
    int d1 = 0;
    if (!mtp_.step(eng_.streams_dev(), nt_buf_.data(), n, done, &d1, err)) return false;
    mtp_pos_ = done + n;
    if (!mtp_.spec_init(K_, err)) return false;
    return mtp_.spec_prime(eng_.pos(), d1, dr_, err);
}

void SpecDecoder::set_lookup(const LookupCfg& cfg, size_t capacity) {
    lk_ = cfg;
    lk_.max_t = std::min(16, std::max(2, lk_.max_t));
    hd_.reset(lk_.enabled() ? new HostDrafter(lk_, capacity) : nullptr);
}

// every window size once: the first window of a size runs eagerly (kernel warm-up), the second captures the graphs, the third launches them
bool SpecDecoder::warm(std::string& err) {
    if (!hd_) return true;
    if (!mtp_.spec_init(K_, err)) return false;
    for (int pass = 0; pass < 3; ++pass) {
        eng_.reset();
        mtp_.reset();
        int rep[40];
        int tmp[16];
        for (int i = 0; i < 16; ++i) tmp[i] = 1000 + 37 * i;
        // a 2-token prefill gives the windows a context; the drafter has no rows (only its warm-up matters)
        int am0 = -1;
        if (!eng_.forward(tmp, 2, 1, nullptr, err, &am0)) return false;
        for (int n = 2; n <= lk_.max_t; ++n) {
            if (!eng_.window_ok(n) || strata::spec::verify_room(n, eng_.pos(), eng_.opt.max_ctx, K_ - 1) < n) continue;
            if (mtp_.elastic_kv_enabled() && !mtp_.ensure_kv(eng_.pos() + n + (K_ - 1), err)) return false;
            if (!eng_.spec_launch(tmp, n, err)) return false;
            if (!mtp_.spec_enqueue_wait(eng_.spec_dev(), n, rep, err)) return false;
            eng_.spec_finish(std::max(1, std::min(rep[0], n)));
        }
    }
    eng_.reset();
    mtp_.reset();
    mtp_pos_ = 0;
    return true;
}

bool SpecDecoder::decode(std::vector<int>& seq, int& made, int limit, const SpecSampling& sp, std::mt19937_64& rng, const std::function<bool(int)>& emit,
                         const std::function<bool()>& cancelled, SpecStats* st, DecodeEnd& end, std::string& err) {
    using clk = std::chrono::steady_clock;
    const int K = K_, V = eng_.vocab();
    auto phase = sp.phase_for(seq, strata::core::PhaseSamplingState::from_env());
    const bool sampled = force_host || sp.needs_host_sampling() || phase.may_sample_stochastic(sp.temperature);
    end = DecodeEnd::Done;
    if (!eng_.window_ok(K + 1)) { end = DecodeEnd::NeedPlain; return true; }
    const bool host_src = hd_ != nullptr;
    const int maxN = host_src ? std::max(K + 1, lk_.max_t) : K + 1;
    int win[16], rep[40];
    std::vector<float> win_lg, copy;
    std::vector<int> scratch, hist;
    if (sp.has_penalty() && sp.pen_last_n != 0) {
        // A wire value like INT_MAX does not imply that many live tokens.
        scratch.reserve(std::min(seq.size() + static_cast<size_t>(maxN),
                                 static_cast<size_t>(sp.pen_last_n > 0 ? sp.pen_last_n : 256)));
    }
    const bool lf_env_on = env_is_one("STRATA_Q4_LOGITS_FILTER_GPU");
    const bool use_gpu_filter = sampled && lf_env_on && !(sp.has_penalty() && sp.pen_last_n != 0);
    const bool legacy_spec_sample = spec_sample_legacy_enabled();
    float filter_max_temp = std::max(0.0f, sp.temperature);
    if (phase.enabled) filter_max_temp = std::max(filter_max_temp, std::max(phase.think_temp, phase.answer_temp));
    const float filter_margin = 20.0f * filter_max_temp;
    std::vector<gpu::FilteredLogitsRow> win_filt;
    if (use_gpu_filter) win_filt.resize(static_cast<size_t>(maxN));
    if (sampled && !use_gpu_filter) win_lg.resize(static_cast<size_t>(maxN) * V);
    if (sampled && legacy_spec_sample) hist.reserve(seq.size() + static_cast<size_t>(maxN));
    Dist dist;
    if (host_src) hd_->rebuild(seq);
    auto adapt_w = strata::spec::AdaptiveDraftWidth::from_env(1, K);
    auto vocab_guard = strata::spec::AdaptiveDraftVocabGuard::from_env();
    if (vocab_guard.enabled) {
        for (int tok : seq) vocab_guard.observe_token(tok);
        mtp_.set_subset_active(vocab_guard.use_subset_vocab());
    }
    if (seq.empty()) { err = "spec: empty sequence"; return false; }
    while (made < limit) {
        if (cancelled && cancelled()) { end = DecodeEnd::Cancel; return true; }
        // spec_enqueue_wait refreshes N rows and immediately drafts K-1
        // more after the kept prefix. Bound both static and elastic KV on
        // a full accept, including a host lookup wider than K+1.
        const int room = std::min(limit - made, strata::spec::verify_room(maxN, eng_.pos(), eng_.opt.max_ctx, K - 1));
        if (room < K + 1) { end = DecodeEnd::NeedPlain; return true; }
        const auto t0 = clk::now();
        win[0] = seq.back();   // the pending token: emitted and counted, not yet fed
        int N = K + 1, src = kSrcMtp;
        if (host_src) {
            hd_->sync(seq);
            int tmp[16], match = 0, s2 = kSrcMtp;
            const int nd = room >= 2 ? hd_->propose(room - 1, tmp, &s2, &match) : 0;
            if (nd >= 1 && (nd >= 2 || !lk_.prefer_mtp_first) && eng_.window_ok(nd + 1)) {
                N = nd + 1;
                src = s2;
                for (int j = 0; j < nd; ++j) win[1 + j] = tmp[j];
            }
        }
        if (src == kSrcMtp) {
            int use = K;
            if (lk_.mtp_tau > 0.0f) {   // --mtp-conf / STRATA_MTP_CUM_P: keep drafts while cumulative survival prob >= mtp_tau
                float cum = 1.0f;
                use = 0;
                while (use < K && cum * dconf_[use] >= lk_.mtp_tau) cum *= dconf_[use++];
                use = std::max(1, use);
                N = use + 1;
            }
            if (adapt_w.enabled) {
                const int aw = std::min(use, adapt_w.next_draft_len(K));
                if (aw >= 1 && eng_.window_ok(aw + 1)) { use = aw; N = use + 1; }
            }
            for (int j = 0; j < use; ++j) win[1 + j] = dr_[j];
        }
        const int nd = N - 1;
        int keep = 1, next_tok = -1;
        if (mtp_.elastic_kv_enabled() && !mtp_.ensure_kv(eng_.pos() + N + (K - 1), err)) return false;
        if (!sampled) {
            if (!eng_.spec_launch(win, N, err)) return false;
            if (!mtp_.spec_enqueue_wait(eng_.spec_dev(), N, rep, err)) return false;
            keep = rep[0];
            if (keep < 1 || keep > N) { err = "spec: bad accepted count " + std::to_string(keep); return false; }
            next_tok = rep[keep];   // the target's token of window row keep - 1
            if (st && src == kSrcMtp) {
                for (int j = 0; j <= std::min(keep - 1, nd - 1); ++j) st->tried[j]++;
                for (int j = 0; j < keep - 1; ++j) st->accepted[j]++;
            }
        } else {
            if (!eng_.spec_launch(win, N, err, true)) return false;
            bool row_filtered = false;
            if (use_gpu_filter) {
                if (!eng_.spec_logits_filtered(win_filt.data(), N, filter_margin, err)) return false;
                bool overflow = false;
                for (int r = 0; r < N; ++r) {
                    if (win_filt[r].count <= 0 || win_filt[r].count > gpu::kLogitsFilterCap) { overflow = true; break; }
                }
                if (!overflow) {
                    row_filtered = true;
                } else {
                    if (win_lg.size() < static_cast<size_t>(maxN) * V) win_lg.resize(static_cast<size_t>(maxN) * V);
                    if (!eng_.spec_logits(win_lg.data(), N, err)) return false;
                }
            } else {
                if (!eng_.spec_logits(win_lg.data(), N, err)) return false;
            }
            const int seq_n = static_cast<int>(seq.size());
            auto build_row_dist = [&](int row_idx, float eff_t) {
                if (row_filtered) {
                    make_dist_filtered(win_filt[row_idx], sp, dist, eff_t);
                } else if (legacy_spec_sample) {
                    make_dist(win_lg.data() + static_cast<size_t>(row_idx) * V, V, sp, hist, copy, scratch, dist, eff_t);
                } else {
                    make_dist_inplace(win_lg.data() + static_cast<size_t>(row_idx) * V, V, sp, seq.data(), seq_n, win + 1, row_idx, scratch, dist, eff_t);
                }
            };
            // lossless acceptance of the greedy drafts (point-mass proposals): draft d at row j is kept with probability p_j(d); a rejection draws from p_j without d; all kept: a bonus from the last row
            if (legacy_spec_sample) {
                hist = seq;   // penalties see the tokens up to the row's input
                if (phase.enabled) phase.init_from_prompt(hist);
            }
            for (int j = 0; j < nd; ++j) {
                build_row_dist(j, phase.effective_temp(sp.temperature));
                const int d = win[1 + j];
                if (st && src == kSrcMtp) st->tried[j]++;
                const double u = std::uniform_real_distribution<double>(0, 1)(rng);
                if (u < dist.prob_of(d)) {
                    if (st && src == kSrcMtp) st->accepted[j]++;
                    ++keep;
                    if (legacy_spec_sample) hist.push_back(d);
                    if (phase.enabled) phase.observe_token(d);
                    continue;
                }
                next_tok = dist.draw(rng, d);
                break;
            }
            if (next_tok < 0) {
                build_row_dist(nd, phase.effective_temp(sp.temperature));
                next_tok = dist.draw(rng);
            }
            if (phase.enabled && !legacy_spec_sample) phase.observe_token(next_tok);
            if (!eng_.spec_commit_keep(keep, next_tok, err)) return false;
            if (!mtp_.spec_enqueue_wait(eng_.spec_dev(), N, rep, err)) return false;
        }
        eng_.spec_finish(keep);
        mtp_pos_ = eng_.pos();
        for (int j = 0; j < K; ++j) { dr_[j] = rep[17 + j]; std::memcpy(&dconf_[j], &rep[25 + j], sizeof(float)); }
        if (st) {
            ++st->rounds;
            st->verify_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            st->tokens += keep;
            st->width_sum += N;
            st->src_rounds[src]++;
            st->src_drafted[src] += nd;
            st->src_accepted[src] += keep - 1;
            if (src != kSrcMtp) { st->ext_rounds++; st->ext_drafted += nd; st->ext_accepted += keep - 1; }
        }
        // the tokens of this round: the kept drafts, then the new pending one.  All of them are fed / pending in the engine (so they go to seq), emission stops at the limit or when emit says so.
        int produced[17], np = 0;
        for (int j = 0; j < keep - 1; ++j) produced[np++] = win[1 + j];
        produced[np++] = next_tok;
        if (adapt_w.enabled && src == kSrcMtp) adapt_w.observe_accepted(keep - 1);
        for (int i = 0; i < np; ++i) {
            seq.push_back(produced[i]);
            if (vocab_guard.enabled) vocab_guard.observe_token(produced[i]);
        }
        if (vocab_guard.enabled) mtp_.set_subset_active(vocab_guard.use_subset_vocab());
        bool stop = false;
        for (int i = 0; i < np; ++i)
            if (!stop && made < limit) {
                ++made;
                if (!emit(produced[i])) stop = true;
            }
        if (stop) { end = DecodeEnd::Stopped; return true; }
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ CLI loops
bool spec_generate_greedy(Q4Engine& eng, Q4Mtp& mtp, const int* prompt, int P, int gen, int K, std::vector<int>& out, SpecStats& st, std::string& err, bool graphs) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    if (P < 1 || K < 1 || K > 3) { err = "spec: P >= 1 and 1 <= K <= 3"; return false; }
    st = SpecStats();
    st.K = K;
    out.clear();
    out.reserve(static_cast<size_t>(std::max(0, gen)));
    eng.reset();
    mtp.reset();
    const int maxt = eng.opt.max_tokens;
    int cur = -1, d[4] = {0, 0, 0, 0}, am[16];
    if (graphs && eng.window_ok(K + 1)) {
        SpecDecoder dec(eng, mtp, K);
        for (int done = 0; done < P;) {
            const int n = std::min(maxt, P - done);
            const bool last = done + n == P;
            if (!eng.forward(prompt + done, n, last ? 1 : 0, nullptr, err, last ? am : nullptr)) return false;
            if (last) {
                cur = am[0];
                if (!dec.start(prompt + done, n, done, cur, err)) return false;
            } else if (!dec.chunk(prompt + done, n, done, prompt[done + n], err)) {
                return false;
            }
            done += n;
        }
        const auto t_start = clk::now();
        std::vector<int> seq(prompt, prompt + P);
        seq.push_back(cur);
        out.push_back(cur);
        int made = 1;
        std::mt19937_64 rng(1);
        SpecDecoder::DecodeEnd end;
        // This is the CLI's greedy reference, even if the serving env
        // has a phase schedule. Do not sample only its middle windows.
        SpecSampling greedy;
        greedy.think_temp = greedy.answer_temp = 0.0f;
        if (!dec.decode(seq, made, gen, greedy, rng, [&](int t) { out.push_back(t); return true; }, nullptr, &st, end, err)) return false;
        while (end == SpecDecoder::DecodeEnd::NeedPlain && made < gen) {   // the last tokens one at a time
            int nxt = -1;
            if (eng.pos() + 1 > eng.opt.max_ctx) { err = "spec: context full"; return false; }
            if (!eng.forward(&seq.back(), 1, 1, nullptr, err, &nxt)) return false;
            seq.push_back(nxt);
            out.push_back(nxt);
            ++made;
        }
        st.emitted = static_cast<long>(out.size());
        st.total_ms = ms(t_start, clk::now());
        return true;
    }
    // eager cycle (forward_spec / spec_commit, the drafter steps on the host): the reference for the graph one
    std::vector<int> nt_buf;
    for (int done = 0; done < P;) {
        const int n = std::min(maxt, P - done);
        const bool last = done + n == P;
        if (!eng.forward(prompt + done, n, last ? 1 : 0, nullptr, err, last ? am : nullptr)) return false;
        nt_buf.resize(static_cast<size_t>(n));
        if (n > 1) std::memcpy(nt_buf.data(), prompt + done + 1, static_cast<size_t>(n - 1) * sizeof(int));
        nt_buf[n - 1] = last ? am[0] : prompt[done + n];
        if (last) cur = am[0];
        if (!mtp.step(eng.streams_dev(), nt_buf.data(), n, done, last ? &d[0] : nullptr, err)) return false;
        done += n;
    }
    const auto t_start = clk::now();
    int win[16];
    while (static_cast<int>(out.size()) < gen) {
        out.push_back(cur);
        if (static_cast<int>(out.size()) >= gen) break;
        const int q = eng.pos() - 1;   // the last fed position; d[0] was drafted from (R_q, cur)
        if (eng.pos() + K + 1 > eng.opt.max_ctx) { err = "spec: context full"; return false; }
        const auto t0 = clk::now();
        for (int j = 1; j < K; ++j)
            if (!mtp.step(mtp.last_stream(), &d[j - 1], 1, q + j, &d[j], err)) return false;
        const auto t1 = clk::now();
        win[0] = cur;
        for (int j = 0; j < K; ++j) win[1 + j] = d[j];
        if (!eng.forward_spec(win, K + 1, am, err)) return false;
        const auto t2 = clk::now();
        int a = 0;
        while (a < K && am[a] == d[a]) ++a;
        for (int j = 0; j <= std::min(a, K - 1); ++j) st.tried[j]++;
        for (int j = 0; j < a; ++j) st.accepted[j]++;
        const int n_keep = a + 1;
        if (!eng.spec_commit(n_keep, err)) return false;
        for (int j = 0; j < a && static_cast<int>(out.size()) < gen; ++j) out.push_back(d[j]);
        cur = am[a];
        ++st.rounds;
        if (static_cast<int>(out.size()) >= gen) { st.verify_ms += ms(t1, t2); st.mtp_ms += ms(t0, t1); break; }
        // refresh the drafter's KV with the TRUE residuals of the kept rows and draft step 1 of the next round from the last of them
        int nt[16];
        for (int i = 0; i + 1 < n_keep; ++i) nt[i] = win[i + 1];
        nt[n_keep - 1] = cur;
        if (!mtp.step(eng.streams_dev(), nt, n_keep, q + 1, &d[0], err)) return false;
        const auto t3 = clk::now();
        st.mtp_ms += ms(t0, t1) + ms(t2, t3);
        st.verify_ms += ms(t1, t2);
    }
    st.emitted = static_cast<long>(out.size());
    st.total_ms = ms(t_start, clk::now());
    return true;
}

bool spec_generate_sampled(Q4Engine& eng, Q4Mtp& mtp, const int* prompt, int P, int gen, int K, const SpecSampling& sp, std::vector<int>& out, SpecStats& st, std::string& err) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    if (P < 1 || K < 1 || K > 3) { err = "spec: P >= 1 and 1 <= K <= 3"; return false; }
    if (!eng.window_ok(K + 1)) { err = "spec sampling needs the window graphs"; return false; }
    st = SpecStats();
    st.K = K;
    out.clear();
    out.reserve(static_cast<size_t>(std::max(0, gen)));
    eng.reset();
    mtp.reset();
    const int V = eng.vocab();
    std::mt19937_64 rng(sp.seed ? sp.seed : std::random_device{}());
    std::vector<int> seq(prompt, prompt + P), scratch;
    auto phase = sp.phase_for(seq, strata::core::PhaseSamplingState::from_env());
    std::vector<float> lg, copy;
    const int maxt = eng.opt.max_tokens;
    SpecDecoder dec(eng, mtp, K);
    dec.force_host = true;
    const bool legacy_sample = spec_sample_legacy_enabled();
    int cur = -1;
    Dist dist;
    for (int done = 0; done < P;) {
        const int n = std::min(maxt, P - done);
        const bool last = done + n == P;
        if (!eng.forward(prompt + done, n, last ? 1 : 0, last ? &lg : nullptr, err)) return false;
        if (last) {
            if (legacy_sample) make_dist(lg.data(), V, sp, seq, copy, scratch, dist, phase.effective_temp(sp.temperature));
            else make_dist_inplace(lg.data(), V, sp, seq.data(), static_cast<int>(seq.size()), nullptr, 0, scratch, dist, phase.effective_temp(sp.temperature));
            cur = dist.draw(rng);
            if (!dec.start(prompt + done, n, done, cur, err)) return false;
        } else if (!dec.chunk(prompt + done, n, done, prompt[done + n], err)) {
            return false;
        }
        done += n;
    }
    const auto t_start = clk::now();
    phase.observe_token(cur);
    seq.push_back(cur);
    out.push_back(cur);
    int made = 1;
    SpecDecoder::DecodeEnd end;
    if (!dec.decode(seq, made, gen, sp, rng, [&](int t) { phase.observe_token(t); out.push_back(t); return true; }, nullptr, &st, end, err)) return false;
    while (end == SpecDecoder::DecodeEnd::NeedPlain && made < gen) {   // the last tokens one at a time
        if (eng.pos() + 1 > eng.opt.max_ctx) { err = "spec: context full"; return false; }
        if (!eng.forward(&seq.back(), 1, 1, &lg, err)) return false;
        if (legacy_sample) make_dist(lg.data(), V, sp, seq, copy, scratch, dist, phase.effective_temp(sp.temperature));
        else make_dist_inplace(lg.data(), V, sp, seq.data(), static_cast<int>(seq.size()), nullptr, 0, scratch, dist, phase.effective_temp(sp.temperature));
        const int nxt = dist.draw(rng);
        phase.observe_token(nxt);
        seq.push_back(nxt);
        out.push_back(nxt);
        ++made;
    }
    st.emitted = static_cast<long>(out.size());
    st.total_ms = ms(t_start, clk::now());
    return true;
}

}  // namespace strata::q4lite
