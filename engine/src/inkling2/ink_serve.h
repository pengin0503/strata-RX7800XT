// engine/src/inkling2/ink_serve.h - Continuous-Batching (1..64 slots) `--serve` Protocol Engine for strata-inkling
// Speaks Strata's native line protocol (INFO / READY / GEN / BGEN / BCO / STOP / BSTOP / BYIELD / QUIT -> PP / T / DONE / BADM / BT / BDONE / BCOK / IMG / ERR)
// PLUS extended protocol commands (HELLO / GENERATE <req_id> / CANCEL <req_id> / STATS) on the same non-blocking stdin loop.
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <algorithm>
#include <array>
#include <string_view>
#include <climits>
#include "../program/generate_numeric.hpp"
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "ink_backend.h"
#include "ink_schedule.hpp"
#include "ink_batch.h"
#include "ink_manifest.h"
#include "ink_vision.h"
#include "ink_vision_policy.h"
#if __has_include("strata/common/sampling_primitives.hpp")
#include "strata/common/sampling_primitives.hpp"
#else
#include "../../include/strata/common/sampling_primitives.hpp"
#endif
#if __has_include("strata/common/serve_line_protocol.hpp")
#include "strata/common/serve_line_protocol.hpp"
#else
#include "../../include/strata/common/serve_line_protocol.hpp"
#endif
#if __has_include("strata/platform/host_helpers.hpp")
#include "strata/platform/host_helpers.hpp"
#else
#include "../../include/strata/platform/host_helpers.hpp"
#endif

namespace ink2 {

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

#ifndef _MSC_VER
inline void proto(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#endif
inline void proto(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    va_list copy;
    va_copy(copy, ap);
    const int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n >= 0 && static_cast<size_t>(n) < sizeof(buf)) fputs(buf, stdout);
    else if (n >= 0) {
        std::string long_line(static_cast<size_t>(n)+1, '\0');
        if (vsnprintf(long_line.data(), long_line.size(), fmt, copy) == n)
            fwrite(long_line.data(), 1, static_cast<size_t>(n), stdout);
    }
    va_end(copy);
    fputc('\n', stdout);
    fflush(stdout);
}

struct SampleOpts {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 64;
    float min_p = 0.0f;
    float rep = 1.0f;
    float freq = 0.0f;
    float pres = 0.0f;
    int last_n = 64;
    uint64_t seed = 0;
    int hold_budget = 0;       // hold=N:ID reasoning budget
    int32_t hold_token_id = -1;
    int pen_from = 0;

    bool greedy() const noexcept { return temperature <= 0.0f; }
    bool penalties() const noexcept { return last_n!=0 && (rep!=1.0f || freq!=0.0f || pres!=0.0f); }
};

// The request can use every physically present vocabulary row. K=0
// means no top-k filter; the narrow device candidate path is a capability,
// not a limit on valid sampling requests.
inline int ink_effective_k(int V,int top_k) noexcept {
    if (V<=0) return 0;
    return top_k<=0 ? V : std::min(V,top_k);
}

struct InkSamplerScratch {
    std::array<int,128> small_ids;
    std::array<float,128> small_values;
    std::array<double,128> small_prob;
    std::vector<int> large_ids, ranking, penalty;
    std::vector<float> large_values;
    std::vector<double> large_prob;

    int* ids(int k) { if(k<=128)return small_ids.data();large_ids.resize(k);return large_ids.data(); }
    float* values(int k) { if(k<=128)return small_values.data();large_values.resize(k);return large_values.data(); }
    double* probs(int k) { if(k<=128)return small_prob.data();large_prob.resize(k);return large_prob.data(); }
};

// Small K retains the measured insertion path. Large K selects in O(V)
// expected work and sorts only the retained candidates with exactly the
// existing logit-descending/id-ascending tie break.
inline void ink_top_k_into(const float* lg,int V,int K,int* idx,float* val,
                          std::vector<int>* rank_scratch=nullptr) {
    if (K<=0 || V<=0) return;
    if (K>128) {
        const auto before=[&](int a,int b) {
            const float x=lg[a],y=lg[b];
            // Inputs are finite-checked by the runtime; define a strict
            // order even for standalone diagnostic calls with NaN.
            const bool nx=std::isnan(x),ny=std::isnan(y);
            if(nx!=ny)return !nx;
            if(nx)return a<b;
            return x==y?a<b:x>y;
        };
        // A bounded heap avoids the V-sized index buffer and whole-row
        // partition when only a small fraction of the vocabulary is wanted.
        if(K<=2048 && K<=V/8) {
            std::iota(idx,idx+K,0);
            std::make_heap(idx,idx+K,before);
            for(int i=K;i<V;++i) {
                if(before(i,idx[0])) {
                    std::pop_heap(idx,idx+K,before);
                    idx[K-1]=i;
                    std::push_heap(idx,idx+K,before);
                }
            }
            std::sort_heap(idx,idx+K,before);
        } else {
            std::vector<int> local;
            auto& ranking=rank_scratch?*rank_scratch:local;
            ranking.resize(static_cast<size_t>(V));
            std::iota(ranking.begin(),ranking.end(),0);
            if(K<V)std::nth_element(ranking.begin(),ranking.begin()+K,ranking.end(),before);
            std::sort(ranking.begin(),ranking.begin()+K,before);
            std::copy_n(ranking.begin(),K,idx);
        }
        for(int i=0;i<K;++i)val[i]=lg[idx[i]];
        return;
    }
    int n=0;
    for(int i=0;i<V;++i) {
        const float v=lg[i];
        if(n==K && !(v>val[K-1]))continue;
        int j=(n<K)?n++:K-1;
        while(j>0 && v>val[j-1]){val[j]=val[j-1];idx[j]=idx[j-1];--j;}
        val[j]=v;idx[j]=i;
    }
}
inline void ink_top_k_ids(const float* lg,int V,int K,std::vector<int>& idx) {
    K=std::max(0,std::min(K,V));idx.resize(static_cast<size_t>(K));
    if(!K)return;
    InkSamplerScratch ws;
    ink_top_k_into(lg,V,K,idx.data(),ws.values(K),&ws.ranking);
}

// Shared exact probability preparation, preserving floating operation
// ordering and tie boundaries in ordinary and speculative sampling.
inline int ink_prepare_probs(const float* tv,int K,const SampleOpts& s,double* p) {
    const double mx=tv[0];
    double sum=0.0;
    for(int i=0;i<K;++i) {
        p[i]=std::exp((tv[i]-mx)/static_cast<double>(s.temperature));
        sum+=p[i];
    }
    for(int i=0;i<K;++i)p[i]/=sum;
    int keep=K;
    if(s.min_p>0.0f) {
        const double thr=static_cast<double>(s.min_p)*p[0];
        keep=1;
        while(keep<K && p[keep]>=thr)++keep;
    }
    if(s.top_p<1.0f) {
        double c=0.0;
        int k2=0;
        while(k2<keep) {
            c+=p[k2++];
            if(c>=static_cast<double>(s.top_p))break;
        }
        keep=std::max(1,k2);
    }
    return keep;
}

inline int32_t ink_sample_top(const float* tv,const int* ti,int K,const SampleOpts& s,
                              std::mt19937_64& rng,InkSamplerScratch* scratch=nullptr) {
    if(K<=0)return -1;
    if(!scratch) { InkSamplerScratch local;return ink_sample_top(tv,ti,K,s,rng,&local); }
    double* p=scratch->probs(K);
    const int keep=ink_prepare_probs(tv,K,s,p);
    double z=0.0;
    for(int i=0;i<keep;++i)z+=p[i];
    std::uniform_real_distribution<double> u(0.0,z);
    const double r=u(rng);
    double c=0.0;
    for(int i=0;i<keep;++i) {
        c+=p[i];if(r<=c)return ti[i];
    }
    return ti[keep-1];
}

inline bool ink_candidate_sampling(int V,const SampleOpts& s) noexcept {
    return !s.penalties() && (s.greedy() || ink_effective_k(V,s.top_k)<=InkBackend::kInkCandidates);
}
inline int32_t sample_candidates(const float* cv,const int32_t* ci,int V,const SampleOpts& s,
                                 std::mt19937_64& rng,InkSamplerScratch* scratch=nullptr) {
    if(V<=0 || !ink_candidate_sampling(V,s))return -1;
    if(s.greedy())return ci[0];
    return ink_sample_top(cv,ci,ink_effective_k(V,s.top_k),s,rng,scratch);
}

inline void ink_apply_penalties(float* lg,int V,const SampleOpts& s,const std::vector<int32_t>& hist,
                                const std::vector<int32_t>* extra,std::vector<int>& scratch) {
    if(!s.penalties() || !s.last_n)return;
    strata::common::PenaltyConfig pcfg;
    pcfg.repeat=s.rep;pcfg.freq=s.freq;pcfg.present=s.pres;pcfg.last_n=s.last_n;
    pcfg.from=std::max(0,s.pen_from);
    strata::common::apply_penalty_window(lg,V,pcfg,reinterpret_cast<const int*>(hist.data()),static_cast<int>(hist.size()),
        extra?reinterpret_cast<const int*>(extra->data()):nullptr,extra?static_cast<int>(extra->size()):0,scratch);
}

inline int32_t sample_logits(float* lg,int V,const SampleOpts& s,const std::vector<int32_t>& hist,std::mt19937_64& rng,
                             const std::vector<int32_t>* extra=nullptr,InkSamplerScratch* scratch=nullptr) {
    if(V<=0)return -1;
    if(!scratch) { InkSamplerScratch local;return sample_logits(lg,V,s,hist,rng,extra,&local); }
    auto& ws=*scratch;
    ink_apply_penalties(lg,V,s,hist,extra,ws.penalty);
    if(s.greedy()) {
        int32_t best=0;
        float mx=lg[0];
        for(int i=1;i<V;++i)if(lg[i]>mx){mx=lg[i];best=i;}
        return best;
    }
    const int K=ink_effective_k(V,s.top_k);
    auto* idx=ws.ids(K);auto* tv=ws.values(K);
    ink_top_k_into(lg,V,K,idx,tv,&ws.ranking);
    return ink_sample_top(tv,idx,K,s,rng,&ws);
}

inline bool finite_logits(const float* lg, int V) noexcept {
    if (V <= 0) return true;
    return strata::common::finite_logits(lg, static_cast<size_t>(V));
}

// Exact lossless speculative verification sampler for DSpark (Leviathan et al., 2023):
// Given target logits `lg[0..V-1]` and a deterministic draft token `draft_tok`:
//   - If greedy: picks argmax and accepts iff argmax == draft_tok.
//   - If non-greedy (temperature > 0 / top_k / min_p / top_p / penalties):
//     Computes exact target distribution p(x), accepts `draft_tok` with probability p(draft_tok),
//     else samples from exact residual p(x) / (1 - p(draft_tok)) over x != draft_tok.
// Marginal distribution of emitted tokens is 100% mathematically identical to sample_logits()!
inline int32_t verify_draft_logits(
    float* lg,int V,const SampleOpts& s,const std::vector<int32_t>& hist,
    std::mt19937_64& rng,int32_t draft_tok,bool& accepted,
    const std::vector<int32_t>* extra=nullptr,InkSamplerScratch* scratch=nullptr) {
    accepted=false;
    if(V<=0)return -1;
    if(s.greedy()) {
        const int32_t tok=sample_logits(lg,V,s,hist,rng,extra,scratch);
        accepted=(tok==draft_tok);
        return tok;
    }
    if(!scratch) { InkSamplerScratch local;return verify_draft_logits(lg,V,s,hist,rng,draft_tok,accepted,extra,&local); }
    auto& ws=*scratch;
    ink_apply_penalties(lg,V,s,hist,extra,ws.penalty);
    const int K=ink_effective_k(V,s.top_k);
    auto* idx=ws.ids(K);auto* tv=ws.values(K);auto* p=ws.probs(K);
    ink_top_k_into(lg,V,K,idx,tv,&ws.ranking);
    const int keep=ink_prepare_probs(tv,K,s,p);
    double z = 0.0;
    int draft_pos = -1;
    for (int i = 0; i < keep; ++i) {
        z += p[i];
        if (idx[i] == draft_tok) draft_pos = i;
    }
    if (z <= 0.0) return idx[0];
    const double p_draft = (draft_pos >= 0) ? (p[draft_pos] / z) : 0.0;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    if (draft_pos >= 0 && (keep == 1 || u01(rng) < p_draft)) {
        accepted = true;
        return draft_tok;
    }
    // Rejected: sample from residual p(x) over i != draft_pos
    const double z_rem = z - (draft_pos >= 0 ? p[draft_pos] : 0.0);
    if (z_rem <= 0.0) {
        accepted = (draft_pos >= 0);
        return (draft_pos >= 0) ? draft_tok : idx[0];
    }
    const double r = u01(rng) * z_rem;
    double c = 0.0;
    int last_valid = idx[0];
    for (int i = 0; i < keep; ++i) {
        if (i == draft_pos) continue;
        last_valid = idx[i];
        c += p[i];
        if (r <= c) return idx[i];
    }
    return last_valid;
}

// Anti-loop repetition detector: detects pathological n-gram stalling while avoiding false positives on structured YAML/JSON (#6620)
inline bool detect_repetition_loop(const std::vector<int32_t>& gen_ids) noexcept {
    const size_t n = gen_ids.size();
    if (n < 96) return false;
    for (size_t period = 1; period <= 32; ++period) {
        const size_t need_reps = (period <= 4) ? 24 : 10;
        if (n < period * need_reps) continue;
        bool match = true;
        for (size_t k = 0; k < period * (need_reps - 1); ++k) {
            if (gen_ids[n - 1 - k] != gen_ids[n - 1 - k - period]) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

struct ParsedGen {
    std::string cmd;      // GEN, BGEN, GENERATE
    int slot = 0;         // for BGEN <slot> ...
    std::string req_id;   // for GENERATE <req_id> ...
    int max_new = 128;
    SampleOpts s;
    std::vector<int32_t> ids;
    std::vector<std::string> images;
    int pin = 0;          // shared-prefix checkpoint boundary (tokens)
    bool prefill_only = false;
    bool slot_read = false;
    bool no_ckpt = false; // ckpt=0: save no prompt-end checkpoint for this request and keep the slot's (a continuation pass)
};

inline int parse_int_lenient(const char* s, int fallback = 0) noexcept {
    if (!s || !*s) return fallback;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    return (end == s) ? fallback : static_cast<int>(v);
}

inline bool parse_id_list(std::string_view s, std::vector<int32_t>& out, std::string& err) {
    return strata::common::parse_token_id_list<int32_t>(s, out, &err);
}

inline bool parse_gen_cmd(const std::string& line, ParsedGen& r, std::string& err) {
    namespace num = strata::program::generate_numeric;
    r = ParsedGen{};
    std::vector<std::string_view> w;
    const std::string_view view(line);
    for (size_t i=0; i<view.size();) {
        size_t j=view.find(' ',i);
        if (j==std::string_view::npos) j=view.size();
        if (j>i) w.push_back(view.substr(i,j-i));
        i=(j==view.size())?j:j+1;
    }
    if (w.empty()) return false;
    r.cmd = w[0];
    size_t arg_idx=1;
    auto fail=[&](std::string_view label) { err="bad "; err+=label; return false; };
    auto parse_integer=[&](std::string_view v, int& dst) {
        const std::string sv(v);
        const auto n=num::number<int>(sv.c_str());
        if (!n || v.find('\0')!=std::string_view::npos) return false;
        dst=*n; return true;
    };
    if (r.cmd=="BGEN") {
        if (w.size()<4 || !parse_integer(w[1],r.slot)) return fail("BGEN slot");
        arg_idx=2;
    } else if (r.cmd=="GENERATE") {
        if (w.size()<4) return fail("GENERATE arguments");
        r.req_id=w[1];
        if (r.req_id.find('\0')!=std::string::npos) return fail("request id");
        arg_idx=2;
    } else if (r.cmd=="GEN") {
        if (w.size()<3) return fail("GEN arguments");
    } else { err="unknown command "+r.cmd; return false; }
    if (!parse_integer(w[arg_idx],r.max_new) || r.max_new<0) return fail("max_new");
    for (size_t k=arg_idx+1;k+1<w.size();++k) {
        const size_t eq=w[k].find('=');
        if (eq==std::string_view::npos) return fail("key");
        const auto key=w[k].substr(0,eq), val=w[k].substr(eq+1);
        if (key=="image") {
            r.images.push_back(pct_decode(std::string(val)));
            continue;
        }
        if (key=="pcie_frac" || key=="spec_min_p" || key=="prefill_pipe") continue;
        if (val.find('\0')!=std::string_view::npos) return fail(key);
        if (key=="seed") {
            const std::string sv(val);
            const auto n=num::seed(sv.c_str());
            if (!n) return fail(key);
            r.s.seed=*n; continue;
        }
        if (key=="hold") {
            const size_t col=val.find(':');
            if (col==std::string_view::npos || !parse_integer(val.substr(0,col),r.s.hold_budget) ||
                !parse_integer(val.substr(col+1),r.s.hold_token_id)) return fail(key);
            continue;
        }
        int* integer=nullptr;
        if (key=="top_k") integer=&r.s.top_k;
        else if (key=="penalty_last_n") integer=&r.s.last_n;
        else if (key=="pen_from") integer=&r.s.pen_from;
        else if (key=="pin") integer=&r.pin;
        if (integer) {
            if (!parse_integer(val,*integer)) return fail(key);
            if (key=="top_k" && r.s.top_k<0) return fail(key);
            if (key=="penalty_last_n" && r.s.last_n<-1) return fail(key);
            if (key=="pin" && r.pin<=0) return fail(key);
            continue;
        }
        float* fp=nullptr;
        if (key=="temperature") fp=&r.s.temperature;
        else if (key=="top_p") fp=&r.s.top_p;
        else if (key=="min_p") fp=&r.s.min_p;
        else if (key=="penalty_repeat") fp=&r.s.rep;
        else if (key=="penalty_freq") fp=&r.s.freq;
        else if (key=="penalty_present") fp=&r.s.pres;
        const std::string sv(val);
        if (fp) {
            const auto n=num::number<float>(sv.c_str());
            if (!n) return fail(key);
            *fp=*n; continue;
        }
        if (key=="prefill" || key=="slot_read" || key=="ckpt") {
            const auto n=num::number<double>(sv.c_str());
            if (!n) return fail(key);
            if (key=="prefill") r.prefill_only=*n!=0;
            else if (key=="slot_read") r.slot_read=*n!=0;
            else r.no_ckpt=*n==0;
            continue;
        }
        err="unsupported key "; err+=key; return false;
    }
    return parse_id_list(w.back(),r.ids,err);
}

// ---- Non-blocking stdin reader thread ----
//
// The reader is detached: it sits in getline() on stdin and cannot be woken, so it can outlive run_serve_loop().  Its mutex, queue
// and flags therefore live in a State that the thread owns a share of (shared_ptr), never in this object: after QUIT the serve loop
// returns, `in` is destroyed while the backend is still being torn down (seconds on a big GPU model), and the harness closing stdin
// then woke the reader, which locked a destroyed mutex ("terminate called after throwing std::system_error: Invalid argument") or
// wrote into a freed stack frame (segmentation fault), in about 1 of 6 runs on every build.
class ServeInput {
public:
    void start(std::istream& in = std::cin) {
        auto st = st_;
        std::thread([st, in_ptr = &in] {
            std::string line;
            while (std::getline(*in_ptr, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                const bool quit = line == "QUIT";
                std::lock_guard<std::mutex> lk(st->m);
                st->q.push_back(std::move(line));
                st->has_lines.store(true,std::memory_order_release);
                line.clear();
                if (line.capacity()<st->spare.capacity()) line.swap(st->spare);
                st->cv.notify_one();
                if (quit) break;
            }
            std::lock_guard<std::mutex> lk(st->m);
            std::string{}.swap(st->spare);
            st->eof.store(true,std::memory_order_release);
            st->cv.notify_all();
        }).detach();
    }

    bool poll(std::string& out) {
        if (!st_->has_lines.load(std::memory_order_acquire)) return false;
        std::lock_guard<std::mutex> lk(st_->m);
        if (st_->q.empty()) return false;
        pop_locked(out);
        return true;
    }

    bool wait_next(std::string& out) {
        std::unique_lock<std::mutex> lk(st_->m);
        st_->cv.wait(lk, [this] { return !st_->q.empty() || st_->eof; });
        if (st_->q.empty()) return false;
        pop_locked(out);
        return true;
    }

    // Like wait_next, for at most ms milliseconds: 1 = a line was read, 0 = nothing came in time, -1 = the input has ended.
    int wait_next_for(std::string& out, int ms) {
        std::unique_lock<std::mutex> lk(st_->m);
        st_->cv.wait_for(lk, std::chrono::milliseconds(std::max(1, ms)), [this] { return !st_->q.empty() || st_->eof; });
        if (st_->q.empty()) return st_->eof ? -1 : 0;
        pop_locked(out);
        return 1;
    }

    bool is_eof() {
        if (!st_->eof.load(std::memory_order_acquire)) return false;
        std::lock_guard<std::mutex> lk(st_->m);
        return st_->eof && st_->q.empty();
    }

private:
    struct State {
        std::mutex m;
        std::condition_variable cv;
        std::deque<std::string> q;
        std::string spare;
        std::atomic<bool> has_lines{false}, eof{false};
    };
    std::shared_ptr<State> st_ = std::make_shared<State>();
    void pop_locked(std::string& out) {
        out.clear();
        if (out.capacity()>st_->spare.capacity() && out.capacity()<=4u*1024u*1024u)
            out.swap(st_->spare);
        out=std::move(st_->q.front());
        st_->q.pop_front();
        st_->has_lines.store(!st_->q.empty(),std::memory_order_release);
    }
};

/// After QUIT, with the backend already released: leave the process without exit()'s own teardown.  The stdin reader above is a detached thread
/// blocked in getline(); with stdin still open, exit() waits for it on glibc (it holds the stdio lock) and the engine never ended until its client
/// killed it.  Nothing is left to flush or free that matters here.
[[noreturn]] inline void leave_after_quit(int rc) {
    std::cout.flush();
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(rc);
}

struct ActiveReq {
    bool active = false;
    bool is_solo = false;       // GEN vs BGEN / GENERATE
    bool is_ext_gen = false;    // GENERATE <req_id>
    std::string req_id;
    int slot = 0;
    int max_new = 0;
    int generated = 0;
    int prompt_len = 0;
    int prefill_pos = 0;        // next prompt token index to feed
    int cur_pos = 0;            // next decode position in slot
    int32_t next_tok = -1;      // token ready to feed in decode step
    SampleOpts s;
    std::mt19937_64 rng;
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> prompt_img_idx;
    std::vector<float> img_embeds;
    bool cache_has_images = false; // KV identity persists across failed admissions
    std::vector<int32_t> gen_ids;
    std::vector<int32_t> cached_prefix;       // tokens currently resident in slot KV
    std::vector<int32_t> prompt_ckpt_prefix;  // prompt-end checkpoint prefix saved before generation (#6627)
    int reused_tokens = 0;                    // prefix tokens reused for this request
    std::vector<int32_t> shared_prefix;
    int pin = 0;
    bool shared_pending = false;
    bool ckpt_pending = false;                // true while prefilling up to ckpt_at to save the prompt checkpoint
    int ckpt_at = 0;                          // where that checkpoint is taken: prompt_len - 1, or one token before the trailing level turn (--tail-role-token)
    double t_start = 0.0;
    double prompt_ms = 0.0;
    double decode_t0 = 0.0;
    int drafts_offered = 0;
    int drafts_accepted = 0;
    bool cancelled = false;
    bool admitted = false;
    bool slot_read = false;
    // STRATA_INK_SPEC=adapt governor state (measurement experiment, see run_serve_loop)
    int gov_plain_left = 0;    // plain decode steps still to run before the next speculative probe
    int gov_calib_left = 0;    // plain steps to run first to learn what one plain step costs
    int gov_win_steps = 0;     // speculative steps in the current window
    int gov_win_emit = 0;      // tokens those steps produced
    double gov_gain = -1.0;    // smoothed gain of the last windows (< 0: none yet)
};

// Only the last 32*10 emitted tokens are examined by the anti-loop
// detector. Keep the full generation only when sampling penalties need it.
inline void note_emitted(ActiveReq& rq, bool anti_loop, int32_t tok) {
    const bool penalties=rq.s.penalties() && rq.s.last_n!=0;
    if(!anti_loop && !penalties)return;
    rq.gen_ids.push_back(tok);
    if(penalties && rq.s.last_n<0)return;  // full-history penalty
    const size_t keep=std::max(anti_loop?size_t{320}:size_t{0},penalties?static_cast<size_t>(rq.s.last_n):size_t{0});
    // Retain at least last_n tokens and the anti-loop detector's horizon.
    // Once history is trimmed, the entire penalty window is in gen_ids,
    // so the missing earlier generation cannot change any token count.
    if(rq.gen_ids.size()>keep+std::max(keep/2,size_t{64})) {
        const size_t drop=rq.gen_ids.size()-keep;
        rq.gen_ids.erase(rq.gen_ids.begin(),rq.gen_ids.begin()+static_cast<std::ptrdiff_t>(drop));
        if(penalties) {
            const size_t from=static_cast<size_t>(std::max(0,rq.s.pen_from));
            rq.s.pen_from=drop>=from?0:static_cast<int>(from-drop);
        }
    }
}

struct ServeConfig {
    std::string model_path;
    std::string vision_path;
    BackendOpts bopts;
    std::string draft_mode = "auto";  // auto | dspark | off
    bool force_cpu = false;
    bool anti_loop = true;
    // --tail-role-token ID (#7241, opt-in, -1 = off): the id of the token that opens a system turn (<|message_system|>).  A prompt that ends with a
    // short turn of that role (the thinking-effort turn Control puts at the END of the prompt, effort_position "end") has its prompt checkpoint one
    // token in front of that turn instead of at the end of the prompt, so a request that changes only the level reads only the tail.
    int64_t tail_role_token = -1;
    std::string version = "0.1.70";
};

/// Where the prompt checkpoint of `ids` goes: prompt_len - 1 (the end of the prompt; the default), or with tail_role_token >= 0 and a system turn
/// that starts within the last kTailTurnMaxTokens tokens: one token in front of that turn (the checkpoint then holds the conversation, whichever
/// level the next request asks for).  The turn must start after the first 16 tokens (the head's own level / tool turns are not a tail).
constexpr int kTailTurnMaxTokens = 64;
inline int prompt_ckpt_position(const std::vector<int32_t>& ids, int64_t tail_role_token) {
    const int n = static_cast<int>(ids.size());
    int at = n - 1;
    if (tail_role_token < 0) return at;
    for (int i = n - 1; i > 16 && n - i <= kTailTurnMaxTokens; --i)
        if (ids[i] == tail_role_token) return std::min(at, i - 1);
    return at;
}

inline int run_serve_loop(const ServeConfig& cfg, InkModelFile& mf, InkBackend& backend) {
    const InkCfg& c = mf.m.c;
    const int V = c.vocab_unpadded;
    const int P = std::max(1, std::min(kMaxParallelSlots, cfg.bopts.parallel));
    const int chunk_sz = std::max(1, backend.effective_chunk() > 0 ? backend.effective_chunk() : cfg.bopts.chunk);
    // STRATA_INK_PREFILL_CAP=N: tokens of prompt read per step while another slot decodes (default 0 = no cap, as before).
    // It only moves time between the request that reads and the ones that decode (measured on an RTX 5090, 4096-token prompt read
    // while another request decodes: cap 64 / 128 / 256 / none = decode 24 / 21 / 17 / 12.6 tok/s, prompt first token after
    // 2.75 / 1.63 / 1.05 / 0.88 s), so it is opt-in; answers are identical for every value.
    int prefill_cap = 0;
    // STRATA_INK_NO_CAND=1: always copy the full logit rows to the host (the old way) instead of the backend's candidate rows.
    const char* no_cand_env = std::getenv("STRATA_INK_NO_CAND");
    bool cand_ok = !(no_cand_env != nullptr && no_cand_env[0] == '1');
    if (const char* e = std::getenv("STRATA_INK_PREFILL_CAP"); e && *e) {
        prefill_cap = std::max(0, strata::platform::parse_env_int("STRATA_INK_PREFILL_CAP", 0));
    } else {
        prefill_cap = backend.preferred_prefill_cap_with_decoders();   // 0 on every backend except one that opts in (HIP R9700 / Strix fast mode)
    }
    const bool use_dspark = (cfg.draft_mode != "off") && backend.dspark_ready();   // the backend says whether a drafter runs: DSpark from the model file, or the DFlash 2 sidecar beside it
    // STRATA_INK_SPEC=block: measurement switch, greedy requests use the linear block-8 drafter + batch verify instead of the beam tree
    const char* spec_env = std::getenv("STRATA_INK_SPEC");
    const bool spec_tree = !(spec_env && std::string(spec_env) == "block");
    // STRATA_INK_SPEC=adapt: greedy drafting stays on only while one verify window is worth its cost. Per request, after every 12 speculative
    // steps: the smoothed tokens per step / (spec step ms / plain step ms) below 0.93 turns drafting off for 40 plain steps, then it probes again. The plain step
    // time is measured on the first 4 decode steps of the first request and refreshed by every plain step after that.
    const bool spec_adapt = (spec_env && std::string(spec_env) == "adapt") || cfg.bopts.spec_adapt;
    double gov_t_plain = 0.0, gov_t_spec = 0.0;
    // one speculative step (the greedy tree step or the sampled block step) took `ms` and produced `n_emit` tokens
    auto gov_step = [&](ActiveReq& rq, int n_emit, double ms) {
        gov_t_spec = (gov_t_spec <= 0.0) ? ms : 0.8 * gov_t_spec + 0.2 * ms;
        rq.gov_win_steps += 1;
        rq.gov_win_emit += n_emit;
        if (rq.gov_win_steps >= 12) {
            const double per_step = static_cast<double>(rq.gov_win_emit) / rq.gov_win_steps;
            const double gain = (gov_t_plain > 0.0 && gov_t_spec > 0.0) ? per_step / (gov_t_spec / gov_t_plain) : 2.0;
            rq.gov_gain = (rq.gov_gain < 0.0) ? gain : 0.5 * rq.gov_gain + 0.5 * gain;
            if (rq.gov_gain < 0.93) { rq.gov_plain_left = 40; rq.gov_gain = -1.0; }
            rq.gov_win_steps = 0;
            rq.gov_win_emit = 0;
        }
    };

    // Probe Vision shard lazily (zero VRAM/RAM until first image request)
    bool images_ok = false;
    VisionShardInfo vprobe;
    CpuVisionEncoder cpu_vit;
    if (!cfg.vision_path.empty()) {
        std::string verr;
        if (vision_probe(cfg.vision_path, vprobe, verr)) images_ok = true;
        else fprintf(stderr, "[inkling2-vision] disabled: %s\n", verr.c_str());
    }
    // Which reader reads pictures: the card's encoder or the CPU reference (ink_vision_policy.h, the rule Qwen3.8-Flash-Next uses).  The backend's
    // encode_image is only asked when the rule says GPU; a picture it cannot take (no room, no encoder) is read on the CPU, with one line.
    bool vision_gpu = false;
    if (images_ok) {
        const VisionPlan vplan = plan_vision_reader(vision_ask_from(cfg.bopts.vision_reader), backend.backend_name(),
                                                    static_cast<double>(backend.primary_device_bytes()) / 1073741824.0);
        vision_gpu = vplan.gpu;
        fprintf(stderr, "[inkling2-vision] picture reader: %s - %s\n", vision_gpu ? "GPU" : "CPU", vplan.reason.c_str());
    }
    bool vision_gpu_failed_noted = false;

    // Allocate all P slots (lazy paged KV uses near-zero memory until populated!)
    for (int s = 0; s < P; ++s) {
        std::string aerr;
        if (!backend.alloc_slot(s, cfg.bopts.max_ctx, cfg.bopts.kv_dtype, aerr)) {
            proto("ERR alloc_slot %d: %s", s, aerr.c_str());
            return 1;
        }
    }

    std::string base = cfg.model_path;
    size_t sl = base.find_last_of("/\\");
    if (sl != std::string::npos) base = base.substr(sl + 1);

    const int eff_max_ctx = (backend.effective_max_ctx() > 0) ? backend.effective_max_ctx() : cfg.bopts.max_ctx;
    const auto kv_str = [&]() -> const char* {
        const KvDtype kd = backend.stats().kv_dtype;
        if (kd == KvDtype::FP8_E4M3) return "fp8";
        if (kd == KvDtype::K8V8)     return "k8v8";
        if (kd == KvDtype::K8V4)     return "k8v4";
        return "fp16";
    }();
    proto("INFO engine=strata-inkling-%s arch=inkling2_loop backend=%s model=%s layers=%d visits=%d vocab=%d chunk=%d batch_slots=%d slot_read=1 shared_prefix=%d kv_dtype=%s drafter=%s drafting=%s images=%d image_pad=%d parallel=%d ckpt_key=1 vision_reader=%s",
          cfg.version.c_str(), backend.backend_name(), base.c_str(), c.n_phys, c.n_visits, V, chunk_sz,
          P, backend.supports_shared_checkpoint() ? 1 : 0, kv_str,
          (mf.m.dspark.present || backend.dspark_ready()) ? "dspark" : "none",
          use_dspark ? "dspark" : "off",
          images_ok ? 1 : 0, c.image_token_id, kMaxParallelSlots, images_ok ? (vision_gpu ? "gpu" : "cpu") : "off");
    proto("READY %d stop hold holdb topk_full1=%d penalty_full1 seed_u641",eff_max_ctx,V);

    std::vector<ActiveReq> reqs(P);
    std::unordered_map<std::string, int> req_id_to_slot;
    ServeInput in;
    in.start();

    auto is_stop_tok = [&](int32_t tok) -> bool {
        return tok == c.eos_token_id || tok == c.eot_token_id;
    };

    auto finish_req = [&](ActiveReq& rq, const char* reason) {
        const double dec_ms = (rq.decode_t0 > 0.0) ? (now_s() - rq.decode_t0) * 1000.0 : 0.0;
        if (rq.is_solo) {
            // Emit full 9-field DONE line so server.py _parse_done() records drafts_accepted, drafts_offered, reused (#6633, #6627)!
            proto("DONE %d %d %.1f %.1f %s %d %d %d",
                  rq.generated, rq.prompt_len, rq.prompt_ms, dec_ms, reason,
                  rq.drafts_accepted, rq.drafts_offered, rq.reused_tokens);
        } else if (rq.is_ext_gen) {
            proto("DONE %s %d %d %.1f %.1f %s %d %d %d",
                  rq.req_id.c_str(), rq.generated, rq.prompt_len, rq.prompt_ms, dec_ms, reason,
                  rq.drafts_accepted, rq.drafts_offered, rq.reused_tokens);
            req_id_to_slot.erase(rq.req_id);
        } else {
            if (!rq.admitted) {
                proto("DONE %d %d %.1f 0.0 %s %d %d %d",
                      rq.generated, rq.prompt_len, rq.prompt_ms, reason,
                      rq.drafts_accepted, rq.drafts_offered, rq.reused_tokens);
                proto("BADM %d 0", rq.slot);
            } else {
                char dstr[64] = "";
                if (rq.drafts_offered > 0) snprintf(dstr, sizeof(dstr), " drafts=%d:%d", rq.drafts_offered, rq.drafts_accepted);
                proto("BDONE %d %d %s %.1f read=%.1f%s", rq.slot, rq.generated, reason, dec_ms, rq.prompt_ms, dstr);
            }
        }
        rq.active = false;
    };

    auto prepare_req = [&](ParsedGen& pg, ActiveReq& rq, std::string& err) -> bool {
        rq.active = true;
        rq.is_solo = (pg.cmd == "GEN");
        rq.is_ext_gen = (pg.cmd == "GENERATE");
        rq.req_id = pg.req_id;
        rq.slot = pg.slot;
        rq.max_new = pg.max_new;
        rq.generated = 0;
        rq.s = pg.s;
        rq.rng.seed(pg.s.seed ? pg.s.seed : 20261121ULL);
        rq.cancelled = false;
        rq.admitted = false;
        rq.slot_read = pg.slot_read;
        rq.drafts_offered = 0;
        rq.drafts_accepted = 0;
        rq.t_start = now_s();
        rq.prompt_ms = 0.0;
        rq.decode_t0 = 0.0;
        rq.gen_ids.clear();
        const bool had_images = rq.cache_has_images;
        const bool can_compare = had_images && !pg.images.empty() && image_slot_keep_enabled();
        std::vector<float> prior_image_rows;
        std::vector<int32_t> prior_image_map;
        if (can_compare) {
            prior_image_rows.swap(rq.img_embeds);
            prior_image_map.swap(rq.prompt_img_idx);
        }
        rq.img_embeds.clear();
        rq.prompt_img_idx.clear();
        // Fail closed on prepare_picture/load errors, not only on successful
        // admission. Live old KV can be reused ONLY after exact comparison below.
        std::vector<int32_t> prior_image_ids;
        if (had_images) {
            if (can_compare) prior_image_ids.swap(rq.cached_prefix);
            else rq.cached_prefix.clear();
            rq.prompt_ckpt_prefix.clear();
            rq.shared_prefix.clear();
            rq.cache_has_images = false;
        }

        if (!pg.images.empty()) {
            if (!images_ok) {
                err = "image: engine started without --vision Inkling-2-Mini-Vision.strata";
                rq.active = false;
                return false;
            }
            std::vector<ImageRec> recs;
            for (const auto& f : pg.images) {
                ImageRec rc;
                if (!prepare_picture(f, vprobe.c, rc, err)) { rq.active = false; return false; }
                recs.push_back(std::move(rc));
            }
            if (!expand_image_pads(pg.ids, c.image_token_id, recs, rq.prompt_ids, rq.prompt_img_idx, err,
                                   eff_max_ctx > 0 ? static_cast<size_t>(eff_max_ctx - 1) : 0u)) {
                rq.active = false;
                return false;
            }
            // Reject over-context image prompts before loading either vision model.
            if (rq.prompt_ids.empty() || rq.prompt_ids.size() >= static_cast<size_t>(eff_max_ctx)) {
                err = "expanded image prompt exceeds context";
                rq.active = false;
                return false;
            }
            size_t total_values=0;
            for (const auto& rec:recs) {
                const size_t rows=static_cast<size_t>(rec.num_lm_tokens());
                if (c.hidden<=0 || rows>(rq.img_embeds.max_size()-total_values)/static_cast<size_t>(c.hidden)) {
                    err="image embeddings exceed addressable memory"; rq.active=false; return false;
                }
                total_values+=rows*static_cast<size_t>(c.hidden);
            }
            if (recs.size()>1) rq.img_embeds.reserve(total_values);
            // Encode images (try GPU backend first, fallback to CPU ViT)
            for (size_t k = 0; k < recs.size(); ++k) {
                std::vector<float> emb;
                std::string verr;
                if (!(vision_gpu && backend.encode_image(recs[k], emb, verr))) {
                    if (vision_gpu && !verr.empty() && !vision_gpu_failed_noted) {
                        vision_gpu_failed_noted = true;
                        fprintf(stderr, "[inkling2-vision] the GPU reader could not read this picture (%s): reading it on the CPU\n", verr.c_str());
                    }
                    if (!cpu_vit.loaded && !cpu_vit.load(cfg.vision_path, err)) { rq.active = false; return false; }
                    if (!cpu_vit.encode(recs[k], emb, err)) { rq.active = false; return false; }
                }
                const size_t rows = static_cast<size_t>(recs[k].num_lm_tokens());
                if (c.hidden <= 0 || rows > SIZE_MAX / size_t(c.hidden) || emb.size() != rows * size_t(c.hidden)) {
                    err = "image encoder returned the wrong row geometry";
                    rq.active = false;
                    return false;
                }
                if (recs.size()==1) rq.img_embeds=std::move(emb);
                else rq.img_embeds.insert(rq.img_embeds.end(), emb.begin(), emb.end());
                proto("IMG %zu %d %d %d", k, recs[k].grid_h, recs[k].grid_w, recs[k].num_lm_tokens());
            }
        } else {
            rq.prompt_ids = std::move(pg.ids);
            // Empty map is the exact text-only sentinel; no per-token image
            // metadata is needed for a million-token text prompt.
        }

        if (rq.prompt_ids.empty() || rq.prompt_ids.size() >= static_cast<size_t>(eff_max_ctx)) {
            err = "prompt length out of range (1.." + std::to_string(eff_max_ctx - 1) + ")";
            rq.active = false;
            return false;
        }
        rq.prompt_len = static_cast<int>(rq.prompt_ids.size());
        // Upstream Hy4 v0.2.47: clamp against the final (image-expanded)
        // prompt, not the number of input placeholders.
        rq.max_new = std::min(rq.max_new, eff_max_ctx - rq.prompt_len);
        if (pg.images.empty() && pg.pin >= rq.prompt_len) {
            err = "bad pin boundary";
            rq.active = false;
            return false;
        }
        // Prefix reuse check (#6627): prefer full cached_prefix match, else restore prompt-end checkpoint!
        // Because prompt_ckpt_prefix is saved at prompt_len - 1 before generation, BOTH multi-turn follow-ups
        // (even if hidden thinking or stop tokens differed) AND exact repeats reuse the full prior prompt!
        int reuse = 0;
        const bool kvq_no_prefix = []() {
            const char* e = std::getenv("STRATA_INK_KVQ");
            if (!e || !*e) return false;
            return std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0 ||
                   std::strcmp(e, "on") == 0 || std::strcmp(e, "yes") == 0 ||
                   std::strcmp(e, "TRUE") == 0 || std::strcmp(e, "ON") == 0 || std::strcmp(e, "YES") == 0;
        }();
        if (kvq_no_prefix) {
            static bool kvq_prefix_logged = false;
            if (!kvq_prefix_logged) {
                kvq_prefix_logged = true;
                std::fprintf(stderr, "[ink-kvq] prefix cache reuse disabled while STRATA_INK_KVQ=1 (safety rule)\n");
            }
        }
        if (can_compare && !kvq_no_prefix && !prior_image_ids.empty() &&
            prior_image_ids.size() < rq.prompt_ids.size() &&
            std::equal(prior_image_ids.begin(), prior_image_ids.end(), rq.prompt_ids.begin()) &&
            same_slot_images(prior_image_rows, prior_image_map, rq.img_embeds, rq.prompt_img_idx, prior_image_ids.size())) {
            rq.cached_prefix.swap(prior_image_ids);
            reuse = static_cast<int>(rq.cached_prefix.size()); // same live slot, no synthetic rewind
        }
        if (pg.images.empty() && !had_images && !kvq_no_prefix) {
            auto matched = [&](const std::vector<int32_t>& prefix) {
                return !prefix.empty() && prefix.size()<rq.prompt_ids.size() &&
                    std::equal(prefix.begin(),prefix.end(),rq.prompt_ids.begin()) ? static_cast<int>(prefix.size()) : 0;
            };
            int full_match = matched(rq.cached_prefix);
            // A shorter checkpoint cannot beat a matching live prefix.
            int ckpt_match = rq.prompt_ckpt_prefix.size()>static_cast<size_t>(full_match) ? matched(rq.prompt_ckpt_prefix) : 0;
            int shared_match = 0;
            if (pg.pin > 0 && static_cast<int>(rq.shared_prefix.size()) == pg.pin &&
                std::equal(rq.shared_prefix.begin(), rq.shared_prefix.end(), rq.prompt_ids.begin())) {
                shared_match = pg.pin;
            }
            if (shared_match > full_match && shared_match > ckpt_match &&
                backend.restore_shared_checkpoint(rq.slot, shared_match)) {
                reuse = shared_match;
                rq.cached_prefix = rq.shared_prefix;
                // The next branch overwrites global KV after the shared boundary.
                rq.prompt_ckpt_prefix.clear();
            } else if (full_match > 0 && full_match >= ckpt_match) {
                reuse = full_match;
            } else if (ckpt_match > 0 && backend.restore_prompt_checkpoint(rq.slot, ckpt_match)) {
                reuse = ckpt_match;
                rq.cached_prefix = rq.prompt_ckpt_prefix;
            } else if (shared_match > 0 && shared_match > full_match &&
                       backend.restore_shared_checkpoint(rq.slot, shared_match)) {
                reuse = shared_match;
                rq.cached_prefix = rq.shared_prefix;
                rq.prompt_ckpt_prefix.clear();
            } else if (full_match > 0) {
                reuse = full_match;
            }
        }
        if (reuse == 0) {
            backend.reset_slot(rq.slot);
            rq.cached_prefix.clear();
            rq.prompt_ckpt_prefix.clear();
            rq.shared_prefix.clear();
        } else {
            proto("RESUME %d", reuse);
        }
        if (reuse < static_cast<int>(rq.shared_prefix.size())) rq.shared_prefix.clear();
        rq.cache_has_images = !pg.images.empty();
        rq.pin = pg.images.empty() ? pg.pin : 0;
        rq.shared_pending = rq.pin > reuse && static_cast<int>(rq.shared_prefix.size()) != rq.pin;
        rq.reused_tokens = reuse;
        // ckpt=0 (a later pass of one request: the thinking budget's wrap-up, a reply written again): the checkpoint of the
        // request's first pass, at the end of the prompt the client sends back, stays; this pass's longer prompt would replace it.
        rq.ckpt_at = pg.images.empty() ? prompt_ckpt_position(rq.prompt_ids, cfg.tail_role_token) : rq.prompt_len - 1;
        rq.ckpt_pending = (pg.images.empty() && !pg.no_ckpt && rq.prompt_len >= 16 && reuse < rq.ckpt_at);
        rq.prefill_pos = reuse;
        rq.cur_pos = reuse;
        backend.hint_prompt_len(rq.slot, rq.prompt_len);
        rq.next_tok = -1;
        rq.gov_plain_left = 0; rq.gov_win_steps = 0; rq.gov_win_emit = 0; rq.gov_gain = -1.0;
        rq.gov_calib_left = (spec_adapt && gov_t_plain <= 0.0) ? 4 : 0;
        return true;
    };

    bool quit_requested = false;
    auto handle_line = [&](const std::string& line) -> bool {
        if (line.empty()) return true;
        if (line == "QUIT") { quit_requested = true; return false; }
        if (line == "HELLO") {
            proto("HELLO ok engine=strata-inkling-%s arch=inkling2_loop backend=%s max_ctx=%d parallel=%d",
                  cfg.version.c_str(), backend.backend_name(), eff_max_ctx, P);
            return true;
        }
        if (line == "STATS") {
            auto st = backend.stats();
            proto("STATS active_slots=%d max_slots=%d vram_experts=%zu ram_experts=%zu total_experts=%zu kv=%s expert_selections=%llu expert_misses=%llu",
                  st.active_slots, st.max_slots, st.vram_experts_loaded, st.ram_experts_loaded, st.total_experts,
                  kv_dtype_name(st.kv_dtype),
                  (unsigned long long)st.expert_selections, (unsigned long long)st.expert_misses);
            return true;
        }
        if (line == "STOP") {
            for (auto& rq : reqs) if (rq.active && rq.is_solo) rq.cancelled = true;
            return true;
        }
        if (line.rfind("BSTOP ", 0) == 0) {
            int s = parse_int_lenient(line.c_str() + 6, -1);
            if (s >= 0 && s < P && reqs[s].active) reqs[s].cancelled = true;
            return true;
        }
        if (line.rfind("CANCEL ", 0) == 0) {
            std::string rid = line.substr(7);
            auto it = req_id_to_slot.find(rid);
            if (it != req_id_to_slot.end() && reqs[it->second].active) reqs[it->second].cancelled = true;
            return true;
        }
        if (line.rfind("BYIELD ", 0) == 0) {
            // Interleaved continuous batching already prevents long-prompt head-of-line blocking!
            return true;
        }
        if (line.rfind("BCO ", 0) == 0) {
            // BCO <slot> <ids>: pre-register coalesced prompt read into free slot
            size_t sp = line.find(' ', 4);
            if (sp != std::string::npos) {
                int s = parse_int_lenient(line.substr(4, sp - 4).c_str(), -1);
                std::vector<int32_t> cids;
                std::string cerr;
                if (s >= 0 && s < P && !reqs[s].active && parse_id_list(std::string_view(line).substr(sp+1), cids, cerr)) {
                    backend.reset_slot(s);
                    reqs[s].cached_prefix.clear();
                    reqs[s].cache_has_images = false;
                    reqs[s].prompt_ckpt_prefix.clear();
                    reqs[s].shared_prefix.clear();
                    const size_t count = cids.size();
                    if (backend.supports_bco_prewarm() && !cids.empty() && count < static_cast<size_t>(eff_max_ctx) &&
                        std::none_of(cids.begin(),cids.end(),[&](int32_t t){return t<0 || t>=V;})) {
                        std::string berr;
                        if (backend.bco_prewarm(s, cids.data(), static_cast<int>(cids.size()), berr)) {
                            reqs[s].cached_prefix = std::move(cids);
                        }
                    }
                    proto("BCOK %d %zu", s, count);
                }
            }
            return true;
        }
        if (line.rfind("GEN ", 0) == 0 || line.rfind("BGEN ", 0) == 0 || line.rfind("GENERATE ", 0) == 0) {
            ParsedGen pg;
            std::string perr;
            if (!parse_gen_cmd(line, pg, perr)) {
                proto("ERR %s", perr.c_str());
                return true;
            }
            if (pg.cmd == "GENERATE") {
                if (req_id_to_slot.find(pg.req_id)!=req_id_to_slot.end()) {
                    proto("ERR GENERATE: request id is already active");
                    return true;
                }
                int free_s = -1;
                for (int s = 0; s < P; ++s) if (!reqs[s].active) { free_s = s; break; }
                if (free_s < 0) {
                    proto("ERR busy: all %d parallel slots active", P);
                    return true;
                }
                pg.slot = free_s;
            }
            if (pg.slot < 0 || pg.slot >= P) {
                proto("ERR BGEN: slot %d out of range 0..%d", pg.slot, P - 1);
                return true;
            }
            if (reqs[pg.slot].active) {
                proto("ERR BGEN: slot %d is busy", pg.slot);
                return true;
            }
            if (!prepare_req(pg, reqs[pg.slot], perr)) {
                proto("ERR %s", perr.c_str());
                return true;
            }
            if (pg.cmd == "GENERATE") {
                req_id_to_slot[pg.req_id] = pg.slot;
            } else if (pg.cmd == "BGEN" && pg.slot_read && pg.max_new > 0) {
                // Zero-HoL admission: immediately release server.py control lines so concurrent
                // HTTP requests 1..64 all prefill and decode together in the coalesced StepBatch!
                proto("DONE 0 %d 0.0 0.0 admit 0 0 %d", reqs[pg.slot].prompt_len, reqs[pg.slot].reused_tokens);
                proto("BADM %d 1", pg.slot);
                reqs[pg.slot].admitted = true;
            }
            return true;
        }
        proto("ERR unknown command");
        return true;
    };

    // Main continuous batching event loop!
    StepBatch batch;
    std::vector<float> merged_img_embeds;
    std::vector<int> logit_slots;
    std::vector<float> logits_buf;
    InkSamplerScratch sampler_scratch;
    CandRows cand;
    std::string line;
    size_t prefill_cursor=0;
    const char* fill_env=std::getenv("STRATA_INK_PF_FILL_BUDGET");
    const bool fill_budget=fill_env && std::strcmp(fill_env,"1")==0;
    const bool sample_prof_on=std::getenv("STRATA_INK_PROF")!=nullptr;
    logit_slots.reserve(static_cast<size_t>(P));

    while (true) {
        // 1. Drain all queued stdin commands without blocking while any slot is active
        bool any_active = false;
        for (const auto& rq : reqs) if (rq.active) { any_active = true; break; }

        if (!any_active) {
            if (quit_requested) break;
            // While nothing runs, an elastic GPU resource (the NVIDIA picture reader) is given back once it has been idle long enough.
            bool got = false;
            for (;;) {
                const int due_ms = backend.idle_release_in_ms();
                if (due_ms < 0) { got = in.wait_next(line); break; }
                if (due_ms == 0) { backend.idle_release(); continue; }
                const int r = in.wait_next_for(line, due_ms);
                if (r != 0) { got = (r > 0); break; }
            }
            if (!got) break;
            handle_line(line);
            while (!quit_requested && in.poll(line)) {
                handle_line(line);
            }
        } else {
            while (!quit_requested && in.poll(line)) {
                handle_line(line);
            }
        }

        // Handle cancellations immediately
        for (auto& rq : reqs) {
            if (rq.active && rq.cancelled) finish_req(rq, "cancel");
        }

        // Count active slots
        int n_active = 0;
        int sole_slot = -1;
        for (int s = 0; s < P; ++s) {
            if (reqs[s].active) { ++n_active; sole_slot = s; }
        }
        if (n_active == 0) {
            if (quit_requested || in.is_eof()) break;
            continue;
        }

        // 2. Fast-path: Single-stream DSpark Adaptive Beam Tree (greedy) / Block-8 Rejection Sampling (temperature >= 0) (#6633)!
        if (use_dspark && n_active == 1 && reqs[sole_slot].prefill_pos >= reqs[sole_slot].prompt_len &&
            reqs[sole_slot].generated + 2 <= reqs[sole_slot].max_new &&
            reqs[sole_slot].s.hold_budget <= 0 &&
            reqs[sole_slot].cur_pos + 8 < eff_max_ctx &&
            !backend.draft_plain_now(reqs[sole_slot].cur_pos) &&   // the one drafter rule: a plain step skips the whole block (the tree step AND the dspark_draft path below)
            !(spec_adapt && (reqs[sole_slot].gov_plain_left > 0 || reqs[sole_slot].gov_calib_left > 0))) {
            auto& rq = reqs[sole_slot];
            // 2a. Zero-D2H fused greedy Beam Tree speculative step (when greedy, no penalties, and headroom >= 12)
            if (spec_tree && rq.s.greedy() && !rq.s.penalties() && rq.cur_pos + 12 < eff_max_ctx) {
                int32_t emitted[32]{};
                int drafted = 0;
                std::string serr;
                const int max_emit = std::min({32, rq.max_new - rq.generated, std::max(1, eff_max_ctx - rq.cur_pos - 2)});
                const double gov_t0 = spec_adapt ? now_s() : 0.0;
                const int n_emit = backend.dspark_spec_step_greedy(
                    rq.slot, rq.next_tok, rq.cur_pos, max_emit, emitted, &drafted, serr);
                if (n_emit < 0) {
                    proto("ERR fatal GPU error: %s", serr.c_str());
                    return 1;
                }
                if (n_emit > max_emit || n_emit > 32 || drafted < 0 ||
                    std::any_of(emitted,emitted+n_emit,[&](int32_t t){return t<0 || t>=V;})) {
                    proto("ERR invalid greedy speculative result"); return 1;
                }
                if (n_emit > 0) {
                    rq.drafts_offered += drafted;
                    if (spec_adapt) gov_step(rq, n_emit, (now_s() - gov_t0) * 1000.0);
                    int kept = 0;
                    bool done = false;
                    const char* fin = nullptr;
                    for (int i = 0; i < n_emit; ++i) {
                        const int32_t tok = emitted[i];
                        note_emitted(rq,cfg.anti_loop,tok);
                        rq.cached_prefix.push_back(i == 0 ? rq.next_tok : emitted[i - 1]);
                        ++rq.generated;
                        ++kept;
                        if (i + 1 < n_emit) ++rq.drafts_accepted;
                        if (rq.is_solo) proto("T %d", tok);
                        else if (rq.is_ext_gen) proto("T %s %d", rq.req_id.c_str(), tok);
                        else proto("BT %d %d", rq.slot, tok);

                        if (is_stop_tok(tok)) { fin = "stop"; done = true; break; }
                        if (rq.generated >= rq.max_new) { fin = "length"; done = true; break; }
                        if (cfg.anti_loop && detect_repetition_loop(rq.gen_ids)) { fin = "stop"; done = true; break; }
                    }
                    if (!done) {
                        rq.next_tok = emitted[n_emit - 1];
                        rq.cur_pos += n_emit;
                    } else {
                        if (kept < n_emit) {
                            backend.rollback_slot(rq.slot, rq.cur_pos + kept);
                        }
                        rq.cur_pos += kept;
                        if (fin) finish_req(rq, fin);
                    }
                    continue;
                }
            }
            // 2a-sampled. Optional on-GPU lossless stochastic tree speculative step (temperature > 0, no penalties)
            const int sampled_k=spec_tree && !rq.s.greedy() && !rq.s.penalties()
                ? backend.sampled_spec_k(V,rq.s.top_k) : 0;
            if (sampled_k>0 && rq.cur_pos + 16 < eff_max_ctx) {
                int32_t emitted[16]{};
                int drafted = 0;
                std::string serr;
                const int max_emit = std::min({16, rq.max_new - rq.generated, std::max(1, eff_max_ctx - rq.cur_pos - 1)});
                const double gov_t0 = spec_adapt ? now_s() : 0.0;
                const uint64_t rng_seed = rq.s.seed ? rq.s.seed : rq.rng();
                const uint64_t rng_off = static_cast<uint64_t>(rq.cur_pos) * 65537ULL + static_cast<uint64_t>(rq.generated) * 131ULL;
                const int n_emit = backend.dspark_spec_step_sampled(
                    rq.slot, rq.next_tok, rq.cur_pos, max_emit,
                    rq.s.temperature, sampled_k, rq.s.top_p, rq.s.min_p,
                    rng_seed, rng_off, emitted, &drafted, serr);
                if (n_emit < 0) {
                    proto("ERR fatal GPU error: %s", serr.c_str());
                    return 1;
                }
                if (n_emit > max_emit || n_emit > 16 || drafted < 0 ||
                    std::any_of(emitted,emitted+n_emit,[&](int32_t t){return t<0 || t>=V;})) {
                    proto("ERR invalid sampled speculative result"); return 1;
                }
                if (n_emit > 0) {
                    rq.drafts_offered += drafted;
                    if (spec_adapt) gov_step(rq, n_emit, (now_s() - gov_t0) * 1000.0);
                    int kept = 0;
                    bool done = false;
                    const char* fin = nullptr;
                    for (int i = 0; i < n_emit; ++i) {
                        const int32_t tok = emitted[i];
                        note_emitted(rq,cfg.anti_loop,tok);
                        rq.cached_prefix.push_back(i == 0 ? rq.next_tok : emitted[i - 1]);
                        ++rq.generated;
                        ++kept;
                        if (i + 1 < n_emit) ++rq.drafts_accepted;
                        if (rq.is_solo) proto("T %d", tok);
                        else if (rq.is_ext_gen) proto("T %s %d", rq.req_id.c_str(), tok);
                        else proto("BT %d %d", rq.slot, tok);

                        if (is_stop_tok(tok)) { fin = "stop"; done = true; break; }
                        if (rq.generated >= rq.max_new) { fin = "length"; done = true; break; }
                        if (cfg.anti_loop && detect_repetition_loop(rq.gen_ids)) { fin = "stop"; done = true; break; }
                    }
                    if (!done) {
                        rq.next_tok = emitted[n_emit - 1];
                        rq.cur_pos += n_emit;
                    } else {
                        if (kept < n_emit) {
                            backend.rollback_slot(rq.slot, rq.cur_pos + kept);
                        }
                        rq.cur_pos += kept;
                        if (fin) finish_req(rq, fin);
                    }
                    continue;
                }
            }
            int32_t draft_ids[8]{};
            std::string derr;
            const int max_d = std::min(7, rq.max_new - rq.generated - 1);
            const double gov_b0 = spec_adapt ? now_s() : 0.0;
            int nd = backend.dspark_draft(rq.slot, rq.next_tok, rq.cur_pos, max_d, draft_ids, derr);
            if (nd < 0 || nd > max_d) { proto("ERR invalid draft result"); return 1; }
            if (nd > 0) {
                if (std::any_of(draft_ids,draft_ids+nd,[&](int32_t t){return t<0 || t>=V;})) {
                    proto("ERR invalid draft token"); return 1;
                }
                backend.snapshot_slot(rq.slot);
                batch.clear();
                batch.capture_taps = true;
                batch.push(rq.slot, rq.cur_pos, rq.next_tok, true);
                for (int i = 0; i < nd; ++i) {
                    batch.push(rq.slot, rq.cur_pos + 1 + i, draft_ids[i], true);
                }
                logits_buf.resize(static_cast<size_t>(nd + 1) * V);
                std::string ferr;
                if (!backend.forward_batch(batch, logits_buf.data(), nullptr, ferr)) {
                    proto("ERR fatal GPU error: %s", ferr.c_str());
                    return 1;
                }
                rq.drafts_offered += nd;
                int accepted = 0;
                bool done = false;
                const char* fin = nullptr;
                for (int i = 0; i <= nd; ++i) {
                    float* lg = logits_buf.data() + static_cast<size_t>(i) * V;
                    if (!finite_logits(lg, V)) {
                        // Never leave poisoned KV/ShortConv prefix cached across retries (#879)!
                        rq.cached_prefix.clear();
                        rq.prompt_ckpt_prefix.clear();
                        rq.shared_prefix.clear();
                        backend.reset_slot(rq.slot);
                        finish_req(rq, "nonfinite");
                        done = true;
                        break;
                    }
                    bool draft_ok = false;
                    int32_t tok = (i < nd)
                        ? verify_draft_logits(lg, V, rq.s, rq.prompt_ids, rq.rng, draft_ids[i], draft_ok, &rq.gen_ids,&sampler_scratch)
                        : sample_logits(lg, V, rq.s, rq.prompt_ids, rq.rng, &rq.gen_ids,&sampler_scratch);
                    note_emitted(rq,cfg.anti_loop,tok);
                    rq.cached_prefix.push_back(i == 0 ? rq.next_tok : draft_ids[i - 1]);
                    ++rq.generated;
                    if (rq.is_solo) proto("T %d", tok);
                    else if (rq.is_ext_gen) proto("T %s %d", rq.req_id.c_str(), tok);
                    else proto("BT %d %d", rq.slot, tok);

                    if (is_stop_tok(tok)) { fin = "stop"; done = true; ++accepted; break; }
                    if (rq.generated >= rq.max_new) { fin = "length"; done = true; ++accepted; break; }
                    if (cfg.anti_loop && detect_repetition_loop(rq.gen_ids)) { fin = "stop"; done = true; ++accepted; break; }
                    if (i < nd && draft_ok) {
                        ++accepted;
                        ++rq.drafts_accepted;
                    } else {
                        rq.next_tok = tok;
                        ++accepted;
                        break;
                    }
                }
                if (!done) {
                    if (accepted <= nd) {
                        // Rolled back to anchor + accepted tokens
                        backend.rollback_slot(rq.slot, rq.cur_pos + accepted);
                    }
                    rq.cur_pos += accepted;
                    if (spec_adapt) gov_step(rq, accepted, (now_s() - gov_b0) * 1000.0);
                } else if (fin) {
                    // The verifier advanced all nd+1 rows. Restore the
                    // actual prefix, including when EOS/anti-loop ended early.
                    if (accepted<=nd) backend.rollback_slot(rq.slot,rq.cur_pos+accepted);
                    rq.cur_pos += accepted;
                    finish_req(rq, fin);
                }
                continue;
            }
        }

        // 2b. Opt-in Batched Multi-Slot Greedy Speculative Step (B >= 2 concurrent decoding slots in ONE pass!)
        if (use_dspark && spec_tree && n_active >= 2 && backend.supports_batched_dspark()) {
            bool all_bspec_ok = true;
            std::array<int,kMaxParallelSlots> bs_slots,bs_pos,bs_rem;
            std::array<int32_t,kMaxParallelSlots> bs_anc;
            int n_bs=0;
            for (int s = 0; s < P; ++s) {
                auto& rq = reqs[s];
                if (!rq.active) continue;
                if (rq.prefill_pos < rq.prompt_len || !rq.s.greedy() || rq.s.penalties() ||
                    rq.s.hold_budget > 0 || rq.generated + 2 > rq.max_new || rq.cur_pos + 8 >= eff_max_ctx) {
                    all_bspec_ok = false;
                    break;
                }
                bs_slots[n_bs]=s;bs_anc[n_bs]=rq.next_tok;bs_pos[n_bs]=rq.cur_pos;
                bs_rem[n_bs]=rq.max_new-rq.generated;++n_bs;
            }
            if (all_bspec_ok && n_bs>=2) {
                const int B=n_bs;
                std::array<int32_t,kMaxParallelSlots*8> bs_emit{};
                std::array<int,kMaxParallelSlots> bs_ne{},bs_dr{};
                std::string berr;
                const int tot = backend.dspark_spec_step_batched_greedy(
                    B, bs_slots.data(), bs_anc.data(), bs_pos.data(), bs_rem.data(),
                    8, bs_emit.data(), bs_ne.data(), bs_dr.data(), berr);
                if (tot < 0) {
                    proto("ERR fatal GPU error: %s", berr.c_str());
                    return 1;
                }
                if (tot > 0) {
                    int counted=0;
                    for(int b=0;b<B;++b) {
                        if (bs_ne[b]<0 || bs_ne[b]>8 || bs_ne[b]>bs_rem[b] || bs_dr[b]<0) {
                            proto("ERR invalid batched speculative row count"); return 1;
                        }
                        counted+=bs_ne[b];
                        const auto* ids=bs_emit.data()+static_cast<size_t>(b)*8;
                        if(std::any_of(ids,ids+bs_ne[b],[&](int32_t t){return t<0 || t>=V;})) {
                            proto("ERR invalid batched speculative token"); return 1;
                        }
                    }
                    if(counted!=tot) {proto("ERR inconsistent batched speculative total");return 1;}
                    for (int b = 0; b < B; ++b) {
                        auto& rq = reqs[bs_slots[b]];
                        const int ne = bs_ne[b];
                        rq.drafts_offered += bs_dr[b];
                        if (ne == 0) continue;
                        int kept = 0;
                        bool done = false;
                        const char* fin = nullptr;
                        for (int i = 0; i < ne; ++i) {
                            const int32_t tok = bs_emit[static_cast<size_t>(b) * 8 + i];
                            note_emitted(rq,cfg.anti_loop,tok);
                            rq.cached_prefix.push_back(i == 0 ? rq.next_tok : bs_emit[static_cast<size_t>(b) * 8 + i - 1]);
                            ++rq.generated;
                            ++kept;
                            if (i + 1 < ne) ++rq.drafts_accepted;
                            if (rq.is_solo) proto("T %d", tok);
                            else if (rq.is_ext_gen) proto("T %s %d", rq.req_id.c_str(), tok);
                            else proto("BT %d %d", rq.slot, tok);

                            if (is_stop_tok(tok)) { fin = "stop"; done = true; break; }
                            if (rq.generated >= rq.max_new || rq.cur_pos + kept + 1 >= eff_max_ctx) { fin = "length"; done = true; break; }
                            if (cfg.anti_loop && detect_repetition_loop(rq.gen_ids)) { fin = "stop"; done = true; break; }
                        }
                        if (!done) {
                            rq.next_tok = bs_emit[static_cast<size_t>(b) * 8 + (ne - 1)];
                            rq.cur_pos += ne;
                        } else {
                            rq.cur_pos += kept;
                            if (kept<ne) {
                                // This batched interface commits its entire
                                // accepted block; unlike single-window
                                // verification it offers no per-slot rewind.
                                // Invalidate instead of advertising stale KV.
                                backend.reset_slot(rq.slot);
                                rq.cached_prefix.clear();rq.prompt_ckpt_prefix.clear();rq.shared_prefix.clear();
                                rq.cache_has_images=false;
                            }
                            if (fin) finish_req(rq, fin);
                        }
                    }
                    continue;
                }
            }
        }

        // 3. Continuous Batched 48-Visit Step across ALL active slots (B = 1..64)!
        // Coalesces chunked-prefill tokens + decode tokens from every active request into ONE StepBatch!
        batch.clear();
        batch.capture_taps = use_dspark;
        merged_img_embeds.clear();
        logit_slots.clear();
        int token_budget = std::max(chunk_sz, n_active);
        if (n_active == 1) {
            const int macro_cap = backend.max_macro_prefill_tokens();
            if (macro_cap > token_budget) token_budget = macro_cap;
        }
        std::array<int,kMaxParallelSlots> prefill_fed{};
        double t_step0 = now_s();

        // First schedule 1 decode token for every decoding slot (zero head-of-line blocking!)
        // Under opt-in multi-slot C64 batched mode (supports_batched_dspark), finish all queued prompt prefills
        // in full per-slot chunks BEFORE starting batched decode so all 64 slots lock-step into B=64 decode!
        bool c64_prefill_first = false;
        if (backend.batched_dspark_prefill_first() && n_active >= 2) {
            for (int s = 0; s < P; ++s) {
                if (reqs[s].active && reqs[s].prefill_pos < reqs[s].prompt_len) { c64_prefill_first = true; break; }
            }
        }
        if (!c64_prefill_first) {
            for (int s = 0; s < P; ++s) {
                auto& rq = reqs[s];
                if (!rq.active || rq.prefill_pos < rq.prompt_len) continue;
                if (rq.cur_pos >= eff_max_ctx) {
                    finish_req(rq, "length");
                    continue;
                }
                batch.push(s, rq.cur_pos, rq.next_tok, true);
                logit_slots.push_back(s);
                --token_budget;
            }
        }
        // While some slot decodes, a prompt is read at most `prefill_cap` tokens per step: one step then costs the decode tokens plus
        // that chunk, so the decoding slots keep their cadence while a long prompt is read (a 2048-token chunk was ~0.5 s per decode token).
        if (prefill_cap > 0 && !logit_slots.empty()) token_budget = std::min(token_budget, prefill_cap);

        // Schedule prompt chunks without crossing checkpoint boundaries or
        // exceeding the actual cap when more slots than rows await prefill.
        if (token_budget>0) {
            std::array<int,kMaxParallelSlots> capacities{};
            const bool async_ckpt=backend.prefers_async_prompt_ckpt();
            for(int s=0;s<P;++s) {
                const auto& rq=reqs[s];
                if(!rq.active || rq.prefill_pos>=rq.prompt_len) continue;
                int cap=rq.prompt_len-rq.prefill_pos;
                if(rq.ckpt_pending && (!async_ckpt || rq.ckpt_at!=rq.prompt_len-1) && rq.prefill_pos<rq.ckpt_at)
                    cap=std::min(cap,rq.ckpt_at-rq.prefill_pos);
                if(rq.shared_pending && rq.prefill_pos<rq.pin)
                    cap=std::min(cap,rq.pin-rq.prefill_pos);
                capacities[s]=cap;
            }
            prefill_fed=schedule::prefill(capacities,token_budget,c64_prefill_first,fill_budget,prefill_cursor);
            size_t total=static_cast<size_t>(batch.n_tokens);
            for(int take:prefill_fed) total+=static_cast<size_t>(take);
            batch.reserve(total);
            for(int s=0;s<P;++s) {
                auto& rq=reqs[s];
                for(int k=0;k<prefill_fed[s];++k) {
                    const int p_i=rq.prefill_pos+k;
                    const bool is_last=p_i==rq.prompt_len-1;
                    const int img_idx=rq.prompt_img_idx.empty() ? -1 : append_image_row(rq.img_embeds,rq.prompt_img_idx[p_i],c.hidden,merged_img_embeds);
                    if(img_idx<-1) {proto("ERR inconsistent image row");return 1;}
                    batch.push(s,p_i,rq.prompt_ids[p_i],is_last,img_idx);
                    if(is_last)logit_slots.push_back(s);
                }
            }
        }
        if (!merged_img_embeds.empty()) batch.img_embeds = merged_img_embeds.data();

        if (batch.n_tokens==0) continue;
        const int n_want = static_cast<int>(logit_slots.size());
        // Candidate rows (the 128 best logits of each wanted row, exact) instead of the full 200058-float rows, when the backend can and
        // no wanted slot needs its whole row (a penalty changes logits anywhere in it).  Many slots: 64 rows are 51 MB per step otherwise.
        bool use_cand = cand_ok && n_want > 0 && backend.supports_candidates();
        for (int wi = 0; use_cand && wi < n_want; ++wi) if (!ink_candidate_sampling(V,reqs[logit_slots[wi]].s)) use_cand=false;
        std::string ferr;
        cand.rows=0; cand.k=0; cand.retry_safe=false;
        cand.val.clear();cand.idx.clear();cand.finite.clear();
        bool fwd_ok = true;
        if (use_cand) {
            fwd_ok = backend.forward_batch_cand(batch, cand, ferr);
            if (!fwd_ok && cand.retry_safe) {   // backend explicitly guarantees no state mutation
                cand_ok = false;
                use_cand = false;
                fwd_ok = true;
            }
        }
        if (!use_cand) {
            if (n_want>0) logits_buf.resize(static_cast<size_t>(n_want) * V);
            fwd_ok = backend.forward_batch(batch, n_want > 0 ? logits_buf.data() : nullptr, nullptr, ferr);
        }
        if (!fwd_ok) {
            // The global K/V could not grow (no room in the card, none to spill to): the engine is fine. End the requests whose positions
            // reach past what the K/V holds (reason "length": the context this card can serve), keep every other request, and go on (#6905).
            if (backend.last_failure_is_kv_growth()) {
                const int cap = backend.kv_capacity_tokens();
                bool ended = false;
                for (int i = 0; i < batch.n_tokens; ++i) {
                    const int s = batch.slot_ids[i];
                    if (batch.pos[i] >= cap && s >= 0 && s < P && reqs[s].active) {
                        std::fprintf(stderr, "[ink-serve] slot %d ended at %d tokens: %s\n", s, batch.pos[i], ferr.c_str());
                        finish_req(reqs[s], "length");
                        ended = true;
                    }
                }
                if (ended) continue;
            }
            proto("ERR fatal GPU error: %s", ferr.c_str());
            return 1;
        }
        if (use_cand && (cand.rows != n_want || cand.k<std::min(V,InkBackend::kInkCandidates) ||
            cand.k>InkBackend::kInkCandidates || cand.idx.size()!=static_cast<size_t>(n_want)*InkBackend::kInkCandidates ||
            cand.val.size()!=cand.idx.size() || cand.finite.size()!=static_cast<size_t>(n_want))) {
            proto("ERR malformed candidate batch"); return 1;
        }
        const double step_ms = (now_s() - t_step0) * 1000.0;

        // Update prefill progress & emit PP lines (+ save prompt-end checkpoint at prompt_len - 1 for #6627!)
        for (int s = 0; s < P; ++s) {
            if (prefill_fed[s] > 0) {
                auto& rq = reqs[s];
                rq.cached_prefix.insert(rq.cached_prefix.end(),rq.prompt_ids.begin()+rq.prefill_pos,
                    rq.prompt_ids.begin()+rq.prefill_pos+prefill_fed[s]);
                rq.prefill_pos += prefill_fed[s];
                if (rq.prefill_pos == rq.prompt_len && rq.cache_has_images && !image_slot_keep_enabled()) {
                    // No decode token reads prompt embeddings. Without multimodal
                    // reuse there is no reason to retain this CPU memory until the next request.
                    std::vector<float>().swap(rq.img_embeds);
                }
                rq.cur_pos = rq.prefill_pos;
                rq.prompt_ms += step_ms;
                if (rq.shared_pending && rq.prefill_pos == rq.pin) {
                    rq.shared_pending = false;
                    rq.shared_prefix.clear();
                    if (backend.save_shared_checkpoint(rq.slot, rq.pin)) {
                        rq.shared_prefix.assign(rq.prompt_ids.begin(), rq.prompt_ids.begin() + rq.pin);
                    }
                }
                if (rq.ckpt_pending && (rq.prefill_pos == rq.ckpt_at || (backend.prefers_async_prompt_ckpt() && rq.ckpt_at == rq.prompt_len - 1 && rq.prefill_pos == rq.prompt_len))) {
                    rq.ckpt_pending = false;
                    const int ckpt_pos = rq.ckpt_at;   // the prompt end - 1, or the tail-role checkpoint (#7241)
                    rq.prompt_ckpt_prefix.clear();
                    if (backend.save_prompt_checkpoint(rq.slot, ckpt_pos)) {
                        rq.prompt_ckpt_prefix.assign(rq.prompt_ids.begin(), rq.prompt_ids.begin() + ckpt_pos);
                    }
                }
                if (rq.is_solo || !rq.admitted) {
                    const double ppts = step_ms > 0.0 ? (prefill_fed[s] * 1000.0 / step_ms) : 0.0;
                    proto("PP %d %d %.1f %.1f", rq.prefill_pos, rq.prompt_len, rq.prompt_ms, ppts);
                }
            }
        }

        struct SampleProf {
            bool on; double t0, fwd_ms; int rows;
            ~SampleProf() {
                if (!on || rows == 0) return;
                static double s_fwd = 0, s_smp = 0; static long s_n = 0, s_rows = 0;
                s_fwd += fwd_ms; s_smp += (now_s() - t0) * 1000.0; ++s_n; s_rows += rows;
                if (s_n % 64 == 0) fprintf(stderr, "[ink_serve PROF] %ld steps, %.1f logit rows avg: forward_batch %.2f ms, sampling+protocol %.2f ms per step\n",
                                           s_n, (double)s_rows / s_n, s_fwd / s_n, s_smp / s_n);
            }
        } smp_prof{sample_prof_on, sample_prof_on ? now_s() : 0.0, step_ms, n_want};

        // Sample next token for every slot that produced logits in this batch!
        for (int wi = 0; wi < n_want; ++wi) {
            const int s = logit_slots[wi];
            auto& rq = reqs[s];
            float* lg = use_cand ? nullptr : logits_buf.data() + static_cast<size_t>(wi) * V;
            bool bad=use_cand ? cand.finite[static_cast<size_t>(wi)] == 0 : !finite_logits(lg,V);
            if(use_cand && !bad) {
                const size_t off=static_cast<size_t>(wi)*InkBackend::kInkCandidates;
                const int k=std::min(V,InkBackend::kInkCandidates);
                for(int j=0;j<k;++j) {
                    if(cand.idx[off+j]<0 || cand.idx[off+j]>=V) {
                        proto("ERR invalid candidate token id");return 1;
                    }
                    if(!std::isfinite(cand.val[off+j])) {bad=true;break;}
                }
            }
            if (bad) {
                // Purge poisoned KV/ShortConv state so subsequent retries start clean (#879)!
                rq.cached_prefix.clear();
                rq.prompt_ckpt_prefix.clear();
                rq.shared_prefix.clear();
                backend.reset_slot(rq.slot);
                finish_req(rq, "nonfinite");
                continue;
            }
            const bool just_finished_prefill = (prefill_fed[s] > 0);
            if (!just_finished_prefill) {
                rq.cached_prefix.push_back(rq.next_tok);
                ++rq.cur_pos;
            }
            if (rq.max_new == 0) {
                finish_req(rq, "length");
                continue;
            }
            int32_t tok = use_cand
                ? sample_candidates(cand.val.data() + static_cast<size_t>(wi) * InkBackend::kInkCandidates,
                                    cand.idx.data() + static_cast<size_t>(wi) * InkBackend::kInkCandidates, V,rq.s,rq.rng,&sampler_scratch)
                : sample_logits(lg, V, rq.s, rq.prompt_ids, rq.rng, &rq.gen_ids,&sampler_scratch);
            note_emitted(rq,cfg.anti_loop,tok);
            rq.next_tok = tok;
            ++rq.generated;

            const bool stop = is_stop_tok(tok);
            const bool hit_len = (rq.generated >= rq.max_new) || (rq.cur_pos + 1 >= eff_max_ctx);
            const bool hit_hold = (rq.s.hold_budget > 0 && rq.generated >= rq.s.hold_budget && tok != rq.s.hold_token_id);
            const bool hit_loop = cfg.anti_loop && detect_repetition_loop(rq.gen_ids);

            if (rq.is_solo) {
                if (just_finished_prefill) rq.decode_t0 = now_s();
                proto("T %d", tok);
                if (stop) finish_req(rq, "stop");
                else if (hit_hold) finish_req(rq, "hold");
                else if (hit_len) finish_req(rq, "length");
                else if (hit_loop) finish_req(rq, "stop");
            } else if (rq.is_ext_gen) {
                if (just_finished_prefill) rq.decode_t0 = now_s();
                proto("T %s %d", rq.req_id.c_str(), tok);
                if (stop) finish_req(rq, "stop");
                else if (hit_hold) finish_req(rq,"hold");
                else if (hit_len) finish_req(rq, "length");
                else if(hit_loop) finish_req(rq,"stop");
            } else {
                // Native Strata BGEN slot protocol: first token goes on control lines (T + DONE + BADM <slot> <cont>),
                // subsequent tokens stream asynchronously on slot lines (BT <slot> <id> ... BDONE <slot> ...)
                if (!rq.admitted) {
                    rq.decode_t0 = now_s();
                    const bool cont = !(stop || hit_len || hit_hold || hit_loop);
                    if (!rq.slot_read) proto("T %d", tok);
                    const char* fin = stop ? "stop" : hit_hold ? "hold" : hit_len ? "length" : hit_loop ? "stop" : "admit";
                    proto("DONE %d %d %.1f 0.0 %s 0 0 %d", rq.slot_read ? 0 : 1, rq.prompt_len, rq.prompt_ms, fin, rq.reused_tokens);
                    proto("BADM %d %d", rq.slot, cont ? 1 : 0);
                    if (rq.slot_read) proto("BT %d %d", rq.slot, tok);
                    rq.admitted = true;
                    if (!cont) {
                        if (rq.slot_read) proto("BDONE %d %d %s 0.0 read=%.1f", rq.slot, rq.generated, fin, rq.prompt_ms);
                        rq.active = false;
                    }
                } else {
                    if (just_finished_prefill) rq.decode_t0 = now_s();
                    proto("BT %d %d", rq.slot, tok);
                    if (stop) finish_req(rq, "stop");
                    else if (hit_hold) finish_req(rq, "hold");
                    else if (hit_len) finish_req(rq, "length");
                    else if (hit_loop) finish_req(rq, "stop");
                }
            }
        }
        if (spec_adapt && use_dspark && n_active == 1 && n_want == 1 && prefill_fed[sole_slot] == 0) {
            // one plain decode step: its whole cost, forward + host sampling + output
            const double ms = (now_s() - t_step0) * 1000.0;
            auto& rg = reqs[sole_slot];
            if (rg.gov_calib_left > 0) {
                --rg.gov_calib_left;
                if (rg.gov_calib_left < 3) gov_t_plain = (gov_t_plain <= 0.0) ? ms : std::min(gov_t_plain, ms);  // the first step may capture the graph
            } else {
                if (rg.gov_plain_left > 0) --rg.gov_plain_left;
                gov_t_plain = (gov_t_plain <= 0.0) ? ms : 0.9 * gov_t_plain + 0.1 * ms;
            }
        }
    }
    return 0;
}

}  // namespace ink2
