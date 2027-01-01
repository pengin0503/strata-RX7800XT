// engine/src/inkling2/ink_cpu_backend.cpp - Exact Multi-Slot (B=1..64) CPU Backend for strata-inkling
// Implements 24->48 looped visits, AttnRes, 4x Rank-64 controllers, 4-tap static+dynamic ShortConv,
// Paged SWA-1024 + Global KV (FP16/FP8), coalesced multi-slot MoE (SF4/MX8/paired-2-row S_K + SITU),
// and embedded DSpark Block-8 Recurrent Markov drafter.
// MIT License - Copyright (c) 2026 Strata contributors
#define INKLING_DEFINE_STBI 1
#include "ink_backend.h"
#include "ink_cold_store.hpp"
#include "ink_kvq_dump.h"
#include "ink_vision.h"
#include "strata/core/moe_wave_plan.hpp"
#include "strata/core/router_lookahead_v2.hpp"
#include "strata/inkling2/inkling2_loop.hpp"
#include "strata/platform/cgroup_mem.hpp"
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/sk_codecs.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <numeric>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ink2 {
namespace {

using namespace strata::inkling2;
using namespace strata::quant::sk;

// Decode any Section 1 trunk/DSpark tensor format (F32, BF16, F16, Q8_ROW, S2_K..S8_K) into FP32
std::vector<float> decode_section1_tensor(const uint8_t* sec1, const TInfo& ti) {
    const size_t n = static_cast<size_t>(ti.numel());
    std::vector<float> out(n, 0.0f);
    const uint8_t* src = sec1 + ti.off;
    if (ti.fmt == F_F32) {
        std::memcpy(out.data(), src, n * sizeof(float));
    } else if (ti.fmt == F_BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
    } else if (ti.fmt == F_F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) out[i] = fp16_to_f32(p[i]);
    } else if (ti.fmt == F_Q8ROW) {
        const size_t rows = static_cast<size_t>(ti.rows());
        const size_t cols = static_cast<size_t>(ti.cols());
        // Q8_ROW layout: [rows] float32 scales followed by [rows, cols] int8_t weights
        const float* scales = reinterpret_cast<const float*>(src);
        const int8_t* qs = reinterpret_cast<const int8_t*>(src + rows * sizeof(float));
        for (size_t r = 0; r < rows; ++r) {
            const float sc = scales[r];
            for (size_t c = 0; c < cols; ++c) out[r * cols + c] = static_cast<float>(qs[r * cols + c]) * sc;
        }
    } else {
        // S_K super-block format (e.g., S6_K unembed or S5_K embed)
        dequant_sk_row(src, static_cast<SkCode>(ti.fmt), out.data(), n);
    }
    return out;
}

// Dense float32 dot: the ISA tier of strata::quant::sk (AVX-512 / AVX2 / NEON, chosen at run time by caps(); plain 4-accumulator C++ on a CPU with none of them).
inline float dot_f32_fast(const float* a, const float* b, int n) noexcept {
    return strata::quant::sk::dot_f32(a, b, static_cast<size_t>(n));
}

// y[M, N] = x[M, K] . w[N, K]^T (+ bias).  Parallel over the weight rows, not over the activation rows: a one-token matmul (decode, M = 1) uses every thread, and
// a prompt matmul reads each weight row from memory once and reuses it for all M rows from L1.  Every y[m][n] is the same dot product as before, so the result does
// not depend on the thread count.  (It used to be parallel over m, and not at all when M * N < 4096: the q / k / v / o projections of a decode step ran on one thread.)
void matmul_f32(const float* x, const float* w, float* y, int M, int N, int K, const float* bias = nullptr) {
#ifdef _OPENMP
    const bool par = static_cast<size_t>(M) * static_cast<size_t>(N) * static_cast<size_t>(K) >= (static_cast<size_t>(1) << 20);
    #pragma omp parallel for schedule(static) if (par)
#endif
    for (int n = 0; n < N; ++n) {
        const float* wn = w + static_cast<size_t>(n) * K;
        const float bn = bias ? bias[n] : 0.0f;
        for (int m = 0; m < M; ++m) {
            y[static_cast<size_t>(m) * N + n] = dot_f32_fast(x + static_cast<size_t>(m) * K, wn, K) + bn;
        }
    }
}

// Share the very same scalar sin/cos pairs across draft layers, Q and K.
std::vector<float> half_rope_phases(int count,int hd,int first,const std::vector<float>& freq) {
    const int half=hd/2;
    std::vector<float> phases(size_t(count)*half*2);
    for(int i=0;i<count;++i) for(int j=0;j<half;++j){
        const float angle=float(int64_t(first)+i)*freq[j];
        phases[(size_t(i)*half+j)*2]=std::cos(angle);
        phases[(size_t(i)*half+j)*2+1]=std::sin(angle);
    }
    return phases;
}
void apply_half_rope_vec(float* x,int n_heads,int head_dim,const float* phases) noexcept {
    const int half=head_dim/2;
    for (int j=0;j<half;++j) {
        const float c=phases[2*j],s=phases[2*j+1];
        for(int h=0;h<n_heads;++h) {
            float* xh=x+h*head_dim;
            const float a=xh[j],b=xh[j+half];
            xh[j]=a*c-b*s; xh[j+half]=a*s+b*c;
        }
    }
}

// Histories are owned by this backend and already rounded to BF16 on
// insertion. Shift their original bits rather than materializing and
// re-rounding three FP32 vectors on every token, visit and sublayer.
void shortconv_bf16(const float* cur,const float* weight,const float* dynamic,
                    size_t C,size_t n_heads,uint16_t* hist,float* out,bool add=false) noexcept {
    const float scale=dynamic ? (1.0f/3.0f) : (1.0f/std::sqrt(5.0f));
    const size_t head_dim=dynamic && n_heads ? C/n_heads : C;
    for(size_t c=0;c<C;++c) {
        const float h0=bf16_to_f32(hist[c]),h1=bf16_to_f32(hist[C+c]),h2=bf16_to_f32(hist[2*C+c]);
        const float* sw=weight+4*c; const float x=cur[c];
        float acc=h0*sw[0]+h1*sw[1]+h2*sw[2]+x*sw[3];
        if(dynamic) {
            const float* dt=dynamic+4*(c/head_dim);
            acc+=x*dt[0]+h2*dt[1]+h1*dt[2]+h0*dt[3];
        }
        const float y=(x+acc)*scale;
        if(add) out[c]+=y; else out[c]=y;
        hist[c]=hist[C+c]; hist[C+c]=hist[2*C+c]; hist[2*C+c]=f32_to_bf16(x);
    }
}

struct CpuSlot {
    bool allocated = false;
    int max_ctx = 0;
    SlotKvPages kv;
    SlotShortConvState sconv;
    std::vector<SlotShortConvState> sconv_snaps;  // Step-indexed exact post-token state; grow only for an actual verify batch.
    struct SwaUndo {
        std::vector<uint8_t> bytes;
        std::vector<float> scales;
        void copy(SlotKvPages& kv, int pos, int slot, bool save) {
            const int rpos=pos % kv.swa_win, pi=slot*kv.max_swa_pages+rpos/kKvPageTokens, off=rpos%kKvPageTokens;
            const size_t kb=kv.k_row_bytes(), vb=kv.v_row_bytes(), ks=kv.k_scales_per_tok(), vs=kv.v_scales_per_tok();
            if (save && bytes.empty()) {
                bytes.resize(size_t(kv.n_swa_visits)*(kb+vb));
                scales.resize(size_t(kv.n_swa_visits)*(ks+vs));
            }
            auto transfer=[save](auto* journal,auto* live,size_t n) {
                if(save) std::memcpy(journal,live,n*sizeof(*live)); else std::memcpy(live,journal,n*sizeof(*live));
            };
            auto* buf=bytes.data()+size_t(slot)*(kb+vb);
            transfer(buf,kv.swa_k_pages[pi].data()+off*kb,kb);
            transfer(buf+kb,kv.swa_v_pages[pi].data()+off*vb,vb);
            if (ks || vs) {
                auto* sc=scales.data()+size_t(slot)*(ks+vs);
                if(ks) transfer(sc,kv.swa_k_scales[pi].data()+off*ks,ks);
                if(vs) transfer(sc+ks,kv.swa_v_scales[pi].data()+off*vs,vs);
            }
        }
        void restore(SlotKvPages& kv,int pos) {
            if(!bytes.empty()) for(int s=0;s<kv.n_swa_visits;++s) copy(kv,pos,s,false);
        }
    };
    std::vector<SwaUndo> swa_undo;
    int snap_seq_len = -1;
    bool recording_snaps = false;

    // DSpark per-slot context KV (3 layers) + f_rnn ring [pos, D]
    std::vector<std::vector<uint16_t>> dspark_k;  // [3][max_ctx * kv_dim] BF16 (compact on demand)
    std::vector<std::vector<uint16_t>> dspark_v;
    std::vector<uint16_t> dspark_frnn;            // [pos * hidden] BF16
    int dspark_len = 0;

    // Prompt-end conversation checkpoint (#6627)
    bool ckpt_valid = false;
    int ckpt_seq_len = 0;
    SlotShortConvState ckpt_sconv;
    std::vector<std::vector<uint8_t>> ckpt_swa_k_pages;
    std::vector<std::vector<uint8_t>> ckpt_swa_v_pages;
    std::vector<std::vector<float>>   ckpt_swa_k_scales;
    std::vector<std::vector<float>>   ckpt_swa_v_scales;
    int ckpt_dspark_len = 0;
};

class CpuBackend final : public InkBackend {
public:
    const char* backend_name() const noexcept override { return "cpu"; }
    bool dspark_ready() const override { return has_dspark_; }

    std::string device_info() const override {
        int nth = 1;
#ifdef _OPENMP
        nth = omp_get_max_threads();
#endif
        return std::string("CPU (") + strata::quant::isa_name(strata::quant::best_isa()) + ", " + std::to_string(nth) + " threads)";
    }

    BackendStats stats() const override {
        BackendStats st;
        st.ram_experts_loaded = resident_experts_;
        st.total_experts = model_ ? model_->expert_directory().size() : 0;
        st.max_slots = static_cast<int>(slots_.size());
        for (const auto& s : slots_) if (s.allocated) ++st.active_slots;
        st.kv_dtype = default_kv_dtype_;
        return st;
    }

    bool init(const InkModelFile& model, const BackendOpts& opts, std::string& err) override {
        model_ = &model;
        opts_ = opts;
        c_ = model.m.c;
        dspark_cfg_ = model.m.dspark;
        default_kv_dtype_ = opts.kv_dtype;

        // Stage 0 kvq capture: default-OFF.  When STRATA_INK_KVQ_DUMP is unset
        // this returns nullptr and the attention path below does nothing.
        kvq_dump_ = InkKvqDump::from_env(c_.n_kv, c_.head_dim, c_.n_head, c_.n_global_visits,
                                         8192, opts.max_ctx, static_cast<int>(opts.kv_dtype), "cpu");

#ifdef _OPENMP
        if (opts.threads > 0) omp_set_num_threads(opts.threads);
#endif

        // 1. Load Section 1 trunk + DSpark arena (works identically for .strata, official safetensors, and .gguf!)
        std::vector<uint8_t> sec1;
        if (!model.read_section1(sec1, err)) return false;

        // Decode trunk tensors (keep embed/unembed in compact raw/BF16 if huge? On CPU, keep BF16 for embed/unembed & F32 for layers)
        const std::string embed_k = "model.llm.embed.weight";
        const std::string unemb_k = "model.llm.unembed.weight";

        for (const auto& kv : model.m.trunk) {
            const auto& ti = kv.second;
            if (kv.first == embed_k || kv.first == unemb_k) {
                // Keep embed/unembed in their packed Section 1 format to save RAM, decode rows on the fly!
                if(ti.off>sec1.size() || ti.bytes>sec1.size()-ti.off ||
                   ti.rows()<=0 || ti.cols()!=c_.hidden ||
                   (kv.first==unemb_k && ti.rows()<c_.vocab_unpadded)) {
                    err="invalid resident embedding matrix extent";return false;
                }
                auto& pk=packed_trunk_[kv.first];
                pk={};pk.info=ti;
                if(ti.fmt==F_F32){
                    if(uint64_t(ti.rows())>ti.bytes/sizeof(float)/uint64_t(ti.cols())){
                        err="incomplete resident FP32 embedding matrix";return false;
                    }
                    pk.f32.resize(size_t(ti.rows())*size_t(ti.cols()));
                    std::memcpy(pk.f32.data(),sec1.data()+ti.off,pk.f32.size()*sizeof(float));
                }else pk.bytes.assign(sec1.begin()+ti.off,sec1.begin()+ti.off+ti.bytes);
            } else {
                trunk_f32_[kv.first] = decode_section1_tensor(sec1.data(), ti);
            }
        }

        // Precompute stacked cross-pass msg_queries [4, D] per core layer
        const auto& q_cp = trunk_f32_.at("model.llm.middle_cycle_cross_pass_queries");
        const auto& kv_cp = trunk_f32_.at("model.llm.middle_cycle_cross_pass_kv_queries");
        const int core_len = c_.core_end - c_.core_start;
        msg_queries_.resize(c_.n_phys);
        for (int i = 0; i < core_len; ++i) {
            auto& mq = msg_queries_[c_.core_start + i];
            mq.resize(4u * c_.hidden);
            std::memcpy(mq.data() + 0 * c_.hidden, q_cp.data()  + (2 * i + 0) * c_.hidden, c_.hidden * sizeof(float));
            std::memcpy(mq.data() + 1 * c_.hidden, kv_cp.data() + (2 * i + 0) * c_.hidden, c_.hidden * sizeof(float));
            std::memcpy(mq.data() + 2 * c_.hidden, kv_cp.data() + (2 * i + 1) * c_.hidden, c_.hidden * sizeof(float));
            std::memcpy(mq.data() + 3 * c_.hidden, q_cp.data()  + (2 * i + 1) * c_.hidden, c_.hidden * sizeof(float));
        }

        // Pre-normalize static ShortConv weights to [C, 4] (lag 3..0)
        for (int il = 0; il < c_.n_phys; ++il) {
            const std::string p = "model.llm.layers." + std::to_string(il);
            static_sconv_[p + ".attn_sconv"] = std::move(trunk_f32_.at(p + ".attn_sconv.weight"));
            static_sconv_[p + ".mlp_sconv"]  = std::move(trunk_f32_.at(p + ".mlp_sconv.weight"));
            if (c_.is_swa[il]) {
                static_sconv_[p + ".k_sconv"] = std::move(trunk_f32_.at(p + ".attn.k_sconv.weight"));
                static_sconv_[p + ".v_sconv"] = std::move(trunk_f32_.at(p + ".attn.v_sconv.weight"));
            } else {
                // Global static_w is [4, kv_dim] lag 0..3 -> transpose & flip to [kv_dim, 4] lag 3..0
                const int kv_dim = c_.n_kv * c_.head_dim;
                auto kw = std::move(trunk_f32_.at(p + ".attn.k_sconv.static_w"));
                auto vw = std::move(trunk_f32_.at(p + ".attn.v_sconv.static_w"));
                std::vector<float> kt(kv_dim * 4), vt(kv_dim * 4);
                for (int c = 0; c < kv_dim; ++c) {
                    for (int lag = 0; lag < 4; ++lag) {
                        kt[c * 4 + (3 - lag)] = kw[lag * kv_dim + c];
                        vt[c * 4 + (3 - lag)] = vw[lag * kv_dim + c];
                    }
                }
                static_sconv_[p + ".k_sconv"] = std::move(kt);
                static_sconv_[p + ".v_sconv"] = std::move(vt);
            }
        }

        // 2. Decode embedded DSpark tensors if present and enabled
        // 0.2.23 (owner decision 11-27): the CPU-only engine keeps its built-in DSpark drafter as in 0.2.22 (it has no DFlash 2 port); every GPU backend stays DFlash 2 only. Control's first-start measurement keeps it only where it is faster.
        has_dspark_ = opts.enable_dspark && dspark_cfg_.present;
        if (has_dspark_) {
            rope_freq_.resize(dspark_cfg_.head_dim/2);
            for(size_t j=0;j<rope_freq_.size();++j)
                rope_freq_[j]=1.0f/std::pow(dspark_cfg_.rope_theta,float(2*j)/float(dspark_cfg_.head_dim));
            for (const auto& kv : model.m.dspark_tensors) {
                std::string k = kv.first;
                if (k.rfind("dspark.", 0) == 0) k = k.substr(7);
                dspark_f32_[k] = decode_section1_tensor(sec1.data(), kv.second);
            }
            auto it=dspark_f32_.find("fuse_weight");
            if(it==dspark_f32_.end())
                it=std::find_if(dspark_f32_.begin(),dspark_f32_.end(),[](const auto& kv){ return kv.first.find("fuse")!=std::string::npos; });
            fuse_mix_.clear();
            if(it!=dspark_f32_.end() && dspark_cfg_.n_layers>=0 &&
               size_t(dspark_cfg_.n_layers)+1<=it->second.size()/4) {
                fuse_mix_.resize((size_t(dspark_cfg_.n_layers)+1)*4);
                for(size_t r=0;r<fuse_mix_.size();r+=4) {
                    float mx=-1e30f,sum=0;
                    for(int k=0;k<4;++k) mx=std::max(mx,it->second[r+k]);
                    for(int k=0;k<4;++k) {fuse_mix_[r+k]=std::exp(it->second[r+k]-mx);sum+=fuse_mix_[r+k];}
                    for(int k=0;k<4;++k) fuse_mix_[r+k]/=sum;
                }
            }
        }

        // 3. Load Section 4 experts into RAM in 3x loop-weighted vram_load_order priority (respecting --ram-experts-gb, --ssd-experts, and cgroup ceiling)
        const auto& dir = model.expert_directory();
        expert_bodies_.assign(dir.size(), {});
        split_wire_bodies_.clear();
        // Mapped or privately resident mixed-format experts must retain the
        // Up type all the way into the consuming CPU operator.
        if (model.gguf_adapter) for (const auto& lm : model.gguf_adapter->layers) {
            if (lm.is_nvfp4_to_sf4) continue;
            for (const auto& [wire, width] : {std::pair{lm.gu_type,lm.hidden},
                    std::pair{lm.up_type==UINT32_MAX?lm.gu_type:lm.up_type,lm.hidden},
                    std::pair{lm.dn_type,lm.inter}}) {
                if (!cpu_gguf_projection_supported(wire,width)) {
                    err="CPU expert projection has no dot or decoder for wire " + std::to_string(wire);
                    return false;
                }
            }
        }
        size_t ram_cap_bytes = (opts.ram_experts_gb >= 0.0)
            ? static_cast<size_t>(strata::platform::cgroup_mem::gib_to_bytes(opts.ram_experts_gb))
            : static_cast<size_t>(-1);
        const auto cg = strata::platform::cgroup_mem::probe_cgroup_room(strata::platform::cgroup_mem::kUnlimited);
        if (cg.limited && cg.available_bytes != strata::platform::cgroup_mem::kUnlimited && cg.available_bytes > 0) {
            const uint64_t reserve = std::min<uint64_t>(cg.available_bytes / 8, 2ULL << 30);
            const size_t cg_cap = static_cast<size_t>(
                cg.available_bytes > reserve ? cg.available_bytes - reserve : 0);
            if (ram_cap_bytes > cg_cap) ram_cap_bytes = cg_cap;
        }
        // In explicit --ssd-experts or --ram-experts-gb 0 mode, reserve a bounded LRU ColdStore ring (up to 1 GiB)
        // instead of preloading all experts into RAM; when ram_experts_gb > 0 and < total model, split cleanly.
        size_t total_exp_bytes = 0, max_exp_bytes = 0;
        for (const auto& e : dir) {
            if(e.body_bytes>SIZE_MAX-total_exp_bytes){err="expert byte extent overflow";return false;}
            total_exp_bytes += e.body_bytes;
            max_exp_bytes = std::max<size_t>(max_exp_bytes, e.body_bytes);
        }
        // A RAM ceiling, including cgroup pressure, is not consent to
        // execute native experts via NVMe. Zero is the documented SSD mode.
        const bool allow_cold=opts.ssd_experts || opts.ram_experts_gb==0.0;
        if(model.is_native_strata() && !allow_cold && total_exp_bytes>ram_cap_bytes) {
            err="native CPU expert weights exceed resident RAM budget; SSD streaming was not requested";
            return false;
        }
        const bool need_cold_ssd = opts.ssd_experts || (ram_cap_bytes < total_exp_bytes);
        size_t preload_cap = ram_cap_bytes;
        size_t cold_ring_bytes = 0;
        if (need_cold_ssd) {
            if (opts.ssd_experts && opts.ram_experts_gb <= 0.0) {
                preload_cap = 0;
                cold_ring_bytes = 512ULL << 20;  // bounded 512 MiB O_DIRECT/NO_BUFFERING LRU ring
            } else if (ram_cap_bytes == 0) {
                preload_cap = 0;
                cold_ring_bytes = 256ULL << 20;  // minimum bounded LRU ring when --ram-experts-gb 0
            } else if (model.is_native_strata()) {
                // Only Section-4 file offsets use the direct-I/O ring. Adapters
                // must not lose otherwise usable RAM to a nonexistent ring.
                cold_ring_bytes = std::min<size_t>(512ULL << 20, std::max<size_t>(128ULL << 20, ram_cap_bytes / 4));
                preload_cap = (ram_cap_bytes > cold_ring_bytes) ? (ram_cap_bytes - cold_ring_bytes) : 0;
            }
        }
        size_t loaded_bytes = 0;
        size_t n_loaded = 0;
        for (uint16_t idx : model.vram_load_order) {
            if (idx >= dir.size()) continue;
            if (!expert_bodies_[idx].empty() || dir[idx].body_bytes > preload_cap - loaded_bytes) continue;
            if (model.gguf_adapter) {
                strata::quant::sk::GgufExpertView owned;
                if (!model.gguf_adapter->read_expert_body(idx, c_.n_experts, expert_bodies_[idx], err, &owned)) return false;
                if (owned.mixed_gate_up()) split_wire_bodies_.emplace(idx, owned);
            } else if (!model.read_expert_body(idx, expert_bodies_[idx], err)) return false;
            loaded_bytes += dir[idx].body_bytes;
            ++n_loaded;
        }
        if(model.is_native_strata() && !allow_cold && n_loaded<dir.size()) {
            for(size_t idx=0;idx<dir.size();++idx) {
                if(!expert_bodies_[idx].empty()||!dir[idx].body_bytes)continue;
                if(!model.read_expert_body(idx,expert_bodies_[idx],err))return false;
                ++n_loaded;
            }
        }
        resident_experts_ = n_loaded;
        if (allow_cold && model.is_native_strata() && n_loaded < dir.size() && max_exp_bytes > 0) {
            std::vector<InkColdExpertDesc> cdescs(dir.size());
            const uint64_t sec4_off = model.rd.header().sections[4].file_offset;
            for (size_t i = 0; i < dir.size(); ++i) {
                cdescs[i].file_off   = sec4_off + dir[i].body_offset;
                cdescs[i].body_bytes = dir[i].body_bytes;
                cdescs[i].dn_off     = dir[i].dn_offset;
                cdescs[i].gu_code    = dir[i].gu_code_id;
                cdescs[i].dn_code    = dir[i].dn_code_id;
            }
            const size_t ring_b = std::max<size_t>(cold_ring_bytes, 128ULL << 20);
            if (!cold_store_.open(model.path, std::move(cdescs), max_exp_bytes, ring_b, 4, err)) {
                std::fprintf(stderr, "[inkling-cpu] cold store open failed (%s); falling back to direct reads\n", err.c_str());
                err.clear();
            } else {
                std::vector<int> idle_order;
                idle_order.reserve(dir.size());
                for (uint16_t idx : model.vram_load_order) {
                    if (idx < dir.size() && expert_bodies_[idx].empty()) idle_order.push_back(static_cast<int>(idx));
                }
                cold_store_.start_idle_preloader(std::move(idle_order), 500);
                std::fprintf(stderr, "[inkling-cpu] CPU+SSD streaming active: %zu/%zu RAM-pinned (%.2f GiB), "
                                     "%d-slot LRU ColdStore (%.0f MiB, direct=%d, proj_ready[3]+pe128+lookahead)\n",
                             n_loaded, dir.size(), (double)loaded_bytes / 1073741824.0,
                             cold_store_.num_slots(), (double)cold_store_.pool_bytes() / 1048576.0,
                             (int)cold_store_.is_direct());
            }
        }

        // 4. Initialize slot pool (1..64)
        const int n_slots = std::max(1, std::min(kMaxParallelSlots, opts.parallel));
        slots_.resize(n_slots);
        return true;
    }

    bool alloc_slot(int slot, int max_ctx, KvDtype kv_dtype, std::string& err) override {
        if (slot < 0 || slot >= static_cast<int>(slots_.size())) {
            err = "slot index out of range";
            return false;
        }
        auto& sl = slots_[slot];
        sl.allocated = true;
        sl.max_ctx = max_ctx;
        sl.kv.init(c_.n_swa_visits, c_.n_global_visits, c_.n_kv * c_.head_dim, c_.swa_win, kv_dtype);
        sl.sconv.init(c_.n_visits, c_.n_kv * c_.head_dim, c_.hidden);
        sl.sconv_snaps.clear();
        sl.swa_undo.clear();
        sl.ckpt_valid = false;
        sl.snap_seq_len = -1;
        sl.recording_snaps = false;
        sl.dspark_k.assign(dspark_cfg_.n_layers, {});
        sl.dspark_v.assign(dspark_cfg_.n_layers, {});
        sl.dspark_frnn.clear();
        sl.dspark_len = 0;
        return true;
    }

    void free_slot(int slot) override {
        if (slot < 0 || slot >= static_cast<int>(slots_.size())) return;
        slots_[slot] = CpuSlot{};
    }

    void reset_slot(int slot) override {
        if (slot < 0 || slot >= static_cast<int>(slots_.size()) || !slots_[slot].allocated) return;
        slots_[slot].kv.reset();
        slots_[slot].sconv.reset();
        slots_[slot].recording_snaps = false;
        slots_[slot].snap_seq_len = -1;
        slots_[slot].swa_undo.clear();
        slots_[slot].dspark_len = 0;
        slots_[slot].ckpt_valid = false;
    }

    bool save_prompt_checkpoint(int slot, int seq_len) override {
        if (slot < 0 || slot >= static_cast<int>(slots_.size()) || !slots_[slot].allocated || seq_len <= 0) return false;
        auto& sl = slots_[slot];
        if (seq_len != sl.kv.seq_len) return false;
        sl.ckpt_seq_len = seq_len;
        sl.ckpt_sconv = sl.sconv;
        sl.ckpt_swa_k_pages = sl.kv.swa_k_pages;
        sl.ckpt_swa_v_pages = sl.kv.swa_v_pages;
        sl.ckpt_swa_k_scales = sl.kv.swa_k_scales;
        sl.ckpt_swa_v_scales = sl.kv.swa_v_scales;
        sl.ckpt_dspark_len = sl.dspark_len;
        sl.ckpt_valid = true;
        return true;
    }

    bool restore_prompt_checkpoint(int slot, int seq_len) override {
        if (slot < 0 || slot >= static_cast<int>(slots_.size()) || !slots_[slot].allocated) return false;
        auto& sl = slots_[slot];
        if (!sl.ckpt_valid || sl.ckpt_seq_len != seq_len) return false;
        sl.sconv = sl.ckpt_sconv;
        sl.kv.swa_k_pages = sl.ckpt_swa_k_pages;
        sl.kv.swa_v_pages = sl.ckpt_swa_v_pages;
        sl.kv.swa_k_scales = sl.ckpt_swa_k_scales;
        sl.kv.swa_v_scales = sl.ckpt_swa_v_scales;
        sl.kv.seq_len = seq_len;
        sl.dspark_len = std::min(sl.ckpt_dspark_len, seq_len);
        sl.recording_snaps = false;
        sl.snap_seq_len = -1;
        sl.swa_undo.clear();
        return true;
    }

    void snapshot_slot(int slot) override {
        if (slot < 0 || slot >= static_cast<int>(slots_.size()) || !slots_[slot].allocated) return;
        auto& sl = slots_[slot];
        if(sl.recording_snaps && sl.snap_seq_len==sl.kv.seq_len)return;
        if (sl.sconv_snaps.empty()) sl.sconv_snaps.emplace_back();
        sl.sconv_snaps[0] = sl.sconv;
        sl.swa_undo.clear();
        sl.snap_seq_len = sl.kv.seq_len;
        sl.recording_snaps = true;
    }

    void rollback_slot(int slot, int keep_len) override {
        if (slot < 0 || slot >= static_cast<int>(slots_.size()) || !slots_[slot].allocated) return;
        auto& sl = slots_[slot];
        if (keep_len < 0 || keep_len > sl.kv.seq_len) return;
        if (sl.snap_seq_len >= 0 && keep_len >= sl.snap_seq_len) {
            // A rejected speculative write may have overwritten a still-live
            // SWA ring row. Restore packed bytes/scales, newest writes first.
            for (size_t j = sl.swa_undo.size(); j > size_t(keep_len - sl.snap_seq_len); --j)
                sl.swa_undo[j-1].restore(sl.kv, sl.snap_seq_len + int(j-1));
        }
        // The checkpoint owns SWA/ShortConv, not a private copy of all
        // global KV rows. Divergence before its prefix invalidates it.
        if (sl.ckpt_valid && keep_len < sl.ckpt_seq_len) sl.ckpt_valid = false;
        sl.kv.seq_len = keep_len;
        sl.dspark_len = std::min(sl.dspark_len, keep_len);
        if (sl.snap_seq_len >= 0 && keep_len >= sl.snap_seq_len) {
            const int step = keep_len - sl.snap_seq_len;
            if (step >= 0 && step < static_cast<int>(sl.sconv_snaps.size())) {
                sl.sconv = sl.sconv_snaps[step];
            }
        }
        sl.recording_snaps = false;
        sl.snap_seq_len = -1;
        sl.swa_undo.clear();
    }

    bool forward_batch(const StepBatch& batch, float* logits_out, TapCapture* taps_out, std::string& err) override {
        const int B = batch.n_tokens;
        if (B == 0) return true;
        if (B < 0 || size_t(B) > batch.slot_ids.size() || size_t(B) > batch.pos.size() ||
            size_t(B) > batch.img_embed_idx.size() || size_t(B) > batch.token_ids.size() ||
            size_t(B) > batch.want_logits.size()) {
            err = "incomplete CPU step batch"; return false;
        }
        const int D = c_.hidden;
        const int kv_dim = c_.n_kv * c_.head_dim;
        const int q_dim = c_.n_head * c_.head_dim;

        // Validate physical indices before writing any slot. Text ids address the
        // actual loaded embedding, not a model name or a guessed vocabulary.
        const auto& emb_pk = packed_trunk_.at("model.llm.embed.weight");
        int next_pos[kMaxParallelSlots];
        std::fill_n(next_pos,slots_.size(),-1);
        for (int b = 0; b < B; ++b) {
            int s = batch.slot_ids[b];
            if (s < 0 || s >= static_cast<int>(slots_.size()) || !slots_[s].allocated) {
                err = "unallocated slot " + std::to_string(s);
                return false;
            }
            const auto& sl = slots_[s];
            // ShortConv and attention read the existing contiguous sequence.
            // Holes cannot be reconstructed from zero/unallocated KV pages.
            if (next_pos[s]<0) next_pos[s]=sl.kv.seq_len;
            if (batch.pos[b] != next_pos[s] || batch.pos[b] >= sl.max_ctx ||
                (batch.img_embed_idx[b] >= 0 ? !batch.img_embeds :
                 (batch.token_ids[b] < 0 || batch.token_ids[b] >= emb_pk.info.rows()))) {
                err = "CPU step position or embedding row is out of range"; return false;
            }
            ++next_pos[s];
        }
        // Only the actual number of outstanding proposals needs ShortConv
        // history storage. No implicit eight-step rollback limit.
        for (int b = 0; b < B; ++b) {
            auto& sl=slots_[batch.slot_ids[b]];
            if (!sl.recording_snaps || batch.pos[b] < sl.snap_seq_len) continue;
            const size_t st=size_t(batch.pos[b]-sl.snap_seq_len)+1;
            while (sl.sconv_snaps.size()<=st)
                sl.sconv_snaps.emplace_back().init(c_.n_visits,kv_dim,D);
        }
        // Stage 0 capture is single-sequence: the capture format has no slot
        // id, so only a batch whose tokens all belong to one slot is recorded.
        bool capture_batch = (kvq_dump_ != nullptr) && B > 0;
        for (int b = 1; b < B && capture_batch; ++b) {
            if (batch.slot_ids[b] != batch.slot_ids[0]) capture_batch = false;
        }

        // 1. Embeddings (image tokens bypass embed_norm!)
        ++step_gen_;
        if (cold_store_.is_open()) cold_store_.notify_active();
        struct IdleGuard { InkColdStore& cs; ~IdleGuard() { if (cs.is_open()) cs.notify_idle(); } } idle_guard{cold_store_};
        std::vector<float> cur(static_cast<size_t>(B) * D);
        const float* emb_nw = trunk_f32_.at("model.llm.embed_norm.weight").data();
        for (int b = 0; b < B; ++b) {
            if (batch.img_embed_idx[b] >= 0 && batch.img_embeds != nullptr) {
                std::memcpy(cur.data() + static_cast<size_t>(b) * D,
                            batch.img_embeds + static_cast<size_t>(batch.img_embed_idx[b]) * D,
                            D * sizeof(float));
            } else {
                auto* row = cur.data() + static_cast<size_t>(b) * D;
                decode_packed_row(emb_pk, batch.token_ids[b], row);
                rms_norm_f32(row, emb_nw, row, D, c_.rms_eps);
            }
        }

        // Per-token log-position scaling tau
        std::vector<float> tau(B);
        for (int b = 0; b < B; ++b) tau[b] = log_pos_tau(batch.pos[b], c_.log_scale_floor, c_.log_scale_alpha);

        // Attention-Residual block bank (shared depth schedule across all B tokens!)
        // A depth block is consumed only through its RMS-normalized rows.
        // Normalize once when ownership becomes immutable, never per query/visit.
        auto freeze=[&](std::vector<float>& state){
            for(int b=0;b<B;++b){
                float* row=state.data()+size_t(b)*D;
                rms_norm_f32(row,nullptr,row,D,kInklingRmsEps);
            }
        };
        std::vector<std::vector<float>> blocks;
        std::vector<float> prelude;

        std::vector<std::vector<float>> bank;
        std::vector<float> bank_out;

        // DSpark tap buffers [4][B * D] for target_visits [5, 23, 41, 48]
        const bool need_taps = (taps_out != nullptr) || (has_dspark_ && batch.capture_taps);
        std::vector<float> taps[4];
        if (need_taps) {
            for (int k = 0; k < 4; ++k) taps[k].resize(static_cast<size_t>(B) * D);
        }
        auto maybe_tap = [&](int visit_id, const std::vector<float>& vec) {
            if (!need_taps) return;
            for (int k = 0; k < 4 && k < static_cast<int>(dspark_cfg_.target_visits.size()); ++k) {
                if (dspark_cfg_.target_visits[k] == visit_id) {
                    std::memcpy(taps[k].data(), vec.data(), static_cast<size_t>(B) * D * sizeof(float));
                }
            }
        };

        const int last_pos=*std::max_element(batch.pos.begin(),batch.pos.begin()+B);
        // 2. Run all 48 virtual visits (L0..5 x1, L6..17 x3 passes, L18..23 x1)
        int visit = 0;
        auto run_visit = [&](int ip, int /*pass_idx*/, const std::vector<float>* msgs) -> bool {
            maybe_tap(visit, cur);
            const std::string p = "model.llm.layers." + std::to_string(ip);
            const bool is_swa = c_.is_swa[ip] != 0;
            const int kv_slot = c_.visit_kv_slot[visit];

            const bool shared_input = is_swa && !msgs;
            const size_t rows = size_t(B) * D;
            std::vector<float> in0(rows), k_input(shared_input ? 0 : rows), v_input(shared_input ? 0 : rows);
            auto& in1 = shared_input ? in0 : k_input;
            auto& in2 = shared_input ? in0 : v_input;

            // k1: Attention Residuals depth mix + optional Rank-64 loop controller + input RMSNorm
            if (ip > 0) {
                const auto& q_res = trunk_f32_.at("model.llm.attn_res.attn_queries." + std::to_string(ip - 1));
                const int nq = is_swa ? 1 : 3;
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) if (B > 1)
#endif
                for (int b = 0; b < B; ++b) {

                    auto* first = in0.data() + size_t(b) * D;
                    if (is_swa) {
                        attn_res_bank_f32(blocks,size_t(b)*D,cur.data()+size_t(b)*D,false,q_res.data(),1,D,first);
                        if (!shared_input) {
                            std::copy_n(first,D,in1.data()+size_t(b)*D);
                            std::copy_n(first,D,in2.data()+size_t(b)*D);
                        }
                    } else {
                        float* dests[]={first, in1.data()+size_t(b)*D,in2.data()+size_t(b)*D};
                        attn_res_bank_f32(blocks,size_t(b)*D,cur.data()+size_t(b)*D,false,
                                         q_res.data(),nq,D,nullptr,dests);
                    }
                }
            } else {
                in0 = cur; if (!shared_input) { in1 = cur; in2 = cur; }
            }

            if (msgs != nullptr) {
                const char* cnames[3] = {"attn", "k", "v"};
                std::vector<float>* ins[3] = {&in0, &in1, &in2};
                for (int j = 0; j < 3; ++j) {
                    const std::string cp = p + ".controllers." + cnames[j];
                    const float* wd = trunk_f32_.at(cp + ".down_weight").data();
                    const float* wg = trunk_f32_.at(cp + ".gain_weight").data();
                    const float* wf = trunk_f32_.at(cp + ".forget_weight").data();
#ifdef _OPENMP
                    #pragma omp parallel for schedule(static) if (B > 1)
#endif
                    for (int b = 0; b < B; ++b) {
                        float* row=ins[j]->data()+static_cast<size_t>(b)*D;
                        loop_control_f32(row,
                                         msgs->data() + (static_cast<size_t>(b) * 4 + j) * D,
                                         wd, wg, wf, D, c_.gate_rank, row);
                    }
                }
            }

            if (is_swa) {
                const float* an = trunk_f32_.at(p + ".attn_norm.weight").data();
                for (int b = 0; b < B; ++b) {
                    rms_norm_f32(in0.data() + static_cast<size_t>(b) * D, an, in0.data() + static_cast<size_t>(b) * D, D, c_.rms_eps);
                    if (msgs != nullptr) {
                        rms_norm_f32(in1.data() + static_cast<size_t>(b) * D, an, in1.data() + static_cast<size_t>(b) * D, D, c_.rms_eps);
                        rms_norm_f32(in2.data() + static_cast<size_t>(b) * D, an, in2.data() + static_cast<size_t>(b) * D, D, c_.rms_eps);
                    }
                }
            } else {
                const float* qn = trunk_f32_.at(p + ".q_input_norm.weight").data();
                const float* kn = trunk_f32_.at(p + ".k_input_norm.weight").data();
                const float* vn = trunk_f32_.at(p + ".v_input_norm.weight").data();
                for (int b = 0; b < B; ++b) {
                    rms_norm_f32(in0.data() + static_cast<size_t>(b) * D, qn, in0.data() + static_cast<size_t>(b) * D, D, c_.rms_eps);
                    rms_norm_f32(in1.data() + static_cast<size_t>(b) * D, kn, in1.data() + static_cast<size_t>(b) * D, D, c_.rms_eps);
                    rms_norm_f32(in2.data() + static_cast<size_t>(b) * D, vn, in2.data() + static_cast<size_t>(b) * D, D, c_.rms_eps);
                }
            }

            // Batched Q, K, V, R, Sink, Gate projections across all B active tokens!
            std::vector<float> q(B * q_dim), k_raw(B * kv_dim), v_raw(B * kv_dim), r_raw(B * c_.n_head * c_.d_rel);
            std::vector<float> sinks(B * c_.n_head), gate_a(B * q_dim);
            matmul_f32(in0.data(), trunk_f32_.at(p + ".attn.wq_du.weight").data(), q.data(), B, q_dim, D);
            matmul_f32(in1.data(), trunk_f32_.at(p + ".attn.wk_dv.weight").data(), k_raw.data(), B, kv_dim, D);
            matmul_f32(in2.data(), trunk_f32_.at(p + ".attn.wv_dv.weight").data(), v_raw.data(), B, kv_dim, D);
            matmul_f32(in0.data(), trunk_f32_.at(p + ".attn.wr_du.weight").data(), r_raw.data(), B, c_.n_head * c_.d_rel, D);
            matmul_f32(in0.data(), trunk_f32_.at(p + ".attn.attn_sink_proj.weight").data(), sinks.data(), B, c_.n_head, D);
            matmul_f32(in0.data(), trunk_f32_.at(p + ".attn.gate_attn.weight").data(), gate_a.data(), B, q_dim, D);

            std::vector<float> k_dyn, v_dyn;
            if (!is_swa) {
                k_dyn.resize(B * c_.n_kv * 4);
                v_dyn.resize(B * c_.n_kv * 4);
                matmul_f32(in1.data(), trunk_f32_.at(p + ".attn.k_sconv.weight_proj").data(), k_dyn.data(), B, c_.n_kv * 4, D);
                matmul_f32(in2.data(), trunk_f32_.at(p + ".attn.v_sconv.weight_proj").data(), v_dyn.data(), B, c_.n_kv * 4, D);
            }

            // k2 + k3: Per-token causal ShortConv (K/V) + L2 clip + V RMSNorm + tau + KV store + RelPos Sink GQA!
            // Note: tokens belonging to the SAME slot in batch MUST be processed in ascending position order for causal ShortConv & KV visibility.
            const float* k_sw = static_sconv_.at(p + ".k_sconv").data();
            const float* v_sw = static_sconv_.at(p + ".v_sconv").data();
            const auto& q_clip_vec = trunk_f32_.at(p + ".attn.q_l2_clip.scale");
            const auto& r_clip_vec = trunk_f32_.at(p + ".attn.rel_l2_clip.scale");
            const float* q_clip_sc = q_clip_vec.data();
            const float* r_clip_sc = r_clip_vec.data();
            const bool q_clip_per_head = q_clip_vec.size() >= static_cast<size_t>(c_.n_head * c_.head_dim);
            const bool r_clip_per_head = r_clip_vec.size() >= static_cast<size_t>(c_.n_head * c_.d_rel);
            const float* rel_proj = trunk_f32_.at(p + ".attn.rel_logits_proj.proj").data();  // [16, 1024]

            if (capture_batch && !is_swa) {
                kvq_dump_->begin_visit(visit, ip, trunk_f32_.at(p + ".attn.wo_ud.weight").data(),
                                       D, q_dim, c_.d_rel, c_.rel_extent, rel_proj);
            }

            std::vector<float> attn_out(B * q_dim, 0.0f);
            std::vector<float> k_mem(kv_dim), v_mem(kv_dim);
            // Only visible distances need a bias. Old rows beyond rel_extent
            // use literal +0; no sentinel column or full-extent workspace.
            const int rel_width=std::min({c_.rel_extent, last_pos+1, is_swa?c_.swa_win:last_pos+1});
            std::vector<float> rel_tab(size_t(c_.n_head)*rel_width);
            std::vector<float> h_max(c_.n_head), h_sum(c_.n_head);
            const int n_rep = c_.n_head / c_.n_kv;
            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(c_.head_dim));
            constexpr float kLog2E = strata::gfx1101::ext_wave5::kRcpLn2;

            for (int b = 0; b < B; ++b) {
                auto& sl = slots_[batch.slot_ids[b]];
                const int pos_b = batch.pos[b];

                float* k_conv=k_raw.data()+size_t(b)*kv_dim;
                float* v_conv=v_raw.data()+size_t(b)*kv_dim;
                // ShortConv on K & V
                uint16_t* kh_ptr = sl.sconv.k_hist.data() + static_cast<size_t>(visit) * 3 * kv_dim;
                uint16_t* vh_ptr = sl.sconv.v_hist.data() + static_cast<size_t>(visit) * 3 * kv_dim;
                shortconv_bf16(k_raw.data() + static_cast<size_t>(b) * kv_dim, k_sw,
                                    is_swa ? nullptr : (k_dyn.data() + static_cast<size_t>(b) * c_.n_kv * 4),
                                    kv_dim, c_.n_kv, kh_ptr, k_conv);
                if (sl.recording_snaps) {
                    const int st = pos_b - sl.snap_seq_len + 1;
                    if (st >= 1 && st < static_cast<int>(sl.sconv_snaps.size())) {
                        std::memcpy(sl.sconv_snaps[st].k_hist.data() + static_cast<size_t>(visit) * 3 * kv_dim,
                                    kh_ptr, static_cast<size_t>(3 * kv_dim) * sizeof(uint16_t));
                    }
                }

                shortconv_bf16(v_raw.data() + static_cast<size_t>(b) * kv_dim, v_sw,
                                    is_swa ? nullptr : (v_dyn.data() + static_cast<size_t>(b) * c_.n_kv * 4),
                                    kv_dim, c_.n_kv, vh_ptr, v_conv);
                if (sl.recording_snaps) {
                    const int st = pos_b - sl.snap_seq_len + 1;
                    if (st >= 1 && st < static_cast<int>(sl.sconv_snaps.size())) {
                        std::memcpy(sl.sconv_snaps[st].v_hist.data() + static_cast<size_t>(visit) * 3 * kv_dim,
                                    vh_ptr, static_cast<size_t>(3 * kv_dim) * sizeof(uint16_t));
                    }
                }

                // L2 clip Q/K/R, V RMSNorm, tau scaling on global layers
                float* qb = q.data() + static_cast<size_t>(b) * q_dim;
                float* rb = r_raw.data() + static_cast<size_t>(b) * c_.n_head * c_.d_rel;
                for (int h = 0; h < c_.n_head; ++h) {
                    const float* qsc = q_clip_per_head ? (q_clip_sc + h * c_.head_dim) : q_clip_sc;
                    const float* rsc = r_clip_per_head ? (r_clip_sc + h * c_.d_rel) : r_clip_sc;
                    l2_clip_f32(qb + h * c_.head_dim, qsc, qb + h * c_.head_dim, c_.head_dim, c_.qk_l2_clip);
                    l2_clip_f32(rb + h * c_.d_rel, rsc, rb + h * c_.d_rel, c_.d_rel, c_.rel_l2_clip);
                    if (!is_swa) {
                        for (int j = 0; j < c_.head_dim; ++j) qb[h * c_.head_dim + j] *= tau[b];
                        for (int j = 0; j < c_.d_rel; ++j) rb[h * c_.d_rel + j] *= tau[b];
                    }
                }
                for (int kh = 0; kh < c_.n_kv; ++kh) {
                    l2_clip_f32(k_conv + kh * c_.head_dim, nullptr, k_conv + kh * c_.head_dim, c_.head_dim, c_.qk_l2_clip);
                    rms_norm_f32(v_conv + kh * c_.head_dim, nullptr, v_conv + kh * c_.head_dim, c_.head_dim, c_.rms_eps);
                }

                // Store into paged SWA / Global KV
                if (is_swa) {
                    if (sl.recording_snaps && pos_b >= sl.kv.swa_win && pos_b >= sl.snap_seq_len) {
                        const size_t i = size_t(pos_b-sl.snap_seq_len);
                        if(sl.swa_undo.size()<=i) sl.swa_undo.resize(i+1);
                        sl.swa_undo[i].copy(sl.kv,pos_b,kv_slot,true);
                    }
                    sl.kv.store_swa(kv_slot, pos_b, k_conv, v_conv);
                }
                else        sl.kv.store_global(kv_slot, pos_b, k_conv, v_conv);

                if (capture_batch && !is_swa) {
                    // Raw engine rows, exactly as stored above (FP8/FP16/K8V8/
                    // K8V4); the offline tool dequantises them.  The capture
                    // writes 8-bit engine KV as-is, with its per-token scales.
                    auto& kvp = sl.kv;
                    const int pg = pos_b / kKvPageTokens;
                    const int off = pos_b % kKvPageTokens;
                    if (pg >= 0 && pg < static_cast<int>(kvp.glob_k_pages[kv_slot].size()) &&
                        pg < static_cast<int>(kvp.glob_v_pages[kv_slot].size())) {
                        const size_t kb = kvp.k_row_bytes();
                        const size_t vb = kvp.v_row_bytes();
                        const size_t nks = kvp.k_scales_per_tok();
                        const size_t nvs = kvp.v_scales_per_tok();
                        const uint8_t* kraw = kvp.glob_k_pages[kv_slot][pg].data() + static_cast<size_t>(off) * kb;
                        const uint8_t* vraw = kvp.glob_v_pages[kv_slot][pg].data() + static_cast<size_t>(off) * vb;
                        const float* ksc = (nks && !kvp.glob_k_scales[kv_slot][pg].empty())
                            ? kvp.glob_k_scales[kv_slot][pg].data() + static_cast<size_t>(off) * nks : nullptr;
                        const float* vsc = (nvs && !kvp.glob_v_scales[kv_slot][pg].empty())
                            ? kvp.glob_v_scales[kv_slot][pg].data() + static_cast<size_t>(off) * nvs : nullptr;
                        kvq_dump_->on_token(visit, pos_b, static_cast<uint8_t>(kvp.dtype), kv_dim,
                                            kraw, vraw, static_cast<uint32_t>(kb), static_cast<uint32_t>(vb),
                                            ksc, static_cast<uint32_t>(nks), vsc, static_cast<uint32_t>(nvs),
                                            qb, rb, sinks.data() + static_cast<size_t>(b) * c_.n_head,
                                            gate_a.data() + static_cast<size_t>(b) * q_dim,
                                            c_.n_head, c_.n_kv, c_.head_dim, c_.d_rel);
                    }
                }

                // Compute relative-position bias table[h, d] for d in 0..min(pos_b, rel_extent)
                const int k_start = is_swa ? std::max(0, pos_b - c_.swa_win + 1) : 0;
                const int max_d = std::min(pos_b-k_start, c_.rel_extent - 1);
                for (int h = 0; h < c_.n_head; ++h) {
                    const float* rh = rb + h * c_.d_rel;
                    float* th = rel_tab.data() + size_t(h)*rel_width;
                    std::fill_n(th,max_d+1,0.0f);
                    for(int rc=0;rc<c_.d_rel;++rc) {
                        const float* pr=rel_proj+size_t(rc)*c_.rel_extent;
                        for(int d=0;d<=max_d;++d) th[d]+=rh[rc]*pr[d];
                    }
                }

                // GQA attention with online softmax + per-query sink!
                for (int h = 0; h < c_.n_head; ++h) {
                    // Initialize softmax accumulator with the sink score!
                    h_max[h] = sinks[b * c_.n_head + h];
                    h_sum[h] = 1.0f;
                }
                float* ao = attn_out.data() + static_cast<size_t>(b) * q_dim;
                sl.kv.visit_rows(is_swa,kv_slot,k_start,pos_b+1,k_mem.data(),v_mem.data(),[&](int kp){
                    const int dist = std::min(pos_b - kp, c_.rel_extent);
                    for (int h = 0; h < c_.n_head; ++h) {
                        const int kvh = h / n_rep;
                        const float* qh = qb + h * c_.head_dim;
                        const float* kh = k_mem.data() + kvh * c_.head_dim;
                        const float* vh = v_mem.data() + kvh * c_.head_dim;
                        const float sc = dot_f32_fast(qh, kh, c_.head_dim) * attn_scale +
                                         (dist<c_.rel_extent ? rel_tab[size_t(h)*rel_width+dist] : 0.0f);
                        float* oh = ao + h * c_.head_dim;
                        if (sc > h_max[h]) {
                            const float exp_old = std::exp2((h_max[h] - sc) * kLog2E);
                            h_sum[h] = h_sum[h] * exp_old + 1.0f;
                            for (int j = 0; j < c_.head_dim; ++j) oh[j] = oh[j] * exp_old + vh[j];
                            h_max[h] = sc;
                        } else {
                            const float w = std::exp2((sc - h_max[h]) * kLog2E);
                            h_sum[h] += w;
                            for (int j = 0; j < c_.head_dim; ++j) oh[j] += w * vh[j];
                        }
                    }
                });
                for (int h = 0; h < c_.n_head; ++h) {
                    const float inv = 1.0f / h_sum[h];
                    float* oh = ao + h * c_.head_dim;
                    const float* gh = gate_a.data() + (static_cast<size_t>(b) * q_dim + h * c_.head_dim);
                    for (int j = 0; j < c_.head_dim; ++j) {
                        const float sig = 1.0f / (1.0f + std::exp(-gh[j]));
                        oh[j] = (oh[j] * inv) * sig;
                    }
                }
            }

            // O-proj + post-attention ShortConv
            std::vector<float> o_proj(B * D);
            matmul_f32(attn_out.data(), trunk_f32_.at(p + ".attn.wo_ud.weight").data(), o_proj.data(), B, D, q_dim);
            const float* attn_sw = static_sconv_.at(p + ".attn_sconv").data();
            const bool boundary=ip % c_.block_size == 0;
            for (int b = 0; b < B; ++b) {
                auto& sl = slots_[batch.slot_ids[b]];
                uint16_t* ah_ptr = sl.sconv.attn_hist.data() + static_cast<size_t>(visit) * 3 * D;
                shortconv_bf16(o_proj.data() + static_cast<size_t>(b) * D, attn_sw, nullptr, D, 0, ah_ptr,
                                    (boundary ? o_proj : cur).data() + static_cast<size_t>(b) * D, !boundary);
                if (sl.recording_snaps) {
                    const int st = batch.pos[b] - sl.snap_seq_len + 1;
                    if (st >= 1 && st < static_cast<int>(sl.sconv_snaps.size())) {
                        std::memcpy(sl.sconv_snaps[st].attn_hist.data() + static_cast<size_t>(visit) * 3 * D,
                                    ah_ptr, static_cast<size_t>(3 * D) * sizeof(uint16_t));
                    }
                }
            }

            // Attention-Residual block boundary rule
            if (boundary) {
                freeze(cur);
                blocks.push_back(std::move(cur));
                cur = std::move(o_proj);
            }

            // MoE sublayer: AttnRes mix + optional FFN loop controller + mlp_norm

            const auto& mlp_q = trunk_f32_.at("model.llm.attn_res.mlp_queries." + std::to_string(ip));
            std::vector<float> mlp_in(B * D);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if (B > 1)
#endif
            for (int b = 0; b < B; ++b) {

                attn_res_bank_f32(blocks,size_t(b)*D,cur.data()+size_t(b)*D,false, mlp_q.data(), 1, D,
                                 mlp_in.data() + static_cast<size_t>(b) * D);
            }
            if (msgs != nullptr) {
                const std::string cp = p + ".controllers.mlp";
                const float* wd = trunk_f32_.at(cp + ".down_weight").data();
                const float* wg = trunk_f32_.at(cp + ".gain_weight").data();
                const float* wf = trunk_f32_.at(cp + ".forget_weight").data();
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) if (B > 1)
#endif
                for (int b = 0; b < B; ++b) {
                    float* row=mlp_in.data()+static_cast<size_t>(b)*D;
                    loop_control_f32(row,
                                     msgs->data() + (static_cast<size_t>(b) * 4 + 3) * D,
                                     wd, wg, wf, D, c_.gate_rank, row);
                }
            }
            const float* mn = trunk_f32_.at(p + ".mlp_norm.weight").data();
            for (int b = 0; b < B; ++b) {
                rms_norm_f32(mlp_in.data() + static_cast<size_t>(b) * D, mn, mlp_in.data() + static_cast<size_t>(b) * D, D, c_.rms_eps);
            }

            // Top-8 / 128 Sigmoid Router with F32 bias + COALESCED BATCHED MoE DISPATCH across all B tokens!
            std::vector<float> r_logits(B * c_.n_experts);
            matmul_f32(mlp_in.data(), trunk_f32_.at(p + ".mlp.gate.weight").data(), r_logits.data(), B, c_.n_experts, D);
            const float* r_bias = trunk_f32_.at(p + ".mlp.gate.bias").data();

            // Group (token_idx, weight) by expert_id so every expert body is read ONCE across all B=1..64 slots!
            std::vector<std::vector<std::pair<int, float>>> exp_tokens(c_.n_experts);
            std::vector<std::pair<float, int>> sc(c_.n_experts);
            for (int b = 0; b < B; ++b) {
                float* probs = r_logits.data() + static_cast<size_t>(b) * c_.n_experts;
                for (int e = 0; e < c_.n_experts; ++e) {
                    float pr = 1.0f / (1.0f + std::exp2(-probs[e] * kLog2E));
                    probs[e] = pr;
                    sc[e] = {pr + r_bias[e], e};
                }
                std::partial_sort(sc.begin(), sc.begin() + c_.top_k, sc.end(),
                                  [](const auto& a, const auto& c) { return a.first > c.first || (a.first == c.first && a.second < c.second); });
                float wsum = 0.0f;
                for (int k = 0; k < c_.top_k; ++k) wsum += probs[sc[k].second];
                const float inv_w = c_.route_scale / (wsum + 1e-20f);
                for (int k = 0; k < c_.top_k; ++k) {
                    int eid = sc[k].second;
                    exp_tokens[eid].push_back({b, probs[eid] * inv_w});
                }
            }

            // Collect active experts, apply pe128 Order-A wave ordering on prefill, issue 2-priority NVMe demand reads
            // up front, and overlap gate+up+SITU compute with down NVMe reads via proj_ready[3]!
            std::vector<int> active_exps;
            for (int e = 0; e < c_.n_experts; ++e) if (!exp_tokens[e].empty()) active_exps.push_back(e);

            if (cold_store_.is_open()) {
                cold_store_.drop_stale(visit, step_gen_);
                if (B > 1 && active_exps.size() > 1) {
                    std::vector<int32_t> tok_ids(static_cast<size_t>(B) * c_.top_k, -1);
                    std::vector<int> fill_k(B, 0);
                    for (int e : active_exps) {
                        for (const auto& tw : exp_tokens[e]) {
                            int b = tw.first;
                            if (fill_k[b] < c_.top_k) tok_ids[static_cast<size_t>(b) * c_.top_k + fill_k[b]++] = e;
                        }
                    }
                    const auto w_pe = strata::core::compute_pe128_scores(tok_ids.data(), B, c_.top_k, c_.n_experts);
                    std::vector<uint8_t> is_res(c_.n_experts, 0);
                    for (int e : active_exps) {
                        const int di = model_->dir_index_of[ip * c_.n_experts + e];
                        if (di >= 0 && !expert_bodies_[di].empty()) is_res[e] = 1;
                    }
                    std::vector<int32_t> act32(active_exps.begin(), active_exps.end());
                    const auto wplan = strata::core::plan_moe_waves(act32, is_res, w_pe, std::max(16, cold_store_.num_slots()));
                    active_exps.clear();
                    for (int32_t e : wplan.wave0_residents) active_exps.push_back(e);
                    for (const auto& wv : wplan.cold_waves) {
                        for (int32_t e : wv) active_exps.push_back(e);
                    }
                }
            }

            // 2-visit Router Lookahead (v+1, v+2): enqueue late-binding 512 KiB chunked prefetches for future visits!
            if (cold_store_.is_open() && B == 1) {
                auto next_phys_layer = [&](int v_idx) -> int {
                    if (v_idx < c_.core_start) return v_idx;
                    const int core_len = c_.core_end - c_.core_start;
                    const int rel = v_idx - c_.core_start;
                    if (rel < core_len * c_.num_passes) return c_.core_start + (rel % core_len);
                    const int post = rel - core_len * c_.num_passes;
                    const int pl = c_.core_end + post;
                    return (pl < c_.n_phys) ? pl : -1;
                };
                for (int ahead = 1; ahead <= 2; ++ahead) {
                    const int nv = visit + ahead;
                    const int nlp = next_phys_layer(nv);
                    if (nlp < 0) break;
                    const std::string np = "model.llm.layers." + std::to_string(nlp);
                    auto it_gw = trunk_f32_.find(np + ".mlp.gate.weight");
                    auto it_gb = trunk_f32_.find(np + ".mlp.gate.bias");
                    if (it_gw != trunk_f32_.end() && it_gb != trunk_f32_.end()) {
                        auto pred = strata::core::predict_router_topk_f32(
                            nv, ahead, cur.data(), it_gw->second.data(), it_gb->second.data(),
                            D, c_.n_experts, c_.top_k, true);
                        for (int64_t pe : pred.experts) {
                            const int di = model_->dir_index_of[nlp * c_.n_experts + static_cast<int>(pe)];
                            if (di >= 0 && expert_bodies_[di].empty()) {
                                cold_store_.prefetch_hint(di, nv, step_gen_);
                            }
                        }
                    }
                }
            }

            std::vector<float> moe_out(static_cast<size_t>(B) * D, 0.0f);
            std::vector<std::vector<float>> exp_y(active_exps.size());
            const auto& dir = model_->expert_directory();
            std::string io_err;
            bool io_ok = true;

            // Pre-issue all demand NVMe reads for cold experts in this visit (bounded by cold_store slot count)
            const size_t n_act = active_exps.size();
            const bool use_cold = cold_store_.is_open();
            const size_t wave_cap = use_cold
                ? static_cast<size_t>(std::max(1, cold_store_.num_slots() - 4))
                : n_act;
            for (size_t w0 = 0; w0 < n_act; w0 += wave_cap) {
                const size_t w1 = std::min(n_act, w0 + wave_cap);
                std::vector<const uint8_t*> wave_ptrs;
                std::vector<int> wave_slots;
                if (use_cold) {
                    wave_ptrs.assign(w1-w0,nullptr);
                    wave_slots.assign(w1-w0,-1);
                    for (size_t wi = w0; wi < w1; ++wi) {
                        const int dir_idx = model_->dir_index_of[ip * c_.n_experts + active_exps[wi]];
                        if (dir_idx >= 0 && expert_bodies_[dir_idx].empty()) {
                            wave_ptrs[wi - w0] = cold_store_.demand_begin(dir_idx, visit, step_gen_, wave_slots[wi - w0]);
                        }
                    }
                }

#ifdef _OPENMP
                #pragma omp parallel for schedule(dynamic)
#endif
                for (int wi = static_cast<int>(w0); wi < static_cast<int>(w1); ++wi) {
                    const int eid = active_exps[wi];
                    const int dir_idx = model_->dir_index_of[ip * c_.n_experts + eid];
                    if (dir_idx < 0) continue;
                    const auto& ent = dir[dir_idx];
                    const auto& tok_list = exp_tokens[eid];
                    const size_t m = tok_list.size();
                    // Assignments are appended in increasing batch-row order.
                    const auto first=size_t(tok_list.front().first);
                    const float* expert_input=mlp_in.data()+first*D;
                    std::vector<float> gathered;
                    if (size_t(tok_list.back().first)-first+1 != m) {
                        gathered.resize(m*D);
                        for (size_t t=0;t<m;++t)
                            std::copy_n(mlp_in.data()+size_t(tok_list[t].first)*D,D,gathered.data()+t*D);
                        expert_input=gathered.data();
                    }
                    const uint8_t* body_ptr = nullptr;
                    std::vector<uint8_t> disk_buf;
                    const int cslot = use_cold ? wave_slots[static_cast<size_t>(wi)-w0] : -1;
                    strata::quant::sk::GgufExpertView view{};
                    bool mapped=false;
                    struct DownWaitCtx { InkColdStore* cs; int slot; bool ok; };
                    DownWaitCtx dw_ctx{&cold_store_, cslot, true};
                    auto dw_cb = +[](void* p) {
                        auto* c = static_cast<DownWaitCtx*>(p);
                        if (c->cs && c->slot >= 0) c->ok = c->cs->wait_down(c->slot);
                    };

                    if (!expert_bodies_[dir_idx].empty()) {
                        body_ptr = expert_bodies_[dir_idx].data();
                        if (!split_wire_bodies_.empty()) {
                            const auto it = split_wire_bodies_.find(dir_idx);
                            if (it != split_wire_bodies_.end()) {view=it->second; mapped=true;}
                        }
                    } else if (cslot >= 0 && wave_ptrs[static_cast<size_t>(wi) - w0] != nullptr) {
                        if (cold_store_.wait_gate_up(cslot)) {
                            body_ptr = wave_ptrs[static_cast<size_t>(wi) - w0];
                        } else {
#ifdef _OPENMP
                            #pragma omp critical
#endif
                            { io_ok = false; io_err = "cold NVMe gate+up read failed"; }
                        }
                    } else {
                        std::string view_err;
                        if(ent.gu_code_id==F_GGUF_RAW && ent.dn_code_id==F_GGUF_RAW)
                            mapped=model_->native_expert_view(dir_idx,view,view_err,true);
                        if (!mapped) {
#ifdef _OPENMP
                            #pragma omp critical
#endif
                            {
                                std::string e2;
                                if (!model_->read_expert_body(dir_idx, disk_buf, e2)) {
                                    io_ok = false;
                                    io_err = e2;
                                }
                            }
                            if (!disk_buf.empty()) body_ptr = disk_buf.data();
                        }
                    }
                    if (body_ptr || mapped) {
                        exp_y[wi].resize(m * D);
                        eval_inkling2_expert_batch(body_ptr,
                                                   static_cast<SkCode>(ent.gu_code_id),
                                                   static_cast<SkCode>(ent.dn_code_id),
                                                   ent.dn_offset, expert_input, m, D, c_.inter, exp_y[wi].data(),
                                                   cslot >= 0 ? dw_cb : nullptr, &dw_ctx, mapped ? &view : nullptr);
                        if (cslot >= 0 && !dw_ctx.ok) {
#ifdef _OPENMP
                            #pragma omp critical
#endif
                            { io_ok = false; io_err = "cold NVMe down read failed"; }
                        }
                    }
                    if (cslot >= 0) cold_store_.unpin_slot(cslot);
                }
            }
            if (!io_ok) { err = io_err; return false; }

            // Deterministic scatter-add of active expert outputs in ascending expert_id order
            // (so pe128 Order-A NVMe I/O ordering stays bitwise identical to full-RAM summation!)
            std::vector<size_t> scatter_ord;
            if (cold_store_.is_open() && B>1 && !std::is_sorted(active_exps.begin(),active_exps.end())) {
                scatter_ord.resize(active_exps.size());
                std::iota(scatter_ord.begin(),scatter_ord.end(),size_t{0});
                std::sort(scatter_ord.begin(),scatter_ord.end(),[&](size_t a,size_t b){return active_exps[a]<active_exps[b];});
            }
            for (size_t i=0;i<active_exps.size();++i) {
                const size_t ai=scatter_ord.empty()?i:scatter_ord[i];
                const auto& tok_list = exp_tokens[active_exps[ai]];
                const auto& ye = exp_y[ai];
                if (ye.empty()) continue;
                for (size_t t = 0; t < tok_list.size(); ++t) {
                    const int b = tok_list[t].first;
                    const float w = tok_list[t].second;
                    float* dst = moe_out.data() + static_cast<size_t>(b) * D;
                    const float* src = ye.data() + t * D;
                    for (int d = 0; d < D; ++d) dst[d] += src[d] * w;
                }
            }

            // Post-MLP ShortConv + residual add
            const float* mlp_sw = static_sconv_.at(p + ".mlp_sconv").data();
            for (int b = 0; b < B; ++b) {
                auto& sl = slots_[batch.slot_ids[b]];
                uint16_t* mh_ptr = sl.sconv.mlp_hist.data() + static_cast<size_t>(visit) * 3 * D;
                shortconv_bf16(moe_out.data() + static_cast<size_t>(b) * D, mlp_sw, nullptr, D, 0, mh_ptr,
                                    cur.data() + static_cast<size_t>(b) * D, true);
                if (sl.recording_snaps) {
                    const int st = batch.pos[b] - sl.snap_seq_len + 1;
                    if (st >= 1 && st < static_cast<int>(sl.sconv_snaps.size())) {
                        std::memcpy(sl.sconv_snaps[st].mlp_hist.data() + static_cast<size_t>(visit) * 3 * D,
                                    mh_ptr, static_cast<size_t>(3 * D) * sizeof(uint16_t));
                    }
                }
            }
            ++visit;
            return true;
        };

        // Prelude: physical layers 0..5
        for (int ip = 0; ip < c_.core_start; ++ip) {
            if (!run_visit(ip, 0, nullptr)) return false;
        }

        // Looped Core: physical layers 6..17 x 3 passes
        if(c_.num_passes>1) prelude = cur;
        const size_t prelude_end = blocks.size();
        for (int p_idx = 0; p_idx < c_.num_passes; ++p_idx) {
            if (p_idx > 0) {
                const size_t from=std::min(blocks.size(),prelude_end+1);
                bank.assign(std::make_move_iterator(blocks.begin()+static_cast<ptrdiff_t>(from)),
                            std::make_move_iterator(blocks.end()));
                bank_out.swap(cur);
                freeze(bank_out);
                cur = prelude;
                blocks.resize(prelude_end);
            }
            for (int ip = c_.core_start; ip < c_.core_end; ++ip) {
                std::vector<float> msgs;
                const std::vector<float>* msgs_ptr = nullptr;
                if (p_idx > 0) {
                    msgs.resize(static_cast<size_t>(B) * 4 * D);
                    const float* mq = msg_queries_[ip].data();
#ifdef _OPENMP
                    #pragma omp parallel for schedule(static) if (B > 1)
#endif
                    for (int b = 0; b < B; ++b) {

                        attn_res_bank_f32(bank,size_t(b)*D,bank_out.data()+size_t(b)*D,true,
                                         mq, 4, D, msgs.data() + static_cast<size_t>(b) * 4 * D);
                    }
                    msgs_ptr = &msgs;
                }
                if (!run_visit(ip, p_idx, msgs_ptr)) return false;
            }
        }

        // Coda: physical layers 18..23
        for (int ip = c_.core_end; ip < c_.n_phys; ++ip) {
            if (!run_visit(ip, 0, nullptr)) return false;
        }

        // 3. Output depth mix + output_norm
        const auto& out_q = trunk_f32_.at("model.llm.attn_res.output_query");
        const auto& out_nw = trunk_f32_.at("model.llm.norm.weight");
        const auto& tv=dspark_cfg_.target_visits;
        const auto te=tv.begin()+std::min<size_t>(tv.size(),4);
        const bool final_tap=need_taps && std::find(tv.begin(),te,c_.n_visits)!=te;
        std::vector<int> want_idx;
        if (logits_out) for (int b=0; b<B; ++b) if (batch.want_logits[b]) want_idx.push_back(b);
        // Unembed consumes compact wanted rows in request order. Preserve full
        // token order only when a tap actually needs the entire output.
        const int n_norm=final_tap ? B : static_cast<int>(want_idx.size());
        std::vector<float> h_norm(size_t(n_norm)*D);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (n_norm > 1)
#endif
        for (int i=0; i<n_norm; ++i) {
            const int b=final_tap ? i : want_idx[i];
            float* row = h_norm.data() + size_t(i)*D;
            attn_res_bank_f32(blocks,size_t(b)*D,cur.data()+size_t(b)*D,false,out_q.data(),1,D,row);
            rms_norm_f32(row,out_nw.data(),row,D,c_.rms_eps);
        }
        maybe_tap(c_.n_visits, h_norm);

        // Update slot seq_len and DSpark context cache
        for (int b = 0; b < B; ++b) {
            auto& sl = slots_[batch.slot_ids[b]];
            sl.kv.seq_len = std::max(sl.kv.seq_len, batch.pos[b] + 1);
            if (has_dspark_ && batch.capture_taps && sl.dspark_len==batch.pos[b]) {
                update_dspark_ctx_for_token(sl, batch.pos[b], taps, b);
            }
        }
        for (int b = 0; b < B; ++b) slots_[batch.slot_ids[b]].recording_snaps = false;
        if (taps_out) {
            for (int k = 0; k < 4; ++k) taps_out->taps[k] = std::move(taps[k]);
        }

        // 4. Unembed + logit softcap(30.0) + slice[:vocab_unpadded] ONLY for tokens with want_logits[b] == 1
        if (logits_out != nullptr) {
            const auto& unemb_pk = packed_trunk_.at("model.llm.unembed.weight");
            const int V = c_.vocab_unpadded;
            const float cap = c_.logit_softcap;
            const float inv_cap = 1.0f / cap;
            const int n_want = static_cast<int>(want_idx.size());
            if (n_want > 0) {
#ifdef _OPENMP
                #pragma omp parallel
#endif
                {
                    std::vector<float> wrow(unemb_pk.f32.empty()?size_t(D):0);
#ifdef _OPENMP
                    #pragma omp for schedule(static)
#endif
                    for (int v = 0; v < V; ++v) {
                        const float* weight=read_vocab_row(unemb_pk,v,wrow.data());
                        for (int wi = 0; wi < n_want; ++wi) {
                            const float* hb = h_norm.data() + size_t(final_tap ? want_idx[wi] : wi) * D;
                            const float z = dot_f32_fast(hb, weight, D);
                            logits_out[static_cast<size_t>(wi) * V + v] = cap * std::tanh(z * inv_cap);
                        }
                    }
                }
            }
        }
        return true;
    }

    // Full exact 3-Layer Block-8 Recurrent Markov DSpark drafter!
    int dspark_draft(int slot, int32_t anchor_tok, int anchor_pos, int max_draft, int32_t* out_ids, std::string& err) override {
        if (!has_dspark_ || max_draft <= 0) return 0;
        if (slot < 0 || slot >= static_cast<int>(slots_.size()) || !slots_[slot].allocated) {
            err = "dspark: invalid slot";
            return 0;
        }
        auto& sl = slots_[slot];
        if (anchor_pos < 1 || sl.dspark_len < anchor_pos || !out_ids || anchor_tok < 0 ||
            anchor_tok >= packed_trunk_.at("model.llm.embed.weight").info.rows() || dspark_cfg_.markov_rank<=0 ||
            size_t(anchor_tok)>=dspark_f32_.at("markov_head.markov_w1.weight").size()/dspark_cfg_.markov_rank) return 0;

        const int B = dspark_cfg_.block_size;  // 8
        const int n_draft = std::min(max_draft, B - 1);
        if(n_draft<=0)return 0;
        const int D = dspark_cfg_.hidden;
        const int H = dspark_cfg_.n_head;
        const int KV = dspark_cfg_.n_kv;
        const int hd = dspark_cfg_.head_dim;
        const int kv_dim = KV * hd;
        const int q_dim = H * hd;
        const int inter = dspark_cfg_.inter;
        const int rank = dspark_cfg_.markov_rank;
        const auto phases=half_rope_phases(B,hd,anchor_pos,rope_freq_);

        // Build draft block [B, D]: slot 0 = rms(embed(anchor_tok)), slots 1..B-1 = mask_embed
        std::vector<float> cur(B * D);
        decode_packed_row(packed_trunk_.at("model.llm.embed.weight"), anchor_tok, cur.data());
        rms_norm_f32(cur.data(), trunk_f32_.at("model.llm.embed_norm.weight").data(), cur.data(), D, c_.rms_eps);
        const float* mask_e = dspark_f32_.at("mask_embed").data();
        for (int i = 1; i < B; ++i) std::memcpy(cur.data() + i * D, mask_e, D * sizeof(float));

        const int n_rep = H / KV;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

        // 3 non-causal block-attention layers (attending to ctx < anchor_pos + its own B draft tokens)
        for (int il = 0; il < dspark_cfg_.n_layers; ++il) {
            const std::string p = "layers." + std::to_string(il);
            // Every draft row remains visible as K/V. Only the final
            // layer can prune queries and their downstream residual/MLP.
            const bool last=il+1==dspark_cfg_.n_layers;
            const int first=last ? 1 : 0, nq=last ? n_draft : B;
            // Before the first attention all masked rows are identical.
            // Project/normalize the anchor and one mask, then expand Q/K
            // before their position-dependent rotation. V needs no expansion.
            const bool repeated=il==0;
            const int nk_src=repeated?std::min(B,2):B;
            const int nq_src=repeated?std::min(nq,2-first):nq;
            std::vector<float> h(size_t(B) * D);
            const float* in_ln = dspark_f32_.at(p + ".input_layernorm.weight").data();
            for (int i = 0; i < nk_src; ++i) rms_norm_f32(cur.data()+size_t(i)*D, in_ln, h.data()+size_t(i)*D, D, dspark_cfg_.rms_eps);

            std::vector<float> q(size_t(nq)*q_dim), kd(size_t(B)*kv_dim), vd(size_t(nk_src)*kv_dim);
            matmul_f32(h.data()+size_t(first)*D, dspark_f32_.at(p + ".self_attn.q_proj.weight").data(), q.data(), nq_src, q_dim, D);
            matmul_f32(h.data(), dspark_f32_.at(p + ".self_attn.k_proj.weight").data(), kd.data(), nk_src, kv_dim, D);
            matmul_f32(h.data(), dspark_f32_.at(p + ".self_attn.v_proj.weight").data(), vd.data(), nk_src, kv_dim, D);

            const float* qnw = dspark_f32_.at(p + ".self_attn.q_norm.weight").data();
            const float* knw = dspark_f32_.at(p + ".self_attn.k_norm.weight").data();
            for(int i=0;i<nq_src;++i) for(int hh=0;hh<H;++hh) {
                float* row=q.data()+(size_t(i)*H+hh)*hd;
                rms_norm_f32(row,qnw,row,hd,dspark_cfg_.rms_eps);
            }
            for(int i=0;i<nk_src;++i) for(int kh=0;kh<KV;++kh) {
                float* row=kd.data()+(size_t(i)*KV+kh)*hd;
                rms_norm_f32(row,knw,row,hd,dspark_cfg_.rms_eps);
            }
            // Descend so the source mask is unrotated until all copies exist.
            for(int i=nq-1;i>=0;--i) {
                float* row=q.data()+size_t(i)*q_dim;
                if(i>=nq_src)std::copy_n(q.data()+size_t(nq_src-1)*q_dim,q_dim,row);
                apply_half_rope_vec(row,H,hd,phases.data()+size_t(i+first)*(hd/2)*2);
            }
            for(int i=B-1;i>=0;--i) {
                float* row=kd.data()+size_t(i)*kv_dim;
                if(i>=nk_src)std::copy_n(kd.data()+size_t(nk_src-1)*kv_dim,kv_dim,row);
                apply_half_rope_vec(row,KV,hd,phases.data()+size_t(i)*(hd/2)*2);
            }

            const int c0 = dspark_cfg_.is_swa[il] ? std::max(0, anchor_pos - dspark_cfg_.swa_win + 1) : 0;
            const int c_len = anchor_pos - c0;
            const int tot_k = c_len + B;
            std::vector<float> attn_out(size_t(nq) * q_dim, 0.0f);

            std::vector<float> sc(tot_k);
            for (int qi = 0; qi < nq; ++qi) {
                for (int hh = 0; hh < H; ++hh) {
                    const int kvh = hh / n_rep;
                    const float* qv = q.data() + (qi * H + hh) * hd;
                    float mx = -1e30f;
                    for (int ki = 0; ki < c_len; ++ki) {
                        const uint16_t* kp = sl.dspark_k[il].data() + (static_cast<size_t>(c0 + ki) * KV + kvh) * hd;
                        float dot = 0.0f;
                        for (int j = 0; j < hd; ++j) dot += qv[j] * bf16_to_f32(kp[j]);
                        sc[ki] = dot * attn_scale;
                        if (sc[ki] > mx) mx = sc[ki];
                    }
                    for (int di = 0; di < B; ++di) {
                        const float* kp = kd.data() + (di * KV + kvh) * hd;
                        float dot = dot_f32_fast(qv, kp, hd) * attn_scale;
                        sc[c_len + di] = dot;
                        if (dot > mx) mx = dot;
                    }
                    float sum = 0.0f;
                    for (int t = 0; t < tot_k; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
                    const float inv = 1.0f / sum;
                    float* ov = attn_out.data() + (qi * H + hh) * hd;
                    for (int ki = 0; ki < c_len; ++ki) {
                        const float pr = sc[ki] * inv;
                        const uint16_t* vp = sl.dspark_v[il].data() + (static_cast<size_t>(c0 + ki) * KV + kvh) * hd;
                        for (int j = 0; j < hd; ++j) ov[j] += pr * bf16_to_f32(vp[j]);
                    }
                    for (int di = 0; di < B; ++di) {
                        const float pr = sc[c_len + di] * inv;
                        const float* vp = vd.data() + (size_t(std::min(di,nk_src-1)) * KV + kvh) * hd;
                        for (int j = 0; j < hd; ++j) ov[j] += pr * vp[j];
                    }
                }
            }

            std::vector<float> o_out(size_t(nq) * D);
            matmul_f32(attn_out.data(), dspark_f32_.at(p + ".self_attn.o_proj.weight").data(), o_out.data(), nq, D, q_dim);
            for (int i = 0; i < nq * D; ++i) cur[size_t(first)*D+i] += o_out[i];


            const float* post_ln = dspark_f32_.at(p + ".post_attention_layernorm.weight").data();
            for (int i = 0; i < nq; ++i) rms_norm_f32(cur.data() + size_t(first+i) * D, post_ln, h.data() + i * D, D, dspark_cfg_.rms_eps);
            std::vector<float> mg(size_t(nq) * inter), mu(size_t(nq) * inter);
            matmul_f32(h.data(), dspark_f32_.at(p + ".mlp.gate_proj.weight").data(), mg.data(), nq, inter, D);
            matmul_f32(h.data(), dspark_f32_.at(p + ".mlp.up_proj.weight").data(), mu.data(), nq, inter, D);
            for (int i = 0; i < nq * inter; ++i) {
                const float g = mg[i];
                mg[i] = (g / (1.0f + std::exp(-g))) * mu[i];
            }
            matmul_f32(mg.data(), dspark_f32_.at(p + ".mlp.down_proj.weight").data(), o_out.data(), nq, D, inter);
            for (int i = 0; i < nq * D; ++i) cur[size_t(first)*D+i] += o_out[i];
        }

        // Final norm -> unembed base logits for slots 1..n_draft + 7-step Recurrent Markov head!
        const float* fnw = dspark_f32_.at("norm.weight").data();
        for (int i = 1; i <= n_draft; ++i) rms_norm_f32(cur.data() + i * D, fnw, cur.data() + i * D, D, dspark_cfg_.rms_eps);

        const uint16_t* fr_src = sl.dspark_frnn.data() + static_cast<size_t>(anchor_pos - 1) * D;

        const auto& mw=dspark_f32_.at("markov_head.markov_w1.weight");
        const size_t markov_rows=mw.size()/size_t(rank);
        const float* mw1=mw.data();
        const float* rpw = dspark_f32_.at("markov_head.rnn_proj.weight").data();
        const float* rpb = dspark_f32_.at("markov_head.rnn_proj.bias").data();
        const float* how = dspark_f32_.at("markov_head.hidden_out.weight").data();
        const float* hob = dspark_f32_.at("markov_head.hidden_out.bias").data();
        const auto& unemb_pk = packed_trunk_.at("model.llm.unembed.weight");
        const int V = c_.vocab_unpadded;

        std::vector<float> state(rank, 0.0f);
        std::vector<float> joint(2 * rank + 2 * D), proj(3 * rank), combined(D);
        float* latent=proj.data()+2*rank;
        for(int d=0;d<D;++d) joint[2*rank+D+d]=bf16_to_f32(fr_src[d]);
        int32_t prev_tok = anchor_tok;
        for (int step = 1; step <= n_draft; ++step) {
            if(size_t(prev_tok)>=markov_rows) {
                err="dspark: no Markov embedding for selected draft token";
                return step-1;
            }
            std::memcpy(joint.data(), state.data(), rank * sizeof(float));
            std::memcpy(joint.data() + rank, mw1 + static_cast<size_t>(prev_tok) * rank, rank * sizeof(float));
            std::memcpy(joint.data() + 2 * rank, cur.data() + step * D, D * sizeof(float));

            for (int r = 0; r < 3 * rank; ++r) {
                proj[r] = dot_f32_fast(rpw + static_cast<size_t>(r) * (2 * rank + 2 * D), joint.data(), 2 * rank + 2 * D) + rpb[r];
            }
            for (int r = 0; r < rank; ++r) {
                const float g = 1.0f / (1.0f + std::exp(-proj[r]));
                const float cand = std::tanh(proj[rank + r]);
                state[r] = cand + g * (state[r] - cand);
                latent[r] = std::tanh(proj[2 * rank + r]);
            }
            for (int d = 0; d < D; ++d) {
                const float corr = dot_f32_fast(how + static_cast<size_t>(d) * rank, latent, rank) + hob[d];
                // Notice: base_logits + unembed @ corr == unembed @ (cur[step] + corr)! Exact linear identity saves 2x unembed GEMV!
                combined[d] = cur[step * D + d] + corr;
            }
            // Deterministic first-max argmax over unpadded vocab (softcap is strictly monotone!)
            int32_t best_id = 0;
            float best_z = -1e30f;
#ifdef _OPENMP
            #pragma omp parallel
#endif
            {
                int32_t loc_id = 0;
                float loc_z = -1e30f;
                std::vector<float> wrow(unemb_pk.f32.empty()?size_t(D):0);
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int v = 0; v < V; ++v) {
                    const float* weight=read_vocab_row(unemb_pk,v,wrow.data());
                    float z = dot_f32_fast(combined.data(), weight, D);
                    if (z > loc_z || (z == loc_z && v < loc_id)) {
                        loc_z = z;
                        loc_id = v;
                    }
                }
#ifdef _OPENMP
                #pragma omp critical
#endif
                {
                    if (loc_z > best_z || (loc_z == best_z && loc_id < best_id)) {
                        best_z = loc_z;
                        best_id = loc_id;
                    }
                }
            }
            out_ids[step - 1] = best_id;
            prev_tok = best_id;
        }
        return n_draft;
    }

    bool selfcheck(std::string& err) override {
        // 1. Verify SF4 1-instruction SIMD LUT dot product against scalar reference
        const size_t ncols = 2304;
        std::vector<uint8_t> sf4_p(ncols / 2), sf4_s(ncols / 16);
        std::vector<float> x(ncols), w_dec(ncols);
        for (size_t i = 0; i < sf4_p.size(); ++i) sf4_p[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFFu);
        for (size_t i = 0; i < sf4_s.size(); ++i) sf4_s[i] = static_cast<uint8_t>(0x38u + (i % 16));
        for (size_t i = 0; i < ncols; ++i) x[i] = std::sin(static_cast<float>(i) * 0.013f);
        dequant_sf4_row(sf4_p.data(), sf4_s.data(), 0.25f, w_dec.data(), ncols);
        float ref = 0.0f;
        for (size_t i = 0; i < ncols; ++i) ref += w_dec[i] * x[i];
        float got = dot_sf4_f32_row(sf4_p.data(), sf4_s.data(), 0.25f, x.data(), ncols);
        if (std::fabs(ref - got) > 1e-4f * std::max(1.0f, std::fabs(ref))) {
            err = "SF4 SIMD LUT selfcheck mismatch: ref=" + std::to_string(ref) + " got=" + std::to_string(got);
            return false;
        }
        // 2. Verify MX8 dot product
        std::vector<uint8_t> mx8_w(ncols), mx8_s(ncols / 32);
        for (size_t i = 0; i < ncols; ++i) mx8_w[i] = static_cast<uint8_t>((i * 29 + 7) & 0x7Eu);
        for (size_t i = 0; i < mx8_s.size(); ++i) mx8_s[i] = static_cast<uint8_t>(125 + (i % 5));
        dequant_mx8_row(mx8_w.data(), mx8_s.data(), w_dec.data(), ncols);
        ref = 0.0f;
        for (size_t i = 0; i < ncols; ++i) ref += w_dec[i] * x[i];
        got = dot_mx8_f32_row(mx8_w.data(), mx8_s.data(), x.data(), ncols);
        if (std::fabs(ref - got) > 1e-4f * std::max(1.0f, std::fabs(ref))) {
            err = "MX8 selfcheck mismatch: ref=" + std::to_string(ref) + " got=" + std::to_string(got);
            return false;
        }
        // 3. Verify FP8 E4M3 KV round-trip accuracy
        for (float v : {-12.5f, -1.0f, -0.125f, 0.0f, 0.25f, 3.5f, 48.0f}) {
            float rt = fp8_e4m3_to_f32(f32_to_fp8_e4m3(v));
            if (std::fabs(rt - v) > std::max(0.05f, std::fabs(v) * 0.1f)) {
                err = "FP8 E4M3 KV round-trip error";
                return false;
            }
        }
        // 4. Verify K8V8 & K8V4 KV round-trip accuracy (#6520 / @merbanan)
        {
            std::vector<float> kv_in(1024), kv_k(1024), kv_v(1024);
            for (int i = 0; i < 1024; ++i) kv_in[i] = std::sin(static_cast<float>(i) * 0.031f) * 2.5f;
            SlotKvPages p8, p4;
            p8.init(1, 1, 1024, 64, KvDtype::K8V8);
            p8.store_swa(0, 0, kv_in.data(), kv_in.data());
            p8.load_swa(0, 0, kv_k.data(), kv_v.data());
            for (int i = 0; i < 1024; ++i) {
                if (std::fabs(kv_k[i] - kv_in[i]) > 0.05f || std::fabs(kv_v[i] - kv_in[i]) > 0.05f) {
                    err = "K8V8 KV round-trip error";
                    return false;
                }
            }
            p4.init(1, 1, 1024, 64, KvDtype::K8V4);
            p4.store_swa(0, 0, kv_in.data(), kv_in.data());
            p4.load_swa(0, 0, kv_k.data(), kv_v.data());
            for (int i = 0; i < 1024; ++i) {
                if (std::fabs(kv_k[i] - kv_in[i]) > 0.05f || std::fabs(kv_v[i] - kv_in[i]) > 0.45f) {
                    err = "K8V4 KV round-trip error";
                    return false;
                }
            }
        }
        // 5. Verify Section 5 payload if .strata model is loaded
        if (model_ && model_->kind == ModelSourceKind::Strata) {
            std::vector<uint8_t> s5;
            if (!model_->rd.read_section(5, s5, err)) return false;
            if (s5.empty()) {
                err = "Section 5 sq.selfcheck is empty";
                return false;
            }
        }
        return true;
    }

private:
    struct PackedTensor {
        TInfo info;
        std::vector<uint8_t> bytes;
        std::vector<float> f32; // exclusive typed owner; safely borrow rows for ISA dots
    };

    const InkModelFile* model_ = nullptr;
    BackendOpts opts_;
    InkCfg c_;
    DsparkCfg dspark_cfg_;
    KvDtype default_kv_dtype_ = KvDtype::FP16;
    bool has_dspark_ = false;

    std::unordered_map<std::string, std::vector<float>> trunk_f32_;
    std::unordered_map<std::string, PackedTensor> packed_trunk_;
    std::unordered_map<std::string, std::vector<float>> static_sconv_;
    std::vector<std::vector<float>> msg_queries_;
    std::unordered_map<std::string, std::vector<float>> dspark_f32_;
    std::vector<std::vector<uint8_t>> expert_bodies_;
    std::unordered_map<size_t,strata::quant::sk::GgufExpertView> split_wire_bodies_;
    size_t resident_experts_ = 0;
    std::vector<float> rope_freq_, fuse_mix_;
    InkColdStore cold_store_;
    std::unique_ptr<InkKvqDump> kvq_dump_;
    uint64_t step_gen_ = 0;
    std::vector<CpuSlot> slots_;

    static void decode_packed_row(const PackedTensor& pk, int row, float* dst) noexcept {
        const size_t cols = static_cast<size_t>(pk.info.cols());
        const uint8_t* base = pk.bytes.data();
        if (pk.info.fmt == F_BF16) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(row) * cols;
            for (size_t c = 0; c < cols; ++c) dst[c] = bf16_to_f32(p[c]);
        } else if (pk.info.fmt == F_F16) {
            const uint16_t* p=reinterpret_cast<const uint16_t*>(base)+size_t(row)*cols;
            for(size_t c=0;c<cols;++c) dst[c]=fp16_to_f32(p[c]);
        } else if (pk.info.fmt == F_F32) {
            std::copy_n(pk.f32.data()+size_t(row)*cols,cols,dst);
        } else if (pk.info.fmt == F_Q8ROW) {
            const size_t rows = static_cast<size_t>(pk.info.rows());
            const float sc = reinterpret_cast<const float*>(base)[row];
            const int8_t* q = reinterpret_cast<const int8_t*>(base + rows * 4) + static_cast<size_t>(row) * cols;
            for (size_t c = 0; c < cols; ++c) dst[c] = static_cast<float>(q[c]) * sc;
        } else {
            const size_t sb_b = superblock_bytes(static_cast<SkCode>(pk.info.fmt));
            const size_t row_b = (cols / QK_S) * sb_b;
            dequant_sk_row(base + static_cast<size_t>(row) * row_b, static_cast<SkCode>(pk.info.fmt), dst, cols);
        }
    }

    static const float* read_vocab_row(const PackedTensor& pk,int row,float* scratch) noexcept {
        if(!pk.f32.empty())return pk.f32.data()+size_t(row)*size_t(pk.info.cols());
        decode_packed_row(pk,row,scratch);
        return scratch;
    }

    void update_dspark_ctx_for_token(CpuSlot& sl, int pos, const std::vector<float> (&taps)[4], int b) {
        const int D = dspark_cfg_.hidden;
        const int KV = dspark_cfg_.n_kv;
        const int hd = dspark_cfg_.head_dim;
        const int kv_dim = KV * hd;

        if(fuse_mix_.empty()) return;
        const auto phases=half_rope_phases(1,hd,pos,rope_freq_);
        auto mix_row = [&](int row,const std::string& norm_k,std::vector<float>& out){
            const float* w=fuse_mix_.data()+4*row;
            out.assign(D, 0.0f);
            for (int i = 0; i < 4; ++i) {
                const float* tp = taps[i].data() + static_cast<size_t>(b) * D;
                for (int d = 0; d < D; ++d) out[d] += w[i] * tp[d];
            }
            rms_norm_f32(out.data(), dspark_f32_.at(norm_k).data(), out.data(), D, dspark_cfg_.rms_eps);
        };

        std::vector<float> ctx(D), kc(kv_dim), vc(kv_dim);
        for (int il = 0; il < dspark_cfg_.n_layers; ++il) {
            const std::string p = "layers." + std::to_string(il);
            mix_row(il, p + ".dflare_norm.weight", ctx);
            matmul_f32(ctx.data(), dspark_f32_.at(p + ".self_attn.k_proj_ctx.weight").data(), kc.data(), 1, kv_dim, D);
            matmul_f32(ctx.data(), dspark_f32_.at(p + ".self_attn.v_proj_ctx.weight").data(), vc.data(), 1, kv_dim, D);
            const float* knw = dspark_f32_.at(p + ".self_attn.k_norm_ctx.weight").data();
            for (int kh = 0; kh < KV; ++kh) rms_norm_f32(kc.data() + kh * hd, knw, kc.data() + kh * hd, hd, dspark_cfg_.rms_eps);
            apply_half_rope_vec(kc.data(), KV, hd, phases.data());

            const size_t need = static_cast<size_t>(pos + 1) * kv_dim;
            if (sl.dspark_k[il].size() < need) {
                sl.dspark_k[il].resize(need);
                sl.dspark_v[il].resize(need);
            }
            for (int i = 0; i < kv_dim; ++i) {
                sl.dspark_k[il][static_cast<size_t>(pos) * kv_dim + i] = f32_to_bf16(kc[i]);
                sl.dspark_v[il][static_cast<size_t>(pos) * kv_dim + i] = f32_to_bf16(vc[i]);
            }
        }
        mix_row(dspark_cfg_.n_layers, "markov_head.dflare_norm.weight", ctx);
        const size_t need_fr = static_cast<size_t>(pos + 1) * D;
        if (sl.dspark_frnn.size() < need_fr) sl.dspark_frnn.resize(need_fr);
        for (int d = 0; d < D; ++d) sl.dspark_frnn[static_cast<size_t>(pos) * D + d] = f32_to_bf16(ctx[d]);
        sl.dspark_len = std::max(sl.dspark_len, pos + 1);
    }
};

}  // namespace

std::unique_ptr<InkBackend> make_cpu_backend() {
    return std::make_unique<CpuBackend>();
}

}  // namespace ink2
