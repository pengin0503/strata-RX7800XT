#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/expert_transport_plan.hpp"
#include "strata/core/helper_read_dedup.hpp"
#include "strata/core/device_error_exit.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/window_limits.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>

namespace strata::core {
namespace {
constexpr int64_t H = strata::kernels::cpu::H;
constexpr int K = std::max<int>(1,strata::core::kCompiledGeometry.n_expert_used);
constexpr int MAXT = strata::kernels::kWindowMaxT, CAP = MAXT * K;
struct ReduceMeta { int32_t row[CAP]; float weight[CAP]; };

bool check(cudaError_t status, std::string& err) {
    if (status == cudaSuccess) return true;
    err = std::string("remote expert decode optimization: ") + cudaGetErrorString(status);
    return false;
}

static_assert(H % 4 == 0, "remote_expert_opt requires H divisible by 4");

__global__ __launch_bounds__(256)
void reduce_experts(const float4* __restrict__ parts, const int32_t* __restrict__ rows,
                    const float* __restrict__ weights,
                    float4* __restrict__ sum) {
    const int t = blockIdx.y;
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ alignas(16) int32_t s_row[K];
    __shared__ alignas(16) float s_weight[K];
    for(int j=threadIdx.x;j<K;j+=blockDim.x) {
        const int i=t*K+j;
        s_row[j]=rows[i];
        s_weight[j]=weights[i];
    }
    __syncthreads();
    constexpr int64_t H4 = H / 4;
    if (c4 >= H4) return;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int j = 0; j < K; ++j) {
        const int r = s_row[j];
        if (r >= 0) {
            const float w = s_weight[j];
            const float4 p = parts[(int64_t) r * H4 + c4];
            acc.x = fmaf(p.x, w, acc.x);
            acc.y = fmaf(p.y, w, acc.y);
            acc.z = fmaf(p.z, w, acc.z);
            acc.w = fmaf(p.w, w, acc.w);
        }
    }
    sum[(int64_t) t * H4 + c4] = acc;
}

// Like the upstream mapped-row copy, also skip rows returned in the remote sum.
__global__ __launch_bounds__(128)
void copy_cpu_rows(float4* __restrict__ dst, const volatile float4* src, const int32_t* __restrict__ mask,
                   const int32_t* __restrict__ hit_rows, const int32_t* __restrict__ count) {
    const int row = blockIdx.x;
    __shared__ int skip;
    if (threadIdx.x == 0) {
        int s = mask[row];
        if (!s) {
            const int cnt = *count;
            for (int i = 0; i < cnt; ++i) {
                if (hit_rows[i] == row) { s = 1; break; }
            }
        }
        skip = s;
    }
    __syncthreads();
    const int64_t start = (int64_t) row * (H / 4);
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = threadIdx.x; i < H / 4; i += blockDim.x) {
        if (skip) {
            dst[start + i] = zero;
        } else {
            const volatile float4& s = src[start + i];
            dst[start + i] = make_float4(s.x, s.y, s.z, s.w);
        }
    }
}
} // namespace

void RemoteExpertOpt::attach(RemoteExperts& remote) {
    for(const auto& p:peers_)if(p.remote==&remote)return;
    peers_.push_back({&remote}); // publish only after successful allocation
    remote.remote_opt_ = this;
}

bool RemoteExpertOpt::init(std::string& err) {
    if (!h_sum_) {
        float* host=nullptr;void* mapped=nullptr;
        if(!check(cudaHostAlloc((void**)&host,MAXT*(H+K)*sizeof(float),
                               cudaHostAllocPortable|cudaHostAllocMapped),err))return false;
        if(!check(cudaHostGetDevicePointer(&mapped,host,0),err) || !mapped){
            if(cudaFreeHost(host)!=cudaSuccess)exit_device_error("remote sum: failed to release unpublished host allocation","cudaFreeHost");
            if(err.empty())err="remote sum: missing mapped host address";
            return false;
        }
        h_sum_=host;m_sum_=(float*)mapped;
        h_mask_=reinterpret_cast<int32_t*>(h_sum_+MAXT*H);
        m_mask_=reinterpret_cast<int32_t*>(m_sum_+MAXT*H);
    }
    const char* trim_env=std::getenv("STRATA_REMOTE_ZERO_COPY_TRIM");
    const bool trim=trim_env && std::strcmp(trim_env,"1")==0;
    for(auto& p:peers_){
        if(p.sum)continue; // retry only a missing allocation after a partial failure
        const int dev=p.remote->device_;
        if(dev<0){err="remote sum: helper is not open";return false;}
        if(trim && p.remote->zero_copy_)continue; // reduction writes directly into mapped output
        const OnDevice on(dev);
        if(!on.ok()){err="remote sum: cannot select helper device";return false;}
        float* sum=nullptr;
        if(!check(cudaMalloc((void**)&sum,MAXT*H*sizeof(float)),err))return false;
        p.sum=sum;p.owner=dev;
    }
    return true;
}

RemoteExpertOpt::~RemoteExpertOpt() {
    for (auto& p : peers_) {
        const int owner=p.owner>=0?p.owner:p.remote->device_;
        const OnDevice on(owner);
        if(!on.ok())exit_device_error("remote sum: select allocation owner",cudaGetErrorString(on.err));
        if (p.remote->stream_) {
            const auto e=cudaStreamSynchronize(p.remote->stream_);
            if(e!=cudaSuccess)exit_device_error("remote sum: outstanding helper compute",cudaGetErrorString(e));
        }
        if (p.sum) {
            const auto e=cudaFree(p.sum);
            if(e!=cudaSuccess)exit_device_error("remote sum: release helper allocation",cudaGetErrorString(e));
        }
        p.remote->remote_opt_ = nullptr;
    }
    if (h_sum_) cudaFreeHost(h_sum_);
}

size_t RemoteExpertOpt::metadata_bytes() { return sizeof(ReduceMeta); }

void RemoteExpertOpt::begin(const float* weights, int token_begin, int tokens) {
    weights_=nullptr;
    if (!weights || !h_sum_ || !h_mask_ || token_begin < 0 || tokens < 0 || token_begin > MAXT - tokens) {
        token_begin_ = 0;
        tokens_ = 0;
        return;
    }
    weights_=weights;
    token_begin_ = token_begin;
    tokens_ = tokens;
    std::memset(h_sum_ + (int64_t) token_begin * H, 0, (size_t) tokens * (size_t) H * sizeof(float));
    std::memset(h_mask_ + (int64_t) token_begin * K, 0, (size_t) tokens * (size_t) K * sizeof(int32_t));
}

size_t RemoteExpertOpt::prepare(RemoteExperts& remote, void* metadata, bool compact, int64_t n_tok) const {
    auto* m = (ReduceMeta*) metadata;
    const int nk = tokens_ * K;
    std::fill(m->row, m->row + nk, -1);
    for (size_t i = 0; i < remote.original_row_.size(); ++i) {
        const int32_t r = remote.original_row_[i];
        if (r >= 0 && r < nk) m->row[r] = (int32_t) i;
    }
    if (compact && tokens_ == n_tok) {
        // Keep token order and within-token expert order. Only rows with an
        // actual owner-side contribution need to traverse the PCIe link.
        remote.reduce_tokens_.resize((size_t) tokens_);
        const size_t used = compact_expert_reduction_rows(m->row, weights_, (size_t) tokens_, K,
                                                           remote.reduce_tokens_.data());
        if (used != 0) {
            remote.reduce_tokens_.resize(used);
            remote.reduce_compact_ = true;
            remote.reduce_packed_ = true;
            return helper_active_reduce_bytes(used,K);
        }
        remote.reduce_tokens_.clear();
    }
    const char* packed=std::getenv("STRATA_REMOTE_ACTIVE_META");
    if(packed && std::strcmp(packed,"1")==0){
        // Preserve every token and expert order, but pack only the active
        // rows/weights even when token reduction itself is not compacted.
        std::memcpy(m->row+nk,weights_,(size_t)nk*sizeof(float));
        remote.reduce_packed_=true;
        return helper_active_reduce_bytes(tokens_,K);
    }
    std::memcpy(m->weight, weights_, (size_t) nk * sizeof(float));
    return sizeof(ReduceMeta);
}

bool RemoteExpertOpt::reduce(RemoteExperts& remote, const void* metadata, std::string& err) {
    const auto it = std::find_if(peers_.begin(), peers_.end(), [&](const Peer& peer) { return peer.remote == &remote; });
    if (it == peers_.end()) {
        err = "remote expert decode optimization: unattached remote peer";
        return false;
    }
    const auto& p = *it;
    // finish() synchronizes this stream before the host reads h_out_. When mapped output is available,
    // write the reduced rows there directly, avoiding a separate device-to-host copy for every layer.
    if (tokens_ <= 0 || tokens_ > MAXT) return true;
    float* sum = remote.zero_copy_ ? remote.z_out_ : p.sum;
    if(!sum || !remote.d_out_){err="remote sum: missing reduction allocation";return false;}
    const int output_tokens = remote.reduce_compact_ ? (int) remote.reduce_tokens_.size() : tokens_;
    const auto* m = (const ReduceMeta*) metadata;
    const float* weight = remote.reduce_packed_
        ? reinterpret_cast<const float*>(m->row + output_tokens*K) : m->weight;
    reduce_experts<<<dim3(((H / 4) + 255) / 256, output_tokens), 256, 0, remote.stream_>>>(
        reinterpret_cast<const float4*>(remote.d_out_), m->row, weight,
        reinterpret_cast<float4*>(sum));
    if (!check(cudaGetLastError(), err)) return false;
    if (remote.zero_copy_) return true;
    return check(cudaMemcpyAsync(remote.h_out_, p.sum, output_tokens * H * sizeof(float),
                                  cudaMemcpyDeviceToHost, remote.stream_), err);
}

void RemoteExpertOpt::accumulate(const RemoteExperts& remote) {
    if (!h_sum_ || !h_mask_ || !remote.h_out_ || tokens_ <= 0 || token_begin_ < 0 || token_begin_ > MAXT - tokens_) return;
    float* __restrict__ dst = h_sum_ + (int64_t) token_begin_ * H;
    const float* __restrict__ src = remote.h_out_;
    const int64_t total = (int64_t) tokens_ * H;
    if (!remote.reduce_compact_) {
        for (int64_t i = 0; i < total; ++i) dst[i] += src[i];
    } else {
        accumulate_expert_reduction_rows(dst, src, H, (size_t) tokens_,
                                         remote.reduce_tokens_.data(), remote.reduce_tokens_.size());
    }
    int32_t* __restrict__ mask = h_mask_ + (int64_t) token_begin_ * K;
    const uint8_t* __restrict__ owned = remote.owned_.data();
    const size_t nk = (std::min)((size_t) tokens_ * (size_t) K, remote.owned_rows_);
    for (size_t i = 0; i < nk; ++i) mask[i] |= owned[i] != 0;
}

void RemoteExpertOpt::copy_rows(float* dst, const float* src, int token_begin, int tokens,
                         const int32_t* hit_rows, const int32_t* count, void* stream) const {
    copy_cpu_rows<<<tokens * K, 128, 0, (cudaStream_t) stream>>>(
        (float4*) dst, (const volatile float4*) src, m_mask_ + token_begin * K, hit_rows, count);
}

void RemoteExpertOpt::combine(float* dst, float* scratch, int token_begin, int tokens,
                       const uint32_t* skip, uint32_t ring, void* stream) const {
    const float* sum = m_sum_ + token_begin * H;
    if (skip) {
        // An all-primary device-planned group bypasses the host: ignore its stale sum.
        strata::kernels::copy_or_zero_from_mapped(scratch, sum, tokens * H, skip, ring, stream);
        sum = scratch;
    }
    strata::kernels::add_inplace(dst, sum, tokens * H, stream);
}

bool RemoteExpertOpt::owns(int64_t layer, int32_t expert) const {
    for (const auto& p : peers_)
        if (p.remote->cache_.peek_slot(layer, expert) >= 0) return true;
    return false;
}

bool RemoteExpertOpt::adapt(const std::vector<float>& usage, const std::vector<int32_t>& primary,
                     const std::vector<std::pair<int32_t, int32_t>>& pending, int max_swaps,
                     ExpertSource& source) {
    if (max_swaps <= 0) return true;
    const auto& lay = strata::kernels::cpu::expert_layout();
    thread_local std::vector<uint8_t> resident;
    resident.assign(primary.size(), 0);
    for (size_t i = 0; i < primary.size(); ++i) resident[i] = primary[i] >= 0;
    for (const auto& [i, slot] : pending) {
        if (i >= 0 && (size_t) i < resident.size()) resident[(size_t) i] = 1;
    }
    for (const auto& p : peers_) {
        const auto& r = *p.remote;
        if (r.n_expert_ <= 0) continue;
        for (int32_t l = 0; l < (int32_t) r.layers_present_.size(); ++l) {
            const size_t base = (size_t) l * (size_t) r.n_expert_;
            if (base >= resident.size()) break;
            for (int32_t e = 0; e < r.n_expert_ && base + (size_t) e < resident.size(); ++e)
                if (r.cache_.peek_slot(l, e) >= 0) resident[base + (size_t) e] = 1;
        }
    }
    struct Swap { float gain; int32_t layer, in, out; };
    std::string err;
    for (auto& p : peers_) {
        auto& r = *p.remote;
        thread_local std::vector<Swap> swaps;
        thread_local std::vector<std::pair<float, int32_t>> candidates, victims;
        swaps.clear();
        if (candidates.capacity() < (size_t) r.n_expert_) candidates.reserve((size_t) r.n_expert_);
        if (victims.capacity() < (size_t) r.n_expert_) victims.reserve((size_t) r.n_expert_);
        const size_t min_vec_sz = (std::min)((std::min)(usage.size(), primary.size()), resident.size());
        for (int32_t l = 0; l < (int32_t) r.layers_present_.size(); ++l) {
            candidates.clear(); victims.clear();
            if (r.n_expert_ <= 0) break;
            const size_t base = (size_t) l * (size_t) r.n_expert_;
            if (base >= min_vec_sz) break;
            float primary_cold = 1.0e30f;
            for (int32_t e = 0; e < r.n_expert_ && base + (size_t) e < min_vec_sz; ++e) {
                const float u = usage[base + (size_t) e];
                if (!std::isfinite(u)) continue;
                if (primary[base + (size_t) e] >= 0) primary_cold = (std::min)(primary_cold, u);
                if (r.cache_.peek_slot(l, e) >= 0) victims.emplace_back(u, e);
                else if (!resident[base + (size_t) e] && u >= 2.0f) candidates.emplace_back(u, e);
            }
            const size_t n = (std::min)(candidates.size(), victims.size());
            if (!n) continue;
            std::sort(candidates.begin(), candidates.end(), [](auto& a, auto& b) { return a.first > b.first; });
            std::partial_sort(victims.begin(), victims.begin() + n, victims.end(),
                              [](auto& a, auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < n; ++i) {
                if (victims[i].first > primary_cold) break;
                if (candidates[i].first < victims[i].first + 1.5f) break;
                const float gain = candidates[i].first - victims[i].first;
                if (!std::isfinite(gain)) continue;
                swaps.push_back({gain, l, candidates[i].second, victims[i].second});
            }
        }
        std::sort(swaps.begin(), swaps.end(), [](auto& a, auto& b) { return a.gain > b.gain; });
        if ((int) swaps.size() > max_swaps) swaps.resize((size_t) max_swaps);
        if (swaps.empty()) continue;
        const char* one_read_env=std::getenv("STRATA_REMOTE_ADAPT_SINGLE_READ");
        const bool one_read=one_read_env && std::strcmp(one_read_env,"1")==0;
        bool blobs_ok = true;
        for (const auto& s : swaps) {
            if ((!one_read && source.blob(s.layer, s.in)==nullptr) || r.cache_.peek_slot(s.layer,s.out)<0) {
                blobs_ok = false;
                break;
            }
        }
        if (!blobs_ok) return false;
        const OnDevice on(r.device_);
        if(!on.ok())return false;
        size_t submitted=0;
        auto publish=[&](size_t count){
            for(size_t j=0;j<count;++j){
                const auto& done=swaps[j];
                r.cache_.replace(done.layer,done.out,done.in);
                const size_t base=(size_t)done.layer*(size_t)r.n_expert_;
                if(base+(size_t)done.out<resident.size())resident[base+(size_t)done.out]=0;
                if(base+(size_t)done.in<resident.size())resident[base+(size_t)done.in]=1;
            }
        };
        auto fence=[&]{
            const auto e=cudaStreamSynchronize(r.stream_);
            if(e!=cudaSuccess)exit_device_error("remote expert adapt: outstanding refill",cudaGetErrorString(e));
        };
        for(const auto& s:swaps){
            const uint8_t* in_blob=source.blob(s.layer,s.in);
            const int32_t slot=r.cache_.peek_slot(s.layer,s.out);
            if(!in_blob || slot<0){if(submitted){fence();publish(submitted);}return false;}
            if(!r.cache_.fill_slot(slot,in_blob,r.stream_,err,(int64_t)lay.blob_bytes(s.layer))){
                fence();publish(submitted);
                r.cache_.discard_resident(s.layer,s.out);
                return false;
            }
            source.note_async_read(in_blob,r.stream_);
            ++submitted;
        }
        if(submitted){fence();publish(submitted);}
    }
    return true;
}
} // namespace strata::core
