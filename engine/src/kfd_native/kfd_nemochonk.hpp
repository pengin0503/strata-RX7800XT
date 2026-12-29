// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "nano_range.hpp"
#include "nano_expert.hpp"
#include "ncx_gguf_prior.hpp"
#include "../nemochonk/nemochonk_gguf_upstream_schema.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <numeric>
#include <future>
#include <span>

namespace strata::kfd::nano {

using nemochonk::kCanonicalUpstreamMoeBlockIds;
static_assert(ncx::kNemoChonkPriorLayers == kCanonicalUpstreamMoeBlockIds.size());
static_assert(ncx::kNemoChonkPriorExperts == 512);

enum Tier : unsigned { Rx, Rtx, Ram };
using Bytes = std::array<uint64_t,3>;

inline constexpr Bytes default_weight_caps{13312ull<<20,10752ull<<20,26624ull<<20};

inline bool matches_shape(std::span<const uint64_t> dims, std::initializer_list<uint64_t> expected) {
    if (dims.size() < expected.size() || !std::equal(expected.begin(),expected.end(),dims.begin())) return false;
    return std::ranges::all_of(dims.subspan(expected.size()),[](auto d){ return d == 1; });
}

inline void validate_model(const nemochonk::GgufReader& reader) {
    using namespace nemochonk;
    UpstreamValidationOptions opt;
    opt.require_all_metadata_keys=false; // community files omit SSM defaults and a separate MTP
    const auto check = validate_upstream_nemochonk_gguf(reader,opt);
    if (!check.valid) throw std::runtime_error(check.errors.front());
    if (reader.get_u64(kKeyBlockCount)!=40 || reader.get_u64(kKeyExpertCount)!=512 ||
        reader.get_u64(kKeyExpertUsedCount)!=10 || reader.get_u64(kKeyMoeLatentSize)!=768 ||
        reader.get_u64("nemochonk.embedding_length")!=3072 || check.has_any_blk40_tensor)
        throw std::runtime_error("expected Nano 95B 40-block text GGUF without embedded MTP");
    // GGUF dimensions run from the innermost axis outwards. Unsloth pads
    // to four axes, whereas GSQ omits the trailing singleton dimensions.
    auto check_shape = [&](const std::string& name, std::initializer_list<uint64_t> dims) {
        const auto* t = reader.find_tensor(name);
        if (!t || !matches_shape(t->dims,dims)) throw std::runtime_error("missing or misshaped tensor: " + name);
    };
    check_shape("token_embd.weight",{3072,262144});
    check_shape("output.weight",{3072,262144});
    check_shape("output_norm.weight",{3072});
    check_shape("hc_head_read.weight",{3});
    for (const auto& block : fold_hybrid_pattern_to_upstream_blocks().blocks) {
        const auto require = [&](const char* key, std::initializer_list<uint64_t> dims) {
            check_shape(make_upstream_block_tensor_name(block.block_id,key),dims);
        };
        require("hc_attn_read.weight",{3});
        require("hc_attn_write.weight",{3});
        require("hc_attn_mix.weight",{3,3});
        require("attn_norm.weight",{3072});
        if (block.is_gdp()) {
            require("attn_q.weight",{3072,3072});
            require("attn_k.weight",{3072,9216});
            require("attn_v.weight",{3072,4608});
            require("attn_gate.weight",{3072,1536});
            require("attn_output.weight",{1536,3072});
            require("ssm_a.weight",{24});
            require("ssm_alpha.weight",{3072,24});
            require("ssm_beta.weight",{3072,72});
            require("ssm_conv1d.weight",{4,16896});
            require("ssm_dt.bias",{24});
            require("ssm_norm.weight",{1536});
        } else {
            require("attn_q.weight",{3072,4096});
            require("attn_k.weight",{3072,256});
            require("attn_v.weight",{3072,256});
            require("attn_output.weight",{4096,3072});
            require("indexer.attn_k.weight",{3072,128});
            require("indexer.attn_q_b.weight",{3072,512});
            require("indexer.k_norm.bias",{128});
            require("indexer.k_norm.weight",{128});
            require("indexer.proj.weight",{3072,4});
            require("indexer.q_norm.bias",{3072});
            require("indexer.q_norm.weight",{3072});
        }
        if (!block.has_ffn()) continue;
        require("hc_ffn_mix.weight",{3,3});
        require("hc_ffn_read.weight",{3});
        require("hc_ffn_write.weight",{3});
        require("ffn_norm.weight",{3072});
        if (block.is_dense()) {
            require("ffn_up.weight",{3072,12288});
            require("ffn_down.weight",{12288,3072});
        } else {
            require("ffn_gate_inp.weight",{3072,512});
            require("ffn_latent_down.weight",{3072,768});
            require("ffn_latent_up.weight",{768,3072});
            require("ffn_pre_exp_norm.weight",{3072});
            require("ffn_routed_norm.weight",{768});
            require("ffn_up_shexp.weight",{3072,4096});
            require("ffn_down_shexp.weight",{4096,3072});
            require("exp_probs_b.bias",{512});
            require("hc_moe_read.weight",{3});
        }
    }
}

inline uint64_t budget(uint64_t cap, uint64_t reserved) {
    if (reserved > cap) throw std::runtime_error("runtime reservation exceeds capacity");
    return cap - reserved;
}

inline uint64_t aligned(uint64_t n) {
    if (n > UINT64_MAX - 255) throw std::runtime_error("allocation overflow");
    return (n + 255) & ~uint64_t{255};
}

struct Pair {
    Range up, down;
    Tier owner{};
    uint64_t destination{}; // aligned slab offset for up, followed by aligned down
    uint64_t size() const { return aligned(up.bytes) + aligned(down.bytes); }
};

struct Usage {
    uint64_t bytes{};
    unsigned count{};
    double prior{};
};

struct Plan {
    std::vector<Pair> pairs;
    std::array<Usage,3> tiers{};
    uint64_t trunk_bytes{}, payload_bytes{};
    std::array<int,40> slots{};

    const Pair& at(uint32_t block, uint32_t expert) const {
        if (block >= slots.size() || slots[block] < 0 || expert >= 512)
            throw std::runtime_error("invalid MoE block or expert");
        return pairs.at(static_cast<size_t>(slots[block]) * 512 + expert);
    }
};

// The input is the reader's bounds-checked directory. The only routed tensors
// accepted here are the packed up and down projections of each canonical block.
inline Plan place(std::span<const nemochonk::GgufParsedTensor> tensors, Bytes caps) {
    Plan out;
    out.slots.fill(-1);
    using Tensor = nemochonk::GgufParsedTensor;
    std::array<std::array<const Tensor*,2>,28> banks{};
    for (size_t i=0; i<banks.size(); ++i)
        out.slots[kCanonicalUpstreamMoeBlockIds[i]] = static_cast<int>(i);

    for (const auto& t : tensors) {
        if (!t.byte_size || t.byte_size > UINT64_MAX - out.payload_bytes)
            throw std::runtime_error("invalid GGUF payload size");
        out.payload_bytes += t.byte_size;
        auto match = nemochonk::classify_upstream_tensor_name(t.name);
        if (!match.is_routed_expert) {
            if (t.name.find("_exps") != std::string::npos)
                throw std::runtime_error("unrecognized expert tensor: " + t.name);
            auto bytes = aligned(t.byte_size);
            if (bytes > caps[Rx] - out.trunk_bytes)
                throw std::runtime_error("trunk exceeds RX budget");
            out.trunk_bytes += bytes;
            continue;
        }
        if (!match.block_id || *match.block_id >= out.slots.size() || out.slots[*match.block_id] < 0)
            throw std::runtime_error("unexpected expert block: " + t.name);
        auto& projection = banks[out.slots[*match.block_id]][match.suffix == "ffn_up_exps.weight" ? 0 : 1];
        if (projection) throw std::runtime_error("duplicate expert tensor: " + t.name);
        projection = &t;
    }

    out.tiers[Rx].bytes = out.trunk_bytes;
    out.pairs.reserve(28 * 512);
    for (const auto& [up,down] : banks) {
        if (!up || !down) throw std::runtime_error("incomplete Nano expert directory");
        for (auto* t : {up,down})
            if (!block_bytes(t->ggml_type_id))
                throw std::runtime_error("unsupported expert kernel: " + t->name + " " + t->codec_name);
        for (unsigned id=0; id<512; ++id)
            out.pairs.push_back({expert_range(*up,id,true), expert_range(*down,id,false)});
    }
    // Keep the busiest pairs on the primary, then the peer. RAM gets the long
    // tail. The prior is indexed by MoE slot, not by physical GGUF block.
    std::vector<size_t> order(out.pairs.size());
    std::iota(order.begin(),order.end(),size_t{0});
    std::stable_sort(order.begin(),order.end(),[](size_t i, size_t j) {
        return ncx::kNemoChonkPriorU16[i] > ncx::kNemoChonkPriorU16[j];
    });
    for (auto i : order) {
        auto& p = out.pairs[i];
        const auto bytes = p.size();
        for (Tier owner : {Rx,Rtx,Ram}) {
            auto& tier = out.tiers[owner];
            if (bytes > caps[owner] - tier.bytes) {
                if (owner == Ram) throw std::runtime_error("expert placement exceeds memory budget");
                continue;
            }
            p.owner = owner;
            p.destination = tier.bytes;
            tier.bytes += bytes;
            ++tier.count;
            tier.prior += ncx::kNemoChonkPriorU16[i] * double(ncx::kNemoChonkPriorScale);
            break;
        }
    }
    return out;
}

struct Job { unsigned rank; Pair pair; };
struct Queue {
    std::array<Job,10> jobs{};
    unsigned count{};
    const Job* begin() const { return jobs.data(); }
    const Job* end() const { return begin() + count; }
    unsigned size() const { return count; }
    const Job& operator[](size_t i) const { return jobs.at(i); }
};

inline auto route(const Plan& plan, uint32_t block, std::span<const uint32_t,10> ids) {
    std::array<Queue,3> queues{};
    std::bitset<512> seen;
    for (unsigned k=0; k<ids.size(); ++k) {
        const auto& pair = plan.at(block,ids[k]);
        if (seen.test(ids[k])) throw std::runtime_error("duplicate routed expert");
        seen.set(ids[k]);
        auto& q = queues[pair.owner];
        q.jobs[q.count++] = {k,pair};
    }
    return queues;
}

// Keep peer completion order out of the numerical reduction.
class Results {
    uint64_t generation_;
    std::bitset<10> done_;
    std::array<std::array<float,768>,10> rows_;
public:
    explicit Results(uint64_t generation) : generation_(generation) {}
    void put(uint64_t generation, unsigned k, const std::array<float,768>& row) {
        if (generation != generation_ || k >= 10 || done_.test(k))
            throw std::runtime_error("stale or duplicate expert completion");
        rows_[k] = row;
        done_.set(k);
    }
    std::array<float,768> combine(std::span<const float,10> weights) const {
        if (!done_.all()) throw std::runtime_error("incomplete expert output");
        std::array<float,768> z{};
        for (unsigned k=0; k<10; ++k)
            for (size_t j=0; j<z.size(); ++j)
                z[j] = std::fma(rows_[k][j], weights[k], z[j]);
        return z;
    }
};

// Board diagnostic: run the peer concurrently. Collect on the calling thread
// so completion bits and reduction order are independent of device timing.
template<class Local, class Peer>
auto run_split(const std::array<Queue,3>& jobs, std::span<const float,10> weights,
               Local local, Peer peer) {
    auto remote = std::async(std::launch::async, [&] {
        std::array<std::array<float,768>,10> y{};
        for (auto& j : jobs[Rtx]) y[j.rank] = peer(j.rank);
        return y;
    });
    Results rows(1);
    for (Tier tier : {Rx,Ram})
        for (auto& j : jobs[tier]) rows.put(1,j.rank,local(j.rank));
    const auto y = remote.get();
    for (auto& j : jobs[Rtx]) rows.put(1,j.rank,y[j.rank]);
    return rows.combine(weights);
}

} // namespace strata::kfd::nano
