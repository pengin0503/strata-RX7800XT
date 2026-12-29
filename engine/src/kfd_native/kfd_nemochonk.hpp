// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "nano_range.hpp"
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
