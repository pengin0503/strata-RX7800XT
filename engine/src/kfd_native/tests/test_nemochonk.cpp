// SPDX-License-Identifier: LGPL-3.0-or-later
#include "../kfd_nemochonk.hpp"
#include <cassert>

using namespace strata::kfd::nano;
using namespace strata::nemochonk;

template<class F> void rejects(F f) {
    try { f(); } catch (const std::runtime_error&) { return; }
    assert(false);
}

int main() {
    assert(matches_shape(std::array<uint64_t,4>{3072,262144,1,1},{3072,262144}));
    assert(!matches_shape(std::array<uint64_t,2>{3072,1},{3072,262144}));
    assert(!matches_shape(std::array<uint64_t,3>{3072,512,2},{3072,512}));
    std::vector<GgufParsedTensor> tensors;
    uint64_t pos = 1024;
    for (auto b : kCanonicalUpstreamMoeBlockIds) {
        for (bool up : {true, false}) {
            auto& t = tensors.emplace_back();
            t.name = "blk." + std::to_string(b) + (up ? ".ffn_up_exps.weight" : ".ffn_down_exps.weight");
            t.dims = {768,4096,512,1};
            if (!up) std::swap(t.dims[0],t.dims[1]);
            t.ggml_type_id = up ? 18 : 21;
            t.absolute_offset = pos;
            t.byte_size = 768ULL * 4096 * 512 / 256 * (up ? 98 : 110);
            pos += t.byte_size;
        }
    }
    const uint64_t pair = 768ULL * 4096 / 256 * (98+110);
    const uint64_t total = pair * 28 * 512;
    auto plan = place(tensors, {pair * 5000, pair * 4000, total - pair * 9000});
    assert(plan.tiers[0].count == 5000 && plan.tiers[1].count == 4000);
    assert(plan.tiers[2].count == 28*512-9000);
    assert(plan.tiers[0].prior > plan.tiers[1].prior);
    const auto& last = plan.at(37,511);
    assert(last.down.offset + last.down.bytes == pos);
    assert(last.up.bytes == 768 * 4096 / 256 * 98);
    assert(last.down.bytes == 768 * 4096 / 256 * 110);
    rejects([&] { plan.at(6,0); });
    rejects([&] { plan.at(3,512); });
    rejects([&] { place(tensors, {pair * 5000, pair * 4000, total - pair * 9000 - 1}); });
    rejects([&] { budget(111,112); });
    assert(budget(112,112) == 0);
    std::array<uint32_t,10> ids{1,7,3,17,281,16,22,73,510,0};
    for (int tier=0; tier<3; ++tier) {
        std::array<uint64_t,3> caps{};
        caps[tier] = total;
        auto single = place(tensors, caps);
        auto jobs = route(single, 3, ids);
        assert(jobs[tier].size() == 10);
        for (unsigned k=0; k<10; ++k) assert(jobs[tier][k].rank == k);
    }
    auto jobs = route(plan,3,ids);
    std::array<float,10> w{};
    w.fill(0.1f);
    Results rows(12);
    std::array<float,768> val{};
    rejects([&] { rows.combine(w); });
    rejects([&] { rows.put(11,0,val); });
    for (auto& group : jobs) {
        for (const auto& job : group) {
            assert(job.pair.up.offset == plan.at(3,ids[job.rank]).up.offset);
            val.fill(float(job.rank));
            rows.put(12,job.rank,val);
            rejects([&] { rows.put(12,job.rank,val); });
        }
    }
    assert(std::abs(rows.combine(w)[767] - 4.5f) < 1e-6f);
    // The board probe uses GTT on the RX for both RX- and RAM-assigned rows.
    // A failed peer must never silently contribute a zero or a stale result.
    auto pair_eval = [](unsigned rank) {
        std::array<float,768> r;
        r.fill(float(rank));
        return r;
    };
    std::bitset<10> peer_ranks;
    auto split = jobs;
    for (auto& q : split) q.count=0;
    for (unsigned i=0; i<10; ++i) {
        auto& q = split[i%3];
        q.jobs[q.count++] = {i,plan.at(3,ids[i])};
    }
    auto output = run_split(split,w,pair_eval,[&](unsigned k) {
        peer_ranks.set(k);
        return pair_eval(k);
    });
    assert(peer_ranks.to_ulong() == 0b0010010010);
    assert(output == rows.combine(w));
    rejects([&] {
        run_split(split,w,pair_eval,[](unsigned) -> std::array<float,768> {
            throw std::runtime_error("peer disconnected");
        });
    });
    ids[1]=ids[0];
    rejects([&] { route(plan,3,ids); });
    ids[1]=512;
    rejects([&] { route(plan,3,ids); });
    tensors.push_back(tensors.front());
    rejects([&] { place(tensors, {total*2,0,0}); });
    tensors.pop_back();
    tensors.back().ggml_type_id=11; // Q3_K has same byte length as IQ3_S
    rejects([&] { place(tensors, {total,0,0}); });
    tensors.back().ggml_type_id=21;
    tensors.back().byte_size--;
    rejects([&] { place(tensors, {total,0,0}); });
    tensors.pop_back();
    rejects([&] { place(tensors, {total,0,0}); });
}
