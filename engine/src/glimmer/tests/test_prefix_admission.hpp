#pragma once
#include "../glimmer_continuous_batch_manager.hpp"
#include <cassert>
namespace strata::glimmer::tests {
inline void prefix_admission() {
    {
        chunked::ChunkedPrefillConfig cfg{};cfg.max_token_budget_per_step=3;cfg.max_decode_seqs_per_step=1;
        chunked::ChunkedPrefillScheduler s(cfg); assert(s.effective_token_budget()==3);
        assert(s.add_decode(1,0,5,3) && s.add_decode(2,0,1,8));
        auto a=s.schedule_next_step(),b=s.schedule_next_step(),c=s.schedule_next_step();
        assert(a.decode_seq_ids[0]==1 && b.decode_seq_ids[0]==2 && c.decode_seq_ids[0]==1);
        assert(a.decode_tokens==3 && b.decode_tokens==1 && c.decode_tokens==2 && !s.has_pending_work());
        cfg.max_prefill_seqs_per_step=1; chunked::ChunkedPrefillScheduler p(cfg);
        for (auto id:{1u,2u,3u}) assert(p.add_prefill(id,8,0,id==1?1:5));
        for(auto id:{2u,3u,2u,3u,2u,3u,1u,1u,1u}) assert(p.schedule_next_step().prefill_slices[0].seq_id==id);
        const chunked::SimulationRequestSpec spec{.seq_id=9,.is_prefill=true,.total_prompt_tokens=12,.suffix_start_offset=12,.arrival_step=400000,.decode_steps=3,.promote_to_decode=true};
        auto r=chunked::run_chunked_prefill_simulation(cfg,{&spec,1},400010);assert(r.all_passed() && r.total_scheduled_decode_tokens==3);
    }
    using namespace cont_batch;
    for (const size_t cap : {2u, 3u}) {
        radix::RadixPrefixCache r({.page_tokens=1, .max_pages=cap, .max_nodes=8});
        const std::vector<int32_t> a{1,2}, root{1}, b{1,3,4};
        const std::vector<kv::BlockId> pa{1,2}, pr{1}, pb{1,3,4};
        const auto child=r.insert_prefix(a,pa);
        assert(child.ok && r.pin_prefix(child.leaf_node_id));
        const auto parent=r.insert_prefix(root,pr);
        assert(parent.ok && !r.unpin_prefix(parent.leaf_node_id));
        assert(r.ref_count(child.leaf_node_id)==1 && r.pin_prefix(child.leaf_node_id));
        assert(r.unpin_prefix(child.leaf_node_id) && !r.is_evictable_leaf(child.leaf_node_id));
        assert(r.unpin_prefix(child.leaf_node_id));
        const auto next=r.insert_prefix(b,pb);
        assert(next.ok==(cap==3));
        if(cap==2) assert(r.match_prefix(a).matched_tokens==2 && next.freed_page_ids.empty());
        else assert(next.freed_page_ids==std::vector<kv::BlockId>{2} &&
                    r.match_prefix(b).matched_page_ids==pb);
        while(r.evict_lru_leaf()) {}
        assert(r.stats().alive_nodes==1 && !r.stats().used_pages);
    }
    {
        radix::RadixPrefixCache r({.page_tokens=1,.max_pages=3,.max_nodes=8});
        const std::vector<int32_t> a{1},b{2},c{3,4,5};
        const std::vector<kv::BlockId> pa{1},pb{2},pc{3,4,5};
        const auto left=r.insert_prefix(a,pa);
        assert(left.ok && r.pin_prefix(left.leaf_node_id) && r.insert_prefix(b,pb).ok);
        const auto refused=r.insert_prefix(c,pc);
        assert(!refused.ok && refused.freed_page_ids.empty() && r.match_prefix(b).matched_page_ids==pb);
        assert(r.unpin_prefix(left.leaf_node_id) && r.insert_prefix(c,pc).ok);
    }
    ContinuousBatchConfig cfg{}; cfg.max_slots=2; cfg.max_kv_pages=4;
    cfg.watermark_free_pages=0; cfg.retain_prefix_cache=false;
    ContinuousBatchManager single(cfg);
    const std::vector<int32_t> first(128,1), ext(192,1);
    assert(single.submit_request(1,ext,0)); single.run_until_idle(4);
    assert(single.stats().peak_active_slots==1 && single.stats().peak_used_kv_pages==3 &&
           single.stats().min_free_kv_pages==1 && !single.used_kv_pages());
    ContinuousBatchManager pair(cfg);
    assert(pair.submit_request(1,first,0) && pair.submit_request(2,first,0));
    pair.run_until_idle(4);
    assert(pair.stats().peak_active_slots==2);
    cfg.retain_prefix_cache=true;
    ContinuousBatchManager reuse(cfg);
    assert(reuse.submit_request(1,first,0)); reuse.run_until_idle(4);
    assert(reuse.submit_request(2,ext,0)); reuse.run_until_idle(4);
    assert(reuse.stats().total_prefix_matched_tokens==128 &&
           reuse.stats().evicted_idle_cache_pages==0 && reuse.stats().total_prefill_tokens==192);
    assert(reuse.submit_request(3,ext,0)); reuse.run_until_idle(4);
    assert(reuse.stats().total_prefix_matched_tokens==320 && reuse.stats().total_prefill_tokens==192 &&
           reuse.stats().completed_requests==3 && reuse.flush_prefix_cache()==3);
    // A match ending inside a compressed four-page edge only needs two
    // of its pages. Pinning the entire edge permanently blocks the new suffix.
    ContinuousBatchManager fork(cfg);
    std::vector<int32_t> full(256,4), diverged=full;
    std::fill(diverged.begin()+128,diverged.end(),5);
    assert(fork.submit_request(1,full,0)); fork.run_until_idle(4);
    assert(fork.submit_request(2,diverged,0)); fork.run_until_idle(4);
    assert(fork.stats().completed_requests==2 && fork.stats().total_prefix_matched_tokens==128 &&
           fork.stats().evicted_idle_cache_pages==2 && fork.flush_prefix_cache()==4);

}
}
