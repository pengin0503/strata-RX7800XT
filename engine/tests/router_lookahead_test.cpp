// Exercise the actual asynchronous file-tier predictor, not a policy replica.
// The probe supplies deterministic logits and counts router evaluations.
#include "strata/core/expert_source.hpp"
#include "strata/core/foresight_swap.hpp"
#include <cassert>
#include <cstring>
#include <cstdio>
#include <cstdlib>

namespace {
std::atomic<int> projections{0},projected_rows{0};
constexpr int experts = 16, width = 8, layers = 5;
}
namespace strata::platform { void name_this_thread(const char*) {} }
namespace strata::aux_cpus { void pin_current_thread() {} }
namespace strata::kernels::cpu {
bool cpu_avx2_ok() { return true; }
bool cpu_avx1_ok() { return false; }
void bf16_rows_dot_multi(const uint16_t* weight, int n, int d, const float* x, int nt, float* out) {
    ++projections;projected_rows+=nt;
    assert(n==experts && d>=width && nt>=1 && nt<=32);
    for (int t = 0; t < nt; ++t) {
        const int first = (int(x[t * d]) + weight[0]) % n;
        for (int e = 0; e < n; ++e) out[t * n + e] = float(n - (n + e - first) % n);
    }
}
void bf16_rows_dot_multi_avx1(const uint16_t*, int, int, const float*, int, float*) { std::abort(); }
}
namespace strata::core {
void ForesightSwap::predict(ExpertSource*, int64_t, int32_t) { std::abort(); }
bool ExpertSource::copy_blob(int64_t, int64_t, uint8_t*) { std::abort(); }
bool ExpertSource::copy_blobs(const int32_t*, const int32_t*, uint8_t* const*, size_t) { std::abort(); }
#include "../src/core/router_lookahead.inl"
}

namespace {
struct Probe final : strata::core::ExpertSource {
    struct Row { int64_t layer; std::vector<int64_t> ids; std::vector<float> confidence; int ahead; };
    std::mutex mu;
    std::condition_variable cv;
    std::vector<Row> observed;
    bool hold = false, scored,throw_after_record=false;
    explicit Probe(bool s) : scored(s) {}
    const uint8_t* blob(int64_t, int64_t) override { std::abort(); }
    bool warms() const override { return true; }
    bool wants_scores() const override { return scored; }
    void warm(int64_t layer, const int64_t* ids, int64_t n) override {
        assert(!scored);
        record(layer, ids, nullptr, n, 0);
    }
    void warm_scored(int64_t layer, const int64_t* ids, const float* confidence, int64_t n, int ahead) override {
        assert(scored);
        record(layer, ids, confidence, n, ahead);
    }
    void record(int64_t layer, const int64_t* ids, const float* confidence, int64_t n, int ahead) {
        Row row{layer, {}, {}, ahead};
        for (int64_t i = 0; i < n; ++i) {
            row.ids.push_back(ids[i]);
            if (confidence) row.confidence.push_back(confidence[i]);
        }
        std::unique_lock<std::mutex> lk(mu);
        observed.push_back(std::move(row));
        cv.notify_one();
        assert(cv.wait_for(lk, std::chrono::seconds(5), [&] { return !hold; }));
        if(throw_after_record)throw std::runtime_error("injected predictor exception");
    }
    void wait(size_t n) {
        std::unique_lock<std::mutex> lk(mu);
        assert(cv.wait_for(lk, std::chrono::seconds(5), [&] { return observed.size() >= n; }));
    }
};
}

int main() {
    for (bool scored : {false, true}) for (bool stats : {false, true}) {
        Probe p(scored);
        strata::core::RouterLookahead look;
        std::vector<std::vector<uint16_t>> weights;
        for (int l = 0; l < layers; ++l) weights.emplace_back(width * experts, uint16_t(l));
        std::string err;
        assert(look.start(std::move(weights), width, experts, 2, &p, err));
        look.set_depth(4);
        if (stats) look.enable_stats(layers);
        float x[8 * width]{};
        int32_t slots[layers * experts]{};
        // Only layer 2 has misses. A pending replacement may not overwrite
        // its activation or captured residency while layer 1 is blocked.
        slots[2 * experts + 2] = slots[2 * experts + 3] = slots[2 * experts + 4] = -1;
        x[width] = 1;
        p.hold = true;
        projections = 0;
        look.submit(0, x, 2, slots);
        p.wait(1);
        std::fill_n(slots, layers * experts, 0);
        look.submit(1, x, 8, slots);  // superseded while layer 1 is held
        x[0] = 11;
        look.submit(3, x, 1, nullptr);
        x[0] = 0;
        { std::lock_guard<std::mutex> lk(p.mu); p.hold = false; }
        p.cv.notify_one();
        p.wait(5);
        look.set_foresight(nullptr); // wait for the final worker epilogue
        assert(look.skipped() == 1 && look.predicted() == 5);
        assert(p.observed.size() == 5 && p.observed[0].ids.empty() && p.observed[2].ids.empty() &&
               p.observed[3].ids.empty());
        const auto& hit = p.observed[1];
        assert(hit.layer == 2 && hit.ids == std::vector<int64_t>({2,3,4}));
        assert(p.observed[4].ids == std::vector<int64_t>({15,0}));
        if (scored) {
            assert(hit.ahead == 2 && hit.confidence == std::vector<float>({.5f,.5f,.25f}));
            assert(p.observed[4].ahead == 1 && p.observed[4].confidence == std::vector<float>({1.f,.5f}));
        } else assert(hit.confidence.empty());
        assert(projections == 2); // not 5: three layer snapshots were entirely resident
        // Alternate buffer ownership repeatedly, changing live token counts and
        // restoring an all-miss table after the no-residency submission.
        std::fill_n(slots, layers * experts, -1);
        for (int i = 0; i < 24; ++i) {
            const int n = i % 8 + 1;
            for (int t = 0; t < n; ++t) x[width * t] = float((i + t) % experts);
            look.submit(3, x, n, i % 2 ? slots : nullptr);
            p.wait(6 + i);
            const auto& ids = p.observed.back().ids;
            assert(int(ids.size()) == n + 1);
            for (int j = 0; j <= n; ++j) assert(ids[j] == (i + j + 4) % experts);
        }
    }
    auto flag=[](const char* name,bool on){
#if defined(_WIN32)
        _putenv_s(name,on?"1":"0");
#else
        setenv(name,on?"1":"0",1);
#endif
    };
    flag("STRATA_LOOKAHEAD_ALL_ROWS",true);
    std::vector<int64_t> expected_ids;
    std::vector<float> expected_conf;
    for(bool dedup:{false,true}){
        flag("STRATA_LOOKAHEAD_DUP_ROWS",dedup);
        Probe p(true);strata::core::RouterLookahead look;std::string err;
        const int odd=9;
        std::vector<std::vector<uint16_t>> routers(7);
        for(int l:{1,3,5})routers[l].assign(odd*experts,(uint16_t)l);
        assert(look.start(std::move(routers),odd,experts,2,&p,err));
        look.set_depth(6);look.enable_stats(7);
        std::vector<float> x(16*odd,0.0f);
        for(int i=0;i<16;++i)x[i*odd]=float(i%4);
        projections=projected_rows=0;
        look.submit(INT64_MAX,x.data(),16,nullptr);
        look.submit(-2,x.data(),16,nullptr);
        look.submit(0,x.data(),16,nullptr);p.wait(3);look.set_foresight(nullptr);
        assert(projections==3 && projected_rows==(dedup?12:48));
        assert(p.observed[0].layer==1 && p.observed[1].layer==3 && p.observed[2].layer==5);
        assert(p.observed[2].ahead==5 && p.observed[2].confidence[0]==1.f/16.f);
        if(!dedup){expected_ids=p.observed[0].ids;expected_conf=p.observed[0].confidence;}
        else assert(p.observed[0].ids==expected_ids && p.observed[0].confidence==expected_conf);
        // Exact all-resident path still publishes empty predictions without
        // projecting or borrowing caller activation bytes.
        std::vector<int32_t> resident(7*experts,0);
        look.submit(0,x.data(),16,resident.data());p.wait(6);
        assert(projected_rows==(dedup?12:48) && p.observed[5].ids.empty());
    }
    {
        Probe p(false);strata::core::RouterLookahead look;std::string err;
        std::vector<std::vector<uint16_t>> routers(2,std::vector<uint16_t>(width*experts));
        assert(look.start(std::move(routers),width,experts,2,&p,err));
        p.throw_after_record=true;float x[width]{};
        look.submit(0,x,1,nullptr);p.wait(1);look.set_foresight(nullptr);
        // If the worker throws after setting busy, detach must not hang.
        look.submit(0,x,1,nullptr);
    }
    flag("STRATA_LOOKAHEAD_ALL_ROWS",false);flag("STRATA_LOOKAHEAD_DUP_ROWS",false);
    std::puts("router duplicate projections 48 -> 12 rows, odd-width and sparse-depth predictions exact");
    std::puts("router_lookahead_test: PASS");
}
