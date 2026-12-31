// Exercise the real serve scheduler with recurrent state and append-only global KV, without a GPU.
#include "ink_serve.h"
#if __has_include("strata/platform/host_helpers.hpp")
#include "strata/platform/host_helpers.hpp"
#else
#include "../../include/strata/platform/host_helpers.hpp"
#endif
#include <cstdlib>

namespace {
void require(bool ok) { if (!ok) std::abort(); }
class MockBackend final : public ink2::InkBackend {
    struct Checkpoint { std::vector<int32_t> prefix; uint64_t recurrent = 0; };
    const int V=std::getenv("INK_TEST_WIDE_VOCAB")?257:64;
    std::vector<int32_t> global[2];
    uint64_t recurrent[2] = {};
    int position[2] = {};
    Checkpoint prompt[2], shared[2];
    bool save(int s, int n, Checkpoint& ck) {
        require(position[s] == n);
        if (std::getenv("INK_TEST_NO_CHECKPOINT")) return false;
        ck.prefix.assign(global[s].begin(), global[s].begin() + n);
        ck.recurrent = recurrent[s];
        return true;
    }
    bool restore(int s, int n, const Checkpoint& ck) {
        if (ck.prefix.empty() || static_cast<int>(ck.prefix.size()) != n) return false;
        // A snapshot of recurrent state alone cannot repair overwritten global KV.
        require(global[s].size() >= ck.prefix.size());
        require(std::equal(ck.prefix.begin(), ck.prefix.end(), global[s].begin()));
        position[s] = n;
        recurrent[s] = ck.recurrent;
        return true;
    }
    // what a real backend's teardown does to the stack below main (CUDA / driver calls, free lists): it reuses the frames the serve loop had
#if defined(_MSC_VER)
    __declspec(noinline)
#else
    __attribute__((noinline))
#endif
    static void scribble_stack(int depth) {
        volatile unsigned char buf[16384];
        for (size_t i = 0; i < sizeof buf; ++i) buf[i] = 0xA5;
        if (depth > 0) scribble_stack(depth - 1);
        buf[0] = buf[sizeof buf - 1];
    }
public:
    // INK_TEST_SLOW_TEARDOWN_MS: the real backends take seconds to free a model after the serve loop returns (QUIT); the shutdown test uses this
    // to hold that window open while the client has already closed stdin, and the stack below main is overwritten as a real teardown does.
    ~MockBackend() override {
        if (std::getenv("INK_TEST_SLOW_TEARDOWN_MS")) {
            scribble_stack(16);
            std::this_thread::sleep_for(std::chrono::milliseconds(
                ::strata::platform::parse_env_int("INK_TEST_SLOW_TEARDOWN_MS", 0)));
        }
    }
    const char* backend_name() const noexcept override { return std::getenv("INK_TEST_VISION") ? "hip-mock" : "prefix-test"; }
    std::string device_info() const override { return "mock"; }
    ink2::BackendStats stats() const override { return {}; }
    bool init(const ink2::InkModelFile&, const ink2::BackendOpts&, std::string&) override { return true; }
    bool alloc_slot(int s, int, ink2::KvDtype, std::string&) override { reset_slot(s); return true; }
    void free_slot(int s) override { reset_slot(s); }
    void reset_slot(int s) override { global[s].clear(); recurrent[s] = 0; position[s] = 0; prompt[s] = {}; shared[s] = {}; }
    void snapshot_slot(int) override {}
    void rollback_slot(int, int) override { std::abort(); }
    bool selfcheck(std::string&) override { return true; }
    bool save_prompt_checkpoint(int s, int n) override { return save(s, n, prompt[s]); }
    bool restore_prompt_checkpoint(int s, int n) override { return restore(s, n, prompt[s]); }
    bool supports_shared_checkpoint() const override { return !std::getenv("INK_TEST_NO_CHECKPOINT"); }
    bool save_shared_checkpoint(int s, int n) override { return save(s, n, shared[s]); }
    bool restore_shared_checkpoint(int s, int n) override { return restore(s, n, shared[s]); }
    bool encode_image(const ink2::ImageRec& img, std::vector<float>& out, std::string&) override {
        out.resize(img.num_lm_tokens());
        for (size_t i = 0; i < out.size(); ++i) out[i] = img.pixel_values[i * 40 * 40 * 3];
        return true;
    }
    bool supports_candidates() const noexcept override { return std::getenv("INK_TEST_CANDIDATE"); }
    bool forward_batch_cand(const ink2::StepBatch& b, ink2::CandRows& out, std::string& err) override {
        const std::string mode = std::getenv("INK_TEST_CANDIDATE");
        if (mode=="safe") { out.retry_safe=true; return false; }
        if(mode=="must_not_run")std::abort();
        std::vector<float> logits(static_cast<size_t>(std::max(1,b.count_logits()))*V);
        require(forward_batch(b,logits.data(),nullptr,err));
        err="candidate step already modified KV";
        return false;
    }
    bool dspark_ready() const override { return std::getenv("INK_TEST_HOLD") || std::getenv("INK_TEST_WIDE_VOCAB"); }
    bool supports_sampled_spec() const noexcept override { return std::getenv("INK_TEST_WIDE_VOCAB"); }
    int dspark_spec_step_sampled(int,int32_t,int,int,float,int,float,float,uint64_t,uint64_t,int32_t*,int*,std::string&) override {
        std::abort(); // wide-K must never be silently narrowed by a fused path
    }
    int dspark_draft(int,int32_t,int,int,int32_t*,std::string&) override {
        if(std::getenv("INK_TEST_WIDE_VOCAB"))return 0;
        std::abort();
    }
    bool forward_batch(const ink2::StepBatch& b, float* logits, ink2::TapCapture*, std::string&) override {
        int row = 0;
        for (int i = 0; i < b.n_tokens; ++i) {
            int s = b.slot_ids[i], p = b.pos[i];
            require(position[s] == p);
            global[s].resize(p + 1);
            global[s][p] = b.token_ids[i];
            const int row_idx = b.img_embed_idx[i];
            const uint64_t val = row_idx < 0 ? b.token_ids[i] : (b.img_embeds[row_idx] > 0 ? 10 : 20);
            recurrent[s] = recurrent[s] * 131 + val;
            ++position[s];
            if (b.want_logits[i]) {
                std::fill(logits + row*V,logits+(row+1)*V,V==64?-10.0f:0.0f);
                if(V==64)logits[row*V+1+recurrent[s]%(V-2)]=10.0f;
                else logits[row*V+V-1]=-1000.f;
                ++row;
            }
        }
        return true;
    }
};
}
int main() {
    ink2::InkModelFile model;
    model.m.c.vocab_unpadded=std::getenv("INK_TEST_WIDE_VOCAB")?257:64;
    model.m.c.eos_token_id=model.m.c.vocab_unpadded-1;
    model.m.c.eot_token_id=model.m.c.eos_token_id;
    ink2::ServeConfig cfg;
    cfg.bopts.parallel = 2;
    cfg.bopts.chunk = 64;
    cfg.bopts.max_ctx = 32768;
    cfg.draft_mode=(std::getenv("INK_TEST_HOLD")||std::getenv("INK_TEST_WIDE_VOCAB"))?"auto":"off";
    if (const char* v = std::getenv("INK_TEST_VISION")) {
        cfg.vision_path = v;
        cfg.bopts.vision_reader = "gpu";
        cfg.bopts.chunk = 1;
        model.m.c.hidden = 1;
        model.m.c.image_token_id = 47;
    }
    if (const char* t = std::getenv("INK_TEST_TAIL_ROLE")) cfg.tail_role_token = std::atoll(t);   // --tail-role-token
    int rc;
    {
        MockBackend backend;
        rc = ink2::run_serve_loop(cfg, model, backend);
    }                                   // the backend is torn down here, as in ink_main.cpp
    ink2::leave_after_quit(rc);
}
