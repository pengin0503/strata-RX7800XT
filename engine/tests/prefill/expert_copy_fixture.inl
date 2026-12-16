// Host fault injection into the production transfer helper (no device runtime).
namespace expert_copy_fixture {
using cudaStream_t = int*;
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaMemcpyHostToDevice = 1;
static int calls, failed_at;
static const char* cudaGetErrorString(int rc) { return rc == 7 ? "injected" : "wrong error"; }
static int next_status() { return ++calls == failed_at ? 7 : 0; }
static int cudaStreamSynchronize(cudaStream_t stream) { ++*stream; return 0; }
static int cudaMemcpyAsync(uint8_t* dst, const uint8_t* src, size_t bytes, int, cudaStream_t) {
    if (const int rc = next_status()) return rc;
    std::memcpy(dst, src, bytes);
    return 0;
}
static int cudaEventRecord(int* ev, cudaStream_t) {
    if (const int rc = next_status()) return rc;
    ++*ev;
    return 0;
}

#include "../../src/prefill/prefill_copy.inl"

struct Jobs {
    const uint8_t* data;
    int completed = 0;
    const uint8_t* wait(int) { return data; }
    int issued_one(int, cudaStream_t) {
        if (const int rc = next_status()) return rc;
        ++completed;
        return 0;
    }
};
struct Ring {
    Jobs* stager;
    uint8_t* stage_dev[1];
    int* copied[1];
    cudaStream_t copy;
};

static void check() {
    for (bool pinned : {false, true}) for (bool record : {false, true}) {
        const int steps = 1 + !pinned + record;
        for (int fail = 0; fail <= steps; ++fail) {
            calls = 0; failed_at = fail;
            uint8_t src = 93, dst = 0;
            int event = 0, stream = 0;
            Jobs jobs{&src};
            Ring m{&jobs, {&dst}, {&event}, &stream};
            std::string error;
            const bool ok = pf_submit_blob(m, 0, pinned ? &src : nullptr, pinned ? -1 : 2, 1, record, error);
            expect(ok == !fail && calls == (fail ? fail : steps), "stop at the exact failed call");
            expect(error.empty() == ok && (ok || error.find("injected") != std::string::npos), "report the failing status");
            expect(event == int(record && ok), "no event published after failure or in sparse mode");
            expect(jobs.completed == int(!pinned && (!fail || fail > 2)), "do not release host buffer on DMA failure");
            expect(dst == (fail == 1 ? 0 : src), "exact bytes on successful DMA");
            jobs.data = nullptr;
            expect(!pf_submit_blob(m, 0, nullptr, 0, 1, record, error), "no DMA from failed worker");
        }
    }
    int cs = 0, copy = 0, side = 0;
    { PrefillCopyGuard guard{&cs, &copy, &side}; guard.complete = true; }
    expect(cs == 0 && copy == 0 && side == 0, "successful path adds no synchronization");
    { PrefillCopyGuard guard{&cs, &copy, &side}; }
    expect(cs == 1 && copy == 1 && side == 1, "error drains borrowed buffers");
}
} // namespace expert_copy_fixture
