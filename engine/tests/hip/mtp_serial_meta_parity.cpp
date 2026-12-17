// Mapped metadata is overwritten between graph launches exactly as in MTP.
// Compare with independent scalar host record staging; no model required.
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>

#define CHECK(e) do { if (!(e)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #e); return 1; } } while (0)
#define HIP(e) CHECK((e) == hipSuccess)

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || !devices) return 77;
    hipDeviceProp_t p{};
    HIP(hipGetDeviceProperties(&p, 0));
    if (p.warpSize != 32 || !strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1101")) return 77;

    constexpr int32_t poison = 0x5a5a5a5a;
    int32_t *host = nullptr, *mapped = nullptr, *tok = nullptr, *step = nullptr, *pos = nullptr;
    int32_t* packet = nullptr;
    HIP(hipMalloc(&packet, 10 * sizeof(int32_t)));
    hipStream_t stream;
    HIP(hipHostMalloc(&host, 10 * sizeof(int32_t), hipHostMallocMapped | hipHostMallocCoherent));
    HIP(hipHostGetDevicePointer(reinterpret_cast<void**>(&mapped), host, 0));
    HIP(hipMalloc(&tok, 8 * sizeof(int32_t)));
    HIP(hipMalloc(&step, 16 * 4 * sizeof(int32_t)));
    HIP(hipMalloc(&pos, 16 * 64 * sizeof(int32_t)));
    HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    for (int max_t : {2, 3, 4, 5, 6, 7, 8}) for (int heads : {16, 32, 64}) for (int rows = 1; rows <= max_t; ++rows) {
        hipGraph_t graph;
        hipGraphExec_t exec;
        HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        strata::kernels::mtp_serial_inputs(mapped + 2, mapped, rows, max_t, heads, tok, step, pos, stream);
        HIP(hipStreamEndCapture(stream, &graph));
        HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Change both the cell and the width without recapture. The last
        // replay shrinks from all drafts to one, so no continuation can write.
        const int cells[] = {0, 62, 63, 64, 32765, 1048570};
        for (int replay = 0; replay < 6; ++replay) {
            const int32_t base = cells[replay];
            const int drafts = replay == 5 ? 1 : max_t - 1 - (replay % (max_t - 1));
            host[0] = base;
            host[1] = drafts;
            for (int i = 0; i < 8; ++i) host[2 + i] = (base + 7937 * i) % 248320;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            std::array<int32_t, 8> ht, rt;
            std::array<int32_t, 16 * 4> hs, rs;
            std::array<int32_t, 16 * 64> hp, rp;
            rt.fill(poison); rs.fill(poison); rp.fill(poison);
            HIP(hipMemsetAsync(tok, 0x5a, sizeof ht, stream));
            HIP(hipMemsetAsync(step, 0x5a, sizeof hs, stream));
            HIP(hipMemsetAsync(pos, 0x5a, sizeof hp, stream));
            HIP(hipGraphLaunch(exec, stream));
            HIP(hipMemcpyAsync(ht.data(), tok, sizeof ht, hipMemcpyDeviceToHost, stream));
            HIP(hipMemcpyAsync(hs.data(), step, sizeof hs, hipMemcpyDeviceToHost, stream));
            HIP(hipMemcpyAsync(hp.data(), pos, sizeof hp, hipMemcpyDeviceToHost, stream));
            HIP(hipStreamSynchronize(stream));
            auto stage = [&](int i, int32_t cell) {
                rs[i * 4] = cell;
                rs[i * 4 + 1] = rs[i * 4 + 3] = cell + 1;
                rs[i * 4 + 2] = (cell + 1) / 4;
                std::fill_n(rp.begin() + i * heads, heads, cell);
            };
            for (int i = 0; i < rows; ++i) { rt[i] = host[2 + i]; stage(i, base + i); }
            for (int j = 1; j < drafts; ++j) stage(max_t + j - 1, base + rows + j - 1);
            CHECK(rt == ht && rs == hs && rp == hp);
            if (heads == 16 && drafts == 1) {
                // E-4 uses the same one-step group on a device packet
                // ahead of the capture, rather than a mapped host read.
                HIP(hipMemcpyAsync(packet, host, (2+rows)*sizeof(int32_t), hipMemcpyHostToDevice, stream));
                HIP(hipMemsetAsync(tok, 0x5a, sizeof ht, stream));
                HIP(hipMemsetAsync(step, 0x5a, sizeof hs, stream));
                HIP(hipMemsetAsync(pos, 0x5a, sizeof hp, stream));
                strata::kernels::mtp_serial_inputs(packet+2, packet, rows, max_t, heads, tok, step, pos, stream);
                HIP(hipMemcpyAsync(ht.data(), tok, sizeof ht, hipMemcpyDeviceToHost, stream));
                HIP(hipMemcpyAsync(hs.data(), step, sizeof hs, hipMemcpyDeviceToHost, stream));
                HIP(hipMemcpyAsync(hp.data(), pos, sizeof hp, hipMemcpyDeviceToHost, stream));
                HIP(hipStreamSynchronize(stream));
                CHECK(rt == ht && rs == hs && rp == hp);
            }
        }
        HIP(hipGraphExecDestroy(exec));
        HIP(hipGraphDestroy(graph));
    }
    HIP(hipStreamDestroy(stream));
    HIP(hipFree(packet));
    HIP(hipFree(pos)); HIP(hipFree(step)); HIP(hipFree(tok)); HIP(hipHostFree(host));
    std::puts("630 HIP graph replays plus Swift E-4 device packets: exact MTP metadata");
}
