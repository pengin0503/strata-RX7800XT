// The draft layer stores plain K/V and has no QSA indexer. Price precisely
// the same format and capacity as the loader, including its ring fallback.
#include "strata/core/layer.hpp"
#include "strata/core/geometry.hpp"

#include <cstdint>
#include <cstdio>

using namespace strata::core;

int main() {
    const ModelGeometry g = kCompiledGeometry;
    int failed = 0;
    for (int fmt = 0; fmt < 3; ++fmt) {
        qsa_set_kv_int8(fmt == 1);
        qsa_set_kv_q4(fmt == 2);
        for (const int64_t cells : {int64_t{65536}, int64_t{1048576}}) {
            for (int mode = 0; mode < 3; ++mode) {
                qsa_set_kv_resident(mode == 0 ? 0 : 8192);
                const int64_t ring = mode == 0 ? 32896 : mode == 1 ? -1 : 32896;
                const auto old = qsa_state_bytes(g, cells, /*with_rope=*/false, ring);
                const auto next = mtp_kv_state_bytes(g, cells, ring);
                const int64_t pooled = mode == 2 ? 2 : cells / g.idx_block + 2;
                const auto expected = static_cast<uint64_t>(pooled + g.idx_block) * g.idx_key_dim * 4 + 16 +
                                      strata::kernels::QsaTokenLayout(g.n_head).words * sizeof(int32_t) + 16;
                if (old != next + expected) ++failed;
                std::printf("fmt=%d ctx=%lld mode=%d saved=%llu expect=%llu B\n", fmt, (long long) cells, mode,
                            (unsigned long long) (old - next), (unsigned long long) expected);
            }
        }
    }
    return failed ? 1 : 0;
}
