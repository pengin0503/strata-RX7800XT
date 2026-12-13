// Exercise the real LayerView without the loader's HIP/CUDA dependencies.
#include "strata/core/layout.hpp"

#include <array>
#include <cstdio>
#include <limits>
#include <string>
#include <thread>

namespace strata::core {
// A lookup records exactly what would have reached the loader's map.
static thread_local std::string observed;
static thread_local const WeightTable* owner;
static thread_local WeightRef result;
const WeightRef* WeightTable::find(const std::string& key) const {
    observed = key;
    owner = this;
    return key.find(".missing") != std::string::npos ? nullptr : &result;
}
}  // namespace strata::core

int main() {
    using namespace strata::core;
    const WeightTable tables[2];
    const std::string long_name(4096, 'z');
    const std::array<const char*, 8> suffixes = {nullptr, "", "hc_attn_down.weight", "missing", "ssm_a",
                                                long_name.c_str(), "ffn_gate_inp_shexp.weight", "attn_q.weight"};
    const std::array<int64_t, 8> layers = {0, 9, 10, 39, -1, std::numeric_limits<int64_t>::min(),
                                           std::numeric_limits<int64_t>::max(), 0};
    std::array<std::thread, 4> workers;
    std::array<int, 4> checked{};
    for (size_t i = 0; i < workers.size(); ++i) {
        workers[i] = std::thread([&, i] {
            for (int round = 0; round < 100; ++round) {
                for (size_t j = 0; j < layers.size(); ++j) {
                    const int64_t layer = layers[(j + i) % layers.size()];
                    for (const char* suffix : suffixes) for (const auto& table : tables) {
                        const LayerView v(table, layer);
                        const auto* w = v.get(suffix);
                        if (observed != v.name(suffix) || owner != &table ||
                            w != (observed.find(".missing") == std::string::npos ? &result : nullptr)) return;
                        ++checked[i];
                    }
                }
            }
        });
    }
    int total = 0;
    for (size_t i = 0; i < workers.size(); ++i) {
        workers[i].join();
        total += checked[i];
    }
    std::printf("layer lookup: %d checks\n", total);
    return total == 51200 ? 0 : 1;
}
