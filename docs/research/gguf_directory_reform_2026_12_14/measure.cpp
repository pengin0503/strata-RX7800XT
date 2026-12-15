// Standalone host-only comparison: see README.md. Allocation counters are thread-local and enabled only inside a sample.
#include "gguf_fixture.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <new>
#include <thread>

namespace {
struct Counts { size_t calls = 0, bytes = 0; };
thread_local bool measuring = false;
thread_local Counts allocations;
void* allocate(size_t n) {
    if (measuring) { ++allocations.calls; allocations.bytes += n; }
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
using Clock = std::chrono::steady_clock;
struct Sample { double us; Counts count; uint64_t digest; };
template<class F> Sample measure(F f) {
    allocations = {};
    const auto start = Clock::now();
    measuring = true;
    const uint64_t digest = f();
    measuring = false;
    const auto end = Clock::now();
    return {std::chrono::duration<double, std::micro>(end - start).count(), allocations, digest};
}
void report(const char* name, std::vector<Sample> samples) {
    std::sort(samples.begin(), samples.end(), [](auto a, auto b) { return a.us < b.us; });
    auto s = samples[samples.size()/2];
    std::cout << name << '\t' << s.us << '\t' << s.count.calls << '\t' << s.count.bytes << '\t' << s.digest << '\n';
}
struct Temp {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("strata-gguf-directory-" + std::to_string(Clock::now().time_since_epoch().count()));
    Temp() { std::filesystem::create_directory(path); }
    ~Temp() { std::filesystem::remove_all(path); }
};
}
void* operator new(size_t n) { return allocate(n); }
void* operator new[](size_t n) { return allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }
void operator delete[](void* p, size_t) noexcept { std::free(p); }

int main(int argc, char** argv) {
    int total = argc > 1 ? std::stoi(argv[1]) : 8192;
    int nshard = argc > 2 ? std::stoi(argv[2]) : 4;
    const char* env = std::getenv("STRATA_GGUF_HEADER_CACHE");
    const bool cache_enabled = !env || env[0] != '0';
    if (total < 16 || nshard < 1 || total % nshard) return 2;
    Temp temp;
    std::vector<std::string> paths, names;
    for (int s = 0; s < nshard; ++s) {
        std::vector<fixture::Kv> kv;
        if (nshard > 1) kv = fixture::split_keys(s, nshard, total);
        if (s == 0) kv.push_back(fixture::str("general.architecture", "qwen4exp"));
        std::vector<fixture::Tensor> tensors;
        for (int i = 0; i < total / nshard; ++i) {
            const int k = s * (total / nshard) + i;
            names.push_back("blk." + std::to_string(k) + (k % 7 ? ".ffn_gate_exps.weight" : ".q"));
            tensors.push_back({names.back(), {1}, 0, static_cast<uint8_t>(k)});
        }
        auto p = temp.path / ("shard" + std::to_string(s) + ".gguf");
        fixture::write(p, kv, tensors);
        paths.push_back(p.string());
    }
    if (cache_enabled) std::this_thread::sleep_for(std::chrono::seconds(4));
    { const strata::GgufModel warm(paths); if (!warm.find(names.back())) return 3; }
    std::vector<Sample> opens, queries, literals;
    for (int rep = 0; rep < 21; ++rep) {
        // Only model opening; the name and tensor payload function are exercised independently below.
        auto o = measure([&] { const strata::GgufModel model(paths); size_t at = 999;
            auto t = model.find(names.back(), &at);
            return t ? uint64_t(at) + 1 : uint64_t(0);
        });
        opens.push_back(o);
        const strata::GgufModel model(paths);
        queries.push_back(measure([&] {
            uint64_t sum = 0;
            for (int i = 0; i < 100000; ++i) {
                const auto& key = names[(i * 37u) % names.size()];
                size_t at = 999;
                if (const auto* t = model.find(key, &at)) sum += (at + 1) + t->offset;
            }
            return sum;
        }));
        literals.push_back(measure([&] {
            uint64_t sum = 0;
            for (int i = 0; i < 100000; ++i) {
                auto v = model.meta().get("general.architecture");
                const char* key = (i & 1) ? "blk.1.ffn_gate_exps.weight" : "blk.1.not_a_real_tensor.weight";
                auto t = model.find(key);
                sum += (v ? v->s.size() : 0) + (t ? t->offset + 1 : 0);
            }
            return sum;
        }));
    }
    report(cache_enabled ? "cached-open" : "uncached-open", opens);
    report("owned-string-query-100k", queries);
    report("literal-pair-100k", literals);
}
