// src/artifact/gguf_reader.cpp - the `strata-gguf` CLI.  The reader itself is header-only in
// include/strata/artifact/gguf_reader.hpp; this file is just the entry point, so it cannot drift
// from the library it exercises.
#include "strata/artifact/gguf_reader.hpp"

#include <limits>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifndef STRATA_GGUF_MAIN_DISABLED
namespace {

#if defined(__linux__)
void advise_mapped_payload(const strata::GgufFile& g, bool sequential) noexcept {
    const auto& tensors = g.tensors();
    if (tensors.empty() || g.file_size() <= g.data_start()) return;
    const uint64_t payload = g.file_size() - g.data_start();
    if (payload < (2ULL << 20)) return;
    const uint8_t* p0 = g.tensor_data(tensors.front());
    if (p0 == nullptr || tensors.front().offset > payload) return;
    const uintptr_t p0_addr = reinterpret_cast<uintptr_t>(p0);
    if (tensors.front().offset > static_cast<uint64_t>(p0_addr)) return;
    const uintptr_t data_base = p0_addr - static_cast<uintptr_t>(tensors.front().offset);
    if (payload > static_cast<uint64_t>((std::numeric_limits<uintptr_t>::max)() - data_base)) return;
    const long ps = ::sysconf(_SC_PAGESIZE);
    const uintptr_t page_mask = (ps > 0 && (ps & (ps - 1)) == 0) ? (static_cast<uintptr_t>(ps) - 1u) : uintptr_t{4095u};
    const uintptr_t a0 = data_base & ~page_mask;
    const size_t len = static_cast<size_t>((data_base + static_cast<uintptr_t>(payload)) - a0);
#if defined(MADV_HUGEPAGE)
    (void) ::madvise(reinterpret_cast<void*>(a0), len, MADV_HUGEPAGE);
#endif
    if (sequential) {
        (void) ::madvise(reinterpret_cast<void*>(a0), len, MADV_SEQUENTIAL);
    }
}
#endif

// Overflow-safe tensor payload byte count using block geometry (el elements per by-byte block).
bool safe_tensor_bytes(const strata::TensorInfo& t, int el, int by, uint64_t& out_bytes) noexcept {
    if (el <= 0 || by <= 0 || t.shape.empty()) return false;
    uint64_t elems = 1;
    for (uint64_t d : t.shape) {
        if (d == 0 || elems > (std::numeric_limits<uint64_t>::max)() / d) return false;
        elems *= d;
    }
    if (elems % static_cast<uint64_t>(el) != 0) return false;
    const uint64_t blocks = elems / static_cast<uint64_t>(el);
    if (blocks > (std::numeric_limits<uint64_t>::max)() / static_cast<uint64_t>(by)) return false;
    out_bytes = blocks * static_cast<uint64_t>(by);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: gguf_reader <file.gguf> [--check]\n");
        return 2;
    }
    const bool check = (argc > 2 && std::strcmp(argv[2], "--check") == 0);
    try {
        strata::GgufFile g(argv[1]);
#if defined(__linux__)
        advise_mapped_payload(g, check);
#endif
        const auto& tensors = g.tensors();
        std::printf("%s\n", argv[1]);
        std::printf("  version %u   tensors %zu   metadata %zu   data_start %llu   size %llu\n", g.version(),
                    tensors.size(), g.metadata().size(), (unsigned long long)g.data_start(),
                    (unsigned long long)g.file_size());

        if (check) {
            size_t n_blk = 0;
            uint64_t n_q2_0 = 0, n_bf16 = 0, n_f32 = 0;
            std::vector<const strata::TensorInfo*> ordered;
            ordered.reserve(tensors.size());
            for (const auto& t : tensors) {
                if (t.name.starts_with("blk.")) ++n_blk;
                if (t.type == 42u) ++n_q2_0;
                else if (t.type == 30u) ++n_bf16;
                else if (t.type == 0u) ++n_f32;
                ordered.push_back(&t);
            }
            std::printf("  blk.* tensors %zu   globals %zu\n", n_blk, tensors.size() - n_blk);
            std::printf("  Q2_0 %llu   BF16 %llu   F32 %llu\n", (unsigned long long)n_q2_0,
                        (unsigned long long)n_bf16, (unsigned long long)n_f32);

            std::sort(ordered.begin(), ordered.end(), [](const strata::TensorInfo* a, const strata::TensorInfo* b) {
                return a->offset < b->offset;
            });
            const uint64_t payload_bytes =
                (g.file_size() >= g.data_start()) ? (g.file_size() - g.data_start()) : 0u;
            const uint64_t align = g.alignment() ? g.alignment() : 32u;
            size_t bad = 0, unknown = 0;
            for (size_t i = 0; i < ordered.size(); ++i) {
#if defined(__GNUC__) || defined(__clang__)
                if (i + 4 < ordered.size()) __builtin_prefetch(ordered[i + 4], 0, 1);
#endif
                const auto* t = ordered[i];
                int el = 0, by = 0;
                if (!strata::block_geometry(t->type, el, by)) {
                    ++unknown;
                    continue;
                }
                uint64_t nb = 0;
                if (!safe_tensor_bytes(*t, el, by, nb) || t->offset > payload_bytes || nb > payload_bytes - t->offset) {
                    ++bad;
                    continue;
                }
                const uint64_t next_off = (i + 1 < ordered.size() && ordered[i + 1]->offset <= payload_bytes)
                                              ? ordered[i + 1]->offset
                                              : payload_bytes;
                const uint64_t end = next_off - t->offset;
                if (end < nb || (end - nb) >= align) ++bad;
            }
            std::printf("  geometry bracket: %zu out of range, %zu types unknown\n", bad, unknown);
            const std::string err = strata::check_architecture(g);
            if (err.empty()) {
                std::printf("  architecture guard: PASS\n");
            } else {
                std::printf("  architecture guard: FAIL - %s\n", err.c_str());
            }
            if (bad) return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 1;
    }
}
#endif // STRATA_GGUF_MAIN_DISABLED
