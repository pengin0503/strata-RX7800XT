// src/artifact/gguf_reader.cpp - the `strata-gguf` CLI.  The reader itself is header-only in
// include/strata/artifact/gguf_reader.hpp; this file is just the entry point, so it cannot drift
// from the library it exercises.
#include "strata/artifact/gguf_reader.hpp"

#ifndef STRATA_GGUF_MAIN_DISABLED
// The inspector reads only the header, never payload pages. No mapping hints or payload pointers are needed.
int main(int argc, char** argv) {
    if (argc < 2 || argc > 3 || (argc == 3 && std::strcmp(argv[2], "--check") != 0)) {
        std::printf("usage: gguf_reader <file.gguf> [--check]\n");
        return 2;
    }
    const bool check = argc == 3;
    try {
        strata::GgufFile g(argv[1]);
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
                const uint64_t nb = strata::tensor_payload_bytes(*t);
                if (!nb || t->offset % align || t->offset > payload_bytes || nb > payload_bytes - t->offset) {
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
            const auto* no = g.get("split.no");
            const auto* count = g.get("split.count");
            if (!g.get("general.architecture") && no && count && no->u > 0 && no->u < count->u) {
                std::printf("  architecture guard: skipped (check the first shard)\n");
            } else if (const auto err = strata::check_architecture(g); !err.empty()) {
                std::printf("  architecture guard: FAIL - %s\n", err.c_str());
                return 1;
            } else {
                std::printf("  architecture guard: PASS\n");
            }
            if (bad || unknown) return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 1;
    }
}
#endif // STRATA_GGUF_MAIN_DISABLED
