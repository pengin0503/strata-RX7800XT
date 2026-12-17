// src/artifact/gguf_reader.cpp - the `strata-gguf` CLI.  The reader itself is header-only in
// include/strata/artifact/gguf_reader.hpp; this file is just the entry point, so it cannot drift
// from the library it exercises.
#include "strata/artifact/gguf_reader.hpp"

#ifndef STRATA_GGUF_MAIN_DISABLED
namespace {

struct OffsetEntry {
    uint64_t offset;
    size_t index;
};

inline uint64_t payload_bytes_from_geometry(const strata::TensorInfo& t, int el, int by) noexcept {
    if (el <= 0 || by <= 0 || t.shape.empty()) return 0;
    const uint64_t be = static_cast<uint64_t>(el);
    const uint64_t bb = static_cast<uint64_t>(by);
    if (t.shape[0] % be != 0) return 0;
    const uint64_t elements = t.elements();
    if (elements == 0 || (elements % be) != 0) return 0;
    const uint64_t blocks = elements / be;
    if (blocks > (std::numeric_limits<uint64_t>::max)() / bb) return 0;
    return blocks * bb;
}

inline bool is_aligned_offset(uint64_t offset, uint64_t align, bool align_is_pot) noexcept {
    if (align == 0) return false;
    return align_is_pot ? ((offset & (align - 1)) == 0) : ((offset % align) == 0);
}

inline void check_tensor_bracket(const strata::TensorInfo& t, uint64_t next_tensor_offset, bool has_next,
                                 uint64_t payload_bytes, uint64_t align, bool align_is_pot,
                                 size_t& bad, size_t& unknown) noexcept {
    int el = 0, by = 0;
    if (!strata::block_geometry(t.type, el, by)) {
        ++unknown;
        return;
    }
    const uint64_t nb = payload_bytes_from_geometry(t, el, by);
    if (!nb || !is_aligned_offset(t.offset, align, align_is_pot) ||
        t.offset > payload_bytes || nb > payload_bytes - t.offset) {
        ++bad;
        return;
    }
    const uint64_t next_off = (has_next && next_tensor_offset <= payload_bytes)
                                  ? next_tensor_offset
                                  : payload_bytes;
    if (next_off < t.offset) {
        ++bad;
        return;
    }
    const uint64_t end = next_off - t.offset;
    if (end < nb || (end - nb) >= align) ++bad;
}

} // namespace

// The inspector reads only the header, never payload pages. Use OnPayload mapping so warm
// header-cache hits skip eager payload mmap/madvise overhead.
int main(int argc, char** argv) {
    if (argc < 2 || argc > 3 || argv == nullptr || argv[1] == nullptr || argv[1][0] == '\0' ||
        (argc == 3 && (argv[2] == nullptr || std::strcmp(argv[2], "--check") != 0))) {
        std::printf("usage: gguf_reader <file.gguf> [--check]\n");
        return 2;
    }
    const bool check = argc == 3;
    try {
        strata::GgufFile g(argv[1], strata::GgufFile::Mapping::OnPayload);
        const auto& tensors = g.tensors();
        std::printf("%s\n", argv[1]);
        std::printf("  version %u   tensors %zu   metadata %zu   data_start %llu   size %llu\n", g.version(),
                    tensors.size(), g.metadata().size(), (unsigned long long)g.data_start(),
                    (unsigned long long)g.file_size());

        if (check) {
            const size_t n = tensors.size();
            size_t n_blk = 0;
            uint64_t n_q2_0 = 0, n_bf16 = 0, n_f32 = 0;
            bool offsets_sorted = true;
            uint64_t prev_offset = 0;
            for (size_t i = 0; i < n; ++i) {
                const auto& t = tensors[i];
                if (t.name.starts_with("blk.")) ++n_blk;
                switch (t.type) {
                case 42u: ++n_q2_0; break;
                case 30u: ++n_bf16; break;
                case 0u:  ++n_f32;  break;
                default: break;
                }
                if (i > 0 && t.offset < prev_offset) offsets_sorted = false;
                prev_offset = t.offset;
            }
            std::printf("  blk.* tensors %zu   globals %zu\n", n_blk, n - n_blk);
            std::printf("  Q2_0 %llu   BF16 %llu   F32 %llu\n", (unsigned long long)n_q2_0,
                        (unsigned long long)n_bf16, (unsigned long long)n_f32);

            const uint64_t payload_bytes =
                (g.file_size() >= g.data_start()) ? (g.file_size() - g.data_start()) : 0u;
            const uint64_t align = g.alignment() ? g.alignment() : 32u;
            const bool align_is_pot = (align & (align - 1)) == 0;
            size_t bad = 0, unknown = 0;

            if (offsets_sorted) {
                // Fast path: most GGUF files store tensors in non-decreasing offset order.
                // Validate directly in sequential memory order with zero heap allocation or sort.
                for (size_t i = 0; i < n; ++i) {
                    const bool has_next = (i + 1 < n);
                    const uint64_t next_off = has_next ? tensors[i + 1].offset : payload_bytes;
                    check_tensor_bracket(tensors[i], next_off, has_next, payload_bytes, align, align_is_pot,
                                         bad, unknown);
                }
            } else {
                // Fallback for out-of-order tensor directories: sort compact (offset, index) pairs
                // to avoid pointer chasing during std::sort.
                std::vector<OffsetEntry> ordered;
                ordered.reserve(n);
                for (size_t i = 0; i < n; ++i) ordered.push_back(OffsetEntry{tensors[i].offset, i});
                std::sort(ordered.begin(), ordered.end(), [](const OffsetEntry& a, const OffsetEntry& b) {
                    return a.offset < b.offset || (a.offset == b.offset && a.index < b.index);
                });
                for (size_t i = 0; i < n; ++i) {
#if defined(__GNUC__) || defined(__clang__)
                    if (i + 4 < n) __builtin_prefetch(&tensors[ordered[i + 4].index], 0, 1);
#endif
                    const bool has_next = (i + 1 < n);
                    const uint64_t next_off = has_next ? ordered[i + 1].offset : payload_bytes;
                    check_tensor_bracket(tensors[ordered[i].index], next_off, has_next, payload_bytes,
                                         align, align_is_pot, bad, unknown);
                }
            }

            std::printf("  geometry bracket: %zu out of range, %zu types unknown\n", bad, unknown);
            const auto* no = g.get("split.no");
            const auto* count = g.get("split.count");
            const bool non_first_shard = !g.get("general.architecture") &&
                                         no && strata::meta_is_int_type(no->type) &&
                                         count && strata::meta_is_int_type(count->type) &&
                                         no->u > 0 && no->u < count->u;
            if (non_first_shard) {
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
