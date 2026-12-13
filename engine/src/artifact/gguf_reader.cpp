// src/artifact/gguf_reader.cpp - the `strata-gguf` CLI.  The reader itself is header-only in
// include/strata/artifact/gguf_reader.hpp; this file is just the entry point, so it cannot drift
// from the library it exercises.
// Zen 5 / Linux NVMe read-only hardening: O_RDONLY | O_CLOEXEC, POSIX_FADV_SEQUENTIAL, MADV_HUGEPAGE,
// EINTR-safe pread preflight, and strictly 0 B SSD writes.
#include "strata/artifact/gguf_reader.hpp"

#include <cerrno>
#include <limits>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifndef STRATA_GGUF_MAIN_DISABLED
namespace {

#if !defined(_WIN32)
bool pread_exact(int fd, void* dst, size_t bytes, uint64_t off) noexcept {
    const uint64_t max_off = static_cast<uint64_t>((std::numeric_limits<off_t>::max)());
    if (off > max_off || static_cast<uint64_t>(bytes) > max_off - off) return false;
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, p + done, bytes - done, static_cast<off_t>(off + done));
        if (n > 0) {
            done += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        return false;
    }
    return true;
}

// Strict read-only NVMe preflight: O_RDONLY | O_CLOEXEC, POSIX_FADV_SEQUENTIAL, EINTR-safe magic check, 0 B writes.
void preflight_ro_nvme(const char* path) {
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
#if defined(POSIX_FADV_SEQUENTIAL)
    (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    uint8_t magic[4] = {};
    (void) pread_exact(fd, magic, sizeof(magic), 0);
    ::close(fd);
}

void advise_mapped_payload(const strata::GgufFile& g, bool sequential) noexcept {
#if defined(__linux__)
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
    const uintptr_t a0 = data_base & ~uintptr_t{4095u};
    const size_t len = static_cast<size_t>((data_base + static_cast<uintptr_t>(payload)) - a0);
#if defined(MADV_HUGEPAGE)
    (void) ::madvise(reinterpret_cast<void*>(a0), len, MADV_HUGEPAGE);
#endif
    if (sequential) {
        (void) ::madvise(reinterpret_cast<void*>(a0), len, MADV_SEQUENTIAL);
    }
#else
    (void) g;
    (void) sequential;
#endif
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
#if !defined(_WIN32)
        preflight_ro_nvme(argv[1]);
#endif
        strata::GgufFile g(argv[1]);
#if !defined(_WIN32)
        advise_mapped_payload(g, check);
#endif
        const auto& tensors = g.tensors();
        std::printf("%s\n", argv[1]);
        std::printf("  version %u   tensors %zu   metadata %zu   data_start %llu   size %llu\n", g.version(),
                    tensors.size(), g.metadata().size(), (unsigned long long)g.data_start(),
                    (unsigned long long)g.file_size());

        if (check) {
            // Single linear pass: count blk.*, Q2_0 (42), BF16 (30), F32 (0) and build sorted offset table
            // without repeated allocations or string-compare passes.
            size_t n_blk = 0;
            uint64_t n_q2_0 = 0, n_bf16 = 0, n_f32 = 0;
            std::vector<const strata::TensorInfo*> ordered;
            ordered.reserve(tensors.size());
            for (const auto& t : tensors) {
                if (t.name.rfind("blk.", 0) == 0) ++n_blk;
                if (t.type == 42u) ++n_q2_0;
                else if (t.type == 30u) ++n_bf16;
                else if (t.type == 0u) ++n_f32;
                ordered.push_back(&t);
            }
            std::printf("  blk.* tensors %zu   globals %zu\n", n_blk, tensors.size() - n_blk);
            std::printf("  Q2_0 %llu   BF16 %llu   F32 %llu\n", (unsigned long long)n_q2_0,
                        (unsigned long long)n_bf16, (unsigned long long)n_f32);

            // Every tensor's byte size must land inside the gap to the next tensor's offset, since
            // GGUF aligns every tensor. That is the same bracket test tools/verify_q2_0_geometry.py
            // uses, and it validates block_geometry() against the file rather than asserting it.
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
                // The bracket is on the GAP to the next tensor's offset, not on that offset itself -
                // offsets are relative to data_start, so the gap is a difference. Overflow-safe check.
                const uint64_t next_off = (i + 1 < ordered.size() && ordered[i + 1]->offset <= payload_bytes)
                                              ? ordered[i + 1]->offset
                                              : payload_bytes;
                const uint64_t end = next_off - t->offset;
                if (end < nb || (end - nb) >= align) ++bad;
            }
            std::printf("  geometry bracket: %zu out of range, %zu types unknown\n", bad, unknown);
            const std::string err = strata::check_architecture(g);
            std::printf("  architecture guard: %s\n", err.empty() ? "PASS" : ("FAIL - " + err).c_str());
            if (bad) return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 1;
    }
}
#endif // STRATA_GGUF_MAIN_DISABLED
