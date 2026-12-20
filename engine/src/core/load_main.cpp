// src/core/load_main.cpp - `strata-load`: the expert arena load, measurable at any scale.
//
// P2.S1 gives this a target (<= 60 s cold, <= 10 s warm for 33.97 GB) and a method (8 threads, 16 MB chunks,
// a checksum per layer).  The size is a FLAG rather than hard-coded because the honest way to measure a 34 GB
// load is to measure a smaller one first and project - and because pinning 34 GB evicts every page of page
// cache on the machine, which is not something a test should do while other work is running.
#include "strata/core/pinned.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>

int main(int argc, char** argv) {
    std::string path;
    uint64_t layers = 2;
    int threads = 8;
    uint64_t chunk = 16ull << 20;
    uint64_t blob_bytes = 1382400;      // architecture §3.2, asserted by tools/pack_layer.py
    uint64_t blobs_per_layer = 512;
    bool pin = true;
    bool stream = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        auto parse_u64 = [](const char* s, uint64_t lo, uint64_t hi, uint64_t& out) -> bool {
            if (!s) return false;
            while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r' || *s == '\f' || *s == '\v') ++s;
            if (*s == '\0' || *s == '-') return false;
            errno = 0;
            char* end = nullptr;
            const unsigned long long v = std::strtoull(s, &end, 10);
            if (errno != 0 || end == s || *end != '\0' || v < lo || v > hi) return false;
            out = static_cast<uint64_t>(v);
            return true;
        };
        if (a == "--file") path = val();
        else if (a == "--layers") {
            if (!parse_u64(val(), 1, 4096, layers)) {
                std::fprintf(stderr, "--layers must be an integer in 1..4096\n");
                return 2;
            }
        } else if (a == "--threads") {
            uint64_t tv = 0;
            if (!parse_u64(val(), 1, 1024, tv)) {
                std::fprintf(stderr, "--threads must be an integer in 1..1024\n");
                return 2;
            }
            threads = static_cast<int>(tv);
        } else if (a == "--chunk-mb") {
            uint64_t mb = 0;
            if (!parse_u64(val(), 1, 16384, mb)) {
                std::fprintf(stderr, "--chunk-mb must be an integer in 1..16384\n");
                return 2;
            }
            chunk = mb << 20;
        } else if (a == "--no-pin") pin = false;
        else if (a == "--stream") stream = true;
        else if (a == "--help" || a == "-h") {
            std::printf("usage: strata-load --file experts.bin [--layers N] [--threads N] [--chunk-mb N]\n"
                        "                   [--no-pin] [--stream]\n");
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    if (path.empty()) { std::fprintf(stderr, "--file is required\n"); return 2; }

    const uint64_t layer_bytes = blobs_per_layer * blob_bytes;
    if (layers > std::numeric_limits<uint64_t>::max() / layer_bytes) {
        std::fprintf(stderr, "requested arena size overflows 64-bit byte count\n");
        return 2;
    }
    const uint64_t bytes = layers * layer_bytes;
    std::printf("expert arena: %llu layers x %llu blobs x %llu B = %.3f GiB\n", (unsigned long long) layers,
                (unsigned long long) blobs_per_layer, (unsigned long long) blob_bytes,
                (double) bytes / (1024.0 * 1024 * 1024));

    std::optional<strata::core::PinnedArena> arena;
    std::unique_ptr<uint8_t, decltype(&std::free)> raw_buf(nullptr, &std::free);
    uint8_t* dst = nullptr;
    if (pin) {
        arena.emplace(bytes);
        std::printf("backing: %s\n", arena->note.c_str());
        if (!arena->valid()) { std::fprintf(stderr, "arena allocation failed\n"); return 1; }
        dst = arena->data();
    } else {
        if (bytes > (std::numeric_limits<size_t>::max)()) {
            std::fprintf(stderr, "requested arena size exceeds size_t\n");
            return 2;
        }
        raw_buf.reset(static_cast<uint8_t*>(std::malloc(static_cast<size_t>(bytes))));
        if (!raw_buf) { std::fprintf(stderr, "malloc failed\n"); return 1; }
        dst = raw_buf.get();
        std::printf("backing: malloc, NOT pinned (--no-pin)\n");
    }

    const strata::core::LoadStats st =
        strata::core::load_experts(path, dst, blob_bytes, blobs_per_layer, layers, threads, chunk);
    if (!st.ok) {
        std::fprintf(stderr, "loading the experts failed: %s\n", st.error.empty() ? "unknown" : st.error.c_str());
        return 1;
    }

    std::printf("loaded %.3f GiB in %.3f s with %d threads and %llu MiB chunks  ->  %.2f GiB/s\n",
                (double) st.bytes / (1024.0 * 1024 * 1024), st.seconds, threads,
                (unsigned long long) (chunk >> 20), st.gib_per_second());
    std::printf("per-layer checksums (FNV-1a 64):\n");
    for (size_t i = 0; i < st.layer_checksums.size() && i < 4; ++i) {
        std::printf("  layer %zu  %016llx\n", i, (unsigned long long) st.layer_checksums[i]);
    }
    if (st.layer_checksums.size() > 4) {
        std::printf("  ... %zu more (all layers loaded)\n", st.layer_checksums.size() - 4);
    }
    if (stream) {
        // The bus is the ceiling, so measure it at the granularity the engine actually uses.  Printed as a
        // sweep rather than one number because "bandwidth" without a transfer size is not a specification.
        std::printf("\nexpert stream over the pinned arena (host -> device, one reused destination):\n");
        const uint64_t granularities[] = {blob_bytes, 16 * blob_bytes, 512 * blob_bytes, bytes};
        const char* names[] = {"1 blob (1.38 MB)", "16 blobs (22 MB)", "1 layer (707 MB)", "whole arena"};
        for (int i = 0; i < 4; ++i) {
            const uint64_t g = granularities[i];
            if (g > bytes) continue;
            const int iters = (int) (g >= bytes ? 3 : (bytes / g >= 8 ? 8 : 3));
            const strata::core::StreamStats ss =
                strata::core::stream_bandwidth(dst, (bytes / g) * g, g, iters);
            if (ss.seconds <= 0.0) continue;
            std::printf("  %-18s chunk %8.2f MB  %6.2f GB/s  (%.3f GiB in %.3f s)\n", names[i],
                        (double) g / 1e6, ss.gib_per_second() * 1.073741824,
                        (double) ss.bytes / (1024.0 * 1024 * 1024), ss.seconds);
        }
        // And what it means, using the design's own constants, stated with the assumption attached.
        const double best = 60.0;    // GB/s, replaced below by the measured best if it is larger
        (void) best;
        std::printf("\nper-token expert stream at E = 663.6 MB and hit rate h (VRAM-resident fraction):\n");
        std::printf("  %-8s %-14s %-14s %s\n", "h", "miss MB/token", "ms at 1 blob", "tok/s ceiling");
        const strata::core::StreamStats one = strata::core::stream_bandwidth(dst, blob_bytes, blob_bytes, 64);
        const double one_gbps = one.seconds > 0.0 ? one.gib_per_second() * 1.073741824 : 0.0;
        if (one_gbps <= 0.0) {
            std::fprintf(stderr, "warning: 1-blob stream bandwidth measurement failed\n");
        } else {
            for (double h : {0.0, 0.5, 0.833, 0.9, 0.95}) {
                const double miss_mb = (1.0 - h) * 663.6;
                const double ms = miss_mb / 1000.0 / one_gbps * 1000.0;
                std::printf("  %-8.3f %-14.1f %-14.2f %.1f\n", h, miss_mb, ms, ms > 0 ? 1000.0 / ms : 0.0);
            }
        }
        std::printf("  h = 0.167 is the design's constant; h = 0.833 is its complement, shown because the\n"
                    "  plan's E = 663.6 MB is the FULL expert set per token, so which fraction is cached is\n"
                    "  the question the number hinges on.\n");
    }

    // The projection is the number the phase's <= 60 s target is about, and it is printed as a projection
    // rather than as the result, because at --layers 2 this program has NOT loaded 33.97 GB.
    const double full = 33973862400.0;
    if (st.gib_per_second() > 0.0) {
        std::printf("projection for the full %.2f GiB at this rate: %.1f s\n", full / (1024.0 * 1024 * 1024),
                    full / (1024.0 * 1024 * 1024) / st.gib_per_second());
    } else {
        std::printf("projection for the full %.2f GiB at this rate: n/a\n", full / (1024.0 * 1024 * 1024));
    }
    return 0;
}
