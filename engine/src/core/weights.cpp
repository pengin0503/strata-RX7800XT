// src/core/weights.cpp - the dense-weight loader.  See the header for the engine-vs-pack distinction.
#include "strata/core/weights.hpp"
#include <vector>
#include <cmath>

#include "strata/core/weights_widen.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/platform/memory.hpp"

#include <cinttypes>
#include <cuda_runtime.h>

#include <chrono>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::core {
namespace {

// Two pinned DMA slots and one shared pageable CPU conversion input (scratch is never read by the GPU).
// Overlaps NVMe/page-cache fread + Zen 5 conversion with async PCIe H2D DMA to RX 7800 XT VRAM.
constexpr uint64_t CHUNK = 4ull << 20;
// R07: minimum FP16 source span (64 KiB = 32,768 scales) to offload Conv::WidenF16 to GPU.
// Smaller planes stay on CPU to avoid kernel launch overhead and keep batch coalescing.
constexpr uint64_t kGpuWidenMinSrcBytes = 64ull << 10;
constexpr uint64_t kDefaultPrefaultWindow = 64ull << 20;  // 64 MiB bounded lookahead to prevent page-cache/SSD thrash

/// Compute bounded zero-SSD-wear read-ahead window for POSIX prefaulting.
/// Default is bounded to 64 MiB (and <= 1/8 of physical RAM when known) so startup never floods
/// host RAM or triggers swap thrashing; opt-in STRATA_WEIGHT_PREFAULT_MIB=0 disables prefaulting.
uint64_t prefault_window_bytes() {
    uint64_t cap = kDefaultPrefaultWindow;
    const char* env = std::getenv("STRATA_WEIGHT_PREFAULT_MIB");
    if (env != nullptr && env[0] != '\0') {
        char* endp = nullptr;
        const unsigned long long mib = std::strtoull(env, &endp, 10);
        if (endp != env) {
            if (mib == 0) return 0;
            const uint64_t max_mib = (std::numeric_limits<uint64_t>::max)() >> 20;
            cap = (mib > max_mib ? max_mib : (uint64_t) mib) << 20;
        }
    }
    const uint64_t phys = strata::platform::total_physical_memory();
    if (phys > 0) {
        const uint64_t eighth = phys / 8;
        if (eighth > 0 && cap > eighth) cap = eighth;
    }
    return cap;
}

inline void advise_sequential(std::FILE* f) {
#if defined(__linux__) && defined(POSIX_FADV_SEQUENTIAL)
    if (f != nullptr) (void) ::posix_fadvise(::fileno(f), 0, 0, POSIX_FADV_SEQUENTIAL);
#else
    (void) f;
#endif
}

struct FileGuard {
    std::FILE* f = nullptr;
    ~FileGuard() { close(); }
    void close() {
        if (f != nullptr) {
            std::fclose(f);
            f = nullptr;
        }
    }
    void reset(std::FILE* nf) {
        close();
        f = nf;
    }
};

struct PinnedGuard {
    void* p = nullptr;
    ~PinnedGuard() {
        if (p != nullptr) (void) cudaFreeHost(p);
    }
};

struct DevGuard {
    uint8_t* p = nullptr;
    ~DevGuard() {
        if (p != nullptr) (void) cudaFree(p);
    }
    uint8_t* release() {
        uint8_t* out = p;
        p = nullptr;
        return out;
    }
};

struct StreamGuard {
    cudaStream_t s = nullptr;
    StreamGuard() {
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            s = nullptr;
        }
    }
    ~StreamGuard() {
        if (s != nullptr) (void) cudaStreamDestroy(s);
    }
    cudaError_t sync() const {
        return cudaStreamSynchronize(s);
    }
};

struct EventPairGuard {
    cudaEvent_t ev[2] = {nullptr, nullptr};
    bool init() {
        return cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) == cudaSuccess &&
               cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) == cudaSuccess;
    }
    ~EventPairGuard() {
        for (cudaEvent_t e : ev) if (e != nullptr) (void) cudaEventDestroy(e);
    }
};

bool add_overflow_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > (std::numeric_limits<uint64_t>::max)() - b) return true;
    out = a + b;
    return false;
}

bool mul_overflow_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > (std::numeric_limits<uint64_t>::max)() / a) return true;
    out = a * b;
    return false;
}

bool align_up_u64(uint64_t v, uint64_t align, uint64_t& out) {
    if (align <= 1) { out = v; return false; }
    const uint64_t rem = v % align;
    if (rem == 0) { out = v; return false; }
    return add_overflow_u64(v, align - rem, out);
}

inline void prefetch_nta_read(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 0);
#else
    (void) p;
#endif
}

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

/// How a segment's bytes must be transformed on the way from the pack to the arena.
enum class Conv : int {
    Copy = 0,      ///< the bytes are already the engine form
    Bf16High = 1,  ///< f32 container holding a bf16 value: take the high 16 bits
    ToF16 = 2,     ///< f32 container holding an f16 value: a real round-to-nearest-even conversion
    WidenF16 = 3,  ///< fp16 bits to be held as f32: EXACT, and the reason this path exists at all
};

// Called for validated element-aligned offsets and chunk sizes.
uint64_t output_span(Conv conv, uint64_t input) {
    return conv == Conv::Copy ? input : conv == Conv::WidenF16 ? input * 2 : input / 2;
}

/// One contiguous run of a tensor's source span with a single destination range and one transform.
struct Seg {
    uint64_t src_off = 0;   ///< relative to the row's src_off
    uint64_t src_bytes = 0;
    uint64_t dst_off = 0;   ///< relative to the row's dst_off
    uint64_t dst_bytes = 0;
    Conv conv = Conv::Copy;
};

struct IndexRow {
    std::string name;
    int file = 0;
    WeightKind kind = WeightKind::Verbatim;
    uint64_t src_off = 0, src_bytes = 0, dst_off = 0, dst_bytes = 0;
    int64_t ne0 = 0, ne1 = 0;
    int code_bits = 0, code_bias = 0, group_elems = 0, codebook = 0, has_offset = 0;
    uint64_t codes_bytes = 0, scales_bytes = 0, offset_bytes = 0;
    int scales_fp16 = 0;
    int act_kind = 0;
    bool raw16 = false;   ///< plan v0.3 P6: already 16-bit in the file (kinds 4/5)
    Seg segs[3];
    int n_segs = 0;
};

bool gpu_widen_f16_enabled() {
    const char* env = std::getenv("STRATA_GPU_WIDEN_F16");
    if (env == nullptr || env[0] == '\0') return true;
    return std::strcmp(env, "0") != 0;
}

bool can_gpu_widen(const IndexRow& r, const Seg& seg, bool gpu_widen_ready, uintptr_t arena_addr) {
    if (!gpu_widen_ready || seg.conv != Conv::WidenF16) return false;
    if (seg.src_bytes < kGpuWidenMinSrcBytes) return false;
    uint64_t dst_start = 0;
    if (add_overflow_u64(r.dst_off, seg.dst_off, dst_start)) return false;
    return (((arena_addr & 3u) + (dst_start & 3u)) & 3u) == 0;
}

constexpr const char* gpu_api_name(const char* cuda_name, const char* hip_name) noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    (void) cuda_name;
    return hip_name;
#else
    (void) hip_name;
    return cuda_name;
#endif
}

WeightRef make_weight_ref(const IndexRow& r, void* data, bool resident) {
    WeightRef wr;
    wr.data = data;
    wr.resident = resident;
    wr.bytes = r.dst_bytes;
    wr.ne0 = r.ne0;
    wr.ne1 = r.ne1;
    wr.elements = r.ne0 * (r.ne1 > 0 ? r.ne1 : 1);
    wr.kind = r.kind;
    wr.code_bits = r.code_bits;
    wr.code_bias = r.code_bias;
    wr.group_elems = r.group_elems;
    wr.codebook_iq4nl = r.codebook != 0;
    wr.has_offset = r.has_offset != 0;
    wr.codes_bytes = r.codes_bytes;
    wr.scales_bytes = r.scales_bytes;
    wr.offset_bytes = r.offset_bytes;
    wr.src_off = r.src_off;
    wr.src_bytes = r.src_bytes;
    wr.file_id = r.file;
    wr.scales_fp16 = r.scales_fp16 != 0;
    wr.act_kind = r.act_kind;
    return wr;
}

const char* file_name(int id) {
    switch (id) {
        case 0: return "dense.bin";
        case 1: return "embd.bin";
        case 2: return "experts.bin";
        case 3: return "extra.bin";   // plan v0.3 P6: a native pack's float tensors that the base pack quantized
        default: return nullptr;
    }
}

bool read_at(std::FILE* f, uint64_t off, void* dst, size_t n, std::string& err, const char* what) {
    if (f == nullptr || (n > 0 && dst == nullptr)) {
        err = std::string(what) + ": invalid read arguments";
        return false;
    }
    if (n == 0) return true;
#if !defined(_WIN32)
    if (off > (uint64_t) (std::numeric_limits<off_t>::max)()) {
        err = std::string(what) + ": seek offset overflow";
        return false;
    }
    const int fd = ::fileno(f);
    if (fd < 0) { err = std::string(what) + ": invalid file descriptor"; return false; }
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n) {
        errno = 0;
        const ssize_t got = ::pread(fd, out + done, n - done, (off_t) (off + done));
        if (got > 0) {
            done += (size_t) got;
            continue;
        }
        if (got < 0 && errno == EINTR) continue;
        err = std::string(what) + ": short read";
        return false;
    }
    return true;
#else
    if (off > (uint64_t) (std::numeric_limits<long long>::max)()) {
        err = std::string(what) + ": seek offset overflow";
        return false;
    }
    if (_fseeki64(f, (long long) off, SEEK_SET) != 0) { err = std::string(what) + ": seek failed"; return false; }
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n) {
        errno = 0;
        const size_t got = std::fread(out + done, 1, n - done, f);
        done += got;
        if (done == n) break;
        if (std::ferror(f) && errno == EINTR) {
            std::clearerr(f);
            continue;
        }
        err = std::string(what) + ": short read";
        return false;
    }
    return true;
#endif
}

// The price walk needs only the first seven fields. Keep its permissive parser
// separate from load's strict 19-field validation.
bool pool_header(const char* line, int& align, uint64_t& pool, int* count = nullptr) {
    unsigned long long p = 0;
    int a = 0, tensors = 0;
    if (std::sscanf(line, "# align %d pool %llu tensors %d", &a, &p, &tensors) != 3) return false;
    pool = p;
    align = a;
    if (count) *count = tensors;
    return true;
}

bool pool_row(const char* line, char (&name)[256], uint64_t& bytes) {
    unsigned long long dst_bytes = 0, dummy = 0;
    int i1 = 0, i2 = 0;
    if (std::sscanf(line, "%255s %d %d %llu %llu %llu %llu", name, &i1, &i2, &dummy, &dummy, &dummy, &dst_bytes) != 7)
        return false;
    bytes = dst_bytes;
    return true;
}

}  // namespace

bool WeightTable::pool_bytes(const std::string& pack_dir, uint64_t& out, std::string& err,
                             const std::set<std::string>* skip) {
    const std::string path = pack_dir + "/index.txt";
    FileGuard f;
    f.reset(std::fopen(path.c_str(), "rb"));
    if (!f.f) { err = "cannot open " + path; return false; }
    char line[1024];
    out = 0;
    uint64_t pool = 0, compact = 0;
    int align = 0;
    while (std::fgets(line, sizeof line, f.f)) {
        if (line[0] == '#') {
            pool_header(line, align, pool);
            continue;
        }
        if (skip == nullptr) continue;
        char name[256] = {0};
        uint64_t dst_bytes = 0;
        if (!pool_row(line, name, dst_bytes) || skip->count(name)) continue;
        const uint64_t a = align > 0 ? (uint64_t) align : 256;
        uint64_t aligned = 0;
        if (align_up_u64(dst_bytes, a, aligned) || add_overflow_u64(compact, aligned, compact)) {
            err = "index.txt: compacted pool size overflow in " + path;
            return false;
        }
    }
    if (pool == 0) { err = "no '# align ... pool ...' header in " + path; return false; }
    out = skip ? compact : pool;
    return true;
}

bool SplitPoolIndex::prepare(const std::string& pack_dir, const std::set<std::string>& skip,
                             std::vector<std::vector<std::string>>& rows) {
    *this = {};
    SplitPoolIndex next;
    next.path_ = pack_dir + "/index.txt";
    FileGuard f;
    f.reset(std::fopen(next.path_.c_str(), "rb"));
    if (!f.f || std::fseek(f.f, 0, SEEK_END)) return false;
    const long size = std::ftell(f.f);
    if (size <= 0 || size > (1 << 20) || std::fseek(f.f, 0, SEEK_SET)) return false;
    next.snapshot_.reserve((size_t) size);
    next.prefix_.resize(rows.size() + 1);
    next.no_base_skip_ = skip.empty();
    next.first_ = (int64_t) rows.size();
    std::vector<std::vector<std::string>> layers(rows.size());
    std::set<std::string> seen;
    int align = 0, count = 0;
    char line[1024], name[256];
    while (std::fgets(line, sizeof line, f.f)) {
        const size_t len = std::strlen(line);
        if (len == 0 || (len == sizeof line - 1 && line[len - 1] != '\n') ||
            next.snapshot_.size() + len > (size_t) size) return false;
        next.snapshot_.append(line, len);
        if (*line == '#') {
            int a = 0;
            uint64_t p = 0;
            errno = 0;
            if (pool_header(line, a, p, &count)) {
                if (next.pool_ || !p || a <= 0 || count <= 0 || errno == ERANGE ||
                    p == (std::numeric_limits<uint64_t>::max)()) return false;
                next.pool_ = p;
                align = a;
            }
            continue;
        }
        uint64_t bytes = 0, aligned = 0;
        errno = 0;
        if (!next.pool_ || !pool_row(line, name, bytes) || errno == ERANGE) return false;
        const auto [it, unique] = seen.emplace(name);
        if (!unique) return false;
        if (skip.count(*it)) continue;
        // Align each row independently, just as pool_bytes does. If even the whole
        // compact sum fits, every subset and every prefix sum fits as well.
        if (align_up_u64(bytes, (uint64_t) align, aligned) ||
            add_overflow_u64(next.compact_, aligned, next.compact_)) return false;
        if (std::strncmp(name, "blk.", 4) || std::strstr(name, "ple")) continue;
        char* end = nullptr;
        const int64_t l = std::strtoll(name + 4, &end, 10);
        if (end == name + 4 || *end != '.' || l < 0 || l >= (int64_t) rows.size()) return false;
        layers[(size_t) l].emplace_back(name);
        next.prefix_[(size_t) l + 1] += aligned;
        next.first_ = std::min(next.first_, l);
        next.last_ = std::max(next.last_, l);
    }
    if (std::ferror(f.f) || !next.pool_ || seen.size() != (size_t) count ||
        next.snapshot_.size() != (size_t) size || std::ftell(f.f) != size) return false;
    for (size_t i = 1; i < next.prefix_.size(); ++i) next.prefix_[i] += next.prefix_[i - 1];
    *this = std::move(next);
    rows = std::move(layers);
    return true;
}

bool SplitPoolIndex::unchanged() const {
    // Packs can be freshly generated. Even size + mtime can collide; compare
    // the bytes from a fresh open instead of admitting stale prices.
    FileGuard f;
    f.reset(std::fopen(path_.c_str(), "rb"));
    if (!f.f) return false;
    char buf[16384];
    for (size_t pos = 0; pos < snapshot_.size();) {
        const size_t count = std::min(sizeof buf, snapshot_.size() - pos);
        if (std::fread(buf, 1, count, f.f) != count || std::memcmp(buf, snapshot_.data() + pos, count)) return false;
        pos += count;
    }
    return std::fgetc(f.f) == EOF && !std::ferror(f.f);
}

bool SplitPoolIndex::stage_bytes(int64_t lb, int64_t le, uint64_t& out) const {
    if (lb < 0 || lb > le || le >= (int64_t) prefix_.size() || !unchanged()) return false;
    // carve_bytes passes nullptr when the base and foreign sets are BOTH
    // empty. Count even a zero-byte foreign tensor as a reason to compact.
    if (no_base_skip_ && lb <= first_ && le > last_) out = pool_;
    else out = compact_ - prefix_.back() + (prefix_[(size_t) le] - prefix_[(size_t) lb]);
    return true;
}

bool SplitPoolIndex::without_layer(int64_t layer, uint64_t& out) const {
    if (layer < 0 || layer >= (int64_t) prefix_.size() - 1 || !unchanged()) return false;
    // trim_prefix always passes a set, even if the omitted layer has no rows.
    out = compact_ - (prefix_[(size_t) layer + 1] - prefix_[(size_t) layer]);
    return true;
}

bool WeightTable::index_code_bits(const std::string& pack_dir, const std::string& name, int& code_bits,
                                  std::string& err) {
    const std::string path = pack_dir + "/index.txt";
    FileGuard f;
    f.reset(std::fopen(path.c_str(), "rb"));
    if (!f.f) { err = "cannot open " + path; return false; }
    char line[1024];
    code_bits = -1;
    while (std::fgets(line, sizeof line, f.f)) {
        if (line[0] == '#') continue;
        char row[256] = {0};
        unsigned long long dummy = 0;
        long long ne = 0;
        int i1 = 0, i2 = 0, bits = 0;
        // the first ten fields of the row `load` parses: name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 code_bits
        if (std::sscanf(line, "%255s %d %d %llu %llu %llu %llu %lld %lld %d", row, &i1, &i2, &dummy, &dummy, &dummy,
                        &dummy, &ne, &ne, &bits) != 10)
            continue;
        if (name == row) { code_bits = bits; break; }
    }
    return true;
}

bool WeightTable::read_bf16_host(const std::string& name, std::vector<uint16_t>& out, std::string& err) const {
    const auto it = table_.find(name);
    if (it == table_.end()) { err = name + ": no such tensor"; return false; }
    const WeightRef& r = it->second;
    const char* fn = file_name(r.file_id);
    if (fn == nullptr || r.kind != WeightKind::Bf16InF32) { err = name + ": not a bf16 row of a pack file"; return false; }
    if (r.elements < 0) { err = name + ": negative element count"; return false; }
    const uint64_t elems = (uint64_t) r.elements;
    uint64_t bytes2 = 0, bytes4 = 0;
    if (elems > (std::numeric_limits<size_t>::max)() / 4 ||
        mul_overflow_u64(elems, 2, bytes2) || mul_overflow_u64(elems, 4, bytes4)) {
        err = name + ": element count overflow";
        return false;
    }
    const bool raw16 = r.src_bytes == bytes2;
    if (!raw16 && r.src_bytes != bytes4) { err = name + ": unexpected source size"; return false; }
    FileGuard f;
    f.reset(std::fopen((pack_dir_ + "/" + fn).c_str(), "rb"));
    if (!f.f) { err = "cannot open " + pack_dir_ + "/" + fn; return false; }
    advise_sequential(f.f);
    out.resize((size_t) elems);
    bool ok = true;
    if (raw16) {
        ok = read_at(f.f, r.src_off, out.data(), (size_t) (elems * 2), err, name.c_str());
    } else {
        std::vector<uint32_t> tmp((size_t) std::min<uint64_t>(elems, 1u << 22));
        for (uint64_t done = 0; ok && done < elems;) {
            const uint64_t n = std::min<uint64_t>(tmp.size(), elems - done);
            uint64_t off_at = 0;
            if (add_overflow_u64(r.src_off, done * 4, off_at)) {
                err = name + ": source offset overflow";
                return false;
            }
            ok = read_at(f.f, off_at, tmp.data(), (size_t) (n * 4), err, name.c_str());
            for (uint64_t i = 0; ok && i < n; ++i) out[(size_t) (done + i)] = (uint16_t) (tmp[(size_t) i] >> 16);
            done += n;
        }
    }
    return ok;
}

bool WeightTable::load(const std::string& pack_dir, void* arena_base, uint64_t arena_bytes, std::string& err,
                       const std::set<std::string>* skip) {
    if (arena_base == nullptr && arena_bytes > 0) {
        err = "arena_base is null";
        return false;
    }
    const std::string path = pack_dir + "/index.txt";
    FileGuard idx;
    idx.reset(std::fopen(path.c_str(), "rb"));
    if (!idx.f) { err = "cannot open " + path + " (run tools/pack_index.py)"; return false; }

    uint64_t pool = 0;
    int align = 0;
    std::vector<IndexRow> rows;
    rows.reserve(512);
    char line[1024];
    while (std::fgets(line, sizeof line, idx.f)) {
        if (line[0] == '#') {
            unsigned long long p = 0;
            int a = 0, t = 0;
            if (std::sscanf(line, "# align %d pool %llu tensors %d", &a, &p, &t) == 3) { pool = p; align = a; }
            continue;
        }
        IndexRow r;
        char name[256] = {0};
        int kind = 0;
        // The format is written by tools/pack_index.py and is space-separated with no quoting; a name with a
        // space in it would break the parse, which is why the parser REFUSES rather than taking what it got.
        const int n = std::sscanf(line,
                                  "%255s %d %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNd64 " %" SCNd64 " %d %d %d %d %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %d %d",
                                  name, &r.file, &kind, &r.src_off, &r.src_bytes, &r.dst_off, &r.dst_bytes,
                                  &r.ne0, &r.ne1, &r.code_bits, &r.code_bias, &r.group_elems, &r.codebook,
                                  &r.has_offset, &r.codes_bytes, &r.scales_bytes, &r.offset_bytes,
                                  &r.scales_fp16, &r.act_kind);
        if (n != 19) {
            // A malformed index line is a WRONG BYTE OFFSET waiting to happen, and a wrong offset decodes to
            // a plausible weight.  Refuse loudly instead of loading the rows that happened to parse.
            err = "index.txt: could not parse a row (" + std::to_string(n) + " of 19 fields)";
            return false;
        }
        if (r.ne0 < 0 || r.ne1 < 0) {
            err = std::string("index.txt: negative shape dimension for ") + name;
            return false;
        }
        if (r.ne1 > 0 && r.ne0 > (std::numeric_limits<int64_t>::max)() / r.ne1) {
            err = std::string("index.txt: shape element count overflow for ") + name;
            return false;
        }
        r.name = name;
        // plan v0.3 P6: a standalone native pack (tools/iq_pack.py) stores 16-bit floats as they are in the GGUF:
        // index kinds 4 (BF16) and 5 (F16) are copied and take the engine forms of kinds 1 and 3
        if (kind == 4 || kind == 5) {
            r.raw16 = true;
            kind = kind == 4 ? (int) WeightKind::Bf16InF32 : (int) WeightKind::F16InF32;
        }
        r.kind = (WeightKind) kind;
        rows.push_back(std::move(r));
    }
    idx.close();

    if (pool == 0 || rows.empty()) { err = "index.txt has no header or no rows"; return false; }
    // Plan v0.3 P1: a skip set compacts the arena.  Kept rows are re-placed in index order at the index's
    // alignment; skipped rows keep their metadata and get no bytes.
    std::vector<bool> skipped(rows.size(), false);
    if (skip != nullptr) {
        const uint64_t a = align > 0 ? (uint64_t) align : 256;
        uint64_t at = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (skip->count(rows[i].name)) { skipped[i] = true; continue; }
            rows[i].dst_off = at;
            uint64_t aligned = 0;
            if (align_up_u64(rows[i].dst_bytes, a, aligned) || add_overflow_u64(at, aligned, at)) {
                err = "index.txt: compacted arena offset overflow";
                return false;
            }
        }
        pool = at;
    }
    if (arena_bytes < pool) {
        err = "arena is " + std::to_string(arena_bytes) + " B but the index needs " + std::to_string(pool);
        return false;
    }
    if (pool > 0 && arena_base == nullptr) {
        err = "arena_base is null for non-empty pool";
        return false;
    }
    // Validate and plan the kept rows before allocating pinned storage.
    const uintptr_t arena_addr = reinterpret_cast<uintptr_t>(arena_base);
    const bool gpu_widen_opt = gpu_widen_f16_enabled();
    uint64_t slot_bytes_cpu = 0, scratch_bytes_cpu = 0;
    uint64_t slot_bytes_gpu = 0, scratch_bytes_gpu = 0;
    uint64_t gpu_widen_scratch_bytes = 0;
    for (size_t row_i = 0; row_i < rows.size(); ++row_i) {
        if (skipped[row_i]) continue;
        IndexRow& r = rows[row_i];
        uint64_t end_off = 0;
        if (add_overflow_u64(r.dst_off, r.dst_bytes, end_off) || end_off > arena_bytes) {
            err = r.name + ": destination span exceeds arena bounds";
            return false;
        }

        if (r.code_bits != 0 && r.dst_bytes == 0) {
            // plan v0.3 P6: a native pack's row that carries a shape only - the GGUF form must serve it
            err = r.name + ": this pack holds the tensor only in its GGUF form (run with --native SHARD1)";
            return false;
        }
        // ---- the segment list: what this tensor's bytes are, plane by plane, in both forms
        auto& segs = r.segs;
        int& n_segs = r.n_segs;
        bool bad = false;
        uint64_t sum_src = 0, sum_dst = 0;
        if (r.codes_bytes != 0) {
            // A quantized tensor: codes, then scales, then the optional offset plane, each contiguous in the
            // source span in that order (pack_index.py verifies the contiguity and refuses otherwise).
            segs[n_segs++] = Seg{0, r.codes_bytes, 0, r.codes_bytes, Conv::Copy};
            if (r.scales_bytes) {
                const uint64_t src_scale_bytes = r.scales_fp16 ? r.scales_bytes / 2 : r.scales_bytes;
                if (r.scales_fp16 && (r.scales_bytes & 1ull)) {
                    err = r.name + ": an fp16 scale plane of an odd byte count";
                    bad = true;
                }
                segs[n_segs++] = Seg{r.codes_bytes, src_scale_bytes, r.codes_bytes, r.scales_bytes,
                                     r.scales_fp16 ? Conv::WidenF16 : Conv::Copy};
            }
            if (r.offset_bytes) {
                uint64_t after = 0, dst_after = 0;
                const uint64_t src_sc = r.scales_fp16 ? r.scales_bytes / 2 : r.scales_bytes;
                if (add_overflow_u64(r.codes_bytes, src_sc, after) ||
                    add_overflow_u64(r.codes_bytes, r.scales_bytes, dst_after)) {
                    err = r.name + ": quantized plane offset overflow";
                    bad = true;
                } else {
                    segs[n_segs++] = Seg{after, r.offset_bytes, dst_after, r.offset_bytes, Conv::Copy};
                }
            }
        } else {
            // Everything else is one run whose transform is the row's kind.  The two promoted types shrink
            // 4 B/elem to 2; the rest are already the engine form.
            Conv c = Conv::Copy;
            if (r.raw16) c = Conv::Copy;
            else if (r.kind == WeightKind::Bf16InF32) c = Conv::Bf16High;
            else if (r.kind == WeightKind::F16InF32) c = Conv::ToF16;
            uint64_t elems = 0, want_src = 0, want_dst = 0;
            if (mul_overflow_u64((uint64_t) r.ne0, (uint64_t) (r.ne1 > 0 ? r.ne1 : 1), elems) ||
                (c != Conv::Copy && (mul_overflow_u64(elems, 4, want_src) || mul_overflow_u64(elems, 2, want_dst)))) {
                err = r.name + ": tensor element count overflow";
                bad = true;
            } else if (c != Conv::Copy && (r.src_bytes != want_src || r.dst_bytes != want_dst)) {
                char buf[320];
                std::snprintf(buf, sizeof buf,
                              "%s: a promoted tensor of %llu elements is %llu B in and %llu B out, not %llu/%llu",
                              r.name.c_str(), (unsigned long long) elems, (unsigned long long) r.src_bytes,
                              (unsigned long long) r.dst_bytes, (unsigned long long) want_src,
                              (unsigned long long) want_dst);
                err = buf;
                bad = true;
            }
            segs[n_segs++] = Seg{0, r.src_bytes, 0, r.dst_bytes, c};
        }
        for (int i = 0; !bad && i < n_segs; ++i) {
            if (add_overflow_u64(sum_src, segs[i].src_bytes, sum_src) ||
                add_overflow_u64(sum_dst, segs[i].dst_bytes, sum_dst)) {
                err = r.name + ": segment byte total overflow";
                bad = true;
            }
        }
        // The segment list is this loop's own idea of the layout, and it is the ONLY thing standing between a
        // mis-sized plane and a wrong byte offset.  It is checked against both recorded totals, not trusted.
        if (!bad && (sum_src != r.src_bytes || sum_dst != r.dst_bytes)) {
            char buf[360];
            std::snprintf(buf, sizeof buf,
                          "%s: the segments cover %llu/%llu B but the index says %llu/%llu - the plane layout "
                          "this loader built is not the one the index describes",
                          r.name.c_str(), (unsigned long long) sum_src, (unsigned long long) sum_dst,
                          (unsigned long long) r.src_bytes, (unsigned long long) r.dst_bytes);
            err = buf;
            bad = true;
        }
        if (bad) return false;

        // Consecutive verbatim planes within one validated tensor are one
        // byte range on both sides. Keep conversion boundaries and row gaps.
        if (n_segs > 1 && std::all_of(segs, segs + n_segs, [](const Seg& seg) { return seg.conv == Conv::Copy; })) {
            segs[0] = Seg{0, sum_src, 0, sum_dst, Conv::Copy};
            n_segs = 1;
        }
        for (int si = 0; si < n_segs; ++si) {
            const Seg& seg = segs[si];
            const uint64_t input = std::min(CHUNK, seg.src_bytes);
            const uint64_t output = output_span(seg.conv, input);
            slot_bytes_cpu = std::max(slot_bytes_cpu, output);
            if (seg.conv != Conv::Copy) scratch_bytes_cpu = std::max(scratch_bytes_cpu, input);
            if (can_gpu_widen(r, seg, gpu_widen_opt, arena_addr)) {
                // R07: stage raw 16-bit FP16 directly in the pinned slot (half the DMA span)
                // and expand on GPU via a bounded device scratch buffer (<= CHUNK).
                slot_bytes_gpu = std::max(slot_bytes_gpu, input);
                gpu_widen_scratch_bytes = std::max(gpu_widen_scratch_bytes, input);
            } else {
                slot_bytes_gpu = std::max(slot_bytes_gpu, output);
                if (seg.conv != Conv::Copy) scratch_bytes_gpu = std::max(scratch_bytes_gpu, input);
            }
        }
    }

    // Bounded device scratch (<= CHUNK) for R07 GPU WidenF16; falls back cleanly to CPU widening on OOM.
    DevGuard gpu_widen_scratch;
    bool use_gpu_widen = false;
    if (gpu_widen_opt && gpu_widen_scratch_bytes > 0) {
        uint64_t dev_bytes = 0;
        if (!align_up_u64(gpu_widen_scratch_bytes, 256, dev_bytes) &&
            dev_bytes <= (std::numeric_limits<size_t>::max)() &&
            cudaMalloc(reinterpret_cast<void**>(&gpu_widen_scratch.p), (size_t) dev_bytes) == cudaSuccess &&
            gpu_widen_scratch.p != nullptr) {
            use_gpu_widen = true;
        } else {
            (void) cudaGetLastError();
            gpu_widen_scratch.p = nullptr;
        }
    }
    const uint64_t slot_bytes = use_gpu_widen ? slot_bytes_gpu : slot_bytes_cpu;
    const uint64_t scratch_bytes = use_gpu_widen ? scratch_bytes_gpu : scratch_bytes_cpu;

    // Each in-flight transfer owns its output until its event completes. The
    // CPU finishes each conversion before enqueueing, so its input can be
    // reused immediately. Verbatim and GPU-widened reads land directly in the upload slot.
    const uint64_t stride = (slot_bytes + 255) & ~uint64_t{255};
    const uint64_t stage_bytes = 2 * stride;
    std::vector<uint8_t> cpu_scratch;
    if (scratch_bytes) cpu_scratch.resize((size_t) scratch_bytes);
    PinnedGuard stage_arena;
    StreamGuard upload_stream;
    EventPairGuard slot_ev;
    if (stage_bytes && (cudaHostAlloc(&stage_arena.p, (size_t) stage_bytes, cudaHostAllocDefault) != cudaSuccess ||
                        !slot_ev.init())) {
        (void) cudaGetLastError();
        err = std::string(gpu_api_name("cudaHostAlloc", "hipHostMalloc")) + " for the staging buffers failed";
        return false;
    }
    uint8_t* const stage = static_cast<uint8_t*>(stage_arena.p);
    bool slot_busy[2] = {false, false};
    int cur_slot = 0;

    uint8_t* dst_base = (uint8_t*) arena_base;
    FileGuard cur;
    int cur_file = -1;
    table_.clear();
    report_ = LoadReport{};
    pack_dir_ = pack_dir;
#if !defined(_WIN32)
    const uint64_t prefault_budget = prefault_window_bytes();
#endif

    const double t_read0 = now_ms();
    double upload_ms = 0;
    // Adjacent short outputs can share an existing slot, even across tensor
    // boundaries. No CPU repack, extra pinned memory or writes to arena padding.
    uint64_t batch_off = 0, batch_bytes = 0;
    const IndexRow* batch_first = nullptr;
    // Consecutive Copy chunks whose source and staging destinations are contiguous
    // are read with one positional read instead of one seek/read pair per chunk.
    bool pending_copy = false;
    uint64_t pending_src = 0, pending_bytes = 0;
    uint8_t* pending_dst = nullptr;
    std::string pending_name;
    auto flush_pending = [&]() -> bool {
        if (!pending_copy) return true;
        pending_copy = false;
        if (!read_at(cur.f, pending_src, pending_dst, (size_t) pending_bytes, err, pending_name.c_str())) {
            (void) upload_stream.sync();
            return false;
        }
        return true;
    };
    auto flush = [&]() {
        if (!flush_pending()) return false;
        if (!batch_bytes) return true;
        const double u0 = now_ms();
        if (cudaMemcpyAsync(dst_base + batch_off, stage + cur_slot * stride, (size_t) batch_bytes,
                            cudaMemcpyHostToDevice, upload_stream.s) != cudaSuccess ||
            cudaEventRecord(slot_ev.ev[cur_slot], upload_stream.s) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) upload_stream.sync();
            err = std::string(gpu_api_name("cudaMemcpyAsync", "hipMemcpyAsync")) + " failed for " + batch_first->name;
            return false;
        }
        upload_ms += now_ms() - u0;
        slot_busy[cur_slot] = true;
        cur_slot ^= 1;
        batch_bytes = 0;
        return true;
    };
    uint64_t wt_advised_unconsumed = 0;
    struct WeightsWillneedGuard {
        uint64_t& rem;
        ~WeightsWillneedGuard() {
            if (rem > 0) { strata::platform::willneed_consume(rem); rem = 0; }
        }
    } wt_willneed_guard{wt_advised_unconsumed};
    for (size_t row_i = 0; row_i < rows.size(); ++row_i) {
        const IndexRow& r = rows[row_i];
        if (skipped[row_i]) {
            table_[r.name] = make_weight_ref(r, nullptr, false);
            ++report_.tensors;
            continue;
        }
        if (r.file != cur_file) {
            if (!flush()) return false;
            const char* fn = file_name(r.file);
            if (fn == nullptr) {
                (void) upload_stream.sync();
                err = r.name + ": unknown pack file id " + std::to_string(r.file);
                return false;
            }
            const std::string p = pack_dir + "/" + fn;
            cur.reset(std::fopen(p.c_str(), "rb"));
            if (!cur.f) {
                (void) upload_stream.sync();
                err = "cannot open " + p;
                return false;
            }
            cur_file = r.file;
            advise_sequential(cur.f);
#if !defined(_WIN32)
            // R05: Coordinate WeightTable's 64 MiB prefault window with the unified startup WILLNEED budget.
            if (wt_advised_unconsumed > 0) {
                strata::platform::willneed_consume(wt_advised_unconsumed);
                wt_advised_unconsumed = 0;
            }
            if (prefault_budget > 0) {
                const uint64_t window = std::min(prefault_budget, strata::platform::willneed_budget_remaining());
                uint64_t advised = 0;
                for (size_t j = row_i; j < rows.size() && advised < window; ++j) {
                    if (rows[j].file != r.file || skipped[j] || rows[j].src_bytes == 0) continue;
                    const uint64_t take = std::min(rows[j].src_bytes, window - advised);
                    const uint64_t granted = strata::platform::advise_willneed_budgeted(fileno(cur.f), rows[j].src_off, take);
                    advised += granted;
                    wt_advised_unconsumed += granted;
                    if (granted < take) break;
                }
            }
#endif
        }

        for (int si = 0; si < r.n_segs; ++si) {
            const Seg& s = r.segs[si];
            const bool widening = (s.conv == Conv::WidenF16);
            if (widening && (s.src_bytes & 1ull)) {
                (void) upload_stream.sync();
                err = r.name + ": an fp16 plane with an odd source byte count";
                return false;
            }
            if (can_gpu_widen(r, s, use_gpu_widen, arena_addr)) {
                if (!flush()) return false;
                uint64_t done = 0;
                while (done < s.src_bytes) {
                    const uint64_t n = std::min(CHUNK, s.src_bytes - done);
                    const uint64_t out_bytes = output_span(s.conv, n);
                    const uint64_t out_at = s.dst_off + output_span(s.conv, done);
                    uint64_t write_off = 0, write_end = 0;
                    if (add_overflow_u64(r.dst_off, out_at, write_off) ||
                        add_overflow_u64(write_off, out_bytes, write_end) ||
                        write_end > arena_bytes || n > stride) {
                        (void) upload_stream.sync();
                        err = r.name + ": staging upload would exceed arena bounds";
                        return false;
                    }
                    uint64_t read_off = 0, read_off2 = 0;
                    if (add_overflow_u64(r.src_off, s.src_off, read_off) ||
                        add_overflow_u64(read_off, done, read_off2)) {
                        (void) upload_stream.sync();
                        err = r.name + ": source read offset overflow";
                        return false;
                    }
                    if (slot_busy[cur_slot]) {
                        const double u0 = now_ms();
                        if (cudaEventSynchronize(slot_ev.ev[cur_slot]) != cudaSuccess) {
                            (void) cudaGetLastError();
                            (void) upload_stream.sync();
                            err = "async upload sync failed for " + r.name;
                            return false;
                        }
                        upload_ms += now_ms() - u0;
                        slot_busy[cur_slot] = false;
                    }
                    uint8_t* const sout = stage + cur_slot * stride;
                    if (!read_at(cur.f, read_off2, sout, (size_t) n, err, r.name.c_str())) {
                        (void) upload_stream.sync();
                        return false;
                    }
                    const double u0 = now_ms();
                    if (cudaMemcpyAsync(gpu_widen_scratch.p, sout, (size_t) n, cudaMemcpyHostToDevice,
                                        upload_stream.s) != cudaSuccess ||
                        launch_widen_f16_to_f32(reinterpret_cast<float*>(dst_base + write_off),
                                                reinterpret_cast<const uint16_t*>(gpu_widen_scratch.p),
                                                n / 2, upload_stream.s) != cudaSuccess ||
                        cudaEventRecord(slot_ev.ev[cur_slot], upload_stream.s) != cudaSuccess) {
                        (void) cudaGetLastError();
                        (void) upload_stream.sync();
                        err = std::string(gpu_api_name("cudaMemcpyAsync", "hipMemcpyAsync")) +
                              " / GPU WidenF16 failed for " + r.name;
                        return false;
                    }
                    upload_ms += now_ms() - u0;
                    slot_busy[cur_slot] = true;
                    cur_slot ^= 1;
                    done += n;
                }
                continue;
            }
            uint64_t done = 0;
            while (done < s.src_bytes) {
                const uint64_t n = std::min(CHUNK, s.src_bytes - done);
                if ((s.conv == Conv::Bf16High || s.conv == Conv::ToF16) && (n & 3ull)) {
                    (void) upload_stream.sync();
                    err = r.name + ": promoted float plane not 4-byte aligned";
                    return false;
                }
                const uint64_t out_bytes = output_span(s.conv, n);
                const uint64_t out_at = s.dst_off + output_span(s.conv, done);
                uint64_t write_off = 0, write_end = 0;
                if (add_overflow_u64(r.dst_off, out_at, write_off) ||
                    add_overflow_u64(write_off, out_bytes, write_end) ||
                    write_end > arena_bytes || out_bytes > stride) {
                    (void) upload_stream.sync();
                    err = r.name + ": staging upload would exceed arena bounds";
                    return false;
                }
                const size_t alignment = widening ? alignof(float) : s.conv == Conv::Copy ? 1 : alignof(uint16_t);
                if (batch_bytes && (batch_off + batch_bytes != write_off || batch_bytes % alignment ||
                                    out_bytes > stride - batch_bytes || n == CHUNK)) {
                    if (!flush()) return false;
                }
                if (!batch_bytes) {
                    batch_off = write_off;
                    batch_first = &r;
                }
                if (slot_busy[cur_slot]) {
                    const double u0 = now_ms();
                    if (cudaEventSynchronize(slot_ev.ev[cur_slot]) != cudaSuccess) {
                        (void) cudaGetLastError();
                        (void) upload_stream.sync();
                        err = "async upload sync failed for " + r.name;
                        return false;
                    }
                    upload_ms += now_ms() - u0;
                    slot_busy[cur_slot] = false;
                }
                uint8_t* const sout = stage + cur_slot * stride + batch_bytes;
                uint8_t* const sin = s.conv == Conv::Copy ? sout : cpu_scratch.data();
                uint64_t read_off = 0, read_off2 = 0;
                if (add_overflow_u64(r.src_off, s.src_off, read_off) ||
                    add_overflow_u64(read_off, done, read_off2)) {
                    (void) upload_stream.sync();
                    err = r.name + ": source read offset overflow";
                    return false;
                }
                if (s.conv == Conv::Copy) {
                    const uintptr_t dst_end = reinterpret_cast<uintptr_t>(pending_dst) + pending_bytes;
                    if (pending_copy && read_off2 >= pending_src && read_off2 - pending_src == pending_bytes &&
                        reinterpret_cast<uintptr_t>(sout) == dst_end && pending_bytes + n <= stride) {
                        pending_bytes += n;
                    } else {
                        if (!flush_pending()) return false;
                        pending_copy = true;
                        pending_src = read_off2;
                        pending_bytes = n;
                        pending_dst = sout;
                        pending_name = r.name;
                    }
                } else {
                    if (!flush_pending()) return false;
                    if (!read_at(cur.f, read_off2, sin, (size_t) n, err, r.name.c_str())) {
                        (void) upload_stream.sync();
                        return false;
                    }
                }
                const uint8_t* src = sin;

                switch (s.conv) {
                    case Conv::Copy:
                        break;
                    case Conv::Bf16High: {
                        const uint64_t elems = n / 4;
                        uint16_t* o = reinterpret_cast<uint16_t*>(sout);
                        for (uint64_t i = 0; i < elems; ++i) {
                            if ((i & 15u) == 0 && (i + 64) < elems) prefetch_nta_read(src + (i + 64) * 4);
                            uint32_t v;
                            std::memcpy(&v, src + i * 4, 4);
                            o[i] = (uint16_t) (v >> 16);
                        }
                        break;
                    }
                    case Conv::ToF16: {
                        const uint64_t elems = n / 4;
                        uint16_t* o = reinterpret_cast<uint16_t*>(sout);
                        for (uint64_t i = 0; i < elems; ++i) {
                            if ((i & 15u) == 0 && (i + 64) < elems) prefetch_nta_read(src + (i + 64) * 4);
                            float v;
                            std::memcpy(&v, src + i * 4, 4);
                            o[i] = strata::kernels::f16_from_f32(v);
                        }
                        break;
                    }
                    case Conv::WidenF16: {
                        const uint64_t elems = n / 2;
                        float* o = reinterpret_cast<float*>(sout);
                        for (uint64_t i = 0; i < elems; ++i) {
                            if ((i & 31u) == 0 && (i + 128) < elems) prefetch_nta_read(src + (i + 128) * 2);
                            uint16_t h;
                            std::memcpy(&h, src + i * 2, 2);
                            o[i] = strata::kernels::f32_from_f16(h);
                        }
                        break;
                    }
                }

                batch_bytes += out_bytes;
                // Keep full-chunk DMA overlapped with the next CPU conversion.
                if ((n == CHUNK || batch_bytes == stride) && !flush()) return false;
                done += n;
            }
        }

        if (wt_advised_unconsumed > 0 && r.src_bytes > 0) {
            const uint64_t rel = std::min<uint64_t>(r.src_bytes, wt_advised_unconsumed);
            strata::platform::willneed_consume(rel);
            wt_advised_unconsumed -= rel;
        }
        table_[r.name] = make_weight_ref(r, dst_base + r.dst_off, true);

        ++report_.tensors;
        if ((r.kind == WeightKind::Bf16InF32 || r.kind == WeightKind::F16InF32) && !r.raw16) {
            ++report_.re_rounded;
            report_.bytes_saved += r.src_bytes - r.dst_bytes;
        }
    }
    if (!flush()) return false;
    cur.close();

    const double u_tail = now_ms();
    if (upload_stream.sync() != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string(gpu_api_name("cudaStreamSynchronize", "hipStreamSynchronize")) + " after the load failed";
        return false;
    }
    upload_ms += now_ms() - u_tail;

    report_.arena_bytes = pool;
    report_.read_ms = std::max(0.0, now_ms() - t_read0 - upload_ms);
    report_.upload_ms = upload_ms;
    return true;
}

const WeightRef* WeightTable::find(const std::string& name) const {
    const auto it = table_.find(name);
    return it == table_.end() ? nullptr : &it->second;
}

void WeightTable::hc_q8_names(int64_t n_layers, std::set<std::string>& out) {
    for (int64_t l = 0; l < n_layers; ++l)
        for (const char* h : {"hc_attn_", "hc_ffn_"})
            for (const char* m : {"down", "up"})
                out.insert("blk." + std::to_string(l) + "." + h + m + ".weight");
}

bool WeightTable::load_hc_q8(const std::string& pack_dir, uint64_t& bytes, std::string& err) {
    bytes = 0;
    std::vector<WeightRef*> todo;
    for (auto& [name, w] : table_) {
        const bool hc = name.find(".hc_attn_down.") != std::string::npos || name.find(".hc_attn_up.") != std::string::npos ||
                        name.find(".hc_ffn_down.") != std::string::npos || name.find(".hc_ffn_up.") != std::string::npos;
        if (!hc || w.resident) continue;
        // the pack holds BF16 either promoted to f32 (4 B/elem) or as it is in the GGUF (a native pack, 2 B/elem)
        uint64_t b2 = 0, b4 = 0;
        if (w.elements < 0 || w.kind != WeightKind::Bf16InF32 || w.ne0 % 32 != 0 ||
            mul_overflow_u64((uint64_t) w.elements, 2, b2) || mul_overflow_u64((uint64_t) w.elements, 4, b4) ||
            (w.src_bytes != b4 && w.src_bytes != b2)) {
            err = "STRATA_HC_REQ8: " + name + " is not a BF16 tensor of whole 32-value blocks";
            return false;
        }
        todo.push_back(&w);
    }
    if (todo.empty()) return true;
    uint64_t total = 0;
    for (const WeightRef* w : todo) {
        uint64_t q_bytes = 0, sc_bytes = 0, step = 0;
        if (align_up_u64((uint64_t) w->elements, 256, q_bytes) ||
            align_up_u64(((uint64_t) w->elements / 32) * 4, 256, sc_bytes) ||
            add_overflow_u64(q_bytes, sc_bytes, step) ||
            add_overflow_u64(total, step, total) ||
            total > (std::numeric_limits<size_t>::max)()) {
            err = "STRATA_HC_REQ8: allocation size overflow";
            return false;
        }
    }
    DevGuard dev_guard;
    if (cudaMalloc((void**) &dev_guard.p, (size_t) total) != cudaSuccess || dev_guard.p == nullptr) {
        (void) cudaGetLastError();
        err = std::string("STRATA_HC_REQ8: ") + gpu_api_name("cudaMalloc", "hipMalloc") + " failed";
        return false;
    }
    uint8_t* dev = dev_guard.p;
    // Coalesce all quantized codes + scales into one host buffer and issue a single async H2D DMA.
    std::vector<uint8_t> host_all((size_t) total, 0);
    std::vector<float> src;
    std::vector<uint16_t> h_raw16;
    struct PendingCommit { WeightRef* w; uint8_t* codes; float* scales; uint64_t bytes; };
    std::vector<PendingCommit> pending;
    pending.reserve(todo.size());
    FileGuard cur;
    int cur_file = -1;
    uint64_t at = 0;
    for (WeightRef* w : todo) {
        if (w->file_id != cur_file) {
            const char* fn = file_name(w->file_id);
            if (fn == nullptr) {
                err = "STRATA_HC_REQ8: invalid pack file id";
                return false;
            }
            const std::string path = pack_dir + "/" + fn;
            cur.reset(std::fopen(path.c_str(), "rb"));
            if (!cur.f) { err = "STRATA_HC_REQ8: cannot open " + path; return false; }
            cur_file = w->file_id;
            advise_sequential(cur.f);
        }
        const size_t n_elems = (size_t) w->elements;
        const bool raw16 = w->src_bytes == (uint64_t) w->elements * 2;
        bool ok = false;
        if (raw16) {
            h_raw16.resize(n_elems);
            ok = read_at(cur.f, w->src_off, h_raw16.data(), n_elems * 2, err, "STRATA_HC_REQ8");
        } else {
            src.resize(n_elems);
            ok = read_at(cur.f, w->src_off, src.data(), n_elems * 4, err, "STRATA_HC_REQ8");
        }
        if (!ok) return false;
        const size_t nb = n_elems / 32;
        uint8_t* codes = dev + at;
        int8_t* h_q = reinterpret_cast<int8_t*>(host_all.data() + at);
        uint64_t q_al = 0, sc_al = 0;
        (void) align_up_u64(n_elems, 256, q_al);
        at += q_al;
        float* scales = reinterpret_cast<float*>(dev + at);
        float* h_sc = reinterpret_cast<float*>(host_all.data() + at);
        (void) align_up_u64(nb * 4, 256, sc_al);
        at += sc_al;
        float blk[32];
        for (size_t b = 0; b < nb; ++b) {   // Q8_0's rule: d = amax / 127, q = round-to-nearest-even(x / d)
            const float* vals = nullptr;
            if (raw16) {
                if (b + 2 < nb) prefetch_nta_read(h_raw16.data() + (b + 2) * 32);
                for (int j = 0; j < 32; ++j) {
                    const uint32_t bits = (uint32_t) h_raw16[b * 32 + j] << 16;
                    std::memcpy(&blk[j], &bits, 4);
                }
                vals = blk;
            } else {
                if (b + 2 < nb) prefetch_nta_read(src.data() + (b + 2) * 32);
                vals = src.data() + b * 32;
            }
            float amax = 0.f;
            bool non_finite = false;
            for (int j = 0; j < 32; ++j) {
                const float a = std::fabs(vals[j]);
                if (!std::isfinite(a)) { non_finite = true; break; }
                if (a > amax) amax = a;
            }
            const float d = non_finite ? 0.f : (amax / 127.f);
            const float id = (d > 0.f && std::isfinite(1.f / d)) ? (1.f / d) : 0.f;
            h_sc[b] = d;
            if (id == 0.f) {
                std::memset(h_q + b * 32, 0, 32);
                continue;
            }
            for (int j = 0; j < 32; ++j) {
                const float scaled = vals[j] * id;
                const float qf = std::isfinite(scaled) ? std::clamp(std::nearbyint(scaled), -127.f, 127.f) : 0.f;
                h_q[b * 32 + j] = (int8_t) qf;
            }
        }
        pending.push_back(PendingCommit{w, codes, scales, n_elems + nb * 4});
    }
    cur.close();
    StreamGuard upload_stream;
    if (cudaMemcpyAsync(dev, host_all.data(), (size_t) total, cudaMemcpyHostToDevice, upload_stream.s) != cudaSuccess ||
        upload_stream.sync() != cudaSuccess) {
        (void) cudaGetLastError();
        err = "STRATA_HC_REQ8: upload failed";
        return false;
    }
    (void) dev_guard.release();
    for (const PendingCommit& pc : pending) {
        pc.w->data = pc.codes;
        pc.w->q8_scale = pc.scales;
        pc.w->resident = true;
        pc.w->bytes = pc.bytes;
    }
    bytes = total;
    return true;
}

}  // namespace strata::core
