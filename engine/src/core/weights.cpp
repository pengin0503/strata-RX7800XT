// src/core/weights.cpp - the dense-weight loader.  See the header for the engine-vs-pack distinction.
#include "strata/core/weights.hpp"
#include <vector>
#include <cmath>

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/hc_fp16.hpp"
#include "strata/platform/memory.hpp"
#include "../glimmer/glimmer_w10_vram_reserve_curve_pinned_load_gfx1101.hpp"

#include <charconv>
#include <string_view>
#include <cuda_runtime.h>

#include <chrono>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <iterator>
#include <memory>
#include <new>
#include <unordered_set>
#include <utility>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::core {
namespace {

// Two pinned DMA slots and one shared pageable CPU conversion input (never passed to DMA).
// Overlaps NVMe/page-cache fread + Zen 5 conversion with async PCIe H2D DMA to RX 7800 XT VRAM.
constexpr uint64_t CHUNK = 16ull << 20;
constexpr uint64_t kCoalesceMinSlot = 4ull << 20;  // 4 MiB coalescing floor (bounded by pool) for small adjacent uploads
constexpr uint64_t kDefaultPrefaultWindow = 64ull << 20;  // 64 MiB bounded lookahead to prevent page-cache/SSD thrash

/// Compute bounded zero-SSD-wear read-ahead window for POSIX prefaulting.
/// Default is bounded to 64 MiB (and <= 1/8 of physical RAM when known) so startup never floods
/// host RAM or triggers swap thrashing; opt-in STRATA_WEIGHT_PREFAULT_MIB=0 disables prefaulting.
uint64_t prefault_window_bytes() {
    uint64_t cap = kDefaultPrefaultWindow;
    const char* env = std::getenv("STRATA_WEIGHT_PREFAULT_MIB");
    if (env != nullptr && env[0] != '\0') {
        uint64_t mib = 0;
        const auto end = env + std::strlen(env);
        const auto parsed = std::from_chars(env, end, mib);
        if (parsed.ec == std::errc{} && parsed.ptr == end && mib <= (UINT64_MAX >> 20)) {
            if (mib == 0) return 0;
            cap = mib << 20;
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
        if (p != nullptr) {
            (void) cudaFreeHost(p);
            p = nullptr;
        }
    }
};

struct DevGuard {
    uint8_t* p = nullptr;
    ~DevGuard() {
        if (p != nullptr) {
            (void) cudaFree(p);
            p = nullptr;
        }
    }
    uint8_t* release() {
        uint8_t* out = p;
        p = nullptr;
        return out;
    }
};

struct StreamGuard {
    cudaStream_t s = nullptr;
    explicit StreamGuard(bool needed = true) {
        if (!needed) return;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            s = nullptr;
        }
    }
    // An exception (e.g. allocating the next file name) can skip the
    // explicit error exits. Drain before the pinned slots are destroyed,
    // including the default-stream fallback.
    bool pending = false;
    ~StreamGuard() {
        if (pending) (void) sync();
        if (s != nullptr) {
            (void) cudaStreamDestroy(s);
            s = nullptr;
        }
    }
    cudaError_t sync() {
        pending = false;
        const cudaError_t q = cudaStreamQuery(s);
        if (q == cudaSuccess) return cudaSuccess;
        if (q != cudaErrorNotReady) {
            (void) cudaGetLastError();
            return q;
        }
        const cudaError_t se = cudaStreamSynchronize(s);
        if (se != cudaSuccess) (void) cudaGetLastError();
        return se;
    }
};

struct EventPairGuard {
    cudaEvent_t ev[2] = {nullptr, nullptr};
    bool init() {
        return cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) == cudaSuccess &&
               cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) == cudaSuccess;
    }
    ~EventPairGuard() {
        for (cudaEvent_t& e : ev) {
            if (e != nullptr) {
                (void) cudaEventDestroy(e);
                e = nullptr;
            }
        }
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
    if ((align & (align - 1)) == 0) {
        const uint64_t mask = align - 1;
        if (v > (std::numeric_limits<uint64_t>::max)() - mask) return true;
        out = (v + mask) & ~mask;
        return false;
    }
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
    int64_t ne0 = 0, ne1 = 0, ne2 = 0, elements = 0;
    int code_bits = 0, code_bias = 0, group_elems = 0, codebook = 0, has_offset = 0;
    uint64_t codes_bytes = 0, scales_bytes = 0, offset_bytes = 0;
    int scales_fp16 = 0;
    int act_kind = 0;
    bool raw16 = false;   ///< plan v0.3 P6: already 16-bit in the file (kinds 4/5)
    Seg segs[3];
    int n_segs = 0;
    WeightRef* ref = nullptr;
};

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
    wr.ne2 = r.ne2;
    wr.elements = r.elements;
    wr.kind = r.kind;
    wr.source_bf16_raw16 = r.raw16 && r.kind == WeightKind::Bf16InF32;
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

// Keep the descriptor table and accepted file IDs in lockstep.
constexpr const char* pack_files[] = {"dense.bin", "embd.bin", "experts.bin", "extra.bin"};
const char* file_name(int id) {
    return id >= 0 && size_t(id) < std::size(pack_files) ? pack_files[id] : nullptr;
}

bool read_next(std::FILE* f, void* dst, size_t n, std::string& err, const char* what) {
    if (n == 0) return true;
    if (f == nullptr || dst == nullptr) {
        err = std::string(what ? what : "read") + ": invalid read arguments";
        return false;
    }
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
}

bool seek_to(std::FILE* f, uint64_t off, std::string& err, const char* what) {
    if (f == nullptr) {
        err = std::string(what ? what : "seek") + ": null file handle";
        return false;
    }
#if defined(_WIN32)
    if (off > (uint64_t) (std::numeric_limits<long long>::max)()) {
        err = std::string(what) + ": seek offset overflow";
        return false;
    }
    if (_fseeki64(f, (long long) off, SEEK_SET) != 0) { err = std::string(what) + ": seek failed"; return false; }
#else
    if (off > (uint64_t) (std::numeric_limits<off_t>::max)()) {
        err = std::string(what) + ": seek offset overflow";
        return false;
    }
    if (fseeko(f, (off_t) off, SEEK_SET) != 0) { err = std::string(what) + ": seek failed"; return false; }
#endif
    return true;
}

bool read_at(std::FILE* f, uint64_t off, void* dst, size_t n, std::string& err, const char* what) {
    if (f == nullptr || (n > 0 && dst == nullptr)) {
        err = std::string(what) + ": invalid read arguments";
        return false;
    }
    if (n == 0) return true;
    if (!seek_to(f, off, err, what)) return false;
    return read_next(f, dst, n, err, what);
}

// The input is a freshly populated CPU tile. Keep this exact high-word
// extraction free of scalar prefetch branches for both host and DMA sinks.
void gather_bf16_high(const uint8_t* src, uint16_t* dst, size_t count) noexcept {
    if (count == 0 || src == nullptr || dst == nullptr) return;
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits;
        std::memcpy(&bits, src + 4 * i, 4);
        dst[i] = static_cast<uint16_t>(bits >> 16);
    }
}

// Skipped HC tensors have no DMA slot. Read one contiguous span with
// one seek and bounded input storage, consuming only whole blocks.
constexpr size_t kHostTile = 1u << 20;
template<class Consume>
bool read_host_tiles(std::FILE* f, uint64_t off, uint64_t bytes, void* tile,
                     std::string& err, const char* what, Consume consume, bool positioned = false) {
    if (bytes == 0) return true;
    if (f == nullptr || tile == nullptr) {
        err = std::string(what ? what : "read") + ": invalid host tile arguments";
        return false;
    }
    if (off > INT64_MAX || bytes > INT64_MAX - off) {
        err = std::string(what) + ": source offset overflow";
        return false;
    }
    for (uint64_t done = 0; done < bytes;) {
        const size_t n = (size_t)std::min<uint64_t>(bytes - done, kHostTile);
        if (!(done || positioned ? read_next(f, tile, n, err, what) : read_at(f, off, tile, n, err, what))) return false;
        consume(done, n);
        done += n;
    }
    return true;
}

// Each file owns one stdio cursor for the duration of this load. A positional
// pread does not advance it. A failed read aborts the load; no retry uses it.
struct PackCursor : FileGuard {
    uint64_t next = 0;
    bool read(uint64_t off, void* dst, size_t n, std::string& err, const char* what) {
        if (n == 0) return true;
        if (f == nullptr || dst == nullptr) {
            err = std::string(what ? what : "read") + ": invalid cursor arguments";
            return false;
        }
        uint64_t end_off = 0;
        if (add_overflow_u64(off, static_cast<uint64_t>(n), end_off)) {
            err = std::string(what ? what : "read") + ": cursor offset overflow";
            return false;
        }
        if (off != next && !seek_to(f, off, err, what)) return false;
        if (!read_next(f, dst, n, err, what)) return false;
        next = end_off; // source extent checked before staging
        return true;
    }
};

// Use a positional syscall only for already-coalesced large spans.
// Unconditional pread loses stdio readahead for short or disjoint ranges.
bool read_copy_run(PackCursor& file, uint64_t off, uint8_t* dst, size_t bytes,
                   bool grouped, std::string& err, const char* what) {
    if (bytes == 0) return true;
    if (file.f == nullptr || dst == nullptr) {
        err = std::string(what ? what : "read") + ": invalid coalesced copy arguments";
        return false;
    }
#if defined(__linux__)
    constexpr size_t kPositionalMin = 64u << 10;
    if (grouped && bytes >= kPositionalMin) {
        constexpr auto limit = uint64_t((std::numeric_limits<off_t>::max)());
        if (off > limit || bytes > limit - off) {
            err = std::string(what) + ": positional read offset overflow";
            return false;
        }
        const int fd = ::fileno(file.f);
        if (fd < 0) {
            err = std::string(what) + ": invalid file descriptor";
            return false;
        }
        size_t done = 0;
        while (done < bytes) {
            const ssize_t got = ::pread(fd, dst + done, bytes - done, (off_t)(off + done));
            if (got > 0) done += (size_t)got;
            else if (got < 0 && errno == EINTR) continue;
            else {
                err = std::string(what) + ": short read in coalesced copy";
                return false;
            }
        }
        return true;
    }
#else
    (void)grouped;
#endif
    return file.read(off, dst, bytes, err, what);
}

// iq_pack writes v4 when any tensor has a third axis, inserting ne2
// in *every* row. Keep skip discovery and loading on one column contract.
struct IndexFields {
    std::string_view rest;
    std::string_view token() {
        constexpr auto ws = " \t\r\n";
        const auto start = rest.find_first_not_of(ws);
        if (start == rest.npos) return {};
        rest.remove_prefix(start);
        const auto part = rest.substr(0, rest.find_first_of(ws));
        rest.remove_prefix(part.size());
        return part;
    }
    template<class T> bool number(T& value) {
        const auto part = token();
        if (part.empty()) return false;
        const auto end = part.data() + part.size();
        const auto parsed = std::from_chars(part.data(), end, value);
        return parsed.ec == std::errc{} && parsed.ptr == end;
    }
};

bool index_version(std::string_view line, int& version) {
    constexpr std::string_view prefix = "# strata pack index v";
    if (line.substr(0, prefix.size()) != prefix) return true;
    IndexFields f{line.substr(prefix.size())};
    return !version && f.number(version) && (version == 3 || version == 4);
}

bool index_row(std::string_view line, int version, IndexRow& r, int& kind) {
    IndexFields f{line};
    const auto name = f.token();
    if (name.empty() || name.size() > 255) return false;
    r.name.assign(name);
    return f.number(r.file) && f.number(kind) && f.number(r.src_off) && f.number(r.src_bytes) &&
           f.number(r.dst_off) && f.number(r.dst_bytes) && f.number(r.ne0) && f.number(r.ne1) &&
           (version != 4 || f.number(r.ne2)) && f.number(r.code_bits) && f.number(r.code_bias) &&
           f.number(r.group_elems) && f.number(r.codebook) && f.number(r.has_offset) &&
           f.number(r.codes_bytes) && f.number(r.scales_bytes) && f.number(r.offset_bytes) &&
           f.number(r.scales_fp16) && f.number(r.act_kind) && f.token().empty();
}

// The price walk needs only the first seven fields. Keep its permissive parser
// separate from load's strict 19-field validation.
bool pool_header(const char* line, int& align, uint64_t& pool, int* count = nullptr) {
    uint64_t p = 0;
    int a = 0, tensors = 0;
    IndexFields f{line};
    if (f.token() != "#" || f.token() != "align" || !f.number(a) || f.token() != "pool" ||
        !f.number(p) || f.token() != "tensors" || !f.number(tensors) || !f.token().empty()) return false;
    pool = p;
    align = a;
    if (count) *count = tensors;
    return true;
}

bool pool_row(const char* line, std::string_view& name, uint64_t& bytes) {
    IndexFields f{line};
    const auto tok = f.token();
    if (tok.empty() || tok.size() > 255) return false;
    int i1 = 0, i2 = 0;
    uint64_t d1 = 0, d2 = 0, d3 = 0, dst_bytes = 0;
    if (!f.number(i1) || !f.number(i2) || !f.number(d1) || !f.number(d2) || !f.number(d3) || !f.number(dst_bytes))
        return false;
    name = tok;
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
    const bool has_skip = skip != nullptr && !skip->empty();
    std::string name_buf;
    if (has_skip) name_buf.reserve(128);
    while (std::fgets(line, sizeof line, f.f)) {
        if (line[0] == '#') {
            pool_header(line, align, pool);
            continue;
        }
        if (skip == nullptr) continue;
        std::string_view name_sv;
        uint64_t dst_bytes = 0;
        if (!pool_row(line, name_sv, dst_bytes)) continue;
        if (has_skip) {
            name_buf.assign(name_sv);
            if (skip->count(name_buf)) continue;
        }
        const uint64_t a = align > 0 ? (uint64_t) align : 256;
        uint64_t aligned = 0;
        if (align_up_u64(dst_bytes, a, aligned) || add_overflow_u64(compact, aligned, compact)) {
            err = "index.txt: compacted pool size overflow in " + path;
            return false;
        }
    }
    if (std::ferror(f.f)) { err = "cannot read " + path; return false; }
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
    std::unordered_set<std::string> seen;
    int align = 0, count = 0;
    char line[1024];
    const bool has_skip = !skip.empty();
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
                seen.reserve(static_cast<size_t>(count));
            }
            continue;
        }
        std::string_view name_sv;
        uint64_t bytes = 0, aligned = 0;
        if (!next.pool_ || !pool_row(line, name_sv, bytes)) return false;
        const auto [it, unique] = seen.emplace(name_sv);
        if (!unique) return false;
        if (has_skip && skip.count(*it)) continue;
        // Align each row independently, just as pool_bytes does. If even the whole
        // compact sum fits, every subset and every prefix sum fits as well.
        if (align_up_u64(bytes, (uint64_t) align, aligned) ||
            add_overflow_u64(next.compact_, aligned, next.compact_)) return false;
        if (name_sv.size() < 6 || name_sv.compare(0, 4, "blk.") != 0 ||
            name_sv.find("ple") != std::string_view::npos) continue;
        int64_t l = -1;
        const char* const num_begin = name_sv.data() + 4;
        const char* const num_end = name_sv.data() + name_sv.size();
        const auto parsed = std::from_chars(num_begin, num_end, l);
        if (parsed.ec != std::errc{} || parsed.ptr == num_begin || parsed.ptr == num_end ||
            *parsed.ptr != '.' || l < 0 || l >= (int64_t) rows.size()) return false;
        layers[(size_t) l].emplace_back(name_sv);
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
    int version = 0;
    while (std::fgets(line, sizeof line, f.f)) {
        if (line[0] == '#') {
            if (!index_version(line, version)) { err = "invalid pack index version"; return false; }
            continue;
        }
        if (IndexFields{line}.token() != name) continue;
        IndexRow r;
        int kind = 0;
        if (!index_row(line, version, r, kind)) { err = "cannot parse index row for " + name; return false; }
        code_bits = r.code_bits;
        break;
    }
    if (std::ferror(f.f)) { err = "cannot read " + path; return false; }
    return true;
}

bool WeightTable::read_bf16_host(const std::string& name, std::vector<uint16_t>& out, std::string& err) const {
    return Bf16Reader(*this).read(name, out, err);
}

WeightTable::Bf16Reader::~Bf16Reader() {
    for (const auto& file : files_) if (file.handle) std::fclose(file.handle);
}

bool WeightTable::Bf16Reader::read(const std::string& name, std::vector<uint16_t>& out, std::string& err) {
    const auto it = table_.table_.find(name);
    if (it == table_.table_.end()) { err = name + ": no such tensor"; return false; }
    return read_impl(name, it->second, nullptr, 0, &out, err);
}

bool WeightTable::Bf16Reader::read_into(const std::string& name, const WeightRef& ref,
                                        uint16_t* dst, size_t count, std::string& err) {
    return read_impl(name, ref, dst, count, nullptr, err);
}

bool WeightTable::Bf16Reader::read_impl(const std::string& name, const WeightRef& r, uint16_t* dst, size_t count,
                                        std::vector<uint16_t>* resize, std::string& err) {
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
    if (r.src_off > INT64_MAX || r.src_bytes > INT64_MAX - r.src_off) {
        err = name + ": source offset overflow";
        return false;
    }
    if (!resize && (count != elems || (!dst && count))) {
        err = name + ": wrong BF16 destination extent";
        return false;
    }
    auto& file = files_[r.file_id];  // file_name validated the id
    if (!file.handle) {
        const auto path = table_.pack_dir_ + "/" + fn;
        file.handle = std::fopen(path.c_str(), "rb");
        if (!file.handle) { err = "cannot open " + path; return false; }
        advise_sequential(file.handle);
    }
    if (resize) {
        resize->resize((size_t)elems);
        dst = resize->data();
    }
    if (!elems) return true;
    auto* f = file.handle;
    const bool contiguous = file.next == r.src_off;
    file.next = UINT64_MAX;   // never assume position after failure
    if (!contiguous && !seek_to(f, r.src_off, err, name.c_str())) return false;
    if (raw16) {
        if (!read_next(f, dst, (size_t)bytes2, err, name.c_str())) {
            if (resize) {
                resize->clear();
                resize->shrink_to_fit();
            }
            return false;
        }
        file.next = r.src_off + bytes2;
        return true;
    }
    const size_t needed = std::min<uint64_t>(bytes4, kHostTile);
    if (needed > tile_capacity_) {
        std::unique_ptr<uint8_t[]> next_tile(new (std::nothrow) uint8_t[needed]);
        if (!next_tile) {
            if (resize) {
                resize->clear();
                resize->shrink_to_fit();
            }
            err = name + ": host tile allocation failed";
            return false;
        }
        tile_ = std::move(next_tile);
        tile_capacity_ = needed;
    }
    const bool ok = read_host_tiles(f, r.src_off, bytes4, tile_.get(), err, name.c_str(), [&](uint64_t done, size_t n) {
        gather_bf16_high(tile_.get(), dst + done / 4, n / 4);
    }, true);
    if (ok) {
        file.next = r.src_off + bytes4;
    } else if (resize) {
        resize->clear();
        resize->shrink_to_fit();
    }
    return ok;
}

bool WeightTable::load(const std::string& pack_dir, void* arena_base, uint64_t arena_bytes, std::string& err,
                       const std::set<std::string>* skip, bool exact_hc_fp16, const BeforeUpload* before_upload) {
    // A retry may target the very same arena: exposing the old table
    // after a failed partial upload would be just as unsafe as the new one.
    table_.clear();
    owned_dev_.clear();
    report_ = {};
    pack_dir_.clear();
    pack_dir_.shrink_to_fit();
    if (arena_base == nullptr && arena_bytes > 0) {
        err = "arena_base is null";
        return false;
    }
    const std::string path = pack_dir + "/index.txt";
    FileGuard idx;
    idx.reset(std::fopen(path.c_str(), "rb"));
    if (!idx.f) { err = "cannot open " + path + " (run tools/pack_index.py)"; return false; }

    uint64_t pool = 0;
    int align = 0, declared = 0, version = 0;
    std::vector<IndexRow> rows;
    rows.reserve(512);
    char line[1024];
    while (std::fgets(line, sizeof line, idx.f)) {
        if (!std::strchr(line, '\n') && !std::feof(idx.f)) {
            err = "index.txt: incomplete or overlong line";
            return false;
        }
        if (line[0] == '#') {
            const int previous = version;
            if (!index_version(line, version) || (version != previous && !rows.empty())) {
                err = "index.txt: invalid or misplaced version";
                return false;
            }
            IndexFields header{line};
            if (header.token() == "#" && header.token() == "align") {
                if (pool || !pool_header(line, align, pool, &declared) || !pool || align <= 0 || declared <= 0) {
                    err = "index.txt: invalid or repeated pool header";
                    return false;
                }
                rows.reserve(static_cast<size_t>(declared));
            }
            continue;
        }
        IndexRow r;
        int kind = 0;
        if (!pool || !index_row(line, version, r, kind) || kind < 0 || kind > 5) {
            err = "index.txt: missing header, malformed row or unknown weight kind";
            return false;
        }
        if (r.ne0 < 0 || r.ne1 < 0 || r.ne2 < 0 || (r.ne2 && !r.ne1)) {
            err = "index.txt: invalid shape dimension for " + r.name;
            return false;
        }
        r.elements = r.ne0;
        for (int64_t axis : {r.ne1, r.ne2}) {
            if (!axis) continue;
            if (r.elements > INT64_MAX / axis) {
                err = "index.txt: shape element count overflow for " + r.name;
                return false;
            }
            r.elements *= axis;
        }
        // plan v0.3 P6: a standalone native pack (tools/iq_pack.py) stores 16-bit floats as they are in the GGUF:
        // index kinds 4 (BF16) and 5 (F16) are copied and take the engine forms of kinds 1 and 3
        if (kind == 4 || kind == 5) {
            r.raw16 = true;
            kind = kind == 4 ? (int) WeightKind::Bf16InF32 : (int) WeightKind::F16InF32;
        }
        r.kind = (WeightKind) kind;
        rows.push_back(std::move(r));
    }
    if (std::ferror(idx.f)) { err = "cannot read " + path; return false; }
    idx.close();

    if (pool == 0 || rows.empty()) { err = "index.txt has no header or no rows"; return false; }
    if (rows.size() != static_cast<size_t>(declared)) { err = "index.txt: tensor count mismatch"; return false; }
    if (before_upload && !before_upload->prepare) { err = "missing weight preparation callback"; return false; }
    // Plan v0.3 P1: a skip set compacts the arena.  Kept rows are re-placed in index order at the index's
    // alignment; skipped rows keep their metadata and get no bytes.
    std::vector<uint8_t> skipped(rows.size(), 0);
    if (skip != nullptr) {
        const uint64_t a = align > 0 ? (uint64_t) align : 256;
        const bool has_skip = !skip->empty();
        uint64_t at = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (has_skip && skip->count(rows[i].name)) { skipped[i] = 1; continue; }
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
    {
        namespace vp = strata::glimmer::w10_vram_pinload;
        if (vp::env_w10_vram_curve_pinload_enabled()) {
            size_t live_free_b = 0, live_total_b = 0;
            uint64_t live_free_mib = vp::kRx7800XtTypicalLiveFreeMiB;
            if (cudaMemGetInfo(&live_free_b, &live_total_b) == cudaSuccess) {
                live_free_mib = static_cast<uint64_t>(live_free_b) / vp::kMiB;
            } else {
                (void) cudaGetLastError();
            }
            const uint64_t req_mib = (pool + vp::kMiB - 1ULL) / vp::kMiB;
            const vp::VramBudgetReport br =
                vp::evaluate_vram_budget_w10(live_free_mib, req_mib, true);
            static const bool vp_logged = [&]() noexcept {
                std::fprintf(stderr,
                             "strata: [glimmer_w10_vram_pinload][weights] curve_reserve=%llu MiB "
                             "recovered=%llu MiB usable=%llu MiB req=%llu MiB full_graph=%d SCR=0B\n",
                             static_cast<unsigned long long>(br.curve_reserve_mib),
                             static_cast<unsigned long long>(br.recovered_mib),
                             static_cast<unsigned long long>(br.usable_vram_mib),
                             static_cast<unsigned long long>(br.model_required_mib),
                             br.full_resident_hip_graph ? 1 : 0);
                return true;
            }();
            (void) vp_logged;
        }
    }
    // Validate and plan the kept rows before allocating pinned storage.
    WeightTable next;
    next.pack_dir_ = pack_dir;
    uint8_t* dst_base = static_cast<uint8_t*>(arena_base);
    uint64_t slot_bytes = 0, scratch_bytes = 0, previous_end = 0;
    size_t resident_nonzero = 0;
    bool ordered = true;
    for (size_t row_i = 0; row_i < rows.size(); ++row_i) {
        IndexRow& r = rows[row_i];
        auto entry = next.table_.emplace(r.name, make_weight_ref(r, nullptr, false));
        if (!entry.second) { err = "index.txt: duplicate tensor " + r.name; return false; }
        r.ref = &entry.first->second;
        if (skipped[row_i]) continue;
        if (!file_name(r.file)) { err = r.name + ": unknown pack file id " + std::to_string(r.file); return false; }
        uint64_t end_off = 0;
        if (add_overflow_u64(r.src_off, r.src_bytes, end_off) ||
            end_off > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) {
            err = r.name + ": source read offset overflow";
            return false;
        }
        if (add_overflow_u64(r.dst_off, r.dst_bytes, end_off) || end_off > pool) {
            err = r.name + ": destination span exceeds arena bounds";
            return false;
        }

        if (r.dst_bytes) {
            ++resident_nonzero;
            if (r.dst_off < previous_end) ordered = false;
            previous_end = end_off;
        }
        entry.first->second.data = dst_base ? dst_base + r.dst_off : nullptr;
        entry.first->second.resident = true;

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
            if (r.kind != WeightKind::Verbatim) {
                uint64_t want_src = 0, want_dst = 0;
                if (mul_overflow_u64(r.elements, r.raw16 ? 2 : 4, want_src) ||
                    mul_overflow_u64(r.elements, r.kind == WeightKind::F32 ? 4 : 2, want_dst) ||
                    r.src_bytes != want_src || r.dst_bytes != want_dst) {
                    err = r.name + ": weight spans do not match shape and kind";
                    bad = true;
                }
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
        for (int i = 0; i < n_segs; ++i) {
            const Seg& seg = segs[i];
            // A Copy row used to validate its recorded sizes against
            // themselves. Check the bytes the DMA will actually write.
            if ((seg.conv == Conv::WidenF16 && seg.src_bytes % sizeof(uint16_t)) ||
                output_span(seg.conv, seg.src_bytes) != seg.dst_bytes) {
                err = r.name + ": invalid staging segment width";
                return false;
            }
        }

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
            slot_bytes = std::max(slot_bytes, output);
            if (seg.conv != Conv::Copy) scratch_bytes = std::max(scratch_bytes, input);
        }
    }

    // Pack writers emit monotone offsets. Validate other layouts without
    // changing read order or allocating another index for ordinary packs.
    if (!ordered) {
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        ranges.reserve(resident_nonzero);
        for (size_t i = 0; i < rows.size(); ++i)
            if (!skipped[i] && rows[i].dst_bytes)
                ranges.emplace_back(rows[i].dst_off, rows[i].dst_off + rows[i].dst_bytes);
        std::sort(ranges.begin(), ranges.end());
        for (size_t i = 1; i < ranges.size(); ++i)
            if (ranges[i].first < ranges[i - 1].second) {
                err = "index.txt: overlapping destination spans";
                return false;
            }
    }

    if (before_upload && !before_upload->prepare(before_upload->context, next, err)) return false;

    // Each in-flight transfer owns its output until its event completes. The
    // CPU finishes each conversion before enqueueing, so its input can be
    // reused immediately. Verbatim reads land directly in the upload slot.
    if (slot_bytes > 0 && resident_nonzero > 1) {
        const uint64_t target = std::min(pool, kCoalesceMinSlot);
        if (slot_bytes < target) slot_bytes = target;
    }
    uint64_t stride = 0, stage_bytes = 0;
    if (align_up_u64(slot_bytes, 256, stride) || mul_overflow_u64(stride, 2, stage_bytes) ||
        stage_bytes > (std::numeric_limits<size_t>::max)() ||
        scratch_bytes > (std::numeric_limits<size_t>::max)()) {
        err = "staging buffer size overflow";
        return false;
    }
    std::unique_ptr<uint8_t[]> cpu_scratch;
    if (scratch_bytes) {
        // A complete read initializes every byte consumed by conversion.
        cpu_scratch.reset(new (std::nothrow) uint8_t[(size_t)scratch_bytes]);
        if (!cpu_scratch) {
            err = "cannot allocate CPU weight conversion scratch";
            return false;
        }
    }
    PinnedGuard stage_arena;
    StreamGuard upload_stream(stage_bytes != 0);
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

    PackCursor files[std::size(pack_files)];
    PackCursor* cur = nullptr;
#if !defined(_WIN32)
    const uint64_t prefault_budget = stage_bytes ? prefault_window_bytes() : 0;
#endif

    const double t_read0 = now_ms();
    double upload_ms = 0;
    // Adjacent short outputs can share an existing slot, even across tensor
    // boundaries. No CPU repack, extra pinned memory or writes to arena padding.
    uint64_t batch_off = 0, batch_bytes = 0;
    const IndexRow* batch_first = nullptr;
    struct CopyRun {
        const IndexRow* first = nullptr;
        uint64_t src_off = 0, stage_off = 0, bytes = 0;
        bool grouped = false;
    } copy;
    auto flush_source = [&]() {
        if (!copy.first) return true;
        if (!read_copy_run(*cur, copy.src_off, stage + cur_slot * stride + copy.stage_off,
                           (size_t)copy.bytes, copy.grouped, err, copy.first->name.c_str())) {
            (void)upload_stream.sync();
            return false;
        }
        copy = {};
        return true;
    };
    auto flush = [&]() {
        if (!flush_source()) return false;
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
        upload_stream.pending = true;
        slot_busy[cur_slot] = true;
        cur_slot ^= 1;
        batch_bytes = 0;
        return true;
    };
    for (size_t row_i = 0; row_i < rows.size(); ++row_i) {
        const IndexRow& r = rows[row_i];
        if (skipped[row_i]) continue;
        if (r.src_bytes == 0 && r.dst_bytes == 0) {
            if ((r.kind == WeightKind::Bf16InF32 || r.kind == WeightKind::F16InF32) && !r.raw16) {
                ++next.report_.re_rounded;
            }
            continue;
        }
        if (cur != &files[r.file]) {
            // Finish reads from the previous descriptor, but keep short
            // contiguous output in this slot. Don't defer a ready DMA when
            // the next row already needs a new slot.
            if (!flush_source()) return false;
            if (batch_bytes && (batch_off + batch_bytes != r.dst_off || r.dst_bytes > stride - batch_bytes)) {
                if (!flush()) return false;
            }
            cur = &files[r.file];  // file_name validated every kept row
        }
        if (!cur->f) {
            const char* fn = file_name(r.file);
            const std::string p = pack_dir + "/" + fn;
            cur->reset(std::fopen(p.c_str(), "rb"));
            if (!cur->f) {
                if (upload_stream.pending) (void) upload_stream.sync();
                err = "cannot open " + p;
                return false;
            }
            advise_sequential(cur->f);
#if !defined(_WIN32)
            // Bounded read-ahead prefault window: overlap sequential reads without flooding RAM / causing SSD swap.
            if (prefault_budget > 0) {
                // Merge adjacent short hints only up to the platform's
                // 128 KiB WILLNEED step. No skipped bytes or index holes.
                constexpr uint64_t step = 128ull << 10;
                const int fd = fileno(cur->f);
                if (fd >= 0) {
                    uint64_t advised = 0, start = 0, span = 0;
                    for (size_t j = row_i; j < rows.size() && advised < prefault_budget; ++j) {
                        if (rows[j].file != r.file || skipped[j] || rows[j].src_bytes == 0) continue;
                        const uint64_t take = (std::min)(rows[j].src_bytes, prefault_budget - advised);
                        if (span && (start + span != rows[j].src_off || span >= step || take > step - span)) {
                            strata::platform::advise_willneed(fd, start, span);
                            span = 0;
                        }
                        if (!span) start = rows[j].src_off;
                        span += take;
                        advised += take;
                    }
                    if (span) strata::platform::advise_willneed(fd, start, span);
                }
            }
#endif
        }

        for (int si = 0; si < r.n_segs; ++si) {
            const Seg& s = r.segs[si];
            if (s.src_bytes == 0 && s.dst_bytes == 0) continue;
            const bool widening = (s.conv == Conv::WidenF16);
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
                    cudaError_t eq = cudaEventQuery(slot_ev.ev[cur_slot]);
                    if (eq == cudaErrorNotReady) {
                        eq = cudaEventSynchronize(slot_ev.ev[cur_slot]);
                    }
                    if (eq != cudaSuccess) {
                        (void) cudaGetLastError();
                        (void) upload_stream.sync();
                        err = "async upload sync failed for " + r.name;
                        return false;
                    }
                    upload_ms += now_ms() - u0;
                    slot_busy[cur_slot] = false;
                }
                uint8_t* const sout = stage + cur_slot * stride + batch_bytes;
                uint8_t* const sin = s.conv == Conv::Copy ? sout : cpu_scratch.get();
                uint64_t read_off = 0, read_off2 = 0;
                if (add_overflow_u64(r.src_off, s.src_off, read_off) ||
                    add_overflow_u64(read_off, done, read_off2)) {
                    (void) upload_stream.sync();
                    err = r.name + ": source read offset overflow";
                    return false;
                }
                // Raw HC copies may be consumed in place before DMA. They
                // must not enter the lazy Copy run, even if later rejected
                // as nonrepresentable by the value-level conversion check.
                const bool hc_read_now = exact_hc_fp16 && r.raw16 && r.kind == WeightKind::Bf16InF32 &&
                    r.n_segs == 1 && s.conv == Conv::Copy && done == 0 && n == r.src_bytes &&
                    n == r.dst_bytes && r.ne0 > 0 && r.ne0 % 8 == 0 && r.ne1 > 0 &&
                    (reinterpret_cast<uintptr_t>(dst_base + write_off) & 15u) == 0 &&
                    kernels::hc_fp16::matrix_name(r.name);
                if (s.conv == Conv::Copy && !hc_read_now) {
                    // Both address spaces must be adjacent in the same
                    // open file and upload slot. Never fill an index gap
                    // just to make one wider read.
                    if (copy.first && read_off2 == copy.src_off + copy.bytes &&
                        batch_bytes == copy.stage_off + copy.bytes) {
                        copy.bytes += n;
                        copy.grouped = true;
                    } else {
                        if (!flush_source()) return false;
                        copy = CopyRun{&r, read_off2, batch_bytes, n, false};
                    }
                } else {
                    if (!flush_source()) return false;
                    if (!cur->read(read_off2, sin, (size_t) n, err, r.name.c_str())) {
                        (void) upload_stream.sync();
                        return false;
                    }
                }
                const uint8_t* src = sin;

                switch (s.conv) {
                    case Conv::Copy:
                        break;
                    case Conv::Bf16High:
                        gather_bf16_high(src, reinterpret_cast<uint16_t*>(sout), n / 4);
                        break;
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

                // Operate inside the already populated pinned slot, before
                // exposing it to asynchronous DMA. Oversized / partial or
                // promoted-F32 matrices are not part of this path.
                if (hc_read_now) {
                    auto& ref = *r.ref;
                    if (ref.resident && ref.elements > 0 && uint64_t(ref.elements) == n / 2 && (n & 1u) == 0 &&
                        kernels::hc_fp16::convert_matrix(sout, size_t(ref.elements))) {
                        ref.hc_fp16 = true;
                        ++next.report_.hc_fp16_tensors;
                        next.report_.hc_fp16_max_elements = std::max(next.report_.hc_fp16_max_elements, size_t(ref.elements));
                    }
                }
                batch_bytes += out_bytes;
                // Keep full-chunk DMA overlapped with the next CPU conversion.
                if ((n == CHUNK || batch_bytes == stride) && !flush()) return false;
                done += n;
            }
        }

        if ((r.kind == WeightKind::Bf16InF32 || r.kind == WeightKind::F16InF32) && !r.raw16) {
            ++next.report_.re_rounded;
            next.report_.bytes_saved += r.src_bytes - r.dst_bytes;
        }
    }
    if (!flush()) return false;
    for (auto& file : files) file.close();

    const double u_tail = now_ms();
    if (upload_stream.pending && upload_stream.sync() != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string(gpu_api_name("cudaStreamSynchronize", "hipStreamSynchronize")) + " after the load failed";
        return false;
    }
    upload_ms += now_ms() - u_tail;

    next.report_.tensors = next.table_.size();
    next.report_.arena_bytes = pool;
    next.report_.read_ms = std::max(0.0, now_ms() - t_read0 - upload_ms);
    next.report_.upload_ms = upload_ms;
    *this = std::move(next);
    return true;
}

const WeightRef* WeightTable::find(const std::string& name) const {
    const auto it = table_.find(name);
    return it == table_.end() ? nullptr : &it->second;
}

void WeightTable::hc_q8_names(int64_t n_layers, std::set<std::string>& out) {
    char buf[64];
    for (int64_t l = 0; l < n_layers; ++l) {
        for (const char* h : {"hc_attn_", "hc_ffn_"}) {
            for (const char* m : {"down", "up"}) {
                const int n = std::snprintf(buf, sizeof buf, "blk.%lld.%s%s.weight", (long long) l, h, m);
                if (n > 0 && static_cast<size_t>(n) < sizeof buf) {
                    out.emplace(buf, static_cast<size_t>(n));
                } else {
                    out.insert("blk." + std::to_string(l) + "." + h + m + ".weight");
                }
            }
        }
    }
}

bool WeightTable::load_hc_q8(const std::string& pack_dir, uint64_t& bytes, std::string& err) {
    bytes = 0;
    struct Pending { WeightRef* w; uint8_t* codes; float* scales; };
    std::vector<Pending> todo;
    uint64_t largest = 0;
    for (auto& [name, w] : table_) {
        if (w.resident) continue;
        const std::string_view sv(name);
        const bool hc = sv.find(".hc_attn_down.") != std::string_view::npos ||
                        sv.find(".hc_attn_up.") != std::string_view::npos ||
                        sv.find(".hc_ffn_down.") != std::string_view::npos ||
                        sv.find(".hc_ffn_up.") != std::string_view::npos;
        if (!hc) continue;
        // the pack holds BF16 either promoted to f32 (4 B/elem) or as it is in the GGUF (a native pack, 2 B/elem)
        uint64_t b2 = 0, b4 = 0;
        if (w.elements < 0 || w.kind != WeightKind::Bf16InF32 || w.ne0 % 32 != 0 ||
            mul_overflow_u64((uint64_t) w.elements, 2, b2) || mul_overflow_u64((uint64_t) w.elements, 4, b4) ||
            (w.src_bytes != b4 && w.src_bytes != b2)) {
            err = "STRATA_HC_REQ8: " + name + " is not a BF16 tensor of whole 32-value blocks";
            return false;
        }
        if (w.src_off > INT64_MAX || w.src_bytes > INT64_MAX - w.src_off) {
            err = "STRATA_HC_REQ8: " + name + " source offset overflow";
            return false;
        }
        todo.push_back({&w, nullptr, nullptr});
        largest = std::max(largest, w.src_bytes);
    }
    if (todo.empty()) return true;
    // Order pack reads by (file_id, src_off) so disk I/O stays sequential and avoids file reopens.
    std::sort(todo.begin(), todo.end(), [](const Pending& a, const Pending& b) {
        if (a.w->file_id != b.w->file_id) return a.w->file_id < b.w->file_id;
        return a.w->src_off < b.w->src_off;
    });
    uint64_t total = 0;
    for (const auto& pc : todo) {
        const auto* w = pc.w;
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
    if (total == 0) {
        for (const auto& pc : todo) {
            pc.w->data = nullptr;
            pc.w->q8_scale = nullptr;
            pc.w->resident = true;
            pc.w->bytes = 0;
        }
        return true;
    }
    DevGuard dev_guard;
    if (cudaMalloc((void**) &dev_guard.p, (size_t) total) != cudaSuccess || dev_guard.p == nullptr) {
        (void) cudaGetLastError();
        err = std::string("STRATA_HC_REQ8: ") + gpu_api_name("cudaMalloc", "hipMalloc") + " failed";
        return false;
    }
    uint8_t* dev = dev_guard.p;
    // Coalesce all quantized codes + scales into one host buffer and issue a single async H2D DMA.
    // Quantization writes all codes and scales. Only the alignment
    // gaps need explicit initialization before the combined upload.
    PinnedGuard host_pinned;
    std::unique_ptr<uint8_t[]> host_pageable;
    uint8_t* host_buf = nullptr;
    const uint64_t phys_b = strata::platform::total_physical_memory();
    if (phys_b > 0 && strata::glimmer::w10_vram_pinload::check_pinned_ram_guardrail(total, phys_b) &&
        cudaHostAlloc(&host_pinned.p, (size_t) total, cudaHostAllocDefault) == cudaSuccess) {
        host_buf = static_cast<uint8_t*>(host_pinned.p);
    } else {
        (void) cudaGetLastError();
        host_pageable.reset(new (std::nothrow) uint8_t[(size_t) total]);
        host_buf = host_pageable.get();
    }
    if (!host_buf) {
        err = "STRATA_HC_REQ8: host staging allocation failed";
        return false;
    }
    // A whole 32-value block is 64 or 128 bytes; every tile boundary
    // is also a block boundary. Promoted floats are consumed in place.
    static_assert(kHostTile % 128 == 0);
    const size_t tile_floats = static_cast<size_t>(std::min<uint64_t>(largest, kHostTile) / sizeof(float));
    std::unique_ptr<float[]> tile(tile_floats ? new (std::nothrow) float[tile_floats] : nullptr);
    if (tile_floats && !tile) {
        err = "STRATA_HC_REQ8: host tile allocation failed";
        return false;
    }
    PackCursor cur;
    int cur_file = -1;
    uint64_t at = 0;
    for (auto& pc : todo) {
        WeightRef* w = pc.w;
        const size_t n_elems = (size_t) w->elements;
        if (n_elems == 0) continue;
        if (w->file_id != cur_file) {
            const char* fn = file_name(w->file_id);
            if (fn == nullptr) {
                err = "STRATA_HC_REQ8: invalid pack file id";
                return false;
            }
            const std::string path = pack_dir + "/" + fn;
            cur.reset(std::fopen(path.c_str(), "rb"));
            if (!cur.f) { err = "STRATA_HC_REQ8: cannot open " + path; return false; }
            cur.next = 0;
            cur_file = w->file_id;
            advise_sequential(cur.f);
        }
        const bool raw16 = w->src_bytes == (uint64_t) w->elements * 2;
        const size_t nb = n_elems / 32;
        pc.codes = dev + at;
        int8_t* h_q = reinterpret_cast<int8_t*>(host_buf + at);
        uint64_t q_al = 0, sc_al = 0;
        (void) align_up_u64(n_elems, 256, q_al);
        at += q_al;
        pc.scales = reinterpret_cast<float*>(dev + at);
        float* h_sc = reinterpret_cast<float*>(host_buf + at);
        (void) align_up_u64(nb * 4, 256, sc_al);
        at += sc_al;
        if (q_al > n_elems) std::memset(h_q + n_elems, 0, static_cast<size_t>(q_al - n_elems));
        if (sc_al > nb * 4) std::memset(h_sc + nb, 0, static_cast<size_t>(sc_al - nb * 4));
        const size_t block_bytes = raw16 ? 64 : 128;
        auto quantize = [&](uint64_t done, size_t n) {
            for (size_t i = 0; i < n; i += block_bytes) {
                const size_t b = (done + i) / block_bytes;
                const auto* src = reinterpret_cast<const uint8_t*>(tile.get()) + i;
                if (i + 2 * block_bytes < n) prefetch_nta_read(src + 2 * block_bytes);
                float blk[32];
                const float* vals = tile.get() + i / sizeof(float);
                if (raw16) {
                    for (int j = 0; j < 32; ++j) {
                        uint16_t code;
                        std::memcpy(&code, src + j * 2, 2);
                        const uint32_t bits = uint32_t(code) << 16;
                        std::memcpy(&blk[j], &bits, 4);
                    }
                    vals = blk;
                }
                float amax = 0.f;
                bool non_finite = false;
                for (int j = 0; j < 32; ++j) {
                    const float a = std::fabs(vals[j]);
                    if (!std::isfinite(a)) { non_finite = true; break; }
                    if (a > amax) amax = a;
                }
                const float d = non_finite ? 0.f : (amax / 127.f);
                const float inv_d = (d > 0.f) ? (1.f / d) : 0.f;
                const float id = std::isfinite(inv_d) ? inv_d : 0.f;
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
        };
        const bool positioned = (cur.next == w->src_off);
        cur.next = UINT64_MAX;
        if (!read_host_tiles(cur.f, w->src_off, w->src_bytes, tile.get(), err, "STRATA_HC_REQ8", quantize, positioned))
            return false;
        cur.next = w->src_off + w->src_bytes;
    }
    cur.close();
    StreamGuard upload_stream;
    if (cudaMemcpyAsync(dev, host_buf, (size_t) total, cudaMemcpyHostToDevice, upload_stream.s) != cudaSuccess ||
        upload_stream.sync() != cudaSuccess) {
        (void) cudaGetLastError();
        err = "STRATA_HC_REQ8: upload failed";
        return false;
    }
    // Keep the guard armed until vector insertion succeeds.
    owned_dev_.emplace_back(dev_guard.p, [](void* p) { if (p) (void) cudaFree(p); });
    (void) dev_guard.release();
    for (const auto& pc : todo) {
        pc.w->data = pc.codes;
        pc.w->q8_scale = pc.scales;
        pc.w->resident = true;
        pc.w->bytes = (uint64_t)pc.w->elements / 32 * 36;
    }
    bytes = total;
    return true;
}

}  // namespace strata::core
