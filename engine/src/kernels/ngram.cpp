// src/kernels/ngram.cpp - P2.S4: the PLE n-gram hash and the IQ4_NL table read.
//
// See include/strata/kernels/ngram.hpp for the semantics, the rival readings, and the note on MADV_RANDOM.
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple_q8_groups.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/ngram/ple_reader.hpp"
#include "strata/ngram/ple_prefetch_slots.hpp"
#include "strata/ngram/r21_ple_window_dedup.hpp"
#include "strata/ngram/ple_stream_gather.hpp"
#include "strata/ngram/ple_cp2.hpp"
#include "strata/core/progress.hpp"
#include "strata/platform/memory.hpp"
#if defined(__linux__)
#include "strata/platform/linux_mem_tune.hpp"
#include "strata/ngram/cuda_ple_sm86.h"
#include <dlfcn.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <charconv>
#include <string_view>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <iterator>
#if !defined(_WIN32)
#include <sys/mman.h>
#include <sys/resource.h>
#endif
#include <algorithm>
#include <atomic>
#include <exception>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>
#include <utility>
#include <stdexcept>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__AVX__) || defined(__F16C__) || defined(__BMI2__)
#include <immintrin.h>
#endif

#if defined(_WIN32)
// `PrefetchVirtualMemory` (memoryapi.h, Windows 8+) is the whole point of the change in `gather` below.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace strata::kernels {

namespace {
/// The A/B arm.  Host-token-path only, so it needs no atomics; see the note on `ple_prefetch_enable`.
bool g_ple_prefetch = true;

bool strict_zero_ssd() noexcept {
    const char* flag = std::getenv("STRATA_STRICT_ZERO_SSD");
    return flag && flag[0] == '1' && flag[1] == '\0';
}

inline void prefetch_row_l1(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#else
    (void) p;
#endif
}

inline void prefetch_row_l2(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 2);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T1);
#else
    (void) p;
#endif
}
}  // namespace

void ple_prefetch_enable(bool on) { g_ple_prefetch = on; }
bool ple_prefetch_enabled() { return g_ple_prefetch; }

PleConsts ple_artifact_consts() {
    // docs/gguf-dump-shard1.txt, verbatim.  Written once here rather than derived, because `head_offsets` is
    // ALSO in the metadata as its own array - and deriving one from the other would hide a mismatch between
    // them instead of surfacing it.  The parity test checks the two agree.
    PleConsts c{};
    c.mult[0] = 23703573157769ull;
    c.mult[1] = 20109073645365ull;
    c.mult[2] = 8052911324071ull;
    const uint64_t vocab[PLE_N_HEADS] = {
        20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
        20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
    const uint64_t offset[PLE_N_HEADS] = {
        0,        20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
        160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        c.vocab[i] = vocab[i];
        c.offset[i] = offset[i];
    }
    return c;
}

bool ple_consts_from_arrays(const std::vector<uint64_t>& mult, const std::vector<uint64_t>& vocab,
                            const std::vector<uint64_t>& offset, uint64_t table_rows, PleConsts& out, std::string& err) {
    if (mult.size() != (size_t) NGRAM_SIZE || vocab.size() != (size_t) PLE_N_HEADS || offset.size() != (size_t) PLE_N_HEADS) {
        err = "the PLE metadata holds " + std::to_string(mult.size()) + " multipliers, " + std::to_string(vocab.size()) +
              " head sizes and " + std::to_string(offset.size()) + " head offsets; the engine needs " +
              std::to_string(NGRAM_SIZE) + ", " + std::to_string(PLE_N_HEADS) + " and " + std::to_string(PLE_N_HEADS);
        return false;
    }
    PleConsts c{};
    for (int i = 0; i < NGRAM_SIZE; ++i) c.mult[i] = mult[i];
    for (int h = 0; h < PLE_N_HEADS; ++h) {
        if (vocab[h] == 0) { err = "PLE head " + std::to_string(h) + " has a hash modulus of 0"; return false; }
        if (table_rows != 0 && (offset[h] > table_rows || vocab[h] > table_rows - offset[h])) {
            err = "PLE head " + std::to_string(h) + " (offset " + std::to_string(offset[h]) + ", " + std::to_string(vocab[h]) +
                  " rows) reaches past the table's " + std::to_string(table_rows) + " rows";
            return false;
        }
        c.vocab[h] = vocab[h];
        c.offset[h] = offset[h];
    }
    out = c;
    return true;
}

bool read_swift_ple_consts(const GgufFile& f, PleConsts& out, std::string& err) {
    const auto* mult = f.get("qwen4exp.ple.layer_multipliers");
    const auto* vocab = f.get("qwen4exp.ple.head_vocab_sizes");
    const auto* offsets = f.get("qwen4exp.ple.head_offsets");
    if (!mult && !vocab && !offsets) return true;
    // Consume the checked header in place. Do not build three temporary
    // vectors, or interpret floats/strings (whose integer field is zero).
    auto read = [&](const MetaValue* v, auto& dst, const char* name) {
        if (!v || v->type != MetaType::ARRAY || !meta_is_int_type(v->elem) ||
            v->count != std::size(dst) || v->items.size() != v->count) {
            err = std::string("qwen4exp.ple.") + name + " must contain " +
                  std::to_string(std::size(dst)) + " integers";
            return false;
        }
        for (size_t i = 0; i < std::size(dst); ++i) dst[i] = v->items[i].u;
        return true;
    };
    PleConsts c;
    if (!read(mult, c.mult, "layer_multipliers") || !read(vocab, c.vocab, "head_vocab_sizes") ||
        !read(offsets, c.offset, "head_offsets")) return false;
    for (int h = 0; h < PLE_N_HEADS; ++h) {
        // Check the inclusive last row before any addition or narrowing.
        // The actual table extent is checked separately when it is opened.
        if (!c.vocab[h] || c.offset[h] > UINT32_MAX || c.vocab[h] - 1 > UINT32_MAX - c.offset[h]) {
            err = "PLE head " + std::to_string(h) + " has an empty or unaddressable uint32 row range";
            return false;
        }
    }
    out = c;
    return true;
}

uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n) {
    if (ctx == nullptr || mult == nullptr || n <= 0) return 0;
    // The first term is an ASSIGNMENT and the rest are XORed into it, which is how the source writes it
    // (`uint64_t mixed = ctx[0]*m[0]; for j=1.. mixed ^= ctx[j]*m[j];`).  Every product wraps mod 2^64,
    // which is what the `(uint64_t)` casts in the source make explicit.
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

namespace {
class PleRowHash {
public:
    explicit PleRowHash(const PleConsts& c) : c_(c) {
#if defined(__SIZEOF_INT128__)
        // Exact reciprocal modulo. q = high64(x * floor((2^64-1)/d))
        // is at most one below floor(x/d) for every uint64_t x, d >= 1.
        // Key by values, not the address of a reloadable PleConsts.
        static thread_local uint64_t moduli[PLE_N_HEADS] = {};
        static thread_local uint64_t inv[PLE_N_HEADS] = {};
        if (std::memcmp(moduli, c.vocab, sizeof(moduli)) != 0) {
            for (int h = 0; h < PLE_N_HEADS; ++h) {
                moduli[h] = c.vocab[h];
                inv[h] = moduli[h] ? (~uint64_t{0}) / moduli[h] : 0;
            }
        }
        inv_ = inv;
#endif
    }

    void rows(int32_t token, int32_t older, int32_t recent, uint32_t* dst) const {
        static_assert(NGRAM_SIZE == 3);
        // Context is OLDEST FIRST. Only a predecessor can cut the
        // sequence, replacing itself and every older position with EOS.
        const bool recent_cut = recent < 0 || recent == PLE_EOS_TOKEN_ID;
        const int32_t p1 = recent_cut ? PLE_EOS_TOKEN_ID : recent;
        const int32_t p2 = recent_cut || older < 0 || older == PLE_EOS_TOKEN_ID ? PLE_EOS_TOKEN_ID : older;
        const uint64_t bi = (uint64_t)token * c_.mult[0] ^ (uint64_t)p1 * c_.mult[1];
        const uint64_t tri = bi ^ (uint64_t)p2 * c_.mult[2];
        group<0>(bi, dst);
        group<HEADS_PER_NGRAM>(tri, dst);
    }

private:
    template <int Base>
    void group(uint64_t mixed, uint32_t* dst) const {
        for (int h = Base; h < Base + HEADS_PER_NGRAM; ++h) {
            const uint64_t d = c_.vocab[h];
#if defined(__SIZEOF_INT128__)
            if (d == 0) { dst[h] = (uint32_t)c_.offset[h]; continue; }
            const uint64_t q = static_cast<uint64_t>((static_cast<__uint128_t>(mixed) * inv_[h]) >> 64);
            uint64_t rem = mixed - q * d;
            if (rem >= d) rem -= d;
            dst[h] = (uint32_t)(rem + c_.offset[h]);
#else
            dst[h] = (uint32_t)((d ? mixed % d : 0) + c_.offset[h]);
#endif
        }
    }

    const PleConsts& c_;
#if defined(__SIZEOF_INT128__)
    const uint64_t* inv_;
#endif
};
}  // namespace

void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out) {
    if (n_tokens <= 0 || tokens == nullptr || prev == nullptr || out == nullptr) return;
    const PleRowHash hash(c);
    for (size_t i = 0; i < static_cast<size_t>(n_tokens); ++i)
        hash.rows(tokens[i], prev[2*i], prev[2*i+1], out + i * PLE_N_HEADS);
}

void ngram_contiguous_rows(const int64_t* tokens, size_t n_tokens, const int32_t prev[2],
                           const PleConsts& c, uint32_t* out) {
    if (!n_tokens || tokens == nullptr || prev == nullptr || out == nullptr) return;
    const PleRowHash hash(c);  // one modulus-cache lookup for the entire chunk
    int32_t older = prev[0], recent = prev[1];
    for (size_t i = 0; i < n_tokens; ++i) {
        const int32_t token = static_cast<int32_t>(tokens[i]);
        hash.rows(token, older, recent, out + i * PLE_N_HEADS);
        older = recent;
        recent = token;
    }
}

#include "ngram_dequant.inl"

const PleFormatInfo* ple_formats() { return kPleFormats; }
int ple_format_count() { return kPleFormatCount; }
const PleFormatInfo& ple_format_info(PleFormat f) {
    const int idx = (int) f;
    return kPleFormats[(idx >= 0 && idx < kPleFormatCount) ? idx : 0];
}
const PleFormatInfo* ple_format_for_type(const char* gguf_type_name) {
    if (gguf_type_name == nullptr) return nullptr;
    for (const PleFormatInfo& f : kPleFormats)
        if (std::strcmp(f.gguf_type, gguf_type_name) == 0) return &f;
    return nullptr;
}
bool ple_gguf_table_only(const strata::GgufFile& f) {
    const MetaValue* v = f.get("general.architecture");
    if (v != nullptr && v->s == "strata-ple") return true;
    // #6026 / #6013: a file whose ONLY tensor is the table (a published PLE GGUF with the model's architecture, an
    // Unsloth engram table without one, a set's table-only shard) holds no projections either.  By content, not by
    // name or split keys; a file with any other tensor stays a model shard (#5942 kept every --ple-gguf out: too wide)
    const std::vector<TensorInfo>& ts = f.tensors();
    return ts.size() == 1 && ts[0].name == "per_layer_token_embd.weight";
}
std::string ple_format_list() {
    std::string out;
    for (int i = 0; i < kPleFormatCount; ++i) {
        const PleFormatInfo& f = kPleFormats[i];
        if (i > 0) out += i + 1 == kPleFormatCount ? " or " : ", ";
        out += std::strcmp(f.gguf_type, "I8") == 0 ? (f.id == PleFormat::NVFP4 ? "NVFP4 (I8)" : "FP8 (I8)") : f.name;
    }
    return out;
}

static_assert(PLE_ROW_BYTES_MAX >= PLE_ROW_BYTES && PLE_ROW_BYTES_MAX >= PLE_ROW_BYTES_FP8, "row buffers too small");

namespace {
// Wave 22: persistent worker pool for PleTable::gather_batch() (mirrors HostCopyPool in conversation_snapshot.cpp:
// leaked intentionally on process exit so Windows CRT teardown never deadlocks on parked threads; 0% CPU while idle).
class PleGatherPool {
public:
    explicit PleGatherPool(unsigned total_threads)
        : n_workers_(total_threads > 1u ? total_threads - 1u : 0u) {
        workers_.reserve(n_workers_);
        for (unsigned w = 0; w < n_workers_; ++w) {
            const unsigned tid = w + 1u;
            workers_.emplace_back([this, tid] {
                uint64_t seen = 0;
                for (;;) {
                    void (*fn)(void*, unsigned) = nullptr;
                    void* ctx = nullptr;
                    unsigned active = 0;
                    {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_start_.wait(lk, [&] { return gen_ != seen; });
                        seen = gen_;
                        fn = cur_fn_;
                        ctx = cur_ctx_;
                        active = active_thr_;
                    }
                    if (fn != nullptr && tid < active) fn(ctx, tid);
                    if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> lk(mu_);
                        cv_done_.notify_one();
                    }
                }
            });
        }
    }

    unsigned size() const { return n_workers_ + 1; }

    template <typename Fn>
    void run(unsigned use_thr, Fn&& fn) {
        if (use_thr <= 1u || n_workers_ == 0u) {
            fn(0u);
            return;
        }
        const unsigned clamped = std::min(use_thr, n_workers_ + 1u);
        std::lock_guard<std::mutex> run_lk(run_mu_);
        auto trampoline = [](void* p, unsigned tid) { (*static_cast<Fn*>(p))(tid); };
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = +trampoline;
            cur_ctx_ = &fn;
            active_thr_ = clamped;
            remaining_.store(static_cast<int>(n_workers_), std::memory_order_release);
            ++gen_;
        }
        cv_start_.notify_all();
        std::exception_ptr err;
        try {
            fn(0u);
        } catch (...) {
            err = std::current_exception();
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return remaining_.load(std::memory_order_acquire) == 0; });
        cur_fn_ = nullptr;
        cur_ctx_ = nullptr;
        if (err) std::rethrow_exception(err);
    }

private:
    unsigned n_workers_ = 0;
    std::mutex run_mu_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t gen_ = 0;
    void (*cur_fn_)(void*, unsigned) = nullptr;
    void* cur_ctx_ = nullptr;
    unsigned active_thr_ = 0;
    std::atomic<int> remaining_{0};
    std::vector<std::thread> workers_;
};

PleGatherPool& ple_gather_pool() {
    static PleGatherPool* pool =
        new PleGatherPool(std::min(8u, std::max(1u, std::thread::hardware_concurrency())));
    return *pool;
}
}  // namespace

struct PleTable::Impl {
    GgufFile* file = nullptr;
    const uint8_t* data = nullptr;
    uint64_t n_rows = 0;
    const PleFormatInfo* fmt = &ple_format_info(PleFormat::IQ4_NL);   // the table's format (#296: Q5_0 is one of them)
    mutable uint64_t bytes_read = 0;
    // Direct mode (plan v0.3 P2): the mapping above is released after the header parse and every row comes
    // from an unbuffered SSD read into `raw`.
    PleIo mode = PleIo::Mmap;
    strata::ngram::PleReader reader;
    strata::ngram::PleReader::Ticket ticket;
    bool pending = false;
    bool pending_ready = false;   // exact prefetch hit already copied to raw
    bool locked = false;
    bool locked_linux_tune = false;
    bool faulted = false;   // true when --ple-io ram already touched/locked every page in RAM (skip per-row madvise!)
    // the table is shared by the prompt path and the decode windows; they can use it at once (one on a worker thread)
    std::recursive_mutex mu;
#if defined(__linux__)
    void* cuda_dl = nullptr;
    void* cuda_handle = nullptr;
    decltype(&strata_ple_cuda_gather_f32) cuda_gather_f32 = nullptr;
    decltype(&strata_ple_cuda_gather_raw) cuda_gather_raw = nullptr;
    decltype(&strata_ple_cuda_get_stats)  cuda_get_stats  = nullptr;
    decltype(&strata_ple_cuda_close)      cuda_close      = nullptr;
#endif
    uint32_t rows[PLE_N_HEADS] = {};
    uint8_t raw[PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    static constexpr size_t kMaxPrefetch = 16;
    strata::ngram::PlePrefetchSlots<PLE_N_HEADS, kMaxPrefetch, PLE_ROW_BYTES_MAX,
                                    strata::ngram::PleReader::Ticket> prefetches;
#if defined(__linux__)
    size_t hint_page = 0;
    bool hint_reported = false;
    strata::ngram::PleHintReceipt<PLE_N_HEADS * kMaxPrefetch> hinted;
    bool refault_hints() const noexcept { return hint_page && file && !locked && faulted; }
    void hint_mmap(const uint32_t* ids, size_t count, bool remember) {
        if (!data || !g_ple_prefetch || locked || (faulted && !refault_hints())) { hinted.n = 0; return; }
        if (!remember && hinted.consume(ids, count)) return;
        const bool ok = strata::ngram::ple_page_hints(reinterpret_cast<uintptr_t>(data), rb, n_rows,
            ids, count, hint_page, [this](uintptr_t p, size_t n) {
                if (madvise(reinterpret_cast<void*>(p), n, MADV_WILLNEED)) return false;
                if (!hint_reported) {
                    hint_reported = true;
                    std::fprintf(stderr, "strata ple: merged mmap hints active (page=%zu)\n", hint_page);
                }
                return true;
            });
        if (!ok) hinted.n = 0;
        else if (remember) hinted.record(ids, count);
    }
#endif
    // Both whole verify groups and MTP's incremental prefetches may
    // reuse earlier rows. Keep every submitted ticket at its original
    // address; the inverse map points only to already-issued row storage.
    struct Window {
        static constexpr size_t capacity = PLE_N_HEADS * kMaxPrefetch;
        strata::ngram::r21::PleWindowRowOwners<capacity> owners;
        size_t slots = 0, pending_saved = 0;
        uint64_t saved = 0, decoded_once = 0;
        // A scalar issue can coexist with a new prefetch before collect.
        // Never store this map in the next window's physical[] or unique[].
        uint32_t scalar_ids[PLE_N_HEADS];
        uint8_t scalar_map[PLE_N_HEADS], scalar_hits = 0;
        uint32_t unique[capacity], physical[capacity];

        void reset() {
            slots = pending_saved = 0;
            owners.reset();
        }

        size_t append(const uint32_t* ids, size_t first, size_t n) {
            // A repeat of a full head group repeats its first row. Skip
            // isolated collisions if this filter misses them; only full-ID
            // equality in the planner below may actually eliminate a row.
            bool likely = false;
            for (size_t i = first; !likely && i < first + n; i += PLE_N_HEADS)
                for (size_t j = 0; j < i; j += PLE_N_HEADS)
                    if (ids[i] == ids[j] || ids[i + HEADS_PER_NGRAM] == ids[j + HEADS_PER_NGRAM]) {
                        likely = true;
                        break;
                    }
            if (!likely) return n;
            // If admission was skipped earlier, index those immutable
            // prefix rows now. Their original physical tickets stay put.
            for (size_t i = owners.size(); i < first; ++i) owners.insert(ids, i);
            const size_t mapped = slots * PLE_N_HEADS;
            size_t count = 0;
            for (size_t i = first; i < first + n; ++i) {
                const size_t owner = owners.insert(ids, i);
                if (owner == i) {
                    physical[i] = uint32_t(first + count);
                    unique[first + count++] = ids[i];
                } else {
                    physical[i] = owner < mapped || owner >= first ? physical[owner] : uint32_t(owner);
                }
            }
            // A newly committed map covers the whole prefix, including
            // any gaps that were previously issued without compaction.
            if (count < n)
                for (size_t i = mapped; i < first; ++i) physical[i] = uint32_t(i);
            return count;
        }

        void commit(size_t first, size_t n, size_t count) noexcept {
            slots = (first + n) / PLE_N_HEADS;
            pending_saved += n - count;
        }
    };
    std::unique_ptr<Window> window;
    bool resident_decode = false, pending_borrowed = false;
    uint64_t resident_rows = 0;

    // An id=0 never comes from PleReader::issue. It means no new I/O:
    // an immutable encoded-RAM borrow, or (R21 only) a slot backed by
    // earlier tickets. A window never borrows resident pointers.
    bool borrow(const uint32_t* ids, size_t n) {
        return resident_decode && !window && !check_on() && reader.prefetch_resident(ids, n);
    }
    bool collect(strata::ngram::PleReader::Ticket t, std::string& err) {
        return !t.id || reader.collect(t, err);
    }
    void decode_borrowed(const uint32_t* ids, size_t n, float* out, const char* where, bool check) {
        alignas(64) static constexpr uint8_t absent[PLE_ROW_BYTES_MAX] = {};
        for (size_t h = 0; h < n; ++h) {
            const auto* src = reader.ram_row_ptr(ids[h]);
            float* dst = out + h * PLE_HEAD_DIM;
            decode(src ? src : absent, dst);
            if (check) check_row(where, ids[h], src ? src : absent, dst);
        }
        resident_rows += n;
    }

    // PlePrefetchSlots calls this only for missing, distinct token keys.
    // Full token duplicates were already free; do not count them as R21.
    strata::ngram::PleReader::Ticket issue(const uint32_t* ids, size_t n, uint8_t* dst) {
        if (window) {
            const size_t first = prefetches.size() * PLE_N_HEADS;
            if (!first) window->reset();
            if (first + n > PLE_N_HEADS && !check_on()) {
                const size_t count = window->append(prefetches.key(0), first, n);
                try {
                    if (count == n) return reader.issue(ids, n, dst);
                    // Zero demand is dependency-only. Errors propagate
                    // through the earlier collected original tickets.
                    const auto ticket = count ? reader.issue(window->unique + first, count, dst) :
                                                strata::ngram::PleReader::Ticket{};
                    window->commit(first, n, count);
                    return ticket;
                } catch (...) {
                    // The caller may retry with DIFFERENT IDs at first.
                    // Earlier output maps and tickets are still committed.
                    window->owners.reset();
                    throw;
                }
            }
        }
        if (borrow(ids, n)) return {};
        return reader.issue(ids, n, dst);
    }

    const uint8_t* compact_row(size_t slot, int h) const {
        return prefetches.raw(0, rb) + window->physical[slot * PLE_N_HEADS + h] * rb;
    }

    // Caller holds mu. Keep the small decode scratch, never a large prompt.
    std::vector<uint8_t> decode_raw;
    uint8_t* decode_buffer(size_t n) {
        const size_t bytes = n * rb;
        if (decode_raw.size() < bytes) decode_raw.resize(bytes);
        return decode_raw.data();
    }
    // R21 Swift Q8 only. Once *all* prefetch tickets succeed, even a
    // rejected draft's bigram or trigram may serve the accepted tokens.
    // The raw store stays private under mu until every result is decoded.
    // Keep the old inverse map intact: an incremental prefetch may already
    // refer to rows in another slot, and the store can be completely full.
    template<bool WireQ8>
    bool gather_swift_window(const uint32_t* ids, size_t n, size_t prefetched,
                             size_t misses, const size_t* matched, void* out, std::string& err) {
        constexpr size_t cap = Window::capacity;
        static_assert(cap == 256);
        // Source indices: [0,cap) physical prefetch rows, [cap,2*cap)
        // fresh demand rows. Store the first output index plus one so
        // repeated rows need no more block-scale conversions or multiplies.
        uint16_t source[cap];
        size_t demand = 0;
        auto physical = [&](size_t k) {
            return k < window->slots * PLE_N_HEADS ? window->physical[k] : uint32_t(k);
        };
        if (!misses) {
            for (size_t i = 0; i < n; ++i)
                source[i] = physical(matched[i / PLE_N_HEADS] * PLE_N_HEADS + i % PLE_N_HEADS);
        } else {
            // At most 256 old + 256 requested rows. Compare full IDs,
            // never hashes. A bounded-probe miss returns to a direct read;
            // a known token hit always has its original address.
            const uint32_t* old = prefetches.key(0);
            uint16_t index[4 * cap] = {};
            auto lookup = [&](uint32_t row, size_t fresh) -> size_t {
                size_t k = (row * 2654435761u) >> 22;
                for (int probe = 0; probe < 8; ++probe, k = (k + 1) % (4 * cap)) {
                    if (!index[k]) { index[k] = uint16_t(fresh + 1); break; }
                    const size_t prior = index[k] - 1;
                    if ((prior < cap ? old[prior] : window->unique[prior - cap]) == row) return prior;
                }
                return fresh;
            };
            for (size_t i = 0; i < prefetched * PLE_N_HEADS; ++i) lookup(old[i], i);
            for (size_t i = 0; i < n; ++i) {
                const size_t m = matched[i / PLE_N_HEADS];
                const size_t key = m < prefetched ? m * PLE_N_HEADS + i % PLE_N_HEADS
                                                  : lookup(ids[i], cap + demand);
                if (key == cap + demand) window->unique[demand++] = ids[i];
                source[i] = uint16_t(key < cap ? physical(key) : key);
            }
        }
        uint8_t* fresh = nullptr;
        if (demand) {
            fresh = decode_buffer(demand);
            const auto t = reader.issue(window->unique, demand, fresh);
            if (!reader.collect(t, err)) return false;
        }
        uint16_t first[2 * cap] = {};
        const auto* prior = prefetches.raw(0, rb);
        for (size_t i = 0; i < n; ++i) {
            const size_t key = source[i];
            const uint8_t* src = key < cap ? prior + key * rb : fresh + (key - cap) * rb;
            if constexpr (WireQ8) {
                std::memcpy(static_cast<uint8_t*>(out) + i * rb, src, rb);
            } else {
                auto* floats = static_cast<float*>(out);
                float* dst = floats + i * PLE_HEAD_DIM;
                if (first[key]) {
                    std::memcpy(dst, floats + (first[key] - 1) * PLE_HEAD_DIM, PLE_HEAD_DIM * sizeof(float));
                    ++window->decoded_once;
                } else {
                    first[key] = uint16_t(i + 1);
                    decode(src, dst);
                }
            }
        }
        window->saved += window->pending_saved + misses * PLE_N_HEADS - demand;
        bytes_read += uint64_t(n) * rb;
        return true;
    }

    bool drain_prefetches(const uint32_t* wanted = nullptr) {
        bool ready = false, prefix_ok = true;
        std::string ignored;
        for (size_t i = 0; i < prefetches.size(); ++i) {
            const bool ok = prefetches.collect(*this, i, ignored);
            prefix_ok &= ok;
            if (ok && (prefix_ok || !window || i >= window->slots) && wanted &&
                !std::memcmp(prefetches.key(i), wanted, sizeof rows)) {
                // A subsequent prefetch may reuse this slot before collect().
                pending_borrowed = !window && !prefetches.ticket(i).id;
                if (pending_borrowed) {
                    // No raw slot payload. Collect will use the already
                    // snapshotted IDs while the same table remains open.
                } else if (window && i < window->slots) {
                    for (int h = 0; h < PLE_N_HEADS; ++h)
                        std::memcpy(raw + h * rb, compact_row(i, h), rb);
                } else std::memcpy(raw, prefetches.raw(i, rb), (size_t) PLE_N_HEADS * rb);
                ready = true;
            }
        }
        if constexpr (swift_ple_geometry(core::kCompiledGeometry)) {
            if (wanted && !ready && prefix_ok && window && !check_on()) {
                // A changed proposal commonly preserves one n-gram. Pack
                // matching encoded heads backwards into the scalar store;
                // the asynchronous issue gets the disjoint leading bytes.
                size_t missing = 0;
                for (int h = 0; h < PLE_N_HEADS; ++h) {
                    size_t j = 0;
                    while (j < prefetches.size() && prefetches.key(j)[h] != wanted[h]) ++j;
                    if (j == prefetches.size()) {
                        window->scalar_map[h] = uint8_t(missing);
                        window->scalar_ids[missing++] = wanted[h];
                    } else {
                        const auto* src = j < window->slots ? compact_row(j, h) : prefetches.raw(j, rb) + h * rb;
                        const size_t slot = PLE_N_HEADS - ++window->scalar_hits;
                        window->scalar_map[h] = uint8_t(slot);
                        std::memcpy(raw + slot * rb, src, rb);
                    }
                }
                ready = !missing;
            }
        }
        prefetches.clear();
        return ready;
    }
    float scale = 1.0f;               // the FP8 table's one scale
    uint32_t rb = PLE_ROW_BYTES;      // bytes per row
    static void decode_cp2(const uint8_t* row, float, float* out) {
        strata::ngram::ple_cp2_dequantize_row(row, PLE_HEAD_DIM, out);
    }
    decltype(PleFormatInfo::dequant) dequant = fmt->dequant;
    void decode(const uint8_t* row, float* out160) const { dequant(row, scale, out160); }
    void decode_mmap_rows16(const uint32_t* rows16, float* out2560) const {
        if (data == nullptr) {
            std::memset(out2560, 0, (size_t) PLE_N_HEADS * PLE_HEAD_DIM * sizeof(float));
            return;
        }
        uint64_t ok_rows = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (h + 2 < PLE_N_HEADS && rows16[h + 2] < n_rows) {
                prefetch_row_l1(data + (size_t) rows16[h + 2] * rb);
            }
            if (h + 6 < PLE_N_HEADS && rows16[h + 6] < n_rows) {
                prefetch_row_l2(data + (size_t) rows16[h + 6] * rb);
            }
            float* dst = out2560 + (size_t) h * PLE_HEAD_DIM;
            const uint32_t r = rows16[h];
            if (r >= n_rows) {
                std::memset(dst, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
                continue;
            }
            decode(data + (size_t) r * rb, dst);
            ++ok_rows;
        }
        bytes_read += ok_rows * (uint64_t) rb;
    }
    void prefetch_mmap_rows16(const uint32_t* rows16, [[maybe_unused]] bool remember = false) {
#if defined(__linux__)
        if (refault_hints()) { hint_mmap(rows16, PLE_N_HEADS, remember); return; }
#endif
        if (data == nullptr || !g_ple_prefetch || locked || faulted) return;
#if defined(_WIN32)
        WIN32_MEMORY_RANGE_ENTRY ranges[PLE_N_HEADS];
        ULONG_PTR n = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] >= n_rows) continue;
            ranges[n].VirtualAddress = (PVOID) (data + (size_t) rows16[h] * rb);
            ranges[n].NumberOfBytes = rb;
            ++n;
        }
        if (n > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n, ranges, 0);
#elif defined(__linux__)
        if (hint_page) { hint_mmap(rows16, PLE_N_HEADS, remember); return; }
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] >= n_rows) continue;
            const uintptr_t r0 = (uintptr_t) (data + (size_t) rows16[h] * rb);
            const uintptr_t p0 = r0 & ~(uintptr_t) 4095;
            (void) madvise((void*) p0, (size_t) (r0 + rb - p0), MADV_WILLNEED);
        }
#else
        (void) rows16;
#endif
    }
    // STRATA_PLE_CHECK=1 (a diagnostic for #3602, off by default): the file and the table's offset, to re-read a row whose decoded
    // values are not plausible and compare the bytes the direct reader delivered with the file's own
    std::string path;
#if defined(__linux__)
    int diagnostic_source_fd = -1;
#endif
    uint64_t table_offset = 0;
    mutable int check_reports = 0;
    static bool check_on() {
        const char* v = std::getenv("STRATA_PLE_CHECK");
        if (v == nullptr || v[0] == '\0') return false;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        return end != v && parsed != 0;
    }
    bool verify_q8_eligible() const {
        if (!swift_ple_geometry(core::kCompiledGeometry) || fmt->id != PleFormat::Q8_0 ||
            dequant != fmt->dequant || rb != PLE_ROW_BYTES_Q8_0 || check_on()) return false;
#if defined(__linux__)
        if (cuda_handle != nullptr) return true;
#endif
        return mode == PleIo::Direct && reader.is_open() && !resident_decode;
    }

    /// One decoded row (`out160`, from `raw`): when a value is not finite or beyond 1e5 (a real PLE value is orders smaller; the
    /// largest an IQ4_NL row can decode to is 8.3e6), say which row, where, and whether the delivered bytes are the file's.
    void check_row(const char* where, uint32_t row, const uint8_t* raw, const float* out160) const {
        if (check_reports >= 8 || row >= n_rows) return;
        int bad = -1;
        for (int j = 0; j < PLE_HEAD_DIM; ++j)
            if (!std::isfinite(out160[j]) || std::fabs(out160[j]) > 1e5f) { bad = j; break; }
        if (bad < 0) return;
        ++check_reports;
        const uint64_t at = table_offset + (uint64_t) row * rb;
        std::vector<uint8_t> file(rb, 0);
        bool read = false;
        {
#if defined(__linux__)
            const auto source = diagnostic_source_fd < 0 ? path : "/proc/self/fd/" + std::to_string(diagnostic_source_fd);
            std::ifstream f(source, std::ios::binary);
#else
            std::ifstream f(path, std::ios::binary);
#endif
            if (f) {
                f.seekg((std::streamoff) at);
                f.read((char*) file.data(), (std::streamsize) rb);
                read = (uint32_t) f.gcount() == rb;
            }
        }
        std::fprintf(stderr, "strata ple check: %s: row %u (file offset %llu, page offset %llu): value %d of 160 decodes to %g", where,
                     row, (unsigned long long) at, (unsigned long long) (at % 4096), bad, (double) out160[bad]);
        if (!read) {
            std::fprintf(stderr, "; the file could not be re-read\n");
            return;
        }
        uint32_t first = rb;
        for (uint32_t b = 0; b < rb; ++b)
            if (raw[b] != file[b]) { first = b; break; }
        if (first == rb) {
            std::fprintf(stderr, "; the delivered bytes ARE the file's bytes (the table itself holds this value)\n");
        } else {
            std::fprintf(stderr, "; THE DELIVERED BYTES DIFFER FROM THE FILE from byte %u (delivered 0x%02x, file 0x%02x); first 8 delivered:", first,
                         raw[first], file[first]);
            for (int b = 0; b < 8 && (uint32_t) b < rb; ++b) std::fprintf(stderr, " %02x", raw[b]);
            std::fprintf(stderr, "; first 8 of the file:");
            for (int b = 0; b < 8 && (uint32_t) b < rb; ++b) std::fprintf(stderr, " %02x", file[b]);
            std::fprintf(stderr, "\n");
        }
    }
};

PleTable::PleTable() : impl_(new Impl) {}
PleTable::~PleTable() { close(); delete impl_; }

bool PleTable::open(const std::string& gguf_path, std::string& err) {
    return open(gguf_path, err, PleIoOptions{});
}

bool PleTable::open(const std::string& gguf_path, std::string& err, const PleIoOptions& io) try {
    close();
    err.clear();
#if defined(__linux__)
    const char* cuda_ple_env = std::getenv("STRATA_PLE_CUDA_VRAM");
    const bool use_cuda_ple = (cuda_ple_env != nullptr && std::strcmp(cuda_ple_env, "1") == 0);
#else
    const bool use_cuda_ple = false;
#endif
    const bool strict = strict_zero_ssd();
    if (strict && !use_cuda_ple && io.mode == PleIo::Mmap && !io.lock) {
        err = "PLE: STRATA_STRICT_ZERO_SSD=1 forbids pageable --ple-io mmap; use --ple-io ram "
              "with a locked table, or direct with STRATA_PLE_RAM_NOPIN=1";
        return false;
    }
    // Direct reads need only the checked GGUF directory, never its payload
    // pointer. A cold header still maps to parse; Mmap stays eager here.
    impl_->file = new GgufFile(gguf_path, (io.mode == PleIo::Direct || use_cuda_ple)
        ? GgufFile::Mapping::OnPayload : GgufFile::Mapping::Eager);
    const TensorInfo* t = impl_->file->find("per_layer_token_embd.weight");
    if (t == nullptr) {
        err = "per_layer_token_embd.weight is not in " + gguf_path;
        close();
        return false;
    }
    // [160, 320001536]: ne0 = 160 is the FAST axis, so the ROW index is shape[1] and a row is contiguous. The NVFP4 table
    // is I8 bytes with ne0 = 90 (the row's byte count), marked strata.ple.format = nvfp4x16.
    const MetaValue* fmt_key = impl_->file->get("strata.ple.format");
    const bool nvfp4x16 = std::strcmp(t->type_name(), "I8") == 0 && fmt_key != nullptr && fmt_key->s == "nvfp4x16";
    const uint64_t want_ne0 = nvfp4x16 ? (uint64_t) PLE_ROW_BYTES_NVFP4 : (uint64_t) PLE_HEAD_DIM;
    // Exporters may pad a matrix to GGUF rank three or four. Singleton outer
    // axes add no planes: the existing stride, byte bounds and row IDs are exact.
    if (t->shape.size() < 2 || t->shape[0] != want_ne0 ||
        !std::all_of(t->shape.begin() + 2, t->shape.end(), [](uint64_t d) { return d == 1; })) {
        err = "per_layer_token_embd.weight has an unexpected shape in " + gguf_path + ": expected ["
              + std::to_string(want_ne0) + ", rows]";
        close();
        return false;
    }
    // The table's type is looked up in the format list (ple_formats()): IQ4_NL (ISTA-DASLab's shard 2, the original's
    // own GGUF), Q5_0 (#296: OrcaRouter's GGUF), or the FP8 table as shipped: I8 bytes marked strata.ple.format =
    // f8_e4m3 with strata.ple.scale (tools/ple_fp8_pack.py)
    const PleFormatInfo* fmt = nvfp4x16 ? &ple_format_info(PleFormat::NVFP4) : ple_format_for_type(t->type_name());
    if (fmt == nullptr) {
        err = std::string("per_layer_token_embd.weight is ") + t->type_name() + ", not " + ple_format_list();
        close();
        return false;
    }
    if (fmt->needs_scale) {
        const MetaValue* f = impl_->file->get("strata.ple.format");
        const MetaValue* s = impl_->file->get("strata.ple.scale");
        const char* want = nvfp4x16 ? "nvfp4x16" : "f8_e4m3";
        if (f == nullptr || f->s != want || s == nullptr || !std::isfinite(s->num()) || !(s->num() > 0.0)) {
            err = std::string("per_layer_token_embd.weight is I8 without strata.ple.format = ") + want + " and a positive strata.ple.scale";
            close();
            return false;
        }
        const double scale = s->num();
        impl_->scale = scale <= (std::numeric_limits<float>::max)() ? static_cast<float>(scale) : 0.0f;
        if (!(impl_->scale > 0.0f)) {
            err = "strata.ple.scale must remain positive and finite in FP32: " + gguf_path;
            close();
            return false;
        }
    }
    impl_->fmt = fmt;
    impl_->dequant = fmt->dequant;
    impl_->rb = fmt->row_bytes;
    // PleReader's row_bytes has been a runtime parameter since the FP8 table (160 B rows) needed it; Q5_0's
    // 110 B rows go through the exact same generic path (ple_reader_test --selftest covers both 90 and 110 B
    // rows: straddling, caching, in-flight tickets, keep-alive). This refusal was stale.
    impl_->n_rows = t->shape[1];
    if (impl_->n_rows == 0 || impl_->n_rows > (uint64_t{1} << 32)) {
        err = "PLE row count " + std::to_string(impl_->n_rows) + " cannot be addressed by 32-bit row IDs: " + gguf_path;
        close();
        return false;
    }
    if (t->offset % impl_->file->alignment() != 0) {
        err = "PLE tensor offset " + std::to_string(t->offset) + " violates GGUF alignment "
              + std::to_string(impl_->file->alignment()) + ": " + gguf_path;
        close();
        return false;
    }

    // THE CHECK THAT MAKES THE OFFSET FALSIFIABLE.  The manifest's `shard2_tensor.offset` is 0, but that is
    // the offset within the GGUF's DATA SECTION: the file's first 192 bytes are a header, and reading at 0
    // would decode the header plus 192 bytes of shifted rows - still plausible IQ4_NL, and wrong for every
    // row.  `GgufFile` parses the header, so `tensor_data` is already correct; this asserts the tensor
    // exactly fills the file from there, which is what makes the whole arrangement checkable rather than
    // assumed.  A wrong data offset would leave a different remainder.
    // A shard may hold other tensors too (Swift 1.5's shard 1 holds layers 0-12 and the table): the table must
    // then fit inside the file at its own offset; alone in its shard (the original's shard 2) it fills it exactly.
    // The size arithmetic is checked before it is used (#865): a header that claims enough rows to wrap the 64-bit
    // product, or a data section that starts past the end of the file, must be refused, not compared after wrapping.
    if (impl_->rb == 0 || impl_->n_rows > std::numeric_limits<uint64_t>::max() / impl_->rb ||
        impl_->file->data_start() > impl_->file->file_size()) {
        err = "PLE table size overflow or invalid data offset in " + gguf_path;
        close();
        return false;
    }
    const uint64_t need = impl_->n_rows * (uint64_t) impl_->rb;
    const uint64_t have = impl_->file->file_size() - impl_->file->data_start();
    const bool alone = impl_->file->tensors().size() == 1;
    if (t->offset > have || need > have - t->offset || (alone && (t->offset != 0 || need != have))) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "PLE table size mismatch: %llu rows x %d B = %llu at offset %llu, but the file holds %llu from "
                      "data_start %llu",
                      (unsigned long long) impl_->n_rows, (int) impl_->rb, (unsigned long long) need,
                      (unsigned long long) t->offset, (unsigned long long) have,
                      (unsigned long long) impl_->file->data_start());
        err = std::string(buf) + ": " + gguf_path;
        if (alone && have > need)
            err += "; the file is longer than its table; verify the GGUF or select the matching complete file";
        close();
        return false;
    }
    // A valid range inside the file is not enough for a shared shard:
    // it must not alias any other tensor. Unknown encodings still cannot
    // start inside PLE; an earlier span is checked when its size is known.
    if (!alone) {
        for (const auto& other : impl_->file->tensors()) {
            if (&other == t) continue;
            const bool overlap = other.offset >= t->offset
                ? other.offset - t->offset < need
                : tensor_wire_payload_bytes(other) > t->offset - other.offset;
            if (overlap) {
                err = "PLE tensor span overlaps '" + other.name + "' at offset " + std::to_string(other.offset) +
                      " in " + gguf_path;
                close();
                return false;
            }
        }
    }
    // The original Q8_0 GGUF is still the source of truth for shape and offset.
    // CP2 is a separate, lossy, explicit Direct-only format, never a GGUF type.
    const char* cp2 = std::getenv("STRATA_PLE_CP2_PATH");
    const bool use_cp2 = cp2 && *cp2;
    if (use_cp2) {
#ifdef __linux__
        constexpr uint64_t cp2_rb = strata::ngram::ple_cp2_row_bytes(PLE_HEAD_DIM);
        static_assert(cp2_rb <= PLE_ROW_BYTES_MAX);
        uint64_t available = 0, total = 0;
        if (io.mode != PleIo::Direct || fmt->id != PleFormat::Q8_0) {
            err = "STRATA_PLE_CP2_PATH requires a Q8_0 table and --ple-io direct (not mmap/ram)";
        } else if (!strata::platform::linux_mem_tune::read_meminfo(available, total)) {
            err = "CP2: cannot determine available host RAM budget";
        } else {
            const uint64_t limit = std::min(available, io.cp2_available_bytes);
            const uint64_t bytes = impl_->n_rows * cp2_rb;   // Q8_0 byte count validated above
            const uint64_t headroom = std::min<uint64_t>(2ull << 30, bytes);
            if (bytes > limit || limit - bytes < headroom)
                err = "CP2 table plus headroom exceeds the available host RAM budget";
            else err.clear();
        }
#else
        err = "native STRATA_PLE_CP2_PATH requires Linux";
#endif
        if (!err.empty()) { close(); return false; }
    }
#if defined(__linux__)
    if (use_cuda_ple) {
        int32_t cfmt = -1;
        switch (fmt->id) {
            case PleFormat::IQ4_NL: cfmt = STRATA_PLE_CUDA_FMT_IQ4_NL; break;
            case PleFormat::Q5_1:   cfmt = STRATA_PLE_CUDA_FMT_Q5_1;   break;
            case PleFormat::Q8_0:   cfmt = STRATA_PLE_CUDA_FMT_Q8_0;   break;
            case PleFormat::Q5_0:   cfmt = STRATA_PLE_CUDA_FMT_Q5_0;   break;
            case PleFormat::Q4_0:   cfmt = STRATA_PLE_CUDA_FMT_Q4_0;   break;
            default: break;
        }
        if (cfmt < 0) {
            err = std::string("PLE: STRATA_PLE_CUDA_VRAM=1 does not support format ") + fmt->name;
            close();
            return false;
        }
        std::vector<std::string> candidates;
        if (const char* lib_env = std::getenv("STRATA_PLE_CUDA_LIB"); lib_env && lib_env[0]) {
            candidates.emplace_back(lib_env);
        }
        char exe_buf[4096] = {};
        const ssize_t exe_n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
        if (exe_n > 0) {
            exe_buf[exe_n] = '\0';
            std::string exe_dir(exe_buf);
            const size_t slash = exe_dir.find_last_of('/');
            if (slash != std::string::npos) {
                exe_dir.resize(slash);
                candidates.push_back(exe_dir + "/libstrata_cuda_ple_sm86.so");
                candidates.push_back(exe_dir + "/../build-kfd-native/libstrata_cuda_ple_sm86.so");
            }
        }
        candidates.emplace_back("./build-kfd-native/libstrata_cuda_ple_sm86.so");
        candidates.emplace_back("libstrata_cuda_ple_sm86.so");

        void* dl = nullptr;
        std::string last_dl_err;
        for (const auto& p : candidates) {
            dl = ::dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (dl) break;
            const char* e = ::dlerror();
            if (e) last_dl_err = e;
        }
        if (!dl) {
            err = "PLE: STRATA_PLE_CUDA_VRAM=1 could not load libstrata_cuda_ple_sm86.so (" + last_dl_err + ")";
            close();
            return false;
        }
        auto fn_open = reinterpret_cast<decltype(&strata_ple_cuda_open)>(::dlsym(dl, "strata_ple_cuda_open"));
        impl_->cuda_gather_f32 = reinterpret_cast<decltype(&strata_ple_cuda_gather_f32)>(::dlsym(dl, "strata_ple_cuda_gather_f32"));
        impl_->cuda_gather_raw = reinterpret_cast<decltype(&strata_ple_cuda_gather_raw)>(::dlsym(dl, "strata_ple_cuda_gather_raw"));
        impl_->cuda_get_stats  = reinterpret_cast<decltype(&strata_ple_cuda_get_stats)>(::dlsym(dl, "strata_ple_cuda_get_stats"));
        impl_->cuda_close      = reinterpret_cast<decltype(&strata_ple_cuda_close)>(::dlsym(dl, "strata_ple_cuda_close"));
        impl_->cuda_dl = dl;
        if (!fn_open || !impl_->cuda_gather_f32 || !impl_->cuda_gather_raw || !impl_->cuda_get_stats || !impl_->cuda_close) {
            err = "PLE: libstrata_cuda_ple_sm86.so missing required symbols";
            close();
            return false;
        }

        // Reject malformed explicit overrides; treating "junk" as device 0 or
        // wrapping a MiB reservation to zero can put weights on the wrong GPU.
        auto read_limit = [](const char* text, uint64_t limit, uint64_t& value) {
            if (!text || !*text) return true;
            const std::string_view v(text);
            uint64_t parsed{};
            auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), parsed);
            if (ec != std::errc{} || end != v.data() + v.size() || parsed > limit) return false;
            value = parsed;
            return true;
        };
        uint64_t dev_idx = 0, reserve_mib = 512;
        if (!read_limit(std::getenv("STRATA_PLE_CUDA_DEVICE"), INT32_MAX, dev_idx) ||
            !read_limit(std::getenv("STRATA_PLE_CUDA_RESERVE_MIB"), UINT64_MAX >> 20, reserve_mib)) {
            err = "PLE: invalid STRATA_PLE_CUDA_DEVICE or STRATA_PLE_CUDA_RESERVE_MIB";
            close();
            return false;
        }
        const uint64_t table_offset = impl_->file->data_start() + t->offset;
        const uint64_t n_rows = impl_->n_rows;
        impl_->path = gguf_path;
        impl_->table_offset = table_offset;
        impl_->diagnostic_source_fd = impl_->file->duplicate_readonly_fd();
        if (impl_->diagnostic_source_fd < 0) {
            err = "PLE: could not retain validated CUDA source descriptor";
            close();
            return false;
        }
        const std::string cuda_source = "/proc/self/fd/" + std::to_string(impl_->diagnostic_source_fd);
        delete impl_->file;
        impl_->file = nullptr;

        char cerr[256] = {};
        impl_->cuda_handle = fn_open(static_cast<int32_t>(dev_idx), cuda_source.c_str(), table_offset, n_rows,
                                     static_cast<uint32_t>(PLE_HEAD_DIM), impl_->rb, cfmt,
                                     reserve_mib << 20, cerr, sizeof(cerr));
        if (!impl_->cuda_handle) {
            err = std::string("PLE: STRATA_PLE_CUDA_VRAM=1 open failed: ") + cerr;
            close();
            return false;
        }
        impl_->n_rows  = n_rows;
        impl_->faulted = true;
        impl_->mode    = io.mode;
        StrataPleCudaStats st{};
        impl_->cuda_get_stats(impl_->cuda_handle, &st);
        // An older explicitly selected .so might ignore the strict flag.
        // Require a positive receipt of the RAM lock, not just a request.
        const auto fn_locked = reinterpret_cast<decltype(&strata_ple_cuda_host_locked)>(
            ::dlsym(dl, "strata_ple_cuda_host_locked"));
        impl_->locked = st.host_bytes == 0 || (fn_locked && fn_locked(impl_->cuda_handle));
        if (strict && !impl_->locked) {
            err = "PLE: strict zero-SSD CUDA host tier lacks a verified RAM lock";
            close();
            return false;
        }
        std::fprintf(stderr,
                     "strata: PLE CUDA VRAM active [%s] fmt=%s rows=%llu -> VRAM=%.2f MiB (%.1f%%) + RAM=%.2f MiB | upload=%.1f ms (host tier %s)\n",
                     st.device_name, fmt->name, (unsigned long long) st.total_rows,
                     (double) st.vram_bytes / (1024.0 * 1024.0),
                     100.0 * (double) st.vram_rows / (double) st.total_rows,
                     (double) st.host_bytes / (1024.0 * 1024.0),
                     st.upload_ms, impl_->locked ? "locked or absent" : "pageable");
        return true;
    }
#endif
    if (io.mode == PleIo::Direct) {
        // The parse above is the validated source of the offset; the mapping itself is not kept, so no page of
        // the table can enter this process's working set or the file cache through it.
        const uint64_t table_offset = impl_->file->data_start() + t->offset;
        const uint64_t n_rows = impl_->n_rows;
        impl_->path = gguf_path;
        impl_->table_offset = table_offset;
        int validated_fd = -1;
#if defined(__linux__)
        impl_->diagnostic_source_fd = impl_->file->duplicate_readonly_fd();
        validated_fd = impl_->diagnostic_source_fd;
        if (validated_fd < 0) {
            err = "PLE: cannot keep the validated GGUF file open: " + gguf_path;
            close();
            return false;
        }
#endif
        delete impl_->file;
        impl_->file = nullptr;
        if (!impl_->reader.open(gguf_path, table_offset, n_rows, io.max_inflight, io.cache_rows, err, io.io_thread,
                                impl_->rb, use_cp2 ? PLE_HEAD_DIM : 0, validated_fd)) {
            close();
            return false;
        }
        if (use_cp2) {
#if defined(__linux__)
            // Diagnostics refer to the packed artifact, not the GGUF
            // descriptor used to check its source binding.
            ::close(impl_->diagnostic_source_fd);
            impl_->diagnostic_source_fd = -1;
#endif
            impl_->rb = impl_->reader.row_bytes();
            impl_->dequant = Impl::decode_cp2;
            impl_->path = cp2;
            impl_->table_offset = sizeof(strata::ngram::PleCp2FileHeader);
        }
        const char* dedup = std::getenv("STRATA_R21_PLE_WINDOW_DEDUP");
        if (dedup && !std::strcmp(dedup, "1") && !use_cp2 && fmt->id == PleFormat::Q8_0)
            impl_->window.reset(new (std::nothrow) Impl::Window);
        const char* resident = std::getenv("STRATA_PLE_RAM_DECODE");
        impl_->resident_decode = resident && !std::strcmp(resident, "1") &&
                                 impl_->reader.has_ram_table() && fmt->id == PleFormat::Q8_0;
        impl_->reader.set_keepalive(io.keepalive_ms, io.keepalive_window_s);
        impl_->n_rows = n_rows;
    } else {
        impl_->data = impl_->file->tensor_data(*t);
    }
    if (io.mode == PleIo::Mmap && io.lock && impl_->data != nullptr) {
#if defined(_WIN32)
        // Windows has no mlock: the platform helper raises the process's minimum working set and
        // VirtualLocks the mapped table instead (ordinary accounts hold the privilege). A failure
        // falls back to touching the pages, i.e. plain mmap behaviour, with a warning - same as POSIX.
        // A table that is more than half of the RAM leaves the rest of the process little (the locked pages cannot be
        // paged out): say so, and go on (recommend, never force).
        MEMORYSTATUSEX ms;
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms) && need > ms.ullTotalPhys / 2)
            std::fprintf(stderr, "strata: warning: --ple-io ram locks %.1f GiB, more than half of this PC's %.1f GiB of RAM\n",
                         (double) need / (1ull << 30), (double) ms.ullTotalPhys / (1ull << 30));
        const strata::platform::LockResult lr =
            strata::platform::lock_resident((void*) impl_->data, need);
        if (lr.ok && lr.locked_bytes >= need) {
            impl_->locked = true;
        } else {
            // a partial lock is not a lock: the unlocked rest would fault on the token path, so give it back
            if (lr.locked_bytes > 0) strata::platform::unlock_resident((void*) impl_->data, lr.locked_bytes);
            if (strict) {
                err = "PLE: STRATA_STRICT_ZERO_SSD=1 could not lock " + gguf_path + ": " + lr.note;
                close();
                return false;
            }
            std::fprintf(stderr, "strata: PLE table lock failed (%s): touching its pages instead\n",
                         lr.note.c_str());
            volatile uint8_t sink = 0;
            for (uint64_t off = 0; off < need; off += 4096) sink = sink + impl_->data[off];
            (void) sink;
        }
#else
        const uint64_t page = 4096;
        const uintptr_t a0 = (uintptr_t) impl_->data & ~(uintptr_t) (page - 1);
        const uintptr_t a1 = (uintptr_t) impl_->data + (uintptr_t) need;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        (void) madvise((void*) a0, a1 - a0, MADV_HUGEPAGE);
#endif
        // Strict placement pins directly. Do not read the entire
        // file into reclaimable cache before finding out mlock fails.
        if (!strict) {
            (void) madvise((void*) a0, a1 - a0, MADV_WILLNEED);
            // Fault the table in with up to 8 threads (single-CCD Zen 5 physical cores) first: mlock (and a single
            // toucher) brings it in one page at a time from one thread. The pages are then resident and mlock pins them.
            if (a1 > a0) {
                constexpr uintptr_t kPiece = 64ull << 20;
                const uintptr_t pieces = (a1 - a0 + kPiece - 1) / kPiece;
                const unsigned threads = std::max(1u, std::min<unsigned>((unsigned) pieces, std::min(8u, std::thread::hardware_concurrency())));
                std::atomic<uintptr_t> next{0};
                auto touch = [&] {
                    volatile uint8_t sink = 0;
                    for (uintptr_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < pieces;)
                        for (uintptr_t p = a0 + i * kPiece, e = std::min(a1, p + kPiece); p < e; p += page)
                            sink = sink + *(const volatile uint8_t*) p;
                    (void) sink;
                };
                std::vector<std::jthread> pool;
                pool.reserve(threads);
                for (unsigned t = 0; t < threads; ++t) pool.emplace_back(touch);
                for (auto& t : pool) t.join();
            }
        }
        // #4671: a systemd service without LimitMEMLOCK may lock 8 MiB (soft and hard), a login shell far more.  Raise the soft limit
        // to what the hard limit allows first (no privilege needed); if the table still does not fit, say what to set.
        struct rlimit rl {};
        if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && (uint64_t) rl.rlim_cur < a1 - a0 &&
            rl.rlim_max > rl.rlim_cur) {
            const rlim_t room = (rlim_t) (a1 - a0) + ((rlim_t) 1 << 30);
            const rlim_t want = rl.rlim_max == RLIM_INFINITY ? room : std::min<rlim_t>(rl.rlim_max, room);
            struct rlimit up = rl;
            up.rlim_cur = want;
            if (setrlimit(RLIMIT_MEMLOCK, &up) == 0)
                std::fprintf(stderr, "strata: the memory this program may lock was %llu MiB; raised to %llu MiB for the PLE table\n",
                             (unsigned long long) (rl.rlim_cur >> 20), (unsigned long long) (want >> 20));
        }
        if (mlock((const void*) a0, a1 - a0) == 0) {
            impl_->locked = true;
        } else {
            const int why = errno;
            if (strict) {
                err = "PLE: STRATA_STRICT_ZERO_SSD=1 could not lock " + gguf_path + " (" + std::strerror(why)
                    + "); check RLIMIT_MEMLOCK, or use direct with STRATA_PLE_RAM_NOPIN=1 and enough host RAM";
                close();
                return false;
            }
            struct rlimit now {};
            if (getrlimit(RLIMIT_MEMLOCK, &now) == 0 && now.rlim_cur != RLIM_INFINITY && (uint64_t) now.rlim_cur < a1 - a0)
                std::fprintf(stderr, "strata: the PLE table (%.1f GiB) was not locked in RAM: this program may lock only %.1f GiB "
                                     "(RLIMIT_MEMLOCK). It still works, with the table's pages faulted in but reclaimable; the lock was measured "
                                     "up to 6%% faster in decode (#4671). In a systemd service set LimitMEMLOCK=infinity, elsewhere run `ulimit -l unlimited`\n",
                             (double) (a1 - a0) / (1ull << 30), (double) now.rlim_cur / (1ull << 30));
            else
                std::fprintf(stderr, "strata: PLE table mlock failed (%s; raise `ulimit -l`): its pages stay faulted in "
                                     "but may be reclaimed\n", std::strerror(why));
        }
#endif
        impl_->faulted = true;
    }
#if defined(__linux__)
    else if (io.mode == PleIo::Mmap && impl_->data != nullptr &&
             strata::platform::linux_mem_tune::ple_mlock_env_enabled()) {
        // Wave U8/Z: opt-in STRATA_LINUX_PLE_MLOCK=1 (default OFF). Reserve conservative headroom
        // (default 8192 MiB, override via STRATA_LINUX_PLE_MLOCK_HEADROOM_MIB) for spillover experts
        // and KV host pools allocated after PleTable::open() so 32 GB hosts never OOM-kill.
        auto tune_cfg = strata::platform::linux_mem_tune::LinuxMemTuneConfig::from_env();
        uint64_t headroom_mib = 8192ULL;
        if (const char* hr = std::getenv("STRATA_LINUX_PLE_MLOCK_HEADROOM_MIB"); hr != nullptr && hr[0] != '\0') {
            char* end = nullptr;
            const unsigned long long v = std::strtoull(hr, &end, 10);
            if (end != hr && *end == '\0' && v <= 1048576ULL) headroom_mib = static_cast<uint64_t>(v);
        }
        tune_cfg.headroom_floor_bytes = headroom_mib * strata::platform::linux_mem_tune::kMiB;
        const auto tune_res = strata::platform::linux_mem_tune::apply_ple_mem_tune(
            const_cast<uint8_t*>(impl_->data), need, tune_cfg);
        if (tune_res.mlock_ok) {
            impl_->locked = true;
            impl_->locked_linux_tune = true;
            impl_->faulted = true;
        }
        std::fprintf(stderr, "strata: linux_mem_tune [%s]: %s\n",
                     strata::platform::linux_mem_tune::tune_decision_name(tune_res.plan.decision),
                     tune_res.note.c_str());
    }
    if (io.mode == PleIo::Mmap && !impl_->locked && impl_->file) {
        const char* v = std::getenv(impl_->faulted ? "STRATA_PLE_REFAULT_HINT" : "STRATA_PLE_MMAP_MERGE");
        if (v && !std::strcmp(v, "1")) {
            const long page = ::sysconf(_SC_PAGESIZE);
            if (page > 0) impl_->hint_page = size_t(page);
        }
    }
#endif
    impl_->mode = io.mode;
    return true;
} catch (const std::exception& e) {
    close();
    err = "PLE: cannot load " + gguf_path + ": " + e.what();
    return false;
}

void PleTable::wait_prefetches() {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    impl_->drain_prefetches();
}

void PleTable::prefetch_rows(const uint32_t* rows16) {
    if (rows16 == nullptr) return;
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
#if defined(__linux__)
    if (impl_->cuda_handle != nullptr) return;
#endif
    if (impl_->mode == PleIo::Direct && impl_->reader.is_open()) {
        if (!impl_->prefetches.append(*impl_, rows16, 1, impl_->rb)) {
            impl_->drain_prefetches();
            (void) impl_->prefetches.append(*impl_, rows16, 1, impl_->rb);
        }
        return;
    }
    impl_->prefetch_mmap_rows16(rows16, true);
}

void PleTable::prefetch_batch(const uint32_t* rows, size_t n_tokens) {
    if (!rows || !n_tokens || n_tokens > std::numeric_limits<size_t>::max() / PLE_N_HEADS) return;
    {
        std::lock_guard<std::recursive_mutex> lk(impl_->mu);
#if defined(__linux__)
        if (impl_->cuda_handle != nullptr) return;
        if (impl_->hint_page) { impl_->hint_mmap(rows, n_tokens * PLE_N_HEADS, true); return; }
#endif
        if (impl_->mode == PleIo::Direct && impl_->reader.is_open() &&
            impl_->prefetches.append(*impl_, rows, n_tokens, impl_->rb))
            return;
    }
    // Keep the original mmap, oversized window and full-store behavior.
    for (size_t t = 0; t < n_tokens; ++t) prefetch_rows(rows + t * PLE_N_HEADS);
}

void PleTable::prefetch_verify_window(const int32_t* tokens, size_t n, const int32_t* prev,
                                      const PleConsts& c, uint32_t* rows, PlePredecessors mode, bool batch) {
    if (!tokens || !prev || !rows || !n || n > std::numeric_limits<size_t>::max() / PLE_N_HEADS) return;
    const PleRowHash hash(c);
    const auto visit = [&](auto predecessors) {
        for (size_t t = 0; t < n; ++t) {
            const auto [older, recent] = predecessors(t);
            auto* dst = rows + t * PLE_N_HEADS;
            hash.rows(tokens[t], older, recent, dst);
            if (!batch) prefetch_rows(dst);
        }
    };
    if (mode == PlePredecessors::Chained) {
        int32_t older = prev[0], recent = prev[1];
        visit([&](size_t t) {
            const std::pair<int32_t, int32_t> pair{older, recent};
            older = recent;
            recent = tokens[t];
            return pair;
        });
    } else {
        visit([&](size_t t) { return std::pair<int32_t, int32_t>{prev[2*t], prev[2*t+1]}; });
    }
    if (batch) prefetch_batch(rows, n);
}

void PleTable::close() {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    impl_->drain_prefetches();
#if defined(__linux__)
    if (impl_->cuda_handle != nullptr && impl_->cuda_close != nullptr) {
        impl_->cuda_close(impl_->cuda_handle);
    }
    impl_->cuda_handle = nullptr;
    impl_->cuda_gather_f32 = nullptr;
    impl_->cuda_gather_raw = nullptr;
    impl_->cuda_get_stats  = nullptr;
    impl_->cuda_close      = nullptr;
    if (impl_->cuda_dl != nullptr) {
        ::dlclose(impl_->cuda_dl);
        impl_->cuda_dl = nullptr;
    }
#endif
    impl_->reader.close();
    impl_->window.reset();
#if defined(__linux__)
    if (impl_->diagnostic_source_fd >= 0) ::close(impl_->diagnostic_source_fd);
    impl_->diagnostic_source_fd = -1;
    impl_->hint_page = impl_->hinted.n = 0;
    impl_->hint_reported = false;
#endif
    impl_->resident_decode = impl_->pending_borrowed = false;
    impl_->resident_rows = 0;
    impl_->pending_ready = false;
    std::vector<uint8_t>().swap(impl_->decode_raw);
    impl_->pending = false;
    impl_->locked = false;   // the unmap below releases the lock
    impl_->locked_linux_tune = false;
    impl_->faulted = false;
    impl_->mode = PleIo::Mmap;
    delete impl_->file;
    impl_->file = nullptr;
    impl_->data = nullptr;
    impl_->path.clear();
    impl_->table_offset = 0;
    impl_->check_reports = 0;
    impl_->n_rows = 0;
    impl_->rb = PLE_ROW_BYTES;
    impl_->fmt = &ple_format_info(PleFormat::IQ4_NL);
    impl_->dequant = impl_->fmt->dequant;
    impl_->scale = 1.0f;
    impl_->bytes_read = 0;
}

bool PleTable::is_open() const {
#if defined(__linux__)
    if (impl_->cuda_handle != nullptr) return true;
#endif
    return impl_->data != nullptr || impl_->reader.is_open();
}
bool PleTable::cuda_vram_active() const {
#if defined(__linux__)
    return impl_->cuda_handle != nullptr;
#else
    return false;
#endif
}
bool PleTable::locked() const { return impl_->locked; }
bool PleTable::unlock() {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (!impl_->locked || impl_->data == nullptr || strict_zero_ssd()) return false;
#if defined(__linux__)
    if (impl_->locked_linux_tune) {
        (void) strata::platform::linux_mem_tune::unlock_ple_region(
            (void*) impl_->data, impl_->n_rows * (uint64_t) impl_->rb);
    } else
#endif
    {
        strata::platform::unlock_resident((void*) impl_->data, impl_->n_rows * (uint64_t) impl_->rb);
    }
    impl_->locked = false;
    impl_->locked_linux_tune = false;
    return true;
}
const char* PleTable::format() const { return impl_->dequant == Impl::decode_cp2 ? "CP2" : impl_->fmt->name; }
PleIo PleTable::mode() const { return impl_->mode; }
uint64_t PleTable::rows() const { return impl_->n_rows; }
uint64_t PleTable::table_bytes() const { return impl_->n_rows * (uint64_t) impl_->rb; }
uint64_t PleTable::bytes_read() const {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    return impl_->bytes_read;
}

void PleTable::read_row(uint32_t row, float* out160) const {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
#if defined(__linux__)
    if (impl_->cuda_handle != nullptr) {
        char cerr[256] = {};
        if (!impl_->cuda_gather_f32(impl_->cuda_handle, &row, 1, out160, cerr, sizeof(cerr))) {
            std::memset(out160, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
            return;
        }
        impl_->bytes_read += impl_->rb;
        return;
    }
#endif
    if (impl_->mode == PleIo::Direct && impl_->reader.is_open()) {
        if (impl_->resident_decode && !Impl::check_on() &&
            impl_->reader.decode_resident(&row, 1, out160, PLE_HEAD_DIM, impl_->rb, impl_->scale, impl_->dequant)) {
            impl_->bytes_read += impl_->rb;
            ++impl_->resident_rows;
            return;
        }
        uint8_t raw[PLE_ROW_BYTES_MAX];
        std::string err;
        const auto t = impl_->reader.issue(&row, 1, raw);
        if (!impl_->reader.collect(t, err)) {
            std::memset(out160, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
            return;
        }
        impl_->decode(raw, out160);
        if (Impl::check_on()) impl_->check_row("read_row", row, raw, out160);
        impl_->bytes_read += impl_->rb;
        return;
    }
    if (impl_->data == nullptr || row >= impl_->n_rows) {
        std::memset(out160, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
        return;
    }
    impl_->decode(impl_->data + (size_t) row * impl_->rb, out160);
    impl_->bytes_read += impl_->rb;
}

bool PleTable::issue(const uint32_t* rows16) {
    if (rows16 == nullptr) return false;
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    // Mmap decodes from impl_->rows at collect time; Direct also needs
    // those exact keys for validation. Never overwrite an outstanding token.
    if (impl_->pending) return false;
    std::memcpy(impl_->rows, rows16, sizeof impl_->rows);
#if defined(__linux__)
    if (impl_->cuda_handle != nullptr) {
        impl_->pending = true;
        return true;
    }
#endif
    if (impl_->mode == PleIo::Direct) {
        impl_->pending_borrowed = false;
        if (impl_->window) impl_->window->scalar_hits = 0;
        impl_->pending_ready = impl_->prefetches.size() && impl_->drain_prefetches(rows16);
        if (!impl_->pending_ready && impl_->window && impl_->window->scalar_hits) {
            impl_->ticket = impl_->reader.issue(impl_->window->scalar_ids,
                                                PLE_N_HEADS - impl_->window->scalar_hits, impl_->raw);
        } else if (!impl_->pending_ready) {
            impl_->pending_borrowed = impl_->borrow(impl_->rows, PLE_N_HEADS);
            if (!impl_->pending_borrowed)
                impl_->ticket = impl_->reader.issue(impl_->rows, PLE_N_HEADS, impl_->raw);
        }
        impl_->pending = true;
        return true;
    }
    impl_->prefetch_mmap_rows16(rows16);
    impl_->pending = true;
    return true;
}

bool PleTable::collect(float* out2560, std::string& err) {
    if (out2560 == nullptr) { err = "PleTable::collect: null output buffer"; return false; }
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (!impl_->pending) { err = "PleTable::collect without issue"; return false; }
    impl_->pending = false;
#if defined(__linux__)
    if (impl_->cuda_handle != nullptr) {
        char cerr[256] = {};
        if (!impl_->cuda_gather_f32(impl_->cuda_handle, impl_->rows, PLE_N_HEADS, out2560, cerr, sizeof(cerr))) {
            err = cerr;
            return false;
        }
        impl_->bytes_read += (uint64_t) PLE_N_HEADS * impl_->rb;
        return true;
    }
#endif
    if (impl_->mode == PleIo::Direct) {
        if (impl_->pending_borrowed) {
            impl_->pending_ready = impl_->pending_borrowed = false;
            impl_->decode_borrowed(impl_->rows, PLE_N_HEADS, out2560, "collect", Impl::check_on());
            impl_->bytes_read += (uint64_t) PLE_N_HEADS * impl_->rb;
            return true;
        }
        if (!impl_->pending_ready && !impl_->reader.collect(impl_->ticket, err)) return false;
        impl_->pending_ready = false;
        if constexpr (swift_ple_geometry(core::kCompiledGeometry)) {
            if (impl_->window && impl_->window->scalar_hits) {
                const bool check = Impl::check_on();
                for (int h = 0; h < PLE_N_HEADS; ++h) {
                    const auto* src = impl_->raw + impl_->window->scalar_map[h] * impl_->rb;
                    float* dst = out2560 + h * PLE_HEAD_DIM;
                    impl_->decode(src, dst);
                    if (check) impl_->check_row("collect", impl_->rows[h], src, dst);
                }
                impl_->window->saved += impl_->window->scalar_hits;
                impl_->bytes_read += uint64_t(PLE_N_HEADS) * impl_->rb;
                return true;
            }
        }
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (h + 2 < PLE_N_HEADS) prefetch_row_l1(impl_->raw + (size_t) (h + 2) * impl_->rb);
            impl_->decode(impl_->raw + (size_t) h * impl_->rb, out2560 + (size_t) h * PLE_HEAD_DIM);
        }
        if (Impl::check_on())
            for (int h = 0; h < PLE_N_HEADS; ++h)
                impl_->check_row("collect", impl_->rows[h], impl_->raw + (size_t) h * impl_->rb, out2560 + (size_t) h * PLE_HEAD_DIM);
        impl_->bytes_read += (uint64_t) PLE_N_HEADS * impl_->rb;
        return true;
    }
    impl_->decode_mmap_rows16(impl_->rows, out2560);
    return true;
}

bool PleTable::gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err, bool* packed_q8,
                            const uint32_t* next_rows, size_t next_tokens, bool accept_hint) {
    return gather_batch(rows, n_tokens, out, err, packed_q8, next_rows, next_tokens, accept_hint, nullptr);
}

namespace {
// First occurrence wins. Hash collisions never authorize reuse: compare all eight
// head IDs (including out-of-table IDs). No state survives a chunk, model or slot.
// The map goes straight into the existing pinned slab. Dense fallback overwrites it.
size_t plan_q8_groups(const uint32_t* rows, size_t tokens, uint8_t* map, std::unique_ptr<uint32_t[]>& ids) {
    namespace q = ple_q8_groups;
    if (NG_N_EMBD != 2048 || tokens < q::min_tokens || tokens > q::max_tokens) return 0;
    static_assert(HEADS_PER_NGRAM == q::heads && PLE_N_HEADS == q::per_token * q::heads);
    const size_t count = tokens * q::per_token;
    size_t capacity = 1;
    while (capacity < 2 * count) capacity *= 2;
    // Store first source offsets, not a copy of every key. Zero denotes
    // empty. No second allocation or ID packing on dense fallback.
    std::unique_ptr<uint32_t[]> slots(new (std::nothrow) uint32_t[capacity]());
    if (!slots) return 0;
    auto slot_at = [&](size_t i) {
        uint32_t slot;
        std::memcpy(&slot, map + i * sizeof slot, sizeof slot);
        return slot;
    };
    size_t distinct = 0, prefix = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto* key = rows + i * q::heads;
        uint32_t hash = 2166136261u;
        for (size_t h = 0; h < q::heads; ++h) hash = (hash ^ key[h]) * 16777619u;
        hash ^= hash >> 16;
        const uint32_t step = (hash >> 13) | 1u;
        for (int probe = 0;; ++probe, hash += step) {
            if (probe == 32) return 0;  // bound even a pathological key distribution
            uint32_t& old = slots[hash & (capacity - 1)];
            uint32_t slot;
            if (!old) {
                old = uint32_t(i + 1);
                slot = uint32_t(distinct++);
                if (!q::valid(tokens, distinct)) return 0;
                if (prefix == i) ++prefix;
            } else {
                if (std::memcmp(rows + (old - 1) * q::heads, key, q::heads * sizeof(uint32_t))) continue;
                slot = slot_at(old - 1);
            }
            std::memcpy(map + i * sizeof slot, &slot, sizeof slot);
            break;
        }
    }
    // Already ordered unique prefix: pass the caller's IDs straight to
    // issue(). Otherwise recycle the retired hash storage, or release it
    // before allocating the exact dictionary size. Never retain both.
    if (prefix == distinct) return distinct;
    if (distinct * q::heads <= capacity) ids = std::move(slots);
    else {
        slots.reset();
        ids.reset(new (std::nothrow) uint32_t[distinct * q::heads]);
        if (!ids) return 0;
    }
    std::copy_n(rows, prefix * q::heads, ids.get());
    for (size_t i = prefix, next = prefix; next < distinct && i < count; ++i) {
        if (slot_at(i) != next) continue;
        std::copy_n(rows + i * q::heads, q::heads, ids.get() + next * q::heads);
        ++next;
    }
    return distinct;
}
}  // namespace

bool PleTable::gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err, bool* packed_q8,
                            const uint32_t* next_rows, size_t next_tokens, bool accept_hint, size_t* q8_groups) {
    return gather_batch_impl<false>(rows, n_tokens, out, err, packed_q8, next_rows, next_tokens, accept_hint, q8_groups);
}

bool PleTable::verify_q8_eligible() const {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    return impl_->verify_q8_eligible();
}

bool PleTable::gather_verify_q8(const uint32_t* rows, size_t n_tokens, uint8_t* out, size_t capacity, std::string& err) {
    constexpr size_t per_token = PLE_N_HEADS * PLE_ROW_BYTES_Q8_0;
    if (n_tokens == 0 || n_tokens > kVerifyQ8Tokens || capacity < n_tokens * per_token) {
        err = "PleTable: incompatible packed Q8_0 verifier input";
        return false;
    }
    if (!gather_batch_impl<true>(rows, n_tokens, out, err, nullptr, nullptr, 0, false, nullptr)) return false;
    // Every finite half times a signed byte is exactly representable in
    // FP32. Do not silently transfer backend-specific NaN payloads.
    for (size_t b = 0; b < n_tokens * per_token; b += 34)
        if ((out[b + 1] & 0x7cu) == 0x7cu) {
            err = "PleTable: non-finite Q8_0 scale; disable STRATA_SWIFT_VERIFY_PLE_Q8";
            return false;
        }
    return true;
}

template<bool WireQ8>
bool PleTable::gather_batch_impl(const uint32_t* rows, size_t n_tokens, void* output, std::string& err, bool* packed_q8,
                                 const uint32_t* next_rows, size_t next_tokens, bool accept_hint, size_t* q8_groups) {
    auto* out = static_cast<float*>(output);
    auto* wire = static_cast<uint8_t*>(output);
    if (q8_groups) *q8_groups = 0;
    if (packed_q8) *packed_q8 = false;
    if (n_tokens == 0) return true;
    if (rows == nullptr || output == nullptr) { err = "PleTable::gather_batch: null buffer"; return false; }
    if (n_tokens > std::numeric_limits<size_t>::max() / PLE_N_HEADS / PLE_HEAD_DIM / sizeof(float)) {
        err = "PleTable::gather_batch: token count overflow";
        return false;
    }
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (impl_->pending) { err = "PleTable::gather_batch while a token is in flight"; return false; }
    if constexpr (WireQ8) {
        if (!impl_->verify_q8_eligible()) { err = "PleTable: incompatible packed Q8_0 verifier input"; return false; }
    }
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
#if defined(__linux__)
    if (impl_->cuda_handle != nullptr) {
        char cerr[256] = {};
        if constexpr (WireQ8) {
            if (!impl_->cuda_gather_raw(impl_->cuda_handle, rows, n, wire, cerr, sizeof(cerr))) {
                err = cerr;
                return false;
            }
        } else {
            if (!impl_->cuda_gather_f32(impl_->cuda_handle, rows, n, out, cerr, sizeof(cerr))) {
                err = cerr;
                return false;
            }
        }
        strata::core::progress_beat();
        impl_->bytes_read += (uint64_t) n * impl_->rb;
        return true;
    }
#endif
    if (impl_->mode == PleIo::Direct) {
        // Speculation can change the chosen window after read-ahead.
        // Keep exact hits even when some other tokens were not prefetched.
        if (impl_->prefetches.size() && n_tokens <= Impl::kMaxPrefetch) {
            size_t matched[Impl::kMaxPrefetch];
            bool used[Impl::kMaxPrefetch] = {};
            // Keep old and new I/O outstanding together for a partial hit.
            // A full store falls back to the existing miss-buffer path.
            const bool kExtendPartial = []() noexcept {
                const char* e = std::getenv("STRATA_PLE_PARTIAL_PREFETCH");
                return e != nullptr && std::strcmp(e, "1") == 0;
            }();
            const size_t misses = impl_->prefetches.match_window(
                *impl_, rows, n_tokens, impl_->rb,
                kExtendPartial, matched, used);
            const size_t prefetched = impl_->prefetches.size();
            const bool swift = swift_ple_geometry(core::kCompiledGeometry) && impl_->window &&
                               (WireQ8 || !Impl::check_on()) && (misses || impl_->window->pending_saved || n_tokens > prefetched);
            if (misses < n_tokens || swift) {
                bool collect_ok = true;
                for (size_t i = 0; i < prefetched; ++i) {
                    std::string ignored;
                    // An all-hit batch retains the original error policy. A
                    // partial batch can retry through the ordinary gather.
                    if (!impl_->prefetches.collect(*impl_, i, !misses && collect_ok ? err : ignored) &&
                        // A later compact slot may depend on an older
                        // ticket even if this token itself was not used.
                        (swift || !misses || used[i] || (impl_->window && i < impl_->window->slots)))
                        collect_ok = false;
                }
                impl_->prefetches.clear();
                if (!collect_ok && !misses) return false;
                if (collect_ok && swift)
                    return impl_->gather_swift_window<WireQ8>(rows, n, prefetched, misses, matched, output, err);
                if (collect_ok) {
                    uint8_t* missing_raw = nullptr;
                    uint32_t missing_rows[Impl::kMaxPrefetch * PLE_N_HEADS];
                    bool missing_borrowed = false;
                    if (misses) {
                        size_t packed = 0;
                        for (size_t t = 0; t < n_tokens; ++t) if (matched[t] == prefetched) {
                            std::memcpy(missing_rows + packed, rows + t * PLE_N_HEADS,
                                        sizeof(uint32_t) * PLE_N_HEADS);
                            packed += PLE_N_HEADS;
                        }
                        missing_borrowed = !WireQ8 && impl_->borrow(missing_rows, packed);
                        if (!missing_borrowed) {
                            missing_raw = impl_->decode_buffer(packed);
                            const auto ticket = impl_->reader.issue(missing_rows, packed, missing_raw);
                            if (!impl_->reader.collect(ticket, err)) return false;
                        }
                    }
                    const bool do_check = !WireQ8 && Impl::check_on();
                    size_t new_slot = 0;
                    bool compact_used = false;
                    for (size_t t = 0; t < n_tokens; ++t) {
                        if (missing_borrowed && matched[t] == prefetched) {
                            impl_->decode_borrowed(missing_rows + new_slot++ * PLE_N_HEADS, PLE_N_HEADS,
                                                    out + t * PLE_N_HEADS * PLE_HEAD_DIM,
                                                    "gather_batch (miss)", do_check);
                            continue;
                        }
                        if (!WireQ8 && !impl_->window && impl_->resident_decode && matched[t] < prefetched &&
                            !impl_->prefetches.ticket(matched[t]).id) {
                            impl_->decode_borrowed(impl_->prefetches.key(matched[t]), PLE_N_HEADS,
                                                    out + t * PLE_N_HEADS * PLE_HEAD_DIM,
                                                    "gather_batch (prefetched)", do_check);
                            continue;
                        }
                        if (impl_->window && matched[t] < impl_->window->slots) {
                            // Consume the inverse map directly after collect,
                            // instead of expanding the raw group a second time.
                            compact_used = true;
                            for (int h = 0; h < PLE_N_HEADS; ++h) {
                                const auto* src = impl_->compact_row(matched[t], h);
                                const size_t i = t * PLE_N_HEADS + h;
                                if constexpr (WireQ8) std::memcpy(wire + i * impl_->rb, src, impl_->rb);
                                else {
                                    impl_->decode(src, out + i * PLE_HEAD_DIM);
                                    if (do_check) impl_->check_row("gather_batch (prefetched)", rows[i], src, out + i * PLE_HEAD_DIM);
                                }
                            }
                            continue;
                        }
                        const uint8_t* slot_raw = matched[t] < prefetched ? impl_->prefetches.raw(matched[t], impl_->rb)
                            : missing_raw + new_slot++ * PLE_N_HEADS * impl_->rb;
                        if constexpr (WireQ8) {
                            std::memcpy(wire + t * PLE_N_HEADS * impl_->rb, slot_raw, PLE_N_HEADS * impl_->rb);
                            continue;
                        }
                        for (int h = 0; h < PLE_N_HEADS; ++h) {
                            if (h + 2 < PLE_N_HEADS) prefetch_row_l1(slot_raw + (size_t) (h + 2) * impl_->rb);
                            impl_->decode(slot_raw + (size_t) h * impl_->rb,
                                          out + (t * PLE_N_HEADS + (size_t) h) * PLE_HEAD_DIM);
                            if (do_check)
                                impl_->check_row("gather_batch (prefetched)", rows[t * PLE_N_HEADS + (size_t) h],
                                                 slot_raw + (size_t) h * impl_->rb,
                                                 out + (t * PLE_N_HEADS + (size_t) h) * PLE_HEAD_DIM);
                        }
                    }
                    if (compact_used) impl_->window->saved += impl_->window->pending_saved;
                    impl_->bytes_read += (uint64_t) n * impl_->rb;
                    return true;
                }
            }
        }
        if (impl_->prefetches.size()) impl_->drain_prefetches();
        if (impl_->rb == 0 || n > std::numeric_limits<size_t>::max() / impl_->rb) {
            err = "PleTable::gather_batch: raw buffer size overflow";
            return false;
        }
        // Both Direct gather arms share the same dequantization loop.
        // Diagnostic check_row mutates check_reports, so never run it in parallel.
        const bool do_check = !WireQ8 && Impl::check_on();
        const bool kDirectParallel = []() noexcept {
            const char* e = std::getenv("STRATA_PLE_DIRECT_PARALLEL_DECODE");
            return e != nullptr && std::strcmp(e, "1") == 0;
        }();
        const bool use_parallel = !WireQ8 && kDirectParallel &&
                                  !do_check && impl_->dequant != Impl::decode_cp2;
        auto decode_raw_rows = [&](size_t at, size_t count, const uint8_t* raw) {
            auto range = [&](size_t lo, size_t hi) {
                for (size_t i = lo; i < hi; ++i) {
                    if (i + 2 < hi) prefetch_row_l1(raw + (i + 2) * impl_->rb);
                    float* dst = out + (at + i) * PLE_HEAD_DIM;
                    const uint8_t* src = raw + i * impl_->rb;
                    impl_->decode(src, dst);
                    if (do_check) impl_->check_row("gather_batch", rows[at + i], src, dst);
                }
            };
            if (use_parallel && count >= 2048)
                strata::ngram::parallel_ple_decode(ple_gather_pool(), count, range);
            else
                range(0, count);
        };
        // CP2 may identify its source as Q8_0 but replaces the decoder and physical rows.
        const bool direct_q8 = packed_q8 && n_tokens > Impl::kMaxPrefetch && impl_->fmt->id == PleFormat::Q8_0 &&
                               impl_->rb == PLE_ROW_BYTES_Q8_0 && impl_->dequant == impl_->fmt->dequant && !do_check;
        // Streamed Direct used to force the CPU decode even when the
        // Swift caller supplied a full packed-Q8 destination. In that
        // combination land bounded issues directly into the upload slab.
        constexpr size_t kStreamRows = 4096;
        const bool kStreamGather = []() noexcept {
            const char* e = std::getenv("STRATA_PLE_STREAM_GATHER");
            return e != nullptr && std::strcmp(e, "1") == 0;
        }();
        const bool use_stream = !WireQ8 && kStreamGather && n > kStreamRows &&
                                n <= UINT32_MAX && !do_check && !impl_->reader.has_ram_table() &&
                                impl_->dequant != Impl::decode_cp2;
        const bool stream_q8 = use_stream && direct_q8 && swift_ple_geometry(core::kCompiledGeometry);
        if (use_stream && !stream_q8) {
            const bool ok = strata::ngram::stream_ple_gather(
                impl_->reader, rows, n, impl_->rb, kStreamRows,
                [&](size_t at, size_t count, const uint8_t* raw) {
                    decode_raw_rows(at, count, raw);
                    strata::core::progress_beat();
                }, err);
            if (ok) impl_->bytes_read += (uint64_t) n * impl_->rb;
            return ok;
        }
        // Direct Q8_0 RAM_NOPIN and explicitly selected packed CP2 only.
        // Do not replace GPU-packed, parallel or diagnostic consumers.
        if (!WireQ8 && impl_->resident_decode && !direct_q8 && !do_check && !(use_parallel && n >= 2048) &&
            impl_->reader.decode_resident(rows, n, out, PLE_HEAD_DIM, impl_->rb, impl_->scale, impl_->dequant)) {
            impl_->bytes_read += (uint64_t)n * impl_->rb;
            impl_->resident_rows += n;
            return true;
        }
        // With no usable prefetch, an R21 verify window previously read
        // every row again. The old slots are fully drained at this point.
        // Rebase at zero; issue in first-use order and decode in caller order.
        size_t demand = n;
        if (impl_->window && !do_check && n_tokens > 1 && n_tokens <= Impl::kMaxPrefetch) {
            auto& window = *impl_->window;
            window.reset();
            demand = window.append(rows, 0, n);
            if (demand < n) window.commit(0, n, demand);
        }
        std::unique_ptr<uint8_t[]> prompt_raw;
        uint8_t* raw;
        if (direct_q8 || (WireQ8 && demand == n)) {
            raw = wire;
        } else if (n_tokens <= Impl::kMaxPrefetch) {
            raw = impl_->decode_buffer(demand);
        } else {
            // A successful collect overwrites every byte, including zero
            // rows for absent IDs. Never decode this scratch on failure.
            prompt_raw.reset(new uint8_t[n * impl_->rb]);
            raw = prompt_raw.get();
        }
        const bool with_hint = direct_q8 && next_rows && next_tokens <= ((1u << 20) / PLE_N_HEADS);
        std::unique_ptr<uint32_t[]> ids;
        const size_t groups = direct_q8 && q8_groups ? plan_q8_groups(rows, n_tokens, raw, ids) : 0;
        const size_t requested = groups ? groups * ple_q8_groups::heads : demand;
        if (groups) raw += ple_q8_groups::map_bytes(n_tokens);
        const uint32_t* request_ids = demand < n ? impl_->window->unique : rows;
        const uint32_t* active_ids = ids ? ids.get() : request_ids;
        if (stream_q8) {
            // Same bounded issue size and first-use order. A failed
            // chunk never publishes either the packed or indexed layout.
            // Streaming doesn't consume one-shot cross-chunk hints.
            for (size_t at = 0; at < requested; at += kStreamRows) {
                const auto ticket = impl_->reader.issue(active_ids + at, std::min(kStreamRows, requested - at),
                                                        raw + at * impl_->rb);
                if (!impl_->reader.collect(ticket, err)) return false;
                strata::core::progress_beat();
            }
        } else {
            const auto ticket = impl_->reader.issue(active_ids, requested, raw,
                                                    with_hint ? next_rows : nullptr,
                                                    with_hint ? next_tokens * PLE_N_HEADS : 0, direct_q8 && accept_hint);
            if (!impl_->reader.collect(ticket, err)) return false;
        }
        if (direct_q8) {
            impl_->bytes_read += (uint64_t) requested * impl_->rb;
            if (q8_groups) *q8_groups = groups;
            *packed_q8 = true;
            return true;
        }
        if constexpr (WireQ8) {
            // Only a compact first-use plan needs a separate scratch.
            if (demand < n) {
                const auto& map = impl_->window->physical;
                for (size_t i = 0; i < n; ++i)
                    std::memcpy(wire + i * impl_->rb, raw + map[i] * impl_->rb, impl_->rb);
                impl_->window->saved += n - demand;
            }
            impl_->bytes_read += uint64_t(n) * impl_->rb;
            return true;
        }
        if (demand < n) {
            const auto& map = impl_->window->physical;
            if constexpr (swift_ple_geometry(core::kCompiledGeometry)) {
                // Fresh compact demand uses first-occurrence order, so
                // owners are assigned before any alias can refer to them.
                uint16_t first[Impl::Window::capacity];
                size_t seen = 0;
                for (size_t i = 0; i < n; ++i) {
                    float* dst = out + i * PLE_HEAD_DIM;
                    if (map[i] == seen) {
                        first[seen++] = uint16_t(i);
                        impl_->decode(raw + map[i] * impl_->rb, dst);
                    } else {
                        std::memcpy(dst, out + first[map[i]] * PLE_HEAD_DIM, PLE_HEAD_DIM * sizeof(float));
                    }
                }
                impl_->window->decoded_once += n - demand;
            } else {
                for (size_t i = 0; i < n; ++i)
                    impl_->decode(raw + map[i] * impl_->rb, out + i * PLE_HEAD_DIM);
            }
            impl_->window->saved += n - demand;
        } else {
            decode_raw_rows(0, n, raw);
        }
        impl_->bytes_read += (uint64_t) n * impl_->rb;
        return true;
    }
    // #1984 #1971: a mapped table that is not in the file cache served this loop as serial demand faults, one random
    // 4 KiB page at a time (16 rows a token, 16 x the chunk's tokens for a prompt), and the first chunk of a prompt has
    // only layer 0 to hide it behind: a cold 27 GB table at ~0.2-1 ms a fault is minutes with no progress mark, which
    // is what the stall watchdog stops.  Ask the OS for the next window's pages in one go (PrefetchVirtualMemory /
    // MADV_WILLNEED, a hint that cannot change a value: an unfetched page is faulted by the read) while this window is read.
    constexpr size_t kWin = 4096;   // rows a window
    auto hint = [&](size_t a, size_t b) {
#if defined(__linux__)
        if (impl_->refault_hints()) { impl_->hint_mmap(rows+a, b-a, false); return; }
#endif
        if (impl_->data == nullptr || !g_ple_prefetch || impl_->locked || impl_->faulted) return;
#if defined(__linux__)
        if (impl_->hint_page) { impl_->hint_mmap(rows + a, b - a, false); return; }
#endif
#if defined(_WIN32)
        WIN32_MEMORY_RANGE_ENTRY ranges[kWin];
        ULONG_PTR k = 0;
        for (size_t i = a; i < b; ++i) {
            if (rows[i] >= impl_->n_rows) continue;
            ranges[k].VirtualAddress = (PVOID) (impl_->data + (size_t) rows[i] * impl_->rb);
            ranges[k].NumberOfBytes = impl_->rb;
            ++k;
        }
        if (k > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), k, ranges, 0);
#else
        for (size_t i = a; i < b; ++i) {
            if (rows[i] >= impl_->n_rows) continue;
            const uintptr_t r0 = (uintptr_t) (impl_->data + (size_t) rows[i] * impl_->rb);
            const uintptr_t p0 = r0 & ~(uintptr_t) 4095;
            (void) madvise((void*) p0, (size_t) (r0 + impl_->rb - p0), MADV_WILLNEED);
        }
#endif
    };
    // Parallelize large in-memory/mmap prompt batches (n >= 2048 rows = >= 128 tokens) across up to 8 CPU threads:
    // each row reads immutable `impl_->data` and writes disjoint `out + i * PLE_HEAD_DIM` via `impl_->decode`, so the
    // decoded floats are bit-for-bit identical to the serial loop while eliminating the ~40 ms single-thread FP8/BF16
    // PLE dequant stall on NVFP4 and non-IQ4_NL tables.
    // Partition against the actual persistent team: a later change in
    // hardware_concurrency() must not leave the final stripes unprocessed.
    const unsigned n_thr = impl_->data && n >= 2048 ? ple_gather_pool().size() : 1u;
    if (n_thr > 1u) {
        const bool in_ram = (impl_->locked || impl_->faulted)
#if defined(__linux__)
            && !impl_->refault_hints()
#endif
            ;
        const uint8_t* data = impl_->data;
        const uint64_t n_rows = impl_->n_rows;
        const size_t rb = impl_->rb;
        const auto decode_range = [&](size_t lo, size_t hi) -> uint64_t {
            uint64_t ok = 0;
            for (size_t i = lo; i < hi; ++i) {
                if (i + 2 < hi && rows[i + 2] < n_rows) {
                    prefetch_row_l1(data + (size_t) rows[i + 2] * rb);
                }
                if (i + 8 < hi && rows[i + 8] < n_rows) {
                    prefetch_row_l2(data + (size_t) rows[i + 8] * rb);
                }
                const uint32_t r = rows[i];
                float* dst = out + i * PLE_HEAD_DIM;
                if (r >= n_rows) {
                    std::memset(dst, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
                    continue;
                }
                impl_->decode(data + (size_t) r * rb, dst);
                ++ok;
            }
            return ok;
        };
        std::atomic<uint64_t> valid_rows{0};
        if (in_ram) {
            // --ple-io ram already faulted/locked every page into RAM: skip 32K+ per-row madvise syscalls and run ONE
            // thread-team pass over the whole batch.
            const unsigned use_thr = n_thr;   // n >= 2048, at least 256 rows per worker
            ple_gather_pool().run(use_thr, [&](unsigned tid) {
                const size_t lo = (n * tid) / use_thr;
                const size_t hi = (n * (tid + 1u)) / use_thr;
                valid_rows.fetch_add(decode_range(lo, hi), std::memory_order_relaxed);
            });
            strata::core::progress_beat();
            impl_->bytes_read += valid_rows.load(std::memory_order_relaxed) * (uint64_t) rb;
            return true;
        }
        hint(0, std::min(n, kWin));
        for (size_t w = 0; w < n; w += kWin) {
            if (w + kWin < n) hint(w + kWin, std::min(n, w + 2 * kWin));
            const size_t e = std::min(n, w + kWin);
            const size_t cnt = e - w;
            const unsigned use_thr = std::min<unsigned>(n_thr, (unsigned) ((cnt + 255) / 256));
            if (use_thr <= 1u) {
                valid_rows.fetch_add(decode_range(w, e), std::memory_order_relaxed);
            } else {
                ple_gather_pool().run(use_thr, [&](unsigned tid) {
                    const size_t lo = w + (cnt * tid) / use_thr;
                    const size_t hi = w + (cnt * (tid + 1u)) / use_thr;
                    valid_rows.fetch_add(decode_range(lo, hi), std::memory_order_relaxed);
                });
            }
            strata::core::progress_beat();
        }
        impl_->bytes_read += valid_rows.load(std::memory_order_relaxed) * (uint64_t) rb;
        return true;
    }
    if (impl_->data != nullptr && (impl_->locked || impl_->faulted)) {
#if defined(__linux__)
        if (impl_->refault_hints()) hint(0,n);
#endif
        const uint8_t* data = impl_->data;
        const uint64_t n_rows = impl_->n_rows;
        const size_t rb = impl_->rb;
        uint64_t valid_rows = 0;
        for (size_t i = 0; i < n; ++i) {
            if (i + 2 < n && rows[i + 2] < n_rows) {
                prefetch_row_l1(data + (size_t) rows[i + 2] * rb);
            }
            if (i + 8 < n && rows[i + 8] < n_rows) {
                prefetch_row_l2(data + (size_t) rows[i + 8] * rb);
            }
            if (rows[i] >= n_rows) {
                std::memset(out + i * PLE_HEAD_DIM, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
                continue;
            }
            impl_->decode(data + (size_t) rows[i] * rb, out + i * PLE_HEAD_DIM);
            ++valid_rows;
        }
        strata::core::progress_beat();
        impl_->bytes_read += valid_rows * (uint64_t) rb;
        return true;
    }
    hint(0, std::min(n, kWin));
    for (size_t w = 0; w < n; w += kWin) {
        if (w + kWin < n) hint(w + kWin, std::min(n, w + 2 * kWin));
        const size_t e = std::min(n, w + kWin);
        // Already under mu. Window and token sizes are multiples of 16,
        // so the small mmap path needs no per-row recursive lock/unlock.
        for (size_t i = w; i < e; i += PLE_N_HEADS)
            impl_->decode_mmap_rows16(rows + i, out + i * PLE_HEAD_DIM);
        strata::core::progress_beat();   // #4682, #3952: a window of demand faults that came back is progress for the serve watchdog
    }
    return true;
}

bool PleTable::gather_raw_iq4nl(const uint32_t* rows, size_t n_tokens, uint8_t* out) const {
    if (n_tokens == 0) return true;
    if (rows == nullptr || out == nullptr || n_tokens > std::numeric_limits<size_t>::max() / PLE_N_HEADS / PLE_ROW_BYTES) return false;
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
#if defined(__linux__)
    if (impl_->cuda_handle != nullptr) {
        if (impl_->fmt->id != PleFormat::IQ4_NL || impl_->rb != PLE_ROW_BYTES) return false;
        const size_t n = n_tokens * (size_t) PLE_N_HEADS;
        char cerr[256] = {};
        if (!impl_->cuda_gather_raw(impl_->cuda_handle, rows, n, out, cerr, sizeof(cerr))) return false;
        impl_->bytes_read += (uint64_t) n * PLE_ROW_BYTES;
        return true;
    }
#endif
    if (impl_->data == nullptr || impl_->fmt->id != PleFormat::IQ4_NL || impl_->rb != PLE_ROW_BYTES) return false;
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    const uint8_t* data = impl_->data;
    const uint64_t n_rows = impl_->n_rows;
    for (size_t i = 0; i < n; ++i) {
        if (i + 2 < n && rows[i + 2] < n_rows) prefetch_row_l1(data + (size_t) rows[i + 2] * PLE_ROW_BYTES);
        if (i + 8 < n && rows[i + 8] < n_rows) prefetch_row_l2(data + (size_t) rows[i + 8] * PLE_ROW_BYTES);
        uint8_t* o = out + i * PLE_ROW_BYTES;
        if (rows[i] >= n_rows) {
            // a row past the table reads as +0.0f (read_row): scale 0 and code 8 (value +1) in every nibble decode to +0.0f
            // on the device, where all-zero bytes would decode to -0.0f (scale 0 times code 0's value -127)
            for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
                uint8_t* blk = o + (size_t) b * 18;
                std::memset(blk, 0, 2);
                std::memset(blk + 2, 0x88, 16);
            }
        } else std::memcpy(o, data + (size_t) rows[i] * PLE_ROW_BYTES, PLE_ROW_BYTES);
    }
    impl_->bytes_read += (uint64_t) n * PLE_ROW_BYTES;
    return true;
}

void PleTable::set_injected_delay_us(double us) { impl_->reader.set_injected_delay_us(us); }

std::string PleTable::io_report() const {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
#if defined(__linux__)
    if (impl_->cuda_handle != nullptr && impl_->cuda_get_stats != nullptr) {
        StrataPleCudaStats st{};
        impl_->cuda_get_stats(impl_->cuda_handle, &st);
        char buf[384];
        const double avg_us = st.gather_calls ? (st.gather_ms * 1000.0 / (double) st.gather_calls) : 0.0;
        std::snprintf(buf, sizeof buf,
                      "ple cuda-vram [%s]: %llu calls (%llu rows), avg %.1f us/call (%.2f ms total), "
                      "VRAM=%.1f MiB (%.1f%%), RAM=%.1f MiB, 0 SSD reads",
                      st.device_name, (unsigned long long) st.gather_calls, (unsigned long long) st.gather_rows,
                      avg_us, st.gather_ms,
                      (double) st.vram_bytes / (1024.0 * 1024.0),
                      st.total_rows ? 100.0 * (double) st.vram_rows / (double) st.total_rows : 0.0,
                      (double) st.host_bytes / (1024.0 * 1024.0));
        return buf;
    }
#endif
    if (impl_->mode != PleIo::Direct || !impl_->reader.is_open()) return {};
    const strata::ngram::ReaderStats s = impl_->reader.snapshot();
    char buf[400];
    int n = std::snprintf(buf, sizeof buf,
                  "ple io: %llu rows, %.1f%% row-cache hits, %llu SSD reads (%.1f MB), read p50 %.0f us p99 %.0f us, "
                  "blocked %.3f ms total (submit %.3f ms), cache %llu/%llu rows",
                  (unsigned long long) s.requests, s.requests ? 100.0 * (double) s.cache_hits / (double) s.requests : 0.0,
                  (unsigned long long) s.reads, (double) s.bytes / 1e6, s.percentile(0.5), s.percentile(0.99),
                  s.wait_us / 1000.0, s.submit_us / 1000.0, (unsigned long long) impl_->reader.cache_size(),
                  (unsigned long long) impl_->reader.cache_capacity());
    if (impl_->window && impl_->window->saved && n > 0 && n < (int) sizeof buf) {
        const int added = std::snprintf(buf + n, sizeof buf - (size_t) n, ", R21 saved=%llu rows",
                                        (unsigned long long) impl_->window->saved);
        if (added > 0) n += added;
    }
    if (impl_->window && impl_->window->decoded_once && n > 0 && n < (int) sizeof buf) {
        const int added = std::snprintf(buf + n, sizeof buf - (size_t) n, ", Q8 dequant skipped=%llu rows",
                                        (unsigned long long) impl_->window->decoded_once);
        if (added > 0) n += added;
    }
    if (impl_->resident_rows && n > 0 && n < (int) sizeof buf) {
        const int added = std::snprintf(buf + n, sizeof buf - (size_t)n, ", resident decode=%llu rows",
                                        (unsigned long long)impl_->resident_rows);
        if (added > 0) n += added;
    }
    if (s.retired_page_hits > 0 && n > 0 && n < (int) sizeof buf) {
        const int added = std::snprintf(buf + n, sizeof buf - (size_t) n, ", %llu rows reused from completed I/O slots",
                                        (unsigned long long) s.retired_page_hits);
        if (added > 0) n += added;
    }
    if (s.compact_plans > 0 && n > 0 && n < (int) sizeof buf) {
        const int added = std::snprintf(buf + n, sizeof buf - (size_t) n, ", compact plans=%llu",
                                        (unsigned long long)s.compact_plans);
        if (added > 0) n += added;
    }
    if (s.lookahead_hits > 0 && n > 0 && n < (int) sizeof buf) {
        const int added = std::snprintf(buf + n, sizeof buf - (size_t)n, ", lookahead rows=%llu",
                                        (unsigned long long)s.lookahead_hits);
        if (added > 0) n += added;
    }
    if (s.compact_streamed_plans > 0 && n > 0 && n < (int)sizeof buf) {
        const int added = std::snprintf(buf + n, sizeof buf - (size_t)n, ", streamed compact plans=%llu",
            (unsigned long long)s.compact_streamed_plans);
        if (added > 0) n += added;
    }
    if (s.subpage_plans > 0 && n > 0 && n < (int)sizeof buf) {
        const int added = std::snprintf(buf + n, sizeof buf - (size_t)n, ", subpage plans=%llu trimmed=%llu B",
            (unsigned long long)s.subpage_plans, (unsigned long long)s.subpage_bytes_trimmed);
        if (added > 0) n += added;
    }
    if (s.joined_rows > 0 && n > 0 && n < (int)sizeof buf) {
        const int added = std::snprintf(buf + n, sizeof buf - (size_t)n, ", in-flight joined rows=%llu",
                                      (unsigned long long)s.joined_rows);
        if (added > 0) n += added;
    }
    if (s.dense_reads_elided > 0 && n > 0 && n < (int)sizeof buf) {
        const int added = std::snprintf(buf + n, sizeof buf - (size_t)n,
            ", dense elided=%llu extra=%llu B leased=%u",
            (unsigned long long)s.dense_reads_elided, (unsigned long long)s.dense_gap_bytes,
            s.dense_extra_cells_peak);
        if (added > 0) n += added;
    }
    if (s.keepalive_reads > 0 && n > 0 && n < (int) sizeof buf)
        std::snprintf(buf + n, sizeof buf - (size_t) n, ", SSD kept awake by %llu reads (slowest %.1f ms)",
                      (unsigned long long) s.keepalive_reads, s.keepalive_us_max / 1000.0);
    return buf;
}

void PleTable::gather(const uint32_t* rows16, float* out2560) const {
    if (rows16 == nullptr || out2560 == nullptr) return;
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);   // issue + collect as one
#if defined(__linux__)
    if (impl_->cuda_handle != nullptr) {
        char cerr[256] = {};
        if (!impl_->cuda_gather_f32(impl_->cuda_handle, rows16, PLE_N_HEADS, out2560, cerr, sizeof(cerr))) {
            std::fprintf(stderr, "PleTable::gather (CUDA): %s\n", cerr);
            std::memset(out2560, 0, (size_t) NG_N_EMBD * sizeof(float));
            return;
        }
        impl_->bytes_read += (uint64_t) PLE_N_HEADS * impl_->rb;
        return;
    }
#endif
    if (impl_->mode == PleIo::Direct) {
        // `gather` stays const for its existing callers; the reader's state is the table's I/O state.
        PleTable* self = const_cast<PleTable*>(this);
        std::string err;
        if (!self->issue(rows16) || !self->collect(out2560, err)) {
            std::fprintf(stderr, "PleTable::gather: %s\n", err.empty() ? "a token is already in flight" : err.c_str());
            std::memset(out2560, 0, (size_t) NG_N_EMBD * sizeof(float));
        }
        return;
    }
    // ================================ SIXTEEN SERIAL PAGE FAULTS, MEASURED ================================
    //
    // **THIS COST 2.10-2.61 ms PER TOKEN AND HAD NEVER BEEN IN THE PLAN'S BUDGET AT ALL.**  The round-309
    // `token host phases` line put it second behind the layer loop among avoidable terms, and the arithmetic
    // says why: the table is 320,001,536 rows of `PLE_ROW_BYTES` = 90 B in a 26.8 GB mapping, so the sixteen
    // rows a token needs are 1,440 B - **0.5 MB/s**.  That is not bandwidth, it is latency: sixteen reads into
    // sixteen different 4 KB pages scattered across 26.8 GB, taken ONE AT A TIME, and on this machine the PLE
    // shard is 26.8 GB against 63 GB of RAM that the 31.6 GB expert arena is also competing for, so they are
    // not in the OS cache.  Sixteen serial NVMe reads at ~150 us is 2.4 ms, which is the measurement.
    //
    // `PrefetchVirtualMemory` issues all sixteen in ONE call and lets them complete in parallel.  It is a hint
    // and cannot change the answer - a range it does not fetch is simply faulted in by the read that follows -
    // so the only risk is that it does nothing.
    impl_->prefetch_mmap_rows16(rows16);
    // HEAD-SLOWEST, which is what `ggml_get_rows` does and what the source's own comment says: head h's 160
    // values occupy [h*160, (h+1)*160).  A head-fastest layout would put element (d, h) at d*16 + h and needs
    // a real transpose - a reshape of the same flat buffer compares equal and would make the check vacuous.
    impl_->decode_mmap_rows16(rows16, out2560);
}

}  // namespace strata::kernels
