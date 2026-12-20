// strata/core/dispatch_stats.hpp - aggregate dispatch counters (BW-MEASURE, P0.2 of the Blackwell plan).
//
// Which kernel path a run really took: the dense projection kernel by type and shape, the grouped expert path, the hyper-connection
// format, the head, the all-resident or partial window graph, and why a fast path was declined.  Counted where a path is CHOSEN:
//   * inside a graph capture (Verifier::record_window): once per recorded window, binned by the window width T and the graph kind;
//     a run's total calls = counts of that bin x how often that graph was launched (graph_launch(), one increment per launch);
//   * outside a capture (the draft head, the prompt path): every call, bin "eager".
// Nothing is read back from the device and nothing runs inside a timed device region.  A call costs one mutex and one hash lookup
// (tens of ns, against a kernel launch of microseconds); STRATA_DISPATCH_STATS=0 turns it off.
// STRATA_DISPATCH_FAST_COUNT=1 opts into a bounded thread-local cache of stable
// atomic counters: repeated keys need no map lock; report snapshots remain
// exact after producer threads join, but are not globally atomic during updates.
//
// The report is JSON, written at exit when STRATA_DISPATCH_REPORT=<path> is set (and by the CLI's --stats to stdout as "dispatch").
// Header only, standard C++17, no CUDA / HIP / SYCL / Metal types: every backend compiles it.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

namespace strata::dispatch {

struct Key {
    uint16_t cat = 0, var = 0, scope = 0, t = 0;
    uint32_t ncols = 0;
    uint16_t pad = 0;
    uint32_t n_in = 0, n_out = 0;
    bool operator==(const Key& o) const noexcept {
        return cat == o.cat && var == o.var && scope == o.scope && t == o.t &&
               ncols == o.ncols && pad == o.pad && n_in == o.n_in && n_out == o.n_out;
    }
};
struct KeyHash {
    size_t operator()(const Key& k) const noexcept {
        const uint64_t a = uint64_t(k.cat) | (uint64_t(k.var) << 16) |
                           (uint64_t(k.scope) << 32) | (uint64_t(k.t) << 48);
        const uint64_t b = uint64_t(k.n_in) | (uint64_t(k.n_out) << 32);
        uint64_t h = a * 0x9E3779B97F4A7C15ull ^ b * 0xBF58476D1CE4E5B9ull ^
                     (uint64_t(k.ncols) | (uint64_t(k.pad) << 32)) * 0x94D049BB133111EBull;
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 27;
        return static_cast<size_t>(h ^ (h >> 31));
    }
};

enum Cat : uint16_t { kStr = 0, kDense = 1, kExpert = 2, kHc = 3, kHead = 4, kWindow = 5 };

class Stats {
public:
    // leaked on purpose: the atexit report must not run after the maps are destroyed
    static Stats& get() { static Stats* s = new Stats(); return *s; }
    bool on() const { return on_; }
    bool fast_count_enabled() const { return fast_count_; }

    // the current thread's bin: 0 = eager, else 1 + (T * 4 + kind) of the graph being captured
    static uint16_t& scope() { thread_local uint16_t s = 0; return s; }

    void count(const Key& k, uint64_t n = 1) {
        if (!on_) return;
        if (fast_count_) {
            // No erasure: unordered_map references survive rehash. Stats is
            // process-lifetime, so cached counter addresses remain valid.
            thread_local CacheEntry cache[128]{};
            auto& entry = cache[KeyHash{}(k) & 127u];
            if (entry.counter == nullptr || !(entry.key == k)) {
                std::lock_guard<std::mutex> lk(m_);
                auto* counter = &map_.try_emplace(k, 0).first->second;
                entry.key = k;
                entry.counter = counter;
            }
            entry.counter->fetch_add(n, std::memory_order_relaxed);
            return;
        }
        std::lock_guard<std::mutex> lk(m_);
        map_.try_emplace(k, 0).first->second.fetch_add(n, std::memory_order_relaxed);
    }
    // a free-text path / reason; owned once per distinct text, looked up without allocating
    void note(const char* text, uint64_t n = 1) {
        if (!on_ || text == nullptr) return;
        const std::string_view name(text);
        const uint16_t sc = scope();
        NoteCacheEntry* cached = nullptr;
        if (fast_count_) {
            // Cache by content and capture scope, never by caller address.
            // Owned names and atomic map counters survive every insertion.
            thread_local NoteCacheEntry cache[64]{};
            cached = &cache[(std::hash<std::string_view>{}(name) ^ (size_t(sc) * 0x9E3779B9u)) & 63u];
            if (cached->counter && cached->scope == sc && cached->name == name) {
                cached->counter->fetch_add(n, std::memory_order_relaxed);
                return;
            }
        }
        std::lock_guard<std::mutex> lk(m_);
        auto it = intern_.find(name);
        if (it == intern_.end()) {
            if (names_.size() >= UINT16_MAX) return;
            const auto id = static_cast<uint16_t>(names_.size());
            names_.emplace_back(name);
            it = intern_.emplace(names_.back(), id).first;
        }
        Key k; k.cat = kStr; k.var = it->second; k.scope = sc;
        auto* counter = &map_.try_emplace(k, 0).first->second;
        if (cached) *cached = NoteCacheEntry{it->first, sc, counter};
        counter->fetch_add(n, std::memory_order_relaxed);
    }
    void graph_launch(int T, int kind) {   // kind: 0 all-resident graph, 1 doorbell (partial) graph, 2 other
        if (!on_) return;
        if (T < 0 || T > 63 || kind < 0 || kind >= 4) return;
        launches_[T][kind].fetch_add(1, std::memory_order_relaxed);
    }
    void graph_capture(int T, int kind) { note_capture_(T, kind); }

    std::string json() {
        std::lock_guard<std::mutex> lk(m_);
        std::string o = "{\n \"launches\": {";
        bool first = true;
        for (int t = 0; t < 64; ++t)
            for (int k = 0; k < 4; ++k) {
                const uint64_t n = launches_[t][k].load(std::memory_order_relaxed);
                if (n == 0) continue;
                char b[96];
                std::snprintf(b, sizeof b, "%s\"T%d/k%d\": %llu", first ? "" : ", ", t, k, (unsigned long long) n);
                o += b; first = false;
            }
        o += "},\n \"counts\": [\n";
        first = true;
        for (const auto& kv : map_) {
            const Key& k = kv.first;
            char b[512];
            const int sc = k.scope == 0 ? -1 : (k.scope - 1) / 4, kd = k.scope == 0 ? -1 : (k.scope - 1) % 4;
            if (k.cat == kStr) {
                const std::string& raw = k.var < names_.size() ? names_[k.var] : std::string("?");
                std::snprintf(b, sizeof b, "%s  {\"scope\": [%d, %d], \"cat\": \"str\", \"key\": \"", first ? "" : ",\n", sc, kd);
                o += b;
                for (unsigned char ch : raw) {
                    if (ch == '"') o += "\\\"";
                    else if (ch == '\\') o += "\\\\";
                    else if (ch == '\n') o += "\\n";
                    else if (ch == '\r') o += "\\r";
                    else if (ch == '\t') o += "\\t";
                    else if (ch < 0x20u) {
                        char esc[8];
                        std::snprintf(esc, sizeof esc, "\\u%04x", static_cast<unsigned>(ch));
                        o += esc;
                    } else {
                        o.push_back(static_cast<char>(ch));
                    }
                }
                std::snprintf(b, sizeof b, "\", \"n\": %llu}", (unsigned long long) kv.second.load(std::memory_order_relaxed));
                o += b;
            } else {
                std::snprintf(b, sizeof b,
                              "%s  {\"scope\": [%d, %d], \"cat\": %u, \"var\": %u, \"type\": %u, \"ncols\": %u, \"n_in\": %u, \"n_out\": %u, \"n\": %llu}",
                              first ? "" : ",\n", sc, kd, k.cat, k.var, k.t, k.ncols, k.n_in, k.n_out, (unsigned long long) kv.second.load(std::memory_order_relaxed));
                o += b;
            }
            first = false;
        }
        o += "\n ]\n}\n";
        return o;
    }
    void write_report() {
        const char* p = std::getenv("STRATA_DISPATCH_REPORT");
        if (!on_ || p == nullptr || p[0] == '\0') return;
        const std::string j = json();
        if (std::FILE* f = std::fopen(p, "wb")) { std::fwrite(j.data(), 1, j.size(), f); std::fclose(f); }
    }

private:
    Stats() {
        const char* e = std::getenv("STRATA_DISPATCH_STATS");
        on_ = e == nullptr || std::strcmp(e, "0") != 0;
        const char* fast = std::getenv("STRATA_DISPATCH_FAST_COUNT");
        fast_count_ = on_ && fast != nullptr && std::strcmp(fast, "1") == 0;
        for (auto& r : launches_) for (auto& c : r) c.store(0);
        if (on_) std::atexit([] { Stats::get().write_report(); });
    }
    void note_capture_(int T, int kind) { note(("capture T" + std::to_string(T) + "/k" + std::to_string(kind)).c_str()); }
    struct CacheEntry {
        Key key{};
        std::atomic<uint64_t>* counter = nullptr;
    };
    struct NoteCacheEntry {
        std::string_view name{};
        uint16_t scope = 0;
        std::atomic<uint64_t>* counter = nullptr;
    };
    bool on_ = true;
    bool fast_count_ = false;
    std::mutex m_;
    std::unordered_map<Key, std::atomic<uint64_t>, KeyHash> map_;
    // End insertion into deque preserves references, including SSO strings.
    // The views refer only to owned, immutable names, never caller buffers.
    std::deque<std::string> names_;
    std::unordered_map<std::string_view, uint16_t> intern_;
    std::atomic<uint64_t> launches_[64][4];
};

// RAII: while alive, this thread's counts go to the bin of a T-token graph of the given kind
struct Scope {
    uint16_t prev;
    Scope(int T, int kind) : prev(Stats::scope()) {
        Stats::scope() = (T >= 0 && T < 16383)
            ? static_cast<uint16_t>(1 + T * 4 + (kind & 3))
            : uint16_t{0};
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() { Stats::scope() = prev; }
};

// a kernel-level choice: a dense projection / expert / hc / head launch with its shape
inline void kernel(Cat cat, int variant, int type, int n_in, int n_out, int ncols) {
    Stats& s = Stats::get();
    if (!s.on()) return;
    Key k; k.cat = cat; k.var = (uint16_t) variant; k.t = (uint16_t) type; k.ncols = (uint32_t) ncols;
    k.n_in = (uint32_t) n_in; k.n_out = (uint32_t) n_out; k.scope = Stats::scope();
    s.count(k);
}
inline void note(const char* text) { Stats::get().note(text); }
inline void notef(const char* fmt, long a = 0, long b = 0, long c = 0) {
    Stats& s = Stats::get();
    if (!s.on() || fmt == nullptr) return;
    char buf[200];
    const int len = std::snprintf(buf, sizeof buf, fmt, a, b, c);
    if (len < 0) return;
    s.note(buf);
}

}  // namespace strata::dispatch
