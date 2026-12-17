// src/q4lite/q4_tier.cpp - see q4_tier.hpp (CPU side: expert ranking, 16 GiB VRAM budget & fragmentation-free tier planner)
// Optimized for Ubuntu 24.04.5 LTS + Ryzen 7 9700X (Zen 5): 0 B SSD write read-only NVMe mmap (O_RDONLY, MADV_HUGEPAGE) with safe fallback.
#include "strata/q4lite/q4_file.hpp"

#include "q4_tier.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::q4lite {

namespace {

constexpr uint64_t kDefault16GiBHeadroomBytes = 512ull << 20;  // 512 MiB auto headroom for <=16 GiB discrete GPUs when unbudgeted
constexpr uint64_t kTableGranularityBytes = 4096ull;           // 4 KiB page alignment for d_experts + slab_tab_ VRAM overhead

// Zero-copy read-only NVMe view (0 B SSD write: O_RDONLY | O_CLOEXEC, PROT_READ | MAP_PRIVATE, MADV_HUGEPAGE + MADV_SEQUENTIAL).
// Falls back cleanly to Q4File::read_tensor() if mmap is unavailable or the tensor is not file-backed.
struct ReadOnlyTensorView {
    const uint8_t* data = nullptr;
    size_t size = 0;
#if defined(__linux__)
    void* map_base = nullptr;
    size_t map_len = 0;
#endif
    std::vector<uint8_t> fallback;

    ~ReadOnlyTensorView() {
#if defined(__linux__)
        if (map_base != nullptr && map_base != MAP_FAILED) ::munmap(map_base, map_len);
#endif
    }

    bool open(const Q4File& f, const TensorInfo& t, int section, std::string& err) {
#if defined(__linux__)
        if (!f.path().empty() && t.bytes > 0) {
            const int fd = ::open(f.path().c_str(), O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                struct stat st{};
                const uint64_t file_off = f.section_offset(section) + t.off;
                const uint64_t end_off = file_off + t.bytes;
                if (::fstat(fd, &st) == 0 && end_off <= static_cast<uint64_t>(st.st_size)) {
                    const long ps = ::sysconf(_SC_PAGESIZE);
                    const uint64_t page = ps > 0 ? static_cast<uint64_t>(ps) : 4096ull;
                    const uint64_t aligned = file_off & ~(page - 1);
                    const uint64_t delta = file_off - aligned;
                    const size_t mlen = static_cast<size_t>(delta + t.bytes);
                    void* p = ::mmap(nullptr, mlen, PROT_READ, MAP_PRIVATE, fd, static_cast<off_t>(aligned));
                    if (p != MAP_FAILED) {
                        ::madvise(p, mlen, MADV_SEQUENTIAL);
#if defined(MADV_HUGEPAGE)
                        if (mlen >= (256u << 10)) ::madvise(p, mlen, MADV_HUGEPAGE);
#endif
                        ::madvise(p, mlen, MADV_WILLNEED);
                        ::close(fd);
                        map_base = p;
                        map_len = mlen;
                        data = static_cast<const uint8_t*>(p) + delta;
                        size = static_cast<size_t>(t.bytes);
                        return true;
                    }
                }
                ::close(fd);
            }
        }
#endif
        if (!f.read_tensor(t, section, fallback, err)) return false;
        data = fallback.data();
        size = fallback.size();
        return true;
    }
};

}  // namespace

uint64_t compute_effective_vram_budget(const TierBudgetConfig& cfg) noexcept {
    if (cfg.total_expert_bytes == 0) return 0;

    const uint64_t table_pad = cfg.table_overhead_bytes > 0
        ? ((cfg.table_overhead_bytes + kTableGranularityBytes - 1ull) & ~(kTableGranularityBytes - 1ull))
        : 0ull;

    const bool use_frac = std::isfinite(cfg.vram_frac) && cfg.vram_frac >= 0.0;
    uint64_t budget = use_frac
        ? static_cast<uint64_t>(std::clamp(cfg.vram_frac, 0.0, 1.0) * static_cast<double>(cfg.total_expert_bytes))
        : cfg.requested_budget;

    // Enforce explicit HIP/VRAM safe cap (e.g., 15872 MiB headless / 15360 MiB display on RX 7800 XT)
    // unconditionally—even when vram_frac >= 0—so expert pool + metadata tables never trigger GTT spill or OOM.
    if (cfg.safe_cap_mib > 0 && cfg.total_vram_bytes > 0) {
        const uint64_t cap_bytes = cfg.safe_cap_mib << 20;
        const uint64_t used = cfg.total_vram_bytes > cfg.free_vram_bytes
            ? (cfg.total_vram_bytes - cfg.free_vram_bytes)
            : 0ull;
        uint64_t safe_rem = cap_bytes > used ? (cap_bytes - used) : 0ull;
        safe_rem = safe_rem > table_pad ? (safe_rem - table_pad) : 0ull;
        budget = std::min<uint64_t>(budget, safe_rem);
    }

    // On discrete GPUs, never exceed currently free VRAM minus metadata table overhead and configured headroom.
    if (!cfg.integrated && cfg.total_vram_bytes > 0) {
        uint64_t avail = cfg.free_vram_bytes > table_pad ? (cfg.free_vram_bytes - table_pad) : 0ull;
        uint64_t reserve = cfg.headroom_mib > 0 ? (cfg.headroom_mib << 20) : 0ull;
        if (reserve == 0 && !use_frac && cfg.requested_budget == ~0ull && cfg.safe_cap_mib == 0 &&
            cfg.total_vram_bytes <= (16ull << 30)) {
            reserve = kDefault16GiBHeadroomBytes;
        }
        avail = avail > reserve ? (avail - reserve) : 0ull;
        budget = std::min<uint64_t>(budget, avail);
    }

    if (budget > cfg.total_expert_bytes) budget = cfg.total_expert_bytes;
    return budget;
}

TierPlacementSummary plan_expert_tiers(const std::vector<uint64_t>& slab_bytes,
                                       const std::vector<uint32_t>& order,
                                       uint64_t vram_budget,
                                       uint64_t pinned_ram_cap,
                                       bool allow_ro_ssd,
                                       std::vector<uint8_t>& out_tier) {
    TierPlacementSummary s{};
    const size_t n = slab_bytes.size();
    out_tier.assign(n, 1);
    if (n == 0) return s;

    uint64_t total = 0;
    uint64_t min_nonzero = std::numeric_limits<uint64_t>::max();
    bool has_zero_slab = false;
    for (uint64_t b : slab_bytes) {
        total += b;
        if (b > 0) min_nonzero = std::min<uint64_t>(min_nonzero, b);
        else has_zero_slab = true;
    }
    if (min_nonzero == std::numeric_limits<uint64_t>::max()) min_nonzero = 0;

    // Validate permutation; fall back to identity order if caller passed an invalid order.
    const std::vector<uint32_t>* ord = &order;
    std::vector<uint32_t> fallback_order;
    bool order_valid = (order.size() == n);
    if (order_valid) {
        std::vector<uint8_t> seen(n, 0);
        for (uint32_t k : order) {
            if (k >= n || seen[k]) { order_valid = false; break; }
            seen[k] = 1;
        }
    }
    if (!order_valid) {
        fallback_order.resize(n);
        std::iota(fallback_order.begin(), fallback_order.end(), 0u);
        ord = &fallback_order;
    }

    // Tier 0 (VRAM): hottest slabs first with tail-packing to minimize remaining VRAM slack/fragmentation.
    if (vram_budget >= total) {
        std::fill(out_tier.begin(), out_tier.end(), 0);
        s.vram_bytes = total;
        s.vram_count = static_cast<int>(n);
    } else if (vram_budget >= min_nonzero || has_zero_slab) {
        for (uint32_t k : *ord) {
            const uint64_t b = slab_bytes[k];
            if (b == 0) {
                out_tier[k] = 0;
                ++s.vram_count;
                continue;
            }
            if (s.vram_bytes + b > vram_budget) {
                if (!has_zero_slab && (vram_budget - s.vram_bytes) < min_nonzero) break;
                continue;  // tail-pack smaller hot slabs into remaining VRAM headroom
            }
            out_tier[k] = 0;
            s.vram_bytes += b;
            ++s.vram_count;
        }
    }

    // Tier 1 (pinned DDR5 RAM) & optional Tier 2 (Read-Only SSD, 0 B writes).
    const uint64_t non_vram_bytes = total - s.vram_bytes;
    if (!allow_ro_ssd || pinned_ram_cap == 0 || non_vram_bytes <= pinned_ram_cap) {
        s.host_bytes = non_vram_bytes;
        s.host_count = static_cast<int>(n) - s.vram_count;
        return s;
    }

    for (uint32_t k : *ord) {
        if (out_tier[k] == 0) continue;
        const uint64_t b = slab_bytes[k];
        if (s.host_bytes + b <= pinned_ram_cap) {
            out_tier[k] = 1;
            s.host_bytes += b;
            ++s.host_count;
        } else {
            out_tier[k] = 2;
            s.ssd_bytes += b;
            s.max_ssd_slab_bytes = std::max<uint64_t>(s.max_ssd_slab_bytes, b);
            ++s.ssd_count;
        }
    }
    return s;
}

std::string describe_profile(const Q4File& f) {
    std::string r;
    r.reserve(2048);
    char b[256];
    for (const char* name : {"sq.expert_profile_strp", "sq.rank_map"}) {
        const TensorInfo* t = f.man().find(name);
        if (!t) { r += std::string(name) + ": absent\n"; continue; }
        ReadOnlyTensorView view;
        std::string err;
        if (!view.open(f, *t, 1, err)) { r += std::string(name) + ": " + err + "\n"; continue; }
        std::snprintf(b, sizeof b, "%s: %zu bytes, fmt %s, first 64 bytes:", name, view.size, t->fmt_str.c_str());
        r += b;
        for (size_t i = 0; i < std::min<size_t>(64, view.size); ++i) { std::snprintf(b, sizeof b, " %02x", view.data[i]); r += b; }
        r += "\n";
        if (std::strcmp(name, "sq.expert_profile_strp") == 0 && view.size >= 8 && std::memcmp(view.data, "STRP", 4) == 0) {   // the records decoded: which field the order should follow
            uint32_t cnt = 0;
            std::memcpy(&cnt, view.data + 4, 4);
            struct Rec { uint16_t il, eid; float p, pb; uint32_t bytes; };
            const size_t max_rec = std::min<size_t>(cnt, (view.size - 8) / 16);
            std::vector<Rec> rec;
            rec.reserve(max_rec);
            for (size_t i = 0; i < max_rec; ++i) {
                const uint8_t* q = view.data + 8 + i * 16;
                Rec x;
                std::memcpy(&x.il, q, 2); std::memcpy(&x.eid, q + 2, 2); std::memcpy(&x.p, q + 4, 4); std::memcpy(&x.pb, q + 8, 4); std::memcpy(&x.bytes, q + 12, 4);
                rec.push_back(x);
            }
            double ratio_sum = 0; int ok = 0;
            for (const Rec& x : rec) if (x.p > 0 && x.bytes) { ratio_sum += static_cast<double>(x.pb) * x.bytes / x.p; ++ok; }
            std::snprintf(b, sizeof b, "  strp: %zu records; first (il %u, eid %u, p_hit %g, per_byte %g, bytes %u); mean of per_byte * bytes / p_hit = %g over %d records\n", rec.size(), rec.empty() ? 0u : rec[0].il, rec.empty() ? 0u : rec[0].eid, rec.empty() ? 0.0 : rec[0].p, rec.empty() ? 0.0 : rec[0].pb, rec.empty() ? 0u : rec[0].bytes, ok ? ratio_sum / ok : 0.0, ok);
            r += b;
            double tot_p = 0, tot_b = 0;
            for (const Rec& x : rec) { tot_p += x.p; tot_b += x.bytes; }
            std::vector<uint32_t> by_p(rec.size()), by_pb(rec.size());
            std::iota(by_p.begin(), by_p.end(), 0u);
            std::iota(by_pb.begin(), by_pb.end(), 0u);
            std::stable_sort(by_p.begin(), by_p.end(), [&](uint32_t a, uint32_t c) { return rec[a].p > rec[c].p; });
            std::stable_sort(by_pb.begin(), by_pb.end(), [&](uint32_t a, uint32_t c) { return rec[a].pb > rec[c].pb; });
            for (double frac : {0.2, 0.3, 0.4, 0.5, 0.7, 0.9}) {   // the hit mass the card holds when it has this share of the expert bytes, by each order
                double bp = 0, mp = 0, bpb = 0, mpb = 0;
                const double cap = frac * tot_b;
                for (uint32_t i : by_p) { if (bp + rec[i].bytes > cap) break; bp += rec[i].bytes; mp += rec[i].p; }
                for (uint32_t i : by_pb) { if (bpb + rec[i].bytes > cap) break; bpb += rec[i].bytes; mpb += rec[i].p; }
                const double pct_p = tot_p > 0.0 ? 100.0 * mp / tot_p : 0.0;
                const double pct_pb = tot_p > 0.0 ? 100.0 * mpb / tot_p : 0.0;
                std::snprintf(b, sizeof b, "  strp: card holds %2.0f %% of the bytes: p_hit order captures %.2f %% of the hit mass, per_byte order %.2f %%\n", frac * 100, pct_p, pct_pb);
                r += b;
            }
        }
    }
    return r;
}

namespace {
// `sq.expert_profile_strp`: "STRP", u32 count, then count records of 16 bytes: u16 layer, u16 expert, f32 p_hit, f32 p_hit_per_byte (= p_hit / slab bytes, the sort key), u32 slab bytes.
bool order_from_strp(const Q4File& f, std::vector<uint32_t>& order) {
    const TensorInfo* t = f.man().find("sq.expert_profile_strp");
    if (!t) return false;
    ReadOnlyTensorView view;
    std::string err;
    if (!view.open(f, *t, 1, err) || view.size < 8 || std::memcmp(view.data, "STRP", 4) != 0) return false;
    uint32_t cnt = 0;
    std::memcpy(&cnt, view.data + 4, 4);
    const int L = f.cfg().n_layers, E = f.cfg().n_exp;
    if (L <= 0 || E <= 0) return false;
    const size_t n = static_cast<size_t>(L) * E;
    if (cnt != n || view.size != 8 + static_cast<size_t>(cnt) * 16) return false;
    struct Rec { float score; uint32_t bytes; uint32_t k; };
    std::vector<Rec> r(n);
    std::vector<uint8_t> seen(n, 0);
    const uint8_t* const base = view.data + 8;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* p = base + i * 16;
        uint16_t il = 0, eid = 0;
        float p_hit = 0.0f, sc = 0.0f;
        uint32_t bytes = 0;
        std::memcpy(&il, p, 2);
        std::memcpy(&eid, p + 2, 2);
        std::memcpy(&p_hit, p + 4, 4);
        std::memcpy(&sc, p + 8, 4);   // the hit rate per byte of the slab (p_hit / bytes), the owner's "STRP marginal hit per byte": a card of fixed size holds the most hits that way (the p_hit order, field 3, captures 0.4 to 0.9 points less of the hit mass at 20 to 30 percent of the bytes: --info)
        std::memcpy(&bytes, p + 12, 4);
        if (__builtin_expect(il >= L || eid >= E, 0)) return false;
        const uint32_t k = static_cast<uint32_t>(il) * E + eid;
        if (__builtin_expect(seen[k] || bytes != f.expert(il, eid).body_bytes, 0)) return false;   // a pair twice, or a record that is not about this file's slab
        seen[k] = 1;
        // Sanitize p_hit_per_byte so NaN/Inf never breaks strict weak ordering; fallback to p_hit / bytes if needed.
        if (!std::isfinite(sc) || (sc <= 0.0f && std::isfinite(p_hit) && p_hit > 0.0f && bytes > 0))
            sc = (std::isfinite(p_hit) && p_hit > 0.0f && bytes > 0) ? (p_hit / static_cast<float>(bytes)) : 0.0f;
        if (!std::isfinite(sc) || sc < 0.0f) sc = 0.0f;
        r[i] = {sc, bytes, k};
    }
    // Primary key: descending p_hit_per_byte; exact tie-breaker: smaller slab bytes first to maximize boundary packing.
    std::stable_sort(r.begin(), r.end(), [](const Rec& a, const Rec& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.bytes < b.bytes;
    });
    order.resize(n);
    for (size_t i = 0; i < n; ++i) order[i] = r[i].k;
    return true;
}

// `sq.rank_map` I16 [layers, experts] read as rank -> expert id per layer; ranks interleaved over the layers (all rank-0 experts first, ...).  Direction not verified.
bool order_from_rank_map(const Q4File& f, std::vector<uint32_t>& order) {
    const TensorInfo* t = f.man().find("sq.rank_map");
    const int L = f.cfg().n_layers, E = f.cfg().n_exp;
    if (!t || L <= 0 || E <= 0) return false;
    const size_t n = static_cast<size_t>(L) * E;
    ReadOnlyTensorView view;
    std::string err;
    if (!view.open(f, *t, 1, err) || view.size != n * 2) return false;
    order.resize(n);
    std::vector<uint8_t> seen(n, 0);
    size_t out_idx = 0;
    for (int r = 0; r < E; ++r)
        for (int il = 0; il < L; ++il) {
            uint16_t eid_u16 = 0;
            std::memcpy(&eid_u16, view.data + (static_cast<size_t>(il) * E + r) * 2, 2);
            const int eid = static_cast<int>(eid_u16);
            if (__builtin_expect(eid >= E, 0)) return false;
            const uint32_t k = static_cast<uint32_t>(il) * E + eid;
            if (__builtin_expect(seen[k], 0)) return false;
            seen[k] = 1;
            order[out_idx++] = k;
        }
    return true;
}
}  // namespace

bool expert_hot_order(const Q4File& f, std::vector<uint32_t>& order, std::string& how) {
    const int L = f.cfg().n_layers, E = f.cfg().n_exp;
    const size_t n = static_cast<size_t>(L) * E;
    if (order_from_strp(f, order)) { how = "STRP profile"; return true; }
    if (order_from_rank_map(f, order)) { how = "rank map (STRP profile unusable)"; return true; }
    order.resize(n);
    std::iota(order.begin(), order.end(), 0u);
    how = "expert id order (no usable profile)";
    return true;
}

}  // namespace strata::q4lite
