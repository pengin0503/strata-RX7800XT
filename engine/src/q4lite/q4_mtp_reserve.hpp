// src/q4lite/q4_mtp_reserve.hpp - the card memory a start with the MTP drafter must keep free of experts, computed from the settings actually chosen (chunk, context, --parallel slots), and the
// ladder the engine walks when the card cannot hold it: fewer slots, then a smaller chunk, then no drafter.  No GPU here (unit test: tests/q4lite/q4_mtp_reserve_test.cpp).
//
// The experts take the card down to --vram-reserve; everything the run allocates afterwards comes out of that reserve:
//   the drafter's weights (203 MiB) and experts (254 MiB), its scratch + KV (Q4Mtp::init), the verify-window graphs, the forward graphs and the engine's prefill workspace (gdn / int8 GEMM), the
//   driver's own pages.  The old fixed 1000 MiB was measured with chunk 256 and a short context on a 12 GB RTX 3060.  Measured since (engine 0.1.75.1, Linux, CUDA 12.8 / ROCm 10.2 HIP, int8 KV, the Control's argv):
//   - the drafter's scratch + KV is exact (the engine prints "MTP: ... scratch + KV N MiB"): 140 MiB at chunk 256 / context 8192, 309 at 256 / 131072, 472 at 1024 / 8192, 641 at 1024 / 131072,
//     849 at 256 / 524288, 1181 at 1024 / 524288 = 140 + 0.4323 MiB per chunk token above 256 + 0.001374 MiB per context token above 8192;
//   - the rest was found by lowering --vram-reserve until a start with a 1085 and a 16384 token request failed (the least reserve that ran, with the drafter's scratch + KV subtracted):
//     RTX 4090 Balanced, chunk 1024: 1350 - 641 = 709; chunk 768: 1175 - 531 = 644; chunk 512: 1050 - 420 = 630; RTX 4060 Ti 16 GB Ultra, chunk 512: 1150 - 420 = 730;
//     RTX 3060 12 GB Balanced, chunk 256: 1100 - 309 = 791  (that is the weights and experts 457 + graphs and workspace 170 - 335: more on the cards whose experts live in RAM).
// So: reserve = scratch + KV + 457 + graphs (350 + 0.07 MiB per chunk token above 256) + slots + a safety margin.
// Opt-in STRATA_MTP_VRAM_TIGHT=1 (default OFF, single 16 GiB RX 7800 XT): Q4Mtp::init aliases phase-disjoint scratch buffers (Pre-FC / HC-read / Attention / MoE-shared / MoE-routed),
// saving ~55 MiB at chunk 256 and ~220 MiB at chunk 1024 with a tighter 96 MiB safety margin (floor 896 MiB) while preserving bit-exactness.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::q4lite {

constexpr double kMtpWeightsMib = 203.0 + 254.0;   // the drafter's weights and its experts (printed by "MTP: weights 203 MiB, experts 254 MiB")
constexpr double kMtpGraphsMib = 350.0;            // verify-window graphs, forward graphs, prefill workspace at chunk 256 (worst measured card: 335)
constexpr double kMtpGraphsPerTokenMib = 0.07;     // the same, per chunk token above 256 (measured slope 0.5 MiB per token in all, 0.4323 of it the drafter's scratch)
constexpr double kMtpSlotMib = 300.0;            // per --parallel slot beyond the first, kept free after the experts (RTX 5090 Ultra, chunk 1024: --parallel 3 needs 1450 - 1600 MiB, --parallel 1 runs with 1000: 225 - 300 per slot)
constexpr double kMtpMarginMib = 143.0;            // safety margin: the tightest measured card (RTX 3060 / 16 GB RX 7800 XT) keeps ~100 MiB headroom

// Opt-in STRATA_MTP_VRAM_TIGHT=1 constants for single 16 GiB RX 7800 XT (gfx1101) phase-disjoint scratch arena union.
constexpr double kMtpTightArenaBaseMib = 85.0;          // phase-aliased scratch + KV at chunk 256 / ctx 8192 (~55 MiB below default 140 MiB)
constexpr double kMtpTightArenaPerChunkMib = 0.2173;    // phase-aliased scratch slope per chunk token above 256 (~0.215 MiB/tok saved vs 0.4323)
constexpr double kMtpTightArenaFloorMib = 32.0;         // minimum tight arena floor for tiny chunks / contexts
constexpr double kMtpTightMarginMib = 96.0;             // tightened safety margin on 16 GiB RX 7800 XT
constexpr double kMtpTightMinReserveMib = 896.0;        // minimum reserve floor when STRATA_MTP_VRAM_TIGHT=1

// Dynamic opt-in check for STRATA_MTP_VRAM_TIGHT (default OFF; never static-cached).
inline bool q4_mtp_vram_tight_enabled() noexcept {
    const char* v = std::getenv("STRATA_MTP_VRAM_TIGHT");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// MiB of the drafter's scratch + KV (Q4Mtp::init) for a prefill chunk of `chunk` tokens and a context of `ctx` tokens.
inline constexpr double q4_mtp_arena_mib(int chunk, long long ctx) noexcept {
    const double c = static_cast<double>(chunk > 16 ? chunk : 16);
    const double x = static_cast<double>(ctx > 4 ? ctx : 4);
    return 140.0 + 0.4323 * (c - 256.0) + 0.001374 * (x - 8192.0);
}

// MiB of the drafter's phase-aliased scratch + KV when STRATA_MTP_VRAM_TIGHT=1 is active.
inline constexpr double q4_mtp_arena_mib_tight(int chunk, long long ctx) noexcept {
    const double c = static_cast<double>(chunk > 16 ? chunk : 16);
    const double x = static_cast<double>(ctx > 4 ? ctx : 4);
    const double raw = kMtpTightArenaBaseMib + kMtpTightArenaPerChunkMib * (c - 256.0) + 0.001374 * (x - 8192.0);
    return raw > kMtpTightArenaFloorMib ? raw : kMtpTightArenaFloorMib;
}

// Pure-math VRAM reserve (MiB) parameterized by `vram_tight` (false = legacy default >= 1000 MiB, true = STRATA_MTP_VRAM_TIGHT >= 896 MiB).
inline uint64_t q4_mtp_reserve_mib_for(int chunk, long long ctx, int slots, bool vram_tight) noexcept {
    const double extra_chunk = (chunk > 256 ? static_cast<double>(chunk - 256) : 0.0) * kMtpGraphsPerTokenMib;
    const double arena = vram_tight ? q4_mtp_arena_mib_tight(chunk, ctx) : q4_mtp_arena_mib(chunk, ctx);
    const double margin = vram_tight ? kMtpTightMarginMib : kMtpMarginMib;
    const double floor_mib = vram_tight ? kMtpTightMinReserveMib : 1000.0;
    const double r = std::ceil(arena + kMtpWeightsMib + kMtpGraphsMib + extra_chunk + kMtpSlotMib * std::max(0, slots - 1) + margin);
    return static_cast<uint64_t>(std::max(floor_mib, r));
}

// The VRAM reserve (MiB) a start with the MTP drafter needs: never below 1000 MiB (or 896 MiB when STRATA_MTP_VRAM_TIGHT=1).
inline uint64_t q4_mtp_reserve_mib(int chunk, long long ctx, int slots = 1) noexcept {
    return q4_mtp_reserve_mib_for(chunk, ctx, slots, q4_mtp_vram_tight_enabled());
}

// Pure-math resident VRAM footprint (MiB) besides the experts, parameterized by `vram_tight`.
inline uint64_t q4_mtp_resident_mib_for(int chunk, long long ctx, int slots, bool vram_tight) noexcept {
    return static_cast<uint64_t>(3300.0 + 0.72 * chunk + 350.0 * std::max(0, slots - 1)) + q4_mtp_reserve_mib_for(chunk, ctx, slots, vram_tight);
}

// What must stay on the card besides the experts: the dense trunk and the engine's own buffers (measured on a 4090: 3273 MiB + 0.72 MiB per chunk token, about 350 MiB per extra slot) plus the reserve.
inline uint64_t q4_mtp_resident_mib(int chunk, long long ctx, int slots) noexcept {
    return q4_mtp_resident_mib_for(chunk, ctx, slots, q4_mtp_vram_tight_enabled());
}

struct Q4MtpPlan {
    int chunk = 256;
    int slots = 1;
    uint64_t reserve_mib = 1000;
    bool drop_mtp = false;
    std::vector<std::string> notes;   // one line for each step the ladder took
};

// free_mib: the card's free memory before the engine allocates anything; model_mib: the size of the model file; chunk_explicit: --chunk / --max-tokens was given (it wins, until the last step);
// user_reserve_mib: the --vram-reserve in effect (a larger value wins).
// slots_small_chunk: the tier decodes slower with the drafter, --parallel slots and a chunk above 256 (measured on the Ultra tier, RTX 5090, 100 % of the experts on the card, --parallel 3: decode 193 tok/s
// at chunk 512 and 1024, 231 at chunk 256 and with one slot at any chunk; Compact and Balanced do not show it).
inline Q4MtpPlan q4_mtp_plan(uint64_t free_mib, uint64_t model_mib, int chunk, bool chunk_explicit, long long ctx, int slots, uint64_t user_reserve_mib, bool slots_small_chunk = false) {
    const bool vram_tight = q4_mtp_vram_tight_enabled();
    Q4MtpPlan p;
    p.chunk = chunk;
    p.slots = std::max(1, slots);
    p.notes.reserve(4);
    auto line = [&](std::string s) { p.notes.push_back(std::move(s)); };
    if (!chunk_explicit && slots_small_chunk && p.slots > 1 && p.chunk > 256) {
        line("prefill chunk " + std::to_string(p.chunk) + " -> 256 (--parallel " + std::to_string(p.slots) + " with the drafter decodes slower on this tier with a bigger chunk)");
        p.chunk = 256;
    }
    // with the drafter a bigger chunk costs experts on the card (its scratch, its graphs and the engine's buffers all grow with it): when the model does not fit the card with 1.5 GiB to spare, part of
    // the experts live in RAM anyway and every expert kept on the card is worth more than the faster prompt (RTX 4090 Ultra / RX 7800 XT 16 GB: chunk 256 keeps more hot experts in VRAM)
    if (!chunk_explicit && p.chunk > 256 && free_mib > 0 && free_mib < model_mib + 1500) {
        line("prefill chunk " + std::to_string(p.chunk) + " -> 256 (the model does not fit the card's " + std::to_string(free_mib) + " MiB free memory: a bigger chunk would cost experts on the card)");
        p.chunk = 256;
    }
    auto fits = [&](int c, int s) noexcept { return free_mib == 0 || q4_mtp_resident_mib_for(c, ctx, s, vram_tight) <= free_mib; };
    if (!fits(p.chunk, p.slots)) {   // 1. fewer slots
        int s = p.slots;
        while (s > 1 && !fits(p.chunk, s)) --s;
        if (s < p.slots) { line("parallel " + std::to_string(p.slots) + " -> " + std::to_string(s) + " (the card's " + std::to_string(free_mib) + " MiB free memory cannot hold more slots with the drafter)"); p.slots = s; }
    }
    if (!fits(p.chunk, p.slots) && !chunk_explicit) {   // 2. a smaller chunk
        int c = p.chunk;
        while (c > 256 && !fits(c, p.slots)) c /= 2;
        if (c < p.chunk) { line("prefill chunk " + std::to_string(p.chunk) + " -> " + std::to_string(c) + " (the card's " + std::to_string(free_mib) + " MiB free memory is short for the drafter)"); p.chunk = c; }
    }
    if (!fits(p.chunk, p.slots)) {   // 3. no drafter
        line("MTP drafter off (the card's " + std::to_string(free_mib) + " MiB free memory cannot hold it beside the trunk at chunk " + std::to_string(p.chunk) + ")");
        p.drop_mtp = true;
        return p;
    }
    p.reserve_mib = std::max<uint64_t>(user_reserve_mib, q4_mtp_reserve_mib_for(p.chunk, ctx, p.slots, vram_tight));
    if (p.reserve_mib > user_reserve_mib)
        line("VRAM reserve " + std::to_string(user_reserve_mib) + " -> " + std::to_string(p.reserve_mib) + " MiB for the MTP drafter" + (vram_tight ? " [tight]" : "") + " (prefill chunk " + std::to_string(p.chunk) + ", context " + std::to_string(ctx) + ", " +
             std::to_string(p.slots) + " slot" + (p.slots > 1 ? "s" : "") + ")");
    return p;
}

}  // namespace strata::q4lite
