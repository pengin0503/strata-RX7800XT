// Hardware-free tests for the gfx1101 mirror gate. Compile with
// -DSTRATA_HIP_NIBBLE_MIRROR=1 -Iengine/include.
#include "strata/core/swift_nibble_mirror.hpp"
#include <cstdio>
#include <vector>

int main() {
    namespace m = strata::core::swift_nibble;
    namespace n = strata::core::nibble;
    using strata::kernels::cpu::NativeFmt;
    int failures = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)
    CHECK(m::parse_layer(nullptr) == -1);
    CHECK(m::parse_layer("0") == 0 && m::parse_layer("39") == 39);
    for (auto s : {"40", "-1", "", "01x", "3 ", "2147483648"}) CHECK(m::parse_layer(s) == -2);

    // Positive int parser checks
    CHECK(m::parse_positive_int(nullptr, 256) == 0);
    CHECK(m::parse_positive_int("", 256) == 0);
    CHECK(m::parse_positive_int("1", 256) == 1 && m::parse_positive_int("256", 256) == 256);
    for (auto s : {"0", "-1", "257", "12x", " 4"}) CHECK(m::parse_positive_int(s, 256) == -1);

    // ID list / range parser checks
    std::vector<int> parsed;
    CHECK(m::parse_id_list("0,2-4,2,39", 40, parsed));
    CHECK(parsed == (std::vector<int>{0, 2, 3, 4, 39}));
    CHECK(m::parse_id_list("5-5", 40, parsed) && parsed == (std::vector<int>{5}));
    for (auto s : {"", ",", "0,", ",1", "1,,2", "5-3", "0-40", "-1", "1-2-3", "a"}) {
        CHECK(!m::parse_id_list(s, 40, parsed));
    }

    NativeFmt f{};
    f.gu_type = 18; f.n_embd = 2048; f.n_ff = 512; f.gu_row = 784; f.up_off = 401408; f.down_off = 802816;
    for (int d : {20, 42}) {
        f.d_type = d;
        f.bytes = f.down_off + (d == 20 ? 589824 : 294912);
        const auto v = m::plan(f);
        CHECK(v.on && v.down_off == 1130496 && v.slot_bytes - f.bytes == 327680);
        CHECK(m::kMirrorBytes == 276u * 1024 * 1024);
        CHECK(m::has_room(992u << 20, 700, v));
        CHECK(!m::has_room((992u << 20) - 1, 700, v));
        CHECK(!m::has_room(512u << 20, 1024, v));
        // Budget-capped subset mirror fits in tight 15360 MiB display-active headroom (e.g. 96 MiB budget + 700 MiB reserve)
        CHECK(m::has_room_for(812u << 20, 700, 96u << 20, v));
        CHECK(!m::has_room_for((812u << 20) - 1, 700, 96u << 20, v));
        CHECK(!m::has_room_for(812u << 20, 700, 0, v));
        NativeFmt g = f; g.gu_type = 21; CHECK(!m::plan(g).on);
        g = f; g.n_embd = 2560; CHECK(!m::plan(g).on);
        g = f; g.n_ff = 640; CHECK(!m::plan(g).on);
        g = f; g.had_d = true; CHECK(!m::plan(g).on);
        g = f; g.down_off += 256; CHECK(!m::plan(g).on);
        g = f; g.tail_off = 1; CHECK(!m::plan(g).on);
    }
    for (int gt : {18, 21, 22}) {
        NativeFmt g = f;
        g.gu_type = gt; g.gu_row = n::raw_gu_row(gt);
        g.up_off = 512 * g.gu_row; g.down_off = 2 * g.up_off;
        g.bytes = g.down_off + 294912;
        CHECK(m::plan(g).on && m::plan(g).down_off == n::kGuBytes);
    }

    // Budget planner checks
    {
        // Legacy single-layer full 256-expert mode
        const auto bp_full = m::plan_budget(3, nullptr, nullptr, nullptr, nullptr);
        CHECK(bp_full.ok && !bp_full.subset_mode && bp_full.layers == (std::vector<int>{3}));
        CHECK(bp_full.experts_per_layer.size() == 256);
        CHECK(bp_full.total_bytes == m::kMirrorHeaderBytes + m::kMirrorBytes);

        // Single-layer strict 96 MiB budget cap (fits ~89 experts at 1.078 MiB/expert)
        const auto bp_96 = m::plan_budget(3, nullptr, "96", nullptr, nullptr);
        CHECK(bp_96.ok && bp_96.subset_mode && bp_96.layers == (std::vector<int>{3}));
        CHECK(bp_96.experts_per_layer.size() == 89);
        CHECK(bp_96.total_bytes <= (96u << 20));

        // Multi-layer strict 128 MiB budget cap across 4 layers (0-3)
        const auto bp_multi = m::plan_budget(0, "0-3", "128", nullptr, nullptr);
        CHECK(bp_multi.ok && bp_multi.subset_mode && bp_multi.layers == (std::vector<int>{0, 1, 2, 3}));
        CHECK(bp_multi.experts_per_layer.size() == 29);
        CHECK(bp_multi.total_bytes <= (128u << 20));

        // Explicit hot-expert subset + max_experts cap
        const auto bp_hot = m::plan_budget(5, "5,10", "128", "200,10-15,3", "4");
        CHECK(bp_hot.ok && bp_hot.subset_mode && bp_hot.layers == (std::vector<int>{5, 10}));
        CHECK(bp_hot.experts_per_layer == (std::vector<int>{200, 10, 11, 12}));
        CHECK(bp_hot.total_bytes == 2u * m::mirror_alloc_bytes(4));

        // Refusal when budget cannot fit even 1 expert per layer or malformed inputs
        CHECK(!m::plan_budget(0, "0-3", "2", nullptr, nullptr).ok);
        CHECK(!m::plan_budget(0, "bad", "96", nullptr, nullptr).ok);
        CHECK(!m::plan_budget(0, nullptr, "0", nullptr, nullptr).ok);
        CHECK(!m::plan_budget(0, nullptr, "96", "300", nullptr).ok);
        CHECK(!m::plan_budget(0, nullptr, "96", nullptr, "999").ok);
        // Parser supports display and headless budgets. Actual free VRAM
        // and the runtime reserve are checked before allocation.
        CHECK(m::plan_budget(0, nullptr, "15360", nullptr, nullptr).ok);
        CHECK(m::plan_budget(0, nullptr, "15872", nullptr, nullptr).ok);
        CHECK(!m::plan_budget(0, nullptr, "15873", nullptr, nullptr).ok);
    }

    // MirrorHeader & resolve_slot checks (including 256-byte slot alignment and magic guard)
    {
        std::vector<int> hot = {7, 42, 255};
        m::MirrorHeader hdr{};
        m::init_header(hdr, hot);
        const uint8_t* base = reinterpret_cast<const uint8_t*>(&hdr);
        bool bad_magic = false;
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base);
        const uint8_t* s0 = m::resolve_slot(base, 7, bad_magic);
        CHECK(!bad_magic && reinterpret_cast<uintptr_t>(s0) - base_addr == m::kMirrorHeaderBytes);
        CHECK(((reinterpret_cast<uintptr_t>(s0) - base_addr) % n::kSlotAlign) == 0);
        const uint8_t* s1 = m::resolve_slot(base, 42, bad_magic);
        CHECK(!bad_magic && reinterpret_cast<uintptr_t>(s1) - base_addr == m::kMirrorHeaderBytes + n::kGuBytes);
        const uint8_t* s2 = m::resolve_slot(base, 255, bad_magic);
        CHECK(!bad_magic && reinterpret_cast<uintptr_t>(s2) - base_addr == m::kMirrorHeaderBytes + 2u * n::kGuBytes);
        CHECK(m::resolve_slot(base, 0, bad_magic) == nullptr && !bad_magic);
        CHECK(m::resolve_slot(base, 256, bad_magic) == nullptr && !bad_magic);
        CHECK(m::resolve_slot(base, -1, bad_magic) == nullptr && !bad_magic);
        // Misaligned mirror pointer must be rejected via invalid_magic (prevents UBSan/device alignment fault)
        CHECK(m::resolve_slot(base + 1, 7, bad_magic) == nullptr && bad_magic);
        hdr.magic ^= 1u;
        CHECK(m::resolve_slot(base, 7, bad_magic) == nullptr && bad_magic);
    }

    // Exhaustive SWAR negation bit-exactness check (matches iq3_swar_neg in iq_kernels_split.cuh)
    {
        auto swar_neg = [](uint32_t g, uint32_t nib) -> uint32_t {
            const uint32_t b = ((nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
            const uint32_t m = (b << 8) - b;
            return (g ^ m) + b;
        };
        const uint8_t mags[] = {1, 3, 4, 12, 15, 20, 52, 62};
        for (uint32_t nib = 0; nib < 16u; ++nib) {
            for (uint8_t b0 : mags) {
                for (uint8_t b1 : mags) {
                    const uint32_t g = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
                                       (static_cast<uint32_t>(b0) << 16) | (static_cast<uint32_t>(b1) << 24);
                    const uint32_t got = swar_neg(g, nib);
                    uint32_t exp = 0;
                    for (unsigned i = 0; i < 4; ++i) {
                        const uint8_t byte = static_cast<uint8_t>((g >> (8 * i)) & 0xFFu);
                        const uint8_t neg = ((nib >> i) & 1u) ? static_cast<uint8_t>(-static_cast<int>(byte)) : byte;
                        exp |= static_cast<uint32_t>(neg) << (8 * i);
                    }
                    CHECK(got == exp);
                }
            }
        }
    }

    for (uint32_t w = 0; w < 65536; ++w) {
        uint32_t signs = 0, selectors = 0;
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned b = (w >> (4 * i)) & 15;
            signs |= (b >= 8 ? 255u : 0u) << (8 * i);
            selectors |= (b & 7u) << (8 * i);
        }
        CHECK(n::sign_mask(w) == signs && n::perm_control(w) == selectors);
    }
    uint8_t bytes = 0, bytes2 = 0;
    int32_t ids[] = {255, 0}, dst[] = {1, 0};
    CHECK(!m::selected(3, true));
    m::publish(3, &bytes);
    CHECK(m::selected(3, true) && !m::selected(3, false) && !m::selected(2, true));
    CHECK(m::active.codes == &bytes);
    CHECK(m::expert(ids, dst, 0) == 0 && m::expert(ids, dst, 1) == 255);
    CHECK(m::expert(nullptr, dst, 0) == -1 && m::expert(ids, nullptr, 0) == -1 && m::expert(ids, dst, -1) == -1);
    dst[0] = -1; CHECK(m::expert(ids, dst, 0) == -1);
    dst[0] = 1;
    ids[1] = -1; CHECK(m::expert(ids, dst, 0) == -1);
    ids[1] = 256; CHECK(m::expert(ids, dst, 0) == -1);
    m::publish(-1, nullptr);
    CHECK(!m::selected(3, true));

    // Multi-layer publish_layer / selected switching active.codes per layer
    m::clear_all();
    m::publish_layer(2, &bytes);
    m::publish_layer(9, &bytes2);
    CHECK(m::selected(2, true) && m::active.codes == &bytes);
    CHECK(m::selected(9, true) && m::active.codes == &bytes2);
    CHECK(!m::selected(5, true) && !m::selected(2, false));
    m::clear_all();
    CHECK(!m::selected(2, true) && !m::selected(9, true));

    // init_header must clamp oversized expert lists to kExperts without writing past slot_of capacity.
    {
        std::vector<int> oversize(static_cast<size_t>(m::kExperts) + 16, 0);
        for (size_t i = 0; i < oversize.size(); ++i) oversize[i] = static_cast<int>(i % m::kExperts);
        m::MirrorHeader oh{};
        m::init_header(oh, oversize);
        CHECK(oh.capacity == static_cast<uint32_t>(m::kExperts));
        CHECK(oh.slot_of[0] == 0 && oh.slot_of[m::kExperts - 1] == m::kExperts - 1);
    }

    std::printf("swift_nibble_mirror_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
