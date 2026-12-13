// Hardware-free tests for the gfx1101 mirror gate. Compile with
// -DSTRATA_HIP_NIBBLE_MIRROR=1 -Iengine/include.
#include "strata/core/swift_nibble_mirror.hpp"
#include <cstdio>
int main() {
    namespace m = strata::core::swift_nibble;
    namespace n = strata::core::nibble;
    using strata::kernels::cpu::NativeFmt;
    int failures = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)
    CHECK(m::parse_layer(nullptr) == -1);
    CHECK(m::parse_layer("0") == 0 && m::parse_layer("39") == 39);
    for (auto s : {"40", "-1", "", "01x", "3 ", "2147483648"}) CHECK(m::parse_layer(s) == -2);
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
    for (uint32_t w = 0; w < 65536; ++w) {
        uint32_t signs = 0, selectors = 0;
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned b = (w >> (4 * i)) & 15;
            signs |= (b >= 8 ? 255u : 0u) << (8 * i);
            selectors |= (b & 7u) << (8 * i);
        }
        CHECK(n::sign_mask(w) == signs && n::perm_control(w) == selectors);
    }
    uint8_t bytes = 0;
    int32_t ids[] = {255, 0}, dst[] = {1, 0};
    CHECK(!m::selected(3, true));
    m::publish(3, &bytes);
    CHECK(m::selected(3, true) && !m::selected(3, false) && !m::selected(2, true));
    CHECK(m::expert(ids, dst, 0) == 0 && m::expert(ids, dst, 1) == 255);
    ids[1] = -1; CHECK(m::expert(ids, dst, 0) == -1);
    ids[1] = 256; CHECK(m::expert(ids, dst, 0) == -1);
    m::publish(-1, nullptr);
    CHECK(!m::selected(3, true));
    std::printf("swift_nibble_mirror_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
