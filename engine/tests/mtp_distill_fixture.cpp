// Cross-language fixture for terminal/tools/test_mtp_distill.py. Uses the production writer and loader.
#include "strata/core/mtp_distill.hpp"

using namespace strata::core::mtp_distill;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "failed at %d: %s\n", __LINE__, #cond); return 1; } } while(0)

int main(int argc, char** argv) {
    CHECK(argc == 3);
    std::string err;
    const std::vector<int32_t> ids{6, 2, 4};
    std::vector<uint8_t> base(3 * 2 * 18, 0x88);
    for (int block = 0; block < 6; ++block) {
        base[block * 18] = 0;
        base[block * 18 + 1] = 0x30; // scale +0.125
        base[block * 18 + 2] = uint8_t(0x87 + block / 2);
    }
    const auto hdr = header(64, 7, ids, base);
    CHECK(crc("123456789", 9) == 0xcbf43926u);
    const bool validation = !std::strcmp(argv[1], "validation");
    if (validation || !std::strcmp(argv[1], "write")) {
        Capture c;
        CHECK(c.open(argv[2], hdr, ids, base, err));
        for (int i = 0; i < 64; ++i) {
            c.anchor = i % 7;
            c.position = 100 + i;
            const int a = validation ? i % 13 - 6 : i % 9 - 4;
            const int b = validation ? (i * 5) % 17 - 8 : (i * 3) % 11 - 5;
            const int x[] = {a, b};
            for (int k = 0; k < 2; ++k) {
                c.xq[k * 36 + 1] = 0x3c; // Q8_1 d=1
                c.xq[k * 36 + 4] = uint8_t(x[k]);
                c.xq[k * 36 + 5] = uint8_t(-x[k]); // sum is zero
            }
            std::fill(c.target.begin(), c.target.end(), 77.f); // non-subset must be ignored
            c.target[6] = -0.125f * (1.25f * a + 0.7f * b);
            c.target[2] = 0;
            c.target[4] = 0.125f * (0.8f * a + 1.35f * b);
            if (!i) {
                CHECK(!c.commit(101, c.anchor, err));
                CHECK(!c.commit(100, c.anchor + 1, err));
            }
            CHECK(c.commit(100 + i, i % 7, err));
            CHECK(!c.pending());
        }
        CHECK(c.written == 64);
    } else {
        auto before = base;
        const bool ok = load(argv[2], hdr, base, err);
        if (!std::strcmp(argv[1], "reject")) CHECK(!ok && before == base);
        else {
            CHECK(ok && before != base);
            for (size_t off = 0; off < base.size(); off += 18)
                CHECK(!std::memcmp(base.data() + off + 2, before.data() + off + 2, 16));
        }
    }
}
