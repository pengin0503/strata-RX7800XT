// mtp_draft_head_row_cap (include/strata/core/mtp_head_rule.hpp): the draft head subset's row bytes (#5841).  No GPU.
#include <cstdio>
#include <array>
#include "strata/core/bf16_head_upload.hpp"
#include "strata/core/mtp_graph_retry.hpp"

#include "strata/core/mtp_head_rule.hpp"

using strata::core::mtp_draft_head_row_cap;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    using namespace strata::core;
    {
        std::array<int,3> a{1,2,0}, b{0,3,0};
        int sync=0, drops=0, attempts=0;
        auto retire = [&](int sync_error,int bad) { return reclaim_prefill_graphs(1,0,a[0],a,b,
            [&]{++sync; return sync_error;},[&](int g){++drops;return g==bad ? 9 : 0;},[&]{++attempts;return 0;}); };
        CHECK(retire(7,0)==7 && sync==1 && drops==0 && attempts==0 && a[1]==2);
        CHECK(retire(0,3)==9 && drops==2 && attempts==0 && a[1]==0 && b[1]==3);
        CHECK(retire(0,0)==0 && drops==3 && attempts==1 && b[1]==0 && a[0]==1);
        CHECK(retire(0,0)==1 && sync==3 && attempts==1); // current slot alone never triggers another retry
    }
    // A split head's second device sees block-relative slices, not a second copy of the first half.
    std::array<uint16_t,96> src{}; std::array<uint8_t,34> tmp{}; std::array<uint8_t,68> dst{};
    src[32] = 0x42fe; src[33] = 0xc2fc; src[64] = 0x437e; src[65] = 0xc37c;
    auto sink = [&](size_t offset, const uint8_t* data, size_t n) { std::memcpy(dst.data()+offset,data,n); return true; };
    CHECK(bf16_head::encode(src.data()+32, 2, tmp.data(), tmp.size(), sink));
    CHECK(dst[0]==0 && dst[1]==0x3c && dst[2]==127 && dst[3]==130);
    CHECK(dst[34]==0 && dst[35]==0x40 && dst[36]==127 && dst[37]==130);
    size_t writes=0;
    src[64]=0x7fc1;
    CHECK(!bf16_head::encode(src.data()+32, 2, tmp.data(), tmp.size(), [&](auto,auto,auto){++writes;return true;}));
    CHECK(writes==1);
    CHECK(!bf16_head::encode(src.data(), 1, tmp.data(), 33, sink));
    CHECK(!bf16_head::encode(src.data(), 1, tmp.data(), 34, [](auto,auto,auto){return false;}));
    src[0]=0x7f7f;
    CHECK(!bf16_head::encode(src.data(), 1, tmp.data(), 34, sink));
    constexpr int64_t vocab = 248320, sub = 95324;
    CHECK(mtp_vocab_span(0, vocab) == MtpVocabSpan::unavailable);
    CHECK(mtp_vocab_span(sub * 4 - 1, vocab) == MtpVocabSpan::unavailable);
    CHECK(mtp_vocab_span(sub * 4, vocab) == MtpVocabSpan::valid);
    CHECK(mtp_vocab_span(vocab * 4, vocab) == MtpVocabSpan::valid);
    CHECK(mtp_vocab_span(vocab * 4 + 4, vocab) == MtpVocabSpan::too_large);
    CHECK(mtp_vocab_span(UINT64_MAX - 3, vocab) == MtpVocabSpan::too_large);
    CHECK(mtp_vocab_span(4, INT64_MAX) == MtpVocabSpan::too_large);
    CHECK(mtp_logits_bytes(3, vocab, sub, true) == 1143888);
    CHECK(mtp_logits_bytes(3, vocab, sub, false) == 2979840);
    CHECK(mtp_logits_bytes(3, vocab, 0, true) == 2979840);
    CHECK(mtp_logits_bytes(0, vocab, sub, false) == 0 && mtp_logits_bytes(4, vocab, vocab + 1, true) == 0);
    CHECK(mtp_logits_bytes(16, INT64_MAX, 0, false) == 0);
    const std::vector<int32_t> ids{4, 2, 4, 0, 3};
    CHECK(mtp_host_token(ids, 0) == 4 && mtp_host_token(ids, 4) == 3);
    CHECK(mtp_host_token({}, 0) == -1 && mtp_host_token(ids, -1) == -1 && mtp_host_token(ids, 5) == -1);
    CHECK(mtp_inverse_vocab(ids, 6) == std::vector<int32_t>({3, -1, 1, 4, 0, -1}));
    CHECK(mtp_inverse_vocab({4, -1, 2}, 4).empty() && mtp_inverse_vocab({0, -1}, 4).empty());
    const int64_t n = 2560;
    const int64_t iq4_xs = n / 256 * 136;   // 1360
    const int64_t q4_0 = n / 32 * 18;       // 1440
    const int64_t q6_k = n / 256 * 210;     // 2100
    const int64_t q8_0 = n / 32 * 34;       // 2720
    CHECK(iq4_xs == 1360 && q4_0 == 1440);
    // #5841: an IQ4_XS head rewritten as Q4_0 needs the Q4_0 row: 106,299 rows x 80 bytes = 8.1 MiB more than the head's own
    CHECK(mtp_draft_head_row_cap(iq4_xs, n, true) == q4_0);
    CHECK(106299 * (mtp_draft_head_row_cap(iq4_xs, n, true) - iq4_xs) == 106299 * 80);
    // --mtp-q4 off: the head's own row, as before
    CHECK(mtp_draft_head_row_cap(iq4_xs, n, false) == iq4_xs);
    // formats at least as wide as Q4_0: unchanged
    CHECK(mtp_draft_head_row_cap(q6_k, n, true) == q6_k);
    CHECK(mtp_draft_head_row_cap(q8_0, n, true) == q8_0);
    CHECK(mtp_draft_head_row_cap(q4_0, n, true) == q4_0);
    // an n_embd that is no multiple of 32 has no Q4_0 row: the head's own
    CHECK(mtp_draft_head_row_cap(iq4_xs, 2564, true) == iq4_xs);
    if (failed) { std::fprintf(stderr, "mtp_head_rule_test: %d failed\n", failed); return 1; }
    std::printf("mtp_head_rule_test: ok\n");
    return 0;
}
