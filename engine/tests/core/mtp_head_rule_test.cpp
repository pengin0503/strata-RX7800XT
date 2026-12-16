// mtp_draft_head_row_cap (include/strata/core/mtp_head_rule.hpp): the draft head subset's row bytes (#5841).  No GPU.
#include <cstdio>

#include "strata/core/mtp_head_rule.hpp"

using strata::core::mtp_draft_head_row_cap;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    using namespace strata::core;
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
