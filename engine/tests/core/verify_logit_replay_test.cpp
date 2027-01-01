#include "strata/core/verify_logit_replay.hpp"
#include "strata/core/head_row_transfer.hpp"
#include "../../src/core/verify_logprob_rows.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace {
using namespace strata::core;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

uint32_t row_seed(int row, int col) {
    return 0xFF800001u ^ (uint32_t(row) * 0xD617D11u + uint32_t(col) * 19);
}

void lazy_chunks() {
    for (int T = 1; T <= 32; ++T) for (int first = 0; first < T; ++first)
        for (int count = 1; count <= T - first; ++count)
            for (bool selective : {false, true}) {
                VerifyLogitReplay replay;
                constexpr int vocab = 53;
                std::vector<uint32_t> logits(T * vocab, 0);
                std::vector<std::pair<int, int>> launched;
                auto enqueue = [&](int base, int rows) {
                    check(base % 8 == 0 && rows == std::min(T - base, 8),
                          "partial readback must not change original launch rows or boundaries");
                    for (int t = base; t < base + rows; ++t)
                        for (int id = 0; id < vocab; ++id) logits[t * vocab + id] = row_seed(t, id);
                    launched.emplace_back(base, rows);
                    return true;
                };
                const auto got = replay.ensure_chunks(T, first, count, 8, selective, enqueue);
                check(got.ok && !replay.poisoned(), "lazy readback succeeds");
                for (int t = 0; t < T; ++t) {
                    const bool present = !selective || (t / 8 >= first / 8 && t / 8 <= (first + count - 1) / 8);
                    for (int id = 0; id < vocab; ++id)
                        check(logits[t * vocab + id] == (present ? row_seed(t, id) : 0u), "requested and untouched row bits");
                }
                const int chunks = (T + 7) / 8;
                const int born = selective ? (first + count - 1) / 8 - first / 8 + 1 : chunks;
                check(got.submitted == born && got.complete == (born == chunks), "actual work and complete bit");
                check(replay.ensure_chunks(T, first, count, 8, selective, enqueue).submitted == 0, "reuse prior materialization");
                check(replay.ensure_chunks(T, 0, T, 8, selective, enqueue).complete &&
                      int(launched.size()) == chunks, "later full consumer adds only missing full chunks");
                for (int t = 0; t < T; ++t)
                    for (int id = 0; id < vocab; ++id)
                        check(logits[t * vocab + id] == row_seed(t, id), "eventual output matches stock");
                replay.reset();
                check(replay.ensure_chunks(T, first, count, 8, selective, enqueue).submitted == born,
                      "same graph handle on next replay does not carry materialized rows");
            }
    VerifyLogitReplay replay;
    int calls = 0;
    check(!replay.ensure_chunks(16, 0, 16, 8, true, [&](int, int) { return ++calls == 1; }).ok,
          "rejected second enqueue stops publication");
    check(calls == 2 && replay.poisoned(), "partially enqueued replay is poisoned");
    check(!replay.ensure_chunks(16, 0, 1, 8, true, [&](int, int) { ++calls; return true; }).ok && calls == 2,
          "same replay may not expose earlier rows after a partial failure");
    replay.reset();
    check(replay.ensure_chunks(16, 0, 1, 8, true, [&](int, int) { ++calls; return true; }).ok &&
          calls == 3, "new replay can materialize again");
}

void diagnostics_unchanged() {
    using namespace strata::core::detail;
    for(int t=1;t<=10;++t) for(int mask=0;mask<(1<<t);++mask) {
        std::vector<int32_t> ids(t,-1);
        for(int i=0;i<t;++i) ids[i]=(mask>>i)&1 ? i%5 : (i&1 ? 5 : -1);
        const auto r=scored_window(ids.data(),t,5);
        check(r.first<=r.end && r.end<=t, "diagnostic span within bounds");
        for(int i=0;i<t;++i) if(ids[i]>=0 && ids[i]<5)
            check(i>=r.first && i<r.end, "no scored target discarded");
        check(r.first==r.end || (ids[r.first]>=0 && ids[r.first]<5 && ids[r.end-1]>=0 && ids[r.end-1]<5), "span minimal");
    }
    uint32_t state = 0x1a3927f2;
    std::vector<int32_t> top, oracle;
    for (int shape : {1, 2, 3, 4, 8, 33, 223, 256, 263, 8192}) {
        std::vector<float> row(shape);
        for (int mode = 0; mode < 8; ++mode) {
            for (int i = 0; i < shape; ++i) {
                state = state * 1664525u + 1013904223u;
                switch (mode) {
                case 0: row[i] = float(i); break;
                case 1: row[i] = float(-i); break;
                case 2: row[i] = i % 2 ? 0.0f : -0.0f; break;
                case 3: row[i] = float(int(state % 7) - 3); break;
                case 4: row[i] = float(int(state % 1000) - 500) / 7.0f; break;
                case 5: row[i] = -std::numeric_limits<float>::infinity(); break;
                case 6: row[i] = -900.0f + float(i % 9); break;
                default: row[i] = -10.0f + float(i % 9) / 9.0f; break;
                }
            }
            if (mode == 5 || mode == 6) row[shape / 2] = 2.0f;
            const float pivot = *std::max_element(row.begin(), row.end());
            for (int omit : {-7, -1, 0, shape / 2, shape - 1, shape}) {
                // Wave s11p33 / 2a76d38: logprob_ordered_sums uses Neumaier compensated FP64
                // summation; the oracle must use the same compensated accumulation (exact `==`),
                // not naive `+=` which drifts by O(V*eps) over a 248k-262k vocab.
                double old_sum = 0, old_sum_c = 0, old_mask = 0, old_mask_c = 0;
                auto neumaier = [](double& s, double& c, double v) {
                    const double t = s + v;
                    c += (std::fabs(s) >= std::fabs(v)) ? ((s - t) + v) : ((v - t) + s);
                    s = t;
                };
                for (int id = 0; id < shape; ++id) {
                    const double e = std::exp(double(row[id]) - pivot);
                    neumaier(old_sum, old_sum_c, e);
                    if (id != omit) neumaier(old_mask, old_mask_c, e);
                }
                old_sum += old_sum_c;
                old_mask += old_mask_c;
                const int64_t extra = omit >= 0 && omit < shape ? omit : -1;
                const auto sums = logprob_ordered_sums(row.data(), shape, pivot, extra);
                check(sums.sum == old_sum && sums.without == (extra >= 0 ? old_mask : 0), "same ordered double sum/mask or dead zero");
            }
            for (int k : {2, 3, 7, 16, 31, 128, 256}) {
                if (k > shape) continue;
                oracle.resize(shape);
                for (int32_t i = 0; i < shape; ++i) oracle[i] = i;
                std::partial_sort(oracle.begin(), oracle.begin() + k, oracle.end(), [&](int a, int b) {
                    return row[a] != row[b] ? row[a] > row[b] : a < b;
                });
                choose_logprob_topk(row.data(), shape, k, top);
                check(top.size() == (size_t) k && std::equal(top.begin(), top.end(), oracle.begin()),
                      "bounded heap emits the same descending values with stable token-ID ties");
            }
        }
    }
}

void readback_errors() {
    VerifyLogitReplay replay;
    int calls = 0;
    auto never = [&](int, int) { ++calls; return true; };
    check(!replay.ensure_chunks(8, -1, 1, 8, true, never).ok &&
          !replay.ensure_chunks(8, 7, 2, 8, true, never).ok &&
          !replay.ensure_chunks(33, 0, 1, 8, true, never).ok &&
          !replay.ensure_chunks(8, 0, 1, 0, true, never).ok &&
          calls == 0, "invalid bounds never enqueue");
    constexpr auto max = std::numeric_limits<size_t>::max();
    check(!VerifySplitLogitsLayout{9, 0}.valid(2) &&
          !VerifySplitLogitsLayout{max, max}.valid(1) &&
          !VerifySplitLogitsLayout{max / 2, max / 2}.valid(2),
          "reject empty or overflowing split plans");

}

void asymmetric_transport() {
    using strata::core::HeadRowInterval;
    using strata::core::head_capacity_cut;
    for (int n=2;n<=44;++n) for (int left=1;left<n;++left) {
        const int right=n-left;
        check(head_capacity_cut(n,67,12,31,37,31+67*left,37+79*right)==left,
              "capacity cut fits unequal owners, scratch and peer logit rows");
        check(!head_capacity_cut(n,67,12,31,37,30+67*left,37+79*right),
              "one byte short does not overpromise combined capacity");
        VerifySplitLogitsLayout layout{size_t(left),size_t(right)};
        for (const int T:{1,3,8}) {
            std::vector<int> big(T*n,-1), peer(T*right,-1);
            for (int i=0;i<T;++i) for (int v=0;v<n;++v)
                (v<left ? big[i*left+v] : peer[i*right+v-left])=i*n+v;
            check(layout.merge(T,[&](bool remote,size_t dst,size_t src,size_t count){
                if (!remote && src+count>dst) return false;
                std::copy_n((remote?peer:big).data()+src,count,big.data()+dst);return true;
            }),"owner expansion never overlaps");
            for(size_t i=0;i<big.size();++i) check(big[i]==int(i),"all owner sizes are exact");
        }
        for(int first=0;first<n;++first) {
            std::vector<int32_t> ids(n-first);
            for (size_t i=0;i<ids.size();++i) ids[i]=first+int(i);
            HeadRowInterval p;
            check(HeadRowInterval::plan(ids.data(),ids.size(),left,n,p),"valid row interval");
            size_t covered=0, calls=0;
            check(p.submit(left,[&](bool remote,size_t src,size_t dst,size_t count){
                ++calls;covered+=count;
                return dst+count<=ids.size() && count>0 && ids[dst]==int(src+(remote?left:0));
            }) && covered==ids.size() && calls<=2,"exact physical ranges with no ids or host staging");
        }
    }
    // All assignments through 10 rows, including A-B-A and duplicate token IDs.
    for(size_t n=1;n<=10;++n) for(size_t mask=0;mask<(size_t(1)<<n);++mask) {
        HeadOwnerRuns r; std::vector<size_t> where[2];
        for(size_t i=0;i<n;++i) {
            const int side=(mask>>i)&1u;
            r.add(side!=0,i);
            where[side].push_back(i);
        }
        for(int side=0;side<2;++side) {
            const auto& w=where[side];
            const bool linear = w.empty() || w.back()-w.front()+1==w.size();
            check(r.contiguous(side!=0)==linear && r.counts[side]==w.size() &&
                  (w.empty() || r.first[side]==w.front()), "exact contiguous and scattered destination ownership");
        }
    }
    const int32_t ids[]{2,3,3};
    HeadRowInterval p;
    check(!HeadRowInterval::plan(ids,3,3,8,p),"duplicate IDs retain ordinary gather");
}

void split_layout() {
    for (int total = 2; total <= 81; ++total) for (int T = 1; T <= 16; ++T) {
        const VerifySplitLogitsLayout layout{size_t(total / 2), size_t(total - total / 2)};
        const int width = layout.left + layout.right;
        std::vector<uint32_t> work(T * width, 0), right(T * layout.right);
        for (int row = 0; row < T; ++row) {
            for (size_t id = 0; id < layout.left; ++id) work[row * layout.left + id] = row_seed(row, id);
            for (size_t id = 0; id < layout.right; ++id) right[row * layout.right + id] = row_seed(row, layout.left + id);
        }
        auto op = [&](bool peer, size_t d, size_t src, size_t count) {
            check(peer || d >= src + count, "in-place merge left moves do not overlap");
            std::copy_n((peer ? right : work).data() + src, count, work.data() + d);
            return true;
        };
        check(layout.merge(T, op), "full split head merge succeeds");
        for (int row = 0; row < T; ++row)
            for (int id = 0; id < width; ++id) check(work[row * width + id] == row_seed(row, id), "backward expansion preserves every bit");
        for (int fail = 1; fail <= 2 * T - 1; ++fail) {
            VerifyLogitReplay replay;
            int n = 0;
            auto merge = [&] {
                return layout.merge(T, [&](bool, size_t, size_t, size_t) { return ++n != fail; });
            };
            check(!replay.ensure_split(merge) && n == fail && replay.poisoned(), "fail early on any staged copy");
            check(!replay.ensure_split(merge) && n == fail && !replay.split_ready(), "never retry a partial in-place merge");
            replay.reset();
            n = 0;
            check(replay.ensure_split([] { return true; }) && replay.split_ready(), "new replay clears merge error");
            check(replay.ensure_split([&] { ++n; return true; }) && n == 0, "avoid a second in-place merge");
        }
    }
}
}
int main() {
    lazy_chunks();
    split_layout();
    asymmetric_transport();
    readback_errors();
    diagnostics_unchanged();
    std::puts("verify logit replay ranges, bit patterns and fault injection passed");
}
