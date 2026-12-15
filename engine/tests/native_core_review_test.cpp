// Hardware-free regressions for native core, speculative decode and Q4 host sampling.
#include "strata/core/expert_cache.hpp"
#include "strata/spec/window_rule.hpp"
#include "strata/core/mtp_distill.hpp"
#include "../src/core/verify_logprob_rows.hpp"
#include "../src/q4lite/q4_sampling.hpp"
#include <chrono>
#include <filesystem>
#include <limits>

#define STRATA_EC_NO_VMM 1
namespace strata::core {
#include "../src/core/expert_cache_vmm_profile.inl"
}
#undef STRATA_EC_NO_VMM

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return false; } } while (0)
namespace {
using namespace strata::core;
using Ranking = std::vector<std::pair<int32_t, int32_t>>;
namespace fs = std::filesystem;

bool profile_checks(const std::string& path) {
    std::string err;
    const Ranking original{{0, 0}, {0, 1}, {1, 1}};
    int64_t slots = 0;
    Ranking ranked;
    CHECK(write_expert_profile(path, 2, 2, original, err));
    CHECK(read_expert_profile(path, 2, 2, ranked, slots, err));
    CHECK(ranked == original && slots == 3);
    fs::resize_file(path, 24 + original.size() * 4 - 1);
    CHECK(!read_expert_profile(path, 2, 2, ranked, slots, err));
    CHECK(ranked == original && slots == 3);
    CHECK(write_expert_profile(path, 2, 2, original, err));
    CHECK(!write_expert_profile(path, 2, 2, {{0, 1}, {0, 1}}, err));
    CHECK(read_expert_profile(path, 2, 2, ranked, slots, err));
    CHECK(ranked == original && slots == 3);
    for (uint16_t bad : {1, 2}) {
        auto* f = std::fopen(path.c_str(), "r+b");
        CHECK(f && !std::fseek(f, 24 + 4, SEEK_SET));
        const uint16_t row[2] = {bad, 1};  // duplicate final entry or outside layer range
        CHECK(std::fwrite(row, 2, 2, f) == 2 && !std::fclose(f));
        CHECK(!read_expert_profile(path, 2, 2, ranked, slots, err));
        CHECK(ranked == original && slots == 3);
    }
    return true;
}
bool distill_checks(const std::string& path) {
    using namespace strata::core::mtp_distill;
    constexpr size_t rows = 2051; // two full chunks plus a tail
    std::vector<int32_t> ids(rows);
    for (size_t i = 0; i < rows; ++i) ids[i] = (int32_t) i;
    std::vector<uint8_t> base(18 * rows, 0);
    auto h = header(32, (int) rows, ids, base);
    std::string err;
    for (int mode = 0; mode < 7; ++mode) {
        auto data = base;
        if (mode != 6) {
            data[0] = 10;
            data[1024 * 18 + 1] = 25;
            data[18 * (rows - 1)] = 5;
        }
        if (mode == 1) data.back() ^= 1;             // altered final codes; CRC valid
        if (mode == 2) data[18 * (rows - 1) + 1] = 0x7c; // FP16 infinity
        h[4] = crc(data.data(), data.size());
        if (mode == 3) ++h[4];
        if (mode == 4) data.pop_back();
        if (mode == 5) data.push_back(0);
        auto* f = std::fopen(path.c_str(), "wb");
        CHECK(f && std::fwrite("SMTPOUT1", 1, 8, f) == 8 && std::fwrite(h.data(), 4, 5, f) == 5);
        CHECK(std::fwrite(data.data(), 1, data.size(), f) == data.size() && !std::fclose(f));
        size_t changed = 98;
        auto candidate = base;
        const auto* storage = candidate.data();
        if (mode == 0 || mode == 6) {
            CHECK(load(path.c_str(), h, candidate, err, &changed));
            CHECK(candidate == data && changed == (mode == 0 ? 3u : 0u));
            CHECK(storage == candidate.data());
        } else {
            CHECK(!load(path.c_str(), h, candidate, err, &changed));
            CHECK(candidate == base && changed == 98);
        }
    }
    return true;
}
bool window_checks() {
    using strata::spec::verify_room;
    // Native GEN: 32K + 8K at the eight-row admission margin. Six valid
    // output tokens still remain, but a 16-row lookup no longer fits.
    CHECK(verify_room(16, 40953, 40968) == 15);
    CHECK(verify_room(16, 40958, 40968) == 10);
    CHECK(verify_room(8, 40958, 40968) == 8);
    CHECK(verify_room(16, 40968, 40968) == 0);
    CHECK(verify_room(16, -1, 40968) == 0);
    // Static and elastic Q4 MTP: the refresh may accept every row, then
    // immediately run K-1 more steps before its first host-visible result.
    for (int k = 1; k <= 8; ++k)
        for (int left = 0; left <= 32; ++left)
            for (int n = 2; n <= 16; ++n) {
                const int ctx = std::numeric_limits<int>::max();
                const int room = verify_room(n, ctx - left, ctx, k - 1);
                CHECK(room == std::clamp(left - (k - 1), 0, n));
                for (int keep = 1; keep <= room; ++keep)
                    CHECK(keep + k - 1 <= left);
            }
    return true;
}
bool q4_sampling_checks() {
    using namespace strata::q4lite;
    SpecSampling q;
    q.think_start_id = 4;
    q.think_end_id = 5;
    const auto env = PhaseSamplingState::from_params(1.f, 0.f, 0.f);
    auto thinking = q.phase_for({4, 5, 4}, env);
    auto answer = q.phase_for({4, 5}, env);
    CHECK(q.needs_row_logits(thinking) && !q.needs_row_logits(answer));
    CHECK(thinking.observe_token(5) && !q.needs_row_logits(thinking));
    CHECK(answer.observe_token(4) && q.needs_row_logits(answer));
    q.answer_temp = .2f;
    CHECK(q.phase_for({4}, env).effective_temp(0.f) == 0.f);
    CHECK(q.phase_for({5}, env).effective_temp(0.f) == .2f);
    CHECK(!q.needs_row_logits(thinking));
    // A speculative suffix is visible only to rows after it. The same
    // prefix fed one token at a time must produce exactly these penalties.
    q.pen_repeat = 2.f;
    q.pen_freq = .5f;
    q.pen_present = .25f;
    CHECK(q.needs_row_logits(thinking));
    const std::vector<int> seq{0, 1, 2, 1, 1, 2, 3, 0};
    std::vector<int> scratch;
    for (int last : {-1, 0, 1, 3, 8, std::numeric_limits<int>::max()})
        for (int from : {-1, 2, 8, 9})
            for (int split = 0; split <= 8; ++split) {
                q.pen_last_n = last;
                q.pen_from = from;
                std::vector<float> a{2.f, -1.f, 3.f, 0.f}, b = a;
                apply_pen_window(a.data(), 4, q, seq.data(), split, seq.data() + split, 8 - split, scratch);
                apply_penalties(b.data(), 4, q, seq, scratch);
                CHECK(a == b);
                const int lo = std::min(8, std::max({0, from, last < 0 ? 0 : 8 - last}));
                const int count = std::count(seq.begin() + lo, seq.end(), 1);
                CHECK(a[1] == (count ? -2.25f - .5f * count : -1.f));
            }
    return true;
}
bool score_checks() {
    std::string err;
    std::unique_ptr<FILE, int (*)(FILE*)> out(std::tmpfile(), &std::fclose);
    CHECK(out);
    const auto max = std::numeric_limits<float>::max();
    const float logits[] = {1000.f, 0.f, 0.f, max, max, max};
    const int32_t targets[] = {2, 1};
    CHECK(detail::write_logprob_rows(logits, 3, targets, 2, 17, 0, 1, out.get(), err));
    std::rewind(out.get());
    for (int i = 0; i < 2; ++i) {
        long long pos, winner;
        int target, hit, first;
        double lp, best, extra, without, first_lp;
        CHECK(std::fscanf(out.get(), "%lld %d %lf %lld %lf %d %lf %lf %d:%lf",
                          &pos, &target, &lp, &winner, &best, &hit, &extra, &without, &first, &first_lp) == 10);
        CHECK(pos == 17 + i && target == targets[i] && !hit && winner == 0 && first == winner);
        CHECK(std::abs(without + std::log(2.0)) < 1e-8);
        const double expected = i == 0 ? 0.0 : -std::log(3.0);
        CHECK(std::abs(lp - (i == 0 ? -1000.0 : expected)) < 1e-8);
        CHECK(std::abs(best - expected) < 1e-8 && std::abs(extra - best) < 1e-8);
        CHECK(std::abs(first_lp - expected) < 1e-6);
    }
    std::rewind(out.get());
    const float invalid[] = {0.f, std::numeric_limits<float>::quiet_NaN(), 1.f};
    CHECK(!detail::write_logprob_rows(invalid, 3, targets, 1, 17, 0, 2, out.get(), err));
    CHECK(!err.empty());
#if defined(__linux__)
    std::unique_ptr<FILE, int (*)(FILE*)> full(std::fopen("/dev/full", "w"), &std::fclose);
    if (full) CHECK(!detail::write_logprob_rows(logits, 3, targets, 1, 17, 0, 0, full.get(), err));
#endif
    return true;
}
} // namespace

int main() {
    const auto dir = fs::temp_directory_path() /
        ("strata-native-core-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!fs::create_directory(dir)) return 1;
    const auto path = (dir / "test.bin").string();
    const bool ok = profile_checks(path) && distill_checks(path) && score_checks() && window_checks() && q4_sampling_checks();
    fs::remove_all(dir);
    return ok ? 0 : 1;
}
