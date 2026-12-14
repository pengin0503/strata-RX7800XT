// draft_vocab_test: DFlash2-alone draft-vocabulary choice + Roadmap #11 task-specific MTP draft vocab selection,
// O(1) bidirectional token-ID LUT, and lossless OOV fallback tracker (include/strata/spec/draft_vocab.hpp).
#include "strata/spec/draft_vocab.hpp"

#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

using strata::spec::DraftVocabMap;
using strata::spec::DraftVocabOovTracker;
using strata::spec::OovFallbackAction;
using strata::spec::TaskDraftDomain;
using strata::spec::classify_task_domain_text;
using strata::spec::classify_task_domain_tokens;
using strata::spec::df2_vocab_resolve;
using strata::spec::swift_task_draft_vocab_enabled;
using strata::spec::swift_task_draft_vocab_env;
using strata::spec::task_vocab_resolve;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

int main() {
    const std::set<std::string> files = {
        "/mtp/with/draft_vocab.bin",
        "/mtp/with/draft_vocab_code.bin",
        "/mtp/with/draft_vocab_ja.bin",
        "/mtp/with/draft_vocab_ja_code_95k.bin",
        "/mtp/with/draft_vocab_general.bin",
        "/mtp/fallback/draft_vocab_ja_code_95k.bin",
        "/given.bin",
        "/pkg/data/draft_vocab.bin",
    };
    auto exists = [&](const std::string& p) { return files.count(p) > 0; };

    // Original df2_vocab_resolve checks (preserved 100%)
    for (const char* pkg : {"", "/pkg/data/draft_vocab.bin"}) {
        auto r = df2_vocab_resolve("/mtp/with", "", pkg, false, exists);
        CHECK(r.ok && r.path == "/mtp/with/draft_vocab.bin" && !r.packaged && !r.whole_head);
    }
    { auto r = df2_vocab_resolve("/mtp/with", "/given.bin", "/pkg/data/draft_vocab.bin", false, exists); CHECK(r.ok && r.path == "/given.bin" && !r.packaged); }
    { auto r = df2_vocab_resolve("/mtp/empty", "", "/pkg/data/draft_vocab.bin", false, exists); CHECK(r.ok && r.packaged && r.path == "/pkg/data/draft_vocab.bin"); }
    { auto r = df2_vocab_resolve("/mtp/empty", "", "", false, exists); CHECK(!r.ok && r.why.find("/mtp/empty/draft_vocab.bin") != std::string::npos); }
    { auto r = df2_vocab_resolve("/mtp/empty", "", "/nowhere/draft_vocab.bin", false, exists); CHECK(!r.ok && !r.packaged); }
    { auto r = df2_vocab_resolve("/mtp/with", "/typo.bin", "/pkg/data/draft_vocab.bin", false, exists); CHECK(!r.ok && r.why.find("/typo.bin") != std::string::npos); }
    { auto r = df2_vocab_resolve("/mtp/empty", "", "", true, exists); CHECK(r.ok && r.whole_head); }

    // Dynamic STRATA_SWIFT_TASK_DRAFT_VOCAB env parsing (never static-const cached, never presence-only)
    unsetenv("STRATA_SWIFT_TASK_DRAFT_VOCAB");
    CHECK(!swift_task_draft_vocab_enabled());
    setenv("STRATA_SWIFT_TASK_DRAFT_VOCAB", "0", 1);
    CHECK(!swift_task_draft_vocab_enabled());
    setenv("STRATA_SWIFT_TASK_DRAFT_VOCAB", "off", 1);
    CHECK(!swift_task_draft_vocab_enabled());
    setenv("STRATA_SWIFT_TASK_DRAFT_VOCAB", "1", 1);
    CHECK(swift_task_draft_vocab_enabled() && swift_task_draft_vocab_env().auto_detect);
    setenv("STRATA_SWIFT_TASK_DRAFT_VOCAB", "code", 1);
    CHECK(swift_task_draft_vocab_enabled() && !swift_task_draft_vocab_env().auto_detect &&
          swift_task_draft_vocab_env().forced_domain == TaskDraftDomain::Code);
    setenv("STRATA_SWIFT_TASK_DRAFT_VOCAB", "ja", 1);
    CHECK(swift_task_draft_vocab_enabled() && swift_task_draft_vocab_env().forced_domain == TaskDraftDomain::Japanese);
    setenv("STRATA_SWIFT_TASK_DRAFT_VOCAB", "ja_code", 1);
    CHECK(swift_task_draft_vocab_enabled() && swift_task_draft_vocab_env().forced_domain == TaskDraftDomain::JaCode);

    // Task-specific vocab resolution & explicit file precedence
    setenv("STRATA_SWIFT_TASK_DRAFT_VOCAB", "1", 1);
    {
        auto r = task_vocab_resolve("/mtp/with", "", TaskDraftDomain::Code, "", false, exists);
        CHECK(r.vocab.ok && r.task_specific && r.domain == TaskDraftDomain::Code &&
              r.vocab.path == "/mtp/with/draft_vocab_code.bin");
    }
    {
        auto r = task_vocab_resolve("/mtp/with", "", TaskDraftDomain::Japanese, "", false, exists);
        CHECK(r.vocab.ok && r.task_specific && r.domain == TaskDraftDomain::Japanese &&
              r.vocab.path == "/mtp/with/draft_vocab_ja.bin");
    }
    {
        auto r = task_vocab_resolve("/mtp/with", "", TaskDraftDomain::JaCode, "", false, exists);
        CHECK(r.vocab.ok && r.task_specific && r.vocab.path == "/mtp/with/draft_vocab_ja_code_95k.bin");
    }
    {
        // Fallback from Code to draft_vocab_ja_code_95k.bin when code-only file is absent
        auto r = task_vocab_resolve("/mtp/fallback", "", TaskDraftDomain::Code, "", false, exists);
        CHECK(r.vocab.ok && r.task_specific && r.vocab.path == "/mtp/fallback/draft_vocab_ja_code_95k.bin");
    }
    {
        // Explicit user file always wins over task-specific auto selection
        auto r = task_vocab_resolve("/mtp/with", "/given.bin", TaskDraftDomain::Code, "", false, exists);
        CHECK(r.vocab.ok && !r.task_specific && r.vocab.path == "/given.bin");
    }
    // Disabled env -> falls back strictly to df2_vocab_resolve
    setenv("STRATA_SWIFT_TASK_DRAFT_VOCAB", "0", 1);
    {
        auto r = task_vocab_resolve("/mtp/with", "", TaskDraftDomain::Code, "", false, exists);
        CHECK(r.vocab.ok && !r.task_specific && r.vocab.path == "/mtp/with/draft_vocab.bin");
    }
    unsetenv("STRATA_SWIFT_TASK_DRAFT_VOCAB");

    // Text and token domain classifiers
    {
        const std::string ja_text = "日本語の自然言語処理について詳しく解説してください。";
        CHECK(classify_task_domain_text(ja_text.data(), ja_text.size()) == TaskDraftDomain::Japanese);
        const std::string code_text = "int main() { std::vector<int> v = {1, 2, 3}; return v[0]; }";
        CHECK(classify_task_domain_text(code_text.data(), code_text.size()) == TaskDraftDomain::Code);
        const std::string ja_code_text = "次のC++関数を最適化してください: int f(int x) { return (x << 1) + {0}; }";
        CHECK(classify_task_domain_text(ja_code_text.data(), ja_code_text.size()) == TaskDraftDomain::JaCode);
        const std::string en_text = "The quick brown fox jumps over the lazy dog in the quiet meadow.";
        CHECK(classify_task_domain_text(en_text.data(), en_text.size()) == TaskDraftDomain::General);

        const std::vector<int32_t> ja_toks = {40000, 41234, 52000, 61000, 72000, 100, 200};
        CHECK(classify_task_domain_tokens(ja_toks.data(), ja_toks.size()) == TaskDraftDomain::Japanese);
    }

    // O(1) bidirectional DraftVocabMap & OOV fallback
    {
        const std::vector<int32_t> d2t = {10, 25, 100, 25, -5, 999999, 500};  // includes dup + out-of-range
        DraftVocabMap map;
        CHECK(map.build(d2t.data(), d2t.size(), 1000));
        CHECK(map.valid() && map.draft_vocab() == 4 && map.target_vocab() == 1000);
        CHECK(map.to_target(0) == 10 && map.to_target(1) == 25 && map.to_target(2) == 100 && map.to_target(3) == 500);
        CHECK(map.to_target(4) == DraftVocabMap::kOovId && map.to_target(-1) == DraftVocabMap::kOovId);
        CHECK(map.to_draft(10) == 0 && map.to_draft(25) == 1 && map.to_draft(100) == 2 && map.to_draft(500) == 3);
        CHECK(map.is_oov(42) && map.is_oov(-1) && map.is_oov(1000));

        const int32_t targets[] = {10, 42, 500, 999, 25};
        int32_t drafts[5] = {};
        const size_t oov = map.remap_targets_to_draft(targets, 5, drafts);
        CHECK(oov == 2 && drafts[0] == 0 && drafts[1] == DraftVocabMap::kOovId &&
              drafts[2] == 3 && drafts[3] == DraftVocabMap::kOovId && drafts[4] == 1);

        int32_t roundtrip[5] = {};
        const size_t valid_rt = map.remap_drafts_to_target(drafts, 5, roundtrip);
        CHECK(valid_rt == 3 && roundtrip[0] == 10 && roundtrip[1] == DraftVocabMap::kOovId &&
              roundtrip[2] == 500 && roundtrip[4] == 25);
    }

    // Lossless OOV tracker escalation (Keep -> WidenToJaCode -> FallbackToFullHead)
    {
        DraftVocabOovTracker tracker(0.08, 0.20, 8, 0.92);
        OovFallbackAction act = OovFallbackAction::Keep;
        for (int i = 0; i < 12; ++i) act = tracker.observe(false, TaskDraftDomain::Code);
        CHECK(act == OovFallbackAction::Keep);
        for (int i = 0; i < 6; ++i) act = tracker.observe(true, TaskDraftDomain::Code);
        CHECK(act == OovFallbackAction::FallbackToFullHead);

        tracker.reset();
        for (int i = 0; i < 24; ++i) act = tracker.observe((i % 8) == 7, TaskDraftDomain::Code);
        CHECK(act == OovFallbackAction::WidenToJaCode);
    }

    // Red-team R7: NaN thresholds/decay in DraftVocabOovTracker must sanitize safely (never UB / stuck Keep)
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        DraftVocabOovTracker nan_tracker(qnan, qnan, 4, qnan);
        OovFallbackAction act = OovFallbackAction::Keep;
        for (int i = 0; i < 8; ++i) act = nan_tracker.observe(true, TaskDraftDomain::Code);
        CHECK(std::isfinite(nan_tracker.oov_rate()) && nan_tracker.oov_rate() > 0.20);
        CHECK(act == OovFallbackAction::FallbackToFullHead);

        const char* hw_kata = "\xEF\xBE\x80\xEF\xBE\x81\xEF\xBE\x82\xEF\xBE\x83\xEF\xBE\x84";
        CHECK(classify_task_domain_text(hw_kata, std::strlen(hw_kata)) == TaskDraftDomain::Japanese);
    }

    if (g_fail == 0) std::printf("draft_vocab_test: all checks passed\n");
    return g_fail == 0 ? 0 : 1;
}
