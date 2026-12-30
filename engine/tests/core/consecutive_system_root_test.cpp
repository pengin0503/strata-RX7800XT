// tests/core/consecutive_system_root_test.cpp - X21 (#9729/#7919/#11531): root over consecutive
// leading system sections, and chunk-floored effective candidate.  No model or GPU.
#include "strata/program/message_boundary.hpp"

#include <cstdio>
#include <vector>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
using strata::program::consecutive_system_root_boundary;
using strata::program::root_candidate_effective;
using strata::program::root_turn_boundary;
using Ids = std::vector<int64_t>;
constexpr int64_t TURN = 248045, SYS = 1000, USER = 1001, ASSIST = 1002;

/// `<turn><role>` then `body` filler tokens, returning the next index.
int64_t section(Ids& ids, int64_t role, int64_t body) {
    const int64_t at = (int64_t) ids.size();
    ids.push_back(TURN);
    ids.push_back(role);
    for (int64_t i = 0; i < body; ++i) ids.push_back(900000 + i);
    return at;
}
}

int main() {
    std::printf("consecutive_system_root_test\n");
    {
        // Design row 1: system 1,536 + system 3,072 -> candidate 4,608.
        Ids ids;
        section(ids, SYS, 1536 - 2);
        section(ids, SYS, 3072 - 2);
        section(ids, USER, 16);
        section(ids, ASSIST, 4);
        const int64_t limit = (int64_t) ids.size() - 1;   // final <|im_start|>
        const int64_t c = consecutive_system_root_boundary(ids, limit, TURN, SYS);
        check(c == 4608, "two leading system sections yield candidate 4608");
        check(root_candidate_effective(c, -1, 2048, 0) == 4608, "resident root is 4608");
        check(root_candidate_effective(c, -1, 2048, 8192) == -1, "non-resident chunk 8192 floors 4608 to none");
    }
    {
        // Design row 2: system 2,048 + system 512 -> candidate 2,560, legacy root 2,048.
        Ids ids;
        section(ids, SYS, 2048 - 2);
        section(ids, SYS, 512 - 2);
        section(ids, USER, 16);
        section(ids, ASSIST, 4);
        const int64_t limit = (int64_t) ids.size() - 1;
        const int64_t legacy = root_turn_boundary(ids, limit, TURN, 2048);
        const int64_t c = consecutive_system_root_boundary(ids, limit, TURN, SYS);
        check(legacy == 2048 && c == 2560, "system 2048 + 512: legacy 2048, candidate 2560");
        check(root_candidate_effective(c, legacy, 2048, 0) == 2560, "resident root advances to 2560");
        check(root_candidate_effective(c, legacy, 2048, 8192) == 2048, "non-resident floors to 0 and keeps legacy 2048");
    }
    {
        // Design row 3: system 2,047 + user + system -> never crosses the user turn.
        Ids ids;
        section(ids, SYS, 2047 - 2);
        section(ids, USER, 16);
        section(ids, SYS, 512 - 2);
        section(ids, ASSIST, 4);
        const int64_t limit = (int64_t) ids.size() - 1;
        const int64_t c = consecutive_system_root_boundary(ids, limit, TURN, SYS);
        check(root_candidate_effective(c, -1, 2048, 0) == -1, "a user turn between system sections stops the candidate");
    }
    {
        Ids ids;
        section(ids, USER, 16);
        section(ids, USER, 16);
        section(ids, ASSIST, 4);
        const int64_t limit = (int64_t) ids.size() - 1;
        check(consecutive_system_root_boundary(ids, limit, TURN, SYS) == -1,
              "a user-first prompt is not mistaken for consecutive system sections");
        check(consecutive_system_root_boundary(ids, limit, TURN, -1) == -1, "unknown system role returns -1");
        check(consecutive_system_root_boundary(ids, -1, TURN, SYS) == -1, "unknown final boundary returns -1");
    }
    {
        // Leading system section with no closing turn boundary below limit -> unknown boundary.
        Ids ids;
        section(ids, SYS, 3000 - 2);
        const int64_t limit = (int64_t) ids.size();
        check(consecutive_system_root_boundary(ids, limit, TURN, SYS) == -1,
              "a system section with no closing turn keeps the current root search");
    }
    {
        check(root_candidate_effective(4096, 2048, 2048, 1024) == 4096, "chunk-aligned candidate advances");
        check(root_candidate_effective(3000, 2048, 2048, 1024) == 2048, "unaligned floor is not longer than legacy");
        check(root_candidate_effective(2048, 4096, 2048, 0) == 4096, "candidate never shortens a longer legacy root");
        check(root_candidate_effective(1024, -1, 2048, 0) == -1, "candidate below --prompt-cache-root is ignored");
    }
    std::printf(g_fail ? "consecutive_system_root_test: %d FAILED\n" : "consecutive_system_root_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
