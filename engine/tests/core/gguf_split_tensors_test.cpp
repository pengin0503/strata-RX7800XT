// tests/core/gguf_split_tensors_test.cpp - M1 (#12271): split.tensors.count baseline rules, no model or GPU.
#include "strata/artifact/gguf_split_tensors.hpp"

#include <cstdio>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
using strata::artifact::split_full_set_tensors_ok;
using strata::artifact::split_tensors_count_ok;
}

int main() {
    std::printf("gguf_split_tensors_test\n");
    check(split_tensors_count_ok(7, true, true, 7), "an equal later total is accepted");
    check(split_tensors_count_ok(7, true, true, 5), "an older later total is accepted (M1)");
    check(split_tensors_count_ok(7, true, false, 0), "an omitted later total is accepted (M1)");
    check(!split_tensors_count_ok(7, true, true, 8), "a newer later total is refused");
    check(split_tensors_count_ok(0, false, false, 0), "consistently omitted totals are accepted");
    check(split_tensors_count_ok(0, false, true, 0), "a zero total with no baseline is accepted");
    check(!split_tensors_count_ok(0, false, true, 7), "a later total with no baseline is refused");
    check(!split_tensors_count_ok(0, true, true, 7), "a nonzero later total with a zero baseline is refused");
    check(split_full_set_tensors_ok(7, true, 7, true), "a complete set matching the baseline passes");
    check(!split_full_set_tensors_ok(7, true, 6, true), "a complete set short of the baseline fails");
    check(!split_full_set_tensors_ok(7, true, 8, true), "a complete set over the baseline fails");
    check(split_full_set_tensors_ok(7, true, 6, false), "a partial read skips the full-set comparison");
    check(split_full_set_tensors_ok(0, false, 6, true), "no declared baseline skips the full-set comparison");
    std::printf(g_fail ? "gguf_split_tensors_test: %d FAILED\n" : "gguf_split_tensors_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
