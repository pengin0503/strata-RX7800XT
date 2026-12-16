// Host-only contracts for the native generate/serve argument and environment parser.
#include "../src/program/generate_env_config.hpp"
#include "strata/program/decode_wall_receipt.hpp"

#include <cstdio>
#include <limits>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)

static void env(const char* key, const char* value) {
#ifdef _WIN32
    _putenv_s(key, value ? value : "");
#else
    if (value) setenv(key, value, 1); else unsetenv(key);
#endif
}

int main() {
    using namespace strata::program;
    constexpr auto key = "STRATA_RESIDENT_HEADROOM_GIB";
    for (auto bad : {"", "zero", "0junk", "1GiB", "-1", "NaN", "Inf", "1e-900", "1e-11", "17179869184"}) {
        env(key, bad);
        CHECK(!env_cfg::resident_headroom_gib().has_value());
    }
    env(key, "0");
    CHECK(env_cfg::resident_headroom_bytes() == 0);
    env(key, "  +1.125 ");
    CHECK(env_cfg::resident_headroom_bytes() == 1207959552u);
    env(key, nullptr);
    CHECK(!env_cfg::resident_headroom_bytes().has_value());
    env("STRATA_SPEC_COST", "10");
    CHECK(!env_cfg::spec_cost_on());
    env("STRATA_SPEC_COST", "1");
    CHECK(env_cfg::spec_cost_on());

    // Five emitted IDs, even if the final three-row window committed
    // internal state past the output cap. Drain time is part of wall time.
    const auto wall = native_decode_wall_receipt(30, 35, 3, 13250, 250);
    CHECK(wall && wall->committed == 5 && wall->rounds == 3 &&
          wall->wall_us == 13250 && wall->final_drain_us == 250);
    CHECK(!native_decode_wall_receipt(30, 30, 0, 10, 0));
    CHECK(!native_decode_wall_receipt(30, 29, 1, 10, 0));
    CHECK(!native_decode_wall_receipt(0, 2, 3, 10, 0));
    CHECK(!native_decode_wall_receipt(0, 2, 2, 10, 11));
    CHECK(!native_decode_wall_receipt(0, 2, 2, 10, -1));

    using namespace generate_numeric;
    CHECK(number<int>(" +011 ") == 11);
    CHECK(number<int>("-2147483648") == INT32_MIN);
    CHECK(number<long long>("9223372036854775807") == INT64_MAX);
    CHECK(!number<long long>("9223372036854775808"));
    CHECK(!number<int>("2147483648") && !number<int>("-2147483649"));
    for (const char* bad : {"1a", "", "  ", "+", "+-1", "1.0", "3 7"}) CHECK(!number<int>(bad));
    CHECK(seed("18446744073709551615") == UINT64_MAX);
    CHECK(seed("9223372036854775808") == uint64_t{1} << 63);
    CHECK(seed(" -1 ") == UINT64_MAX && seed("0") == 0);
    CHECK(!seed("-9223372036854775809") && !seed("18446744073709551616"));
    CHECK(request_float("0.01") == 0.01f);
    CHECK(!request_float("1e-100") && !request_float("-1e-80"));
    CHECK(request_float("1e-40") && *request_float("1e-40") > 0.0f);
    CHECK(!request_float("") && !request_float("bad") && !request_float(".5x") && !request_float("1e100"));
    CHECK(number<double>(" -2.5e-1 ") == -0.25);
    CHECK(number<float>("0.5") == 0.5f);
    CHECK(!number<float>("1e100") && !number<float>("1e-100"));
    for (const char* bad : {"nan", "inf", "-inf", "", "2.5junk", "1e500", "1e-500"}) CHECK(!number<double>(bad));
    CHECK(gib("0") == 0.0 && gib("0.5") == 0.5);
    CHECK(gib("17179869183") == 17179869183.0);
    CHECK(!gib(nullptr) && !gib("1e-11") && !gib("17179869184"));
}
