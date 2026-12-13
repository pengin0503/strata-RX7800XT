#include "strata/program/prompt_wire.hpp"

#include <iostream>

#define CHECK(x) do { if (!(x)) { std::cerr << "failed line " << __LINE__ << ": " #x "\n"; return 1; } } while (0)

int main() {
    using namespace strata::program;
    std::vector<int64_t> ids{900};
    std::string err;
    CHECK(!parse_i64_list(nullptr, ids, err) && ids.empty());
    for (auto s : {"", " ,\v\r\n\t", "1 +2", "1 2m", "1;2", "-1", "1 2147483648", "1 99999999999999999999999",
                   "1-2", "1 2.0", "\x81"}) {
        CHECK(!parse_i64_list(s, ids, err) && ids.empty() && !err.empty());
    }
    CHECK(parse_i64_list(",\t-0,,1 2\v3\r4\n5\f2147483647, ", ids, err));
    CHECK(ids == std::vector<int64_t>({0, 1, 2, 3, 4, 5, 2147483647}));
    std::string line = "  a=b=c  temp=0   0";
    for (int i = 1; i < 262144; ++i) line += "," + std::to_string((static_cast<int64_t>(i) * 104729LL) % 248320);
    char* p = line.data();
    std::string tok;
    size_t eq;
    CHECK(read_prompt_key(p, tok, eq) && tok == "a=b=c" && eq == 1);
    CHECK(read_prompt_key(p, tok, eq) && tok == "temp=0" && eq == 4);
    CHECK(!read_prompt_key(p, tok, eq) && tok == "temp=0" && *p == '0');
    CHECK(parse_i64_list(p, ids, err) && ids.size() == 262144);
    for (size_t i = 0; i < ids.size(); ++i) CHECK(ids[i] == (static_cast<int64_t>(i) * 104729LL) % 248320);
    line = "  file.bin 1=2";
    p = line.data();
    CHECK(!read_prompt_key(p, tok, eq) && p == line.data() + 2);
    line = "   ";
    p = line.data();
    CHECK(!read_prompt_key(p, tok, eq) && *p == '\0');
}
