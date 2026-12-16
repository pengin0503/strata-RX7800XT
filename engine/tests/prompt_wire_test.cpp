#include "strata/program/prompt_wire.hpp"
#include "strata/program/serve_commands.hpp"

#include <iostream>
#include <sstream>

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
    {
        auto stream = [&](std::string s) {
            std::istringstream input(std::move(s));
            return parse_i64_stream(input, ids, err);
        };
        // Cross every position of a signed-zero and INT32_MAX at a 64 KiB read boundary.
        constexpr size_t block = 64 * 1024;
        const std::string seq = "-000001,2147483647";
        for (size_t i = 0; i <= seq.size(); ++i) {
            const std::string pad(block - i, ' ');
            CHECK(!stream(pad + seq) && ids.empty());   // negative nonzero
            CHECK(stream(pad + "-000000,2147483647"));
            CHECK(ids == std::vector<int64_t>({0, 2147483647}));
            CHECK(!stream(pad + "-000000,2147483648") && ids.empty());
        }
        CHECK(stream("7, -" + std::string(2 * block, '0') + ",8") &&
              ids == std::vector<int64_t>({7, 0, 8}));
        CHECK(!stream("7, -" + std::string(2 * block, '0') + "1,8") && ids.empty());
        CHECK(stream("1" + std::string(block - 1, ' ') + "2") &&
              ids == std::vector<int64_t>({1, 2}));
        CHECK(stream(std::string(block - 1, ' ') + "7") && ids == std::vector<int64_t>({7}));
        CHECK(!stream(std::string(block, ',') + "-") && ids.empty());
        CHECK(!stream(std::string(block, ',') + "+0") && ids.empty());
        CHECK(!stream(std::string(block, ',') + std::string("7\0,8", 4)) && ids.empty());
        CHECK(!stream(std::string(block, ',') + "1\t3.bad") && ids.empty());
        CHECK(!stream(std::string(block, ',')) && ids.empty());
        const std::string forms[] = {"-00", "0", "999", "2147483647", "2147483648", "-5",
                                     "000002", "2z", "+5", "-00000000000000000000", "0--0", "-"};
        const char* separators[] = {",", " ", "\t\n", "\r\v\f", " , "};
        for (size_t i = 0; i < 120; ++i) {
            const auto& lhs = forms[i % 12];
            const auto& rhs = forms[(i / 12 + 7 * i) % 12];
            const auto* sep = separators[i % 5];
            const std::string payload = std::string(block - (i % 11), ' ') + lhs + sep + rhs;
            std::vector<int64_t> reference;
            std::string reference_error;
            const bool expected_ok = parse_i64_list(payload.c_str(), reference, reference_error);
            CHECK(stream(payload) == expected_ok && ids == reference);
        }
        std::istringstream failed("17");
        failed.setstate(std::ios::badbit);
        CHECK(!parse_i64_stream(failed, ids, err) && ids.empty());
    }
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

    // The unbuffered CLI summary has exactly one leading space per ID.
    // Span multiple chunks, including both signed 64-bit endpoints.
    {
        std::FILE* fp = std::tmpfile();
        CHECK(fp != nullptr);
        CHECK(write_summary_ids(fp, {}));
        std::vector<int64_t> seq{INT64_MIN, INT64_MAX, 0, -1, 42};
        seq.insert(seq.end(), ids.begin(), ids.begin() + 32768);
        CHECK(write_summary_ids(fp, seq));
        std::string expected;
        for (int64_t id : seq) expected += " " + std::to_string(id);
        std::rewind(fp);
        std::string actual(expected.size(), '?');
        CHECK(std::fread(actual.data(), 1, actual.size(), fp) == actual.size());
        CHECK(std::fgetc(fp) == EOF && actual == expected);
        CHECK(std::fclose(fp) == 0);
    }
    {
        // Exercise both orders of the stdin-reader/consumer race without sleeps.
        ServeCommands q;
        std::string cmd;
        CHECK(!q.pop(cmd));
        for (auto gen : {"GEN 8 1,2", "GENI 8 file 1,2", "BGEN 0 8 1,2", "BGENI 0 8 file 1,2"}) {
            q.push("STOP");                         // idle: stale
            q.push(gen);
            CHECK(q.pop(cmd) && cmd == gen && !q.stop_req.load());
            q.push("STOP");                         // after dequeue: live request
            CHECK(q.stop_req.load() && !q.pop(cmd));
            q.push(gen);
            q.push("STOP");                         // coalesced read: queued request
            q.push("STOP");
            q.push("GEN 3 9");
            CHECK(q.pop(cmd) && cmd == gen && q.stop_req.load());
            CHECK(q.pop(cmd) && cmd == "GEN 3 9" && !q.stop_req.load());
            CHECK(!q.pop(cmd));
        }
        // An intervening batch control must not redirect STOP to a previous request.
        for (auto ctrl : {"BSTOP 2", "BYIELD 1", "BCO 2 1,2,3"}) {
            q.push("GEN 2 3,4");
            q.push(ctrl);
            q.push("STOP");
            q.push("STOP");
            CHECK(!q.stop_req.load());
            CHECK(q.pop(cmd) && cmd == "GEN 2 3,4" && q.stop_req.load());
            CHECK(q.pop(cmd) && cmd == ctrl && !q.pop(cmd));
            q.push("GEN 1 9");
            CHECK(q.pop(cmd) && !q.stop_req.load());
        }
        q.push("BSTOP 3");
        q.push("BYIELD 2");
        q.push("QUIT");
        CHECK(q.pop(cmd) && cmd == "BSTOP 3");
        CHECK(q.pop(cmd) && cmd == "BYIELD 2");
        CHECK(q.pop(cmd) && cmd == "QUIT" && !q.pop(cmd));
    }
    {
        long long budget = -1, token = -1;
        CHECK(parse_thinking_hold("768:123", budget, token) && budget == 768 && token == 123);
        for (auto bad : {"", "0:1", "7:", "8:1x", "5:-3", "1::2", "9223372036854775808:1"})
            CHECK(!parse_thinking_hold(bad, budget, token) && budget == 768 && token == 123);
        std::vector<int32_t> allowed{15};
        CHECK(append_allowed_ids("1,2,0", allowed) && allowed == std::vector<int32_t>({15, 1, 2, 0}));
        for (auto bad : {"1,", "3x", ",", "5,,1", "-1", "2147483648"})
            CHECK(!append_allowed_ids(bad, allowed) && allowed.size() == 4);
    }
    {
        std::string frame = "  2  100 temperature=.5 4,5,6";
        char* cursor = frame.data();
        int slot = -1;
        long long limit = 0;
        CHECK(read_command_int(cursor, slot) && slot == 2);
        CHECK(read_command_int(cursor, limit) && limit == 100);
        CHECK(std::string_view(cursor) == "temperature=.5 4,5,6");
        for (auto s : {"", "x", "2+1", "1,2", "1x", "2147483648", "  9999999999999999999999"}) {
            std::string bad(s);
            cursor = bad.data();
            CHECK(!read_command_int(cursor, slot) && slot == 2 && cursor == bad.data());
        }
        for (auto bad : {"", "-1", "3", "x", "2A", "2 1", "4294967296"})
            CHECK(command_slot(bad, 3) == -1);
        CHECK(command_slot(" 2 ", 3) == 2 && command_slot("0", 0) == -1);
        CHECK(command_slot(" 0", 3) == 0);
        long long mib = 100;
        int dev = 1;
        CHECK(vram_fields("VRAM  512  0", mib, dev) && mib == 512 && dev == 0);
        CHECK(vram_fields("VRAM 128", mib, dev) && mib == 128 && dev == -1);
        CHECK(vram_fields("VRAM", mib, dev) && mib == 128 && dev == -1);
        for (auto bad : {"VRAM128", "VRAM -1", "VRAM 1 2 3", "VRAM 3 4294967295", "VRAM 8796093022208",
                         "VRAM 9223372036854775808", "VRAM 0 -1", "VRAM 1e6", "VRAM 0 -0"})
            CHECK(!vram_fields(bad, mib, dev) && mib == 128 && dev == -1);
        std::vector<uint64_t> keys;
        CHECK(parse_image_keys("ff,01,FEDCBA9876543210,ffffffffffffffff", keys));
        CHECK(keys == std::vector<uint64_t>({255, 1, UINT64_C(0xfedcba9876543210), UINT64_MAX}));
        for (auto bad : {"", "1,", "0z", "1,,2", "-1", "0x2", "1,10000000000000000"})
            CHECK(!parse_image_keys(bad, keys) && keys.empty());
    }
    {
        // Every partial SVE1 header byte count must be distinguishable from EOF.
        int32_t in[5]{0x31455653, 6, 3, 2, 2048}, out[5]{};
        for (size_t bytes = 0; bytes <= sizeof(in); ++bytes) {
            std::FILE* f = std::tmpfile();
            CHECK(f && std::fwrite(in, 1, bytes, f) == bytes);
            std::rewind(f);
            CHECK(read_image_header(f, out, 2048, 6) ==
                  (bytes == 0 ? ImageHeader::end : bytes == sizeof(in) ? ImageHeader::ok : ImageHeader::bad));
            std::rewind(f);
            CHECK(read_image_header(f, out, 2048, 5) == (bytes ? ImageHeader::bad : ImageHeader::end));
            std::rewind(f);
            CHECK(read_image_header(f, out, 512, 6) == (bytes ? ImageHeader::bad : ImageHeader::end));
            CHECK(std::fclose(f) == 0);
        }
    }
    PromptWire wire;
    using Result = PromptWire::Result;
    auto read = [&](const char* s) { return wire.parse(s, ids, err); };
    CHECK(read("@1:0:3:1,2,3") == Result::ok);
    CHECK(read("@2:1:5:0,2147483647") == Result::ok);
    CHECK(ids == std::vector<int64_t>({1, 2, 3, 0, 2147483647}));
    CHECK(read("@3:2:5:") == Result::ok && ids.size() == 5 && ids[4] == 2147483647);
    CHECK(read("@4:2:6:9") == Result::miss && ids.empty() && wire.serial() == 4);
    CHECK(read("@5:0:2:9,0") == Result::ok);
    wire.clear();
    CHECK(read("@6:5:3:9") == Result::miss && ids.empty());
    CHECK(read("@6:0:1:7") == Result::bad && ids.empty());  // replay
    CHECK(read("@7:0:1:7") == Result::ok);
    CHECK(read("@8:7:2:") == Result::bad && ids.empty());  // truncated
    CHECK(read("@9:7:2:5") == Result::miss && ids.empty());
    PromptWire long_wire;
    // Boundary growth, several append-only deltas, and an empty continuation.
    std::string large = "@1:0:262144:1";
    for (size_t i = 1; i < 262144; ++i) large += ",2";
    CHECK(long_wire.parse(large.c_str(), ids, err) == Result::ok);
    CHECK(long_wire.parse("@2:1:262145:7", ids, err) == Result::ok);
    CHECK(long_wire.parse("@3:2:262146:9", ids, err) == Result::ok);
    CHECK(long_wire.parse("@4:3:262146:", ids, err) == Result::ok);
    CHECK(ids.size() == 262146 && ids[0] == 1 && ids[262143] == 2 && ids[262144] == 7 && ids.back() == 9);
    // Replacing most of a long prompt must not grow an already-parsed
    // suffix geometrically when inserting the retained prefix.
    constexpr size_t wire_count = 32768;
    std::string known_frame = "@1:0:32768:248319";
    for (size_t i = 1; i < wire_count; ++i) known_frame += ",123456";
    PromptWire known_wire;
    CHECK(known_wire.parse(known_frame.c_str(), ids, err) == Result::ok);
    std::string changed = "^2:1:32768:4096:65432";
    for (size_t i = 4097; i < wire_count; ++i) changed += ",65432";
    std::vector<int64_t> exact;
    exact.reserve(wire_count);
    std::vector<int64_t> known_ids;
    CHECK(known_wire.parse(changed.c_str(), known_ids, err, true) == Result::ok);
    CHECK(known_ids.size() == wire_count && known_ids.front() == 248319 && known_ids[4095] == 123456);
    CHECK(known_ids[4096] == 65432 && known_ids.back() == 65432);
    CHECK(known_ids.capacity() <= exact.capacity());
    {
        constexpr size_t cap = 1048576;
        CHECK(PromptWire::capacity_for_context(262144) == 524288);
        CHECK(PromptWire::capacity_for_context(917504) == 917504);
        CHECK(PromptWire::capacity_for_context(INT64_MAX) == cap);
        std::string frame = "@1:0:1048576:7";
        frame.reserve(2 * cap + 32);
        for (size_t i = 1; i < cap; ++i) frame += ",9";
        PromptWire legacy, extended(cap);
        CHECK(legacy.parse(frame.c_str(), ids, err) == Result::bad && ids.empty());
        CHECK(extended.parse(frame.c_str(), ids, err) == Result::ok);
        CHECK(ids.size() == cap && ids.front() == 7 && ids.back() == 9);
        CHECK(extended.parse("^2:1:1048576:1048575:42", ids, err, true) == Result::ok);
        CHECK(ids.size() == cap && ids.front() == 7 && ids[cap - 2] == 9 && ids.back() == 42);
        CHECK(extended.parse("@3:2:1048577:2", ids, err) == Result::bad && ids.empty());
        CHECK(extended.parse("@4:2:1048576:", ids, err) == Result::miss && ids.empty());
    }
    PromptWire branches;
    CHECK(branches.parse("@1:0:4:1,2,3,4", ids, err) == Result::ok);
    CHECK(branches.parse("^2:1:4:2:5,6", ids, err, true) == Result::ok);
    CHECK(ids == std::vector<int64_t>({1, 2, 5, 6}));
    CHECK(branches.parse("^3:2:2:2:", ids, err, true) == Result::ok);
    CHECK(branches.parse("@4:3:4:8,9", ids, err) == Result::ok);
    CHECK(ids == std::vector<int64_t>({1, 2, 8, 9}));
    CHECK(branches.parse("^5:1:2:2:", ids, err, true) == Result::miss && ids.empty());
    CHECK(branches.parse("^6:5:2:2:", ids, err, true) == Result::miss && ids.empty());
    CHECK(branches.parse("@7:0:2:3,4", ids, err) == Result::ok);
    CHECK(branches.parse("^8:7:2:1:3", ids, err) == Result::bad && ids.empty()); // no capability
    for (auto frame : {"^2:0:2:1:4", "^2:1:1:0:4", "^2:1:2:3:", "^2:1:5:4:7", "^2:1:3:2:",
                       "^2:1:1:1:4", "^2:1:2:1:4,5", "^2:1:2:1:00000000001", "^2:1:2:1:-2",
                       "^2:1:524289:1:4", "^2:1:2:18446744073709551616:4", "^1:1:2:1:4"}) {
        PromptWire bad;
        CHECK(bad.parse("@1:0:3:1,2,3", ids, err) == Result::ok);
        CHECK(bad.parse(frame, ids, err, true) == Result::bad && ids.empty());
    }
    // A full continuation moves the parser storage. An over-reserved
    // legacy line must not inflate the resident prompt at rest.
    std::vector<int64_t> current(17, 9), parsed(262144, 13);
    const auto* incoming = parsed.data();
    adopt_prompt_ids(current, parsed);
    CHECK(current.data() == incoming && parsed.capacity() == 0 && current.back() == 13);
    parsed.reserve(524288);
    parsed.assign(3, 7);
    adopt_prompt_ids(current, parsed);
    CHECK(current == std::vector<int64_t>({7, 7, 7}) && current.capacity() <= 262144 && parsed.capacity() == 0);
    parsed.assign(4096, 11);
    incoming = parsed.data();
    adopt_prompt_ids(current, parsed);
    CHECK(current.data() == incoming && current.back() == 11 && parsed.capacity() == 0);
    PromptWire fresh;
    CHECK(fresh.parse("@2:1:2:1", ids, err) == Result::miss && ids.empty());
    for (auto s : {"", "1", "@0:0:1:1", "@1:x:1:1", "@1:0:524289:3", "@1:0:0:", "@1:0:1:-1", "@1:0:1:4,5",
                   "@1:0:2:1", "@1:0:1:", "@1:1:2:9", "@18446744073709551616:0:2:1,2"}) {
        PromptWire malformed;
        CHECK(malformed.parse(s, ids, err) == Result::bad && ids.empty());
    }
}
