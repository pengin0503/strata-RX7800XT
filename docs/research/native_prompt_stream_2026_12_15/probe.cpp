// Reproduce the native token-file parser comparison. No model or GPU required.
#include "strata/program/prompt_wire.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>

int main(int argc, char** argv) {
    using namespace strata::program;
    if (argc != 4) return 2;
    std::vector<int64_t> ids;
    std::string error;
    const auto start = std::chrono::steady_clock::now();
    std::ifstream input(argv[2], std::ios::binary);
    if (!input) return 2;
    bool ok;
    if (std::string_view(argv[1]) == "old") {
        const std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        ok = !input.bad() && text.find('\0') == std::string::npos && parse_i64_list(text.c_str(), ids, error);
    } else if (std::string_view(argv[1]) == "new") {
        ok = parse_i64_stream(input, ids, error);
    } else {
        return 2;
    }
    const auto end = std::chrono::steady_clock::now();
    if (!ok || ids.size() != std::stoull(argv[3])) return 3;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != static_cast<int64_t>(i * 104729ULL % 248320)) return 4;
    }
    std::ifstream status("/proc/self/status");
    for (std::string line; std::getline(status, line);) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::cout << std::chrono::duration<double, std::milli>(end - start).count()
                      << ' ' << std::stol(line.substr(6)) << '\n';
            return 0;
        }
    }
    return 5;
}
