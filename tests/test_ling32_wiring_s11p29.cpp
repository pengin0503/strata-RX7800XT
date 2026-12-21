// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_ling32_wiring_s11p29.cpp
// Host C++20 verification test for s11p29 Track 9 (ling32 100% header reachability):
//   - Verifies engine/src/ling32/ling32_vision.cpp wires ling32_vision_run.hpp
//   - Verifies engine/src/ling32/ling32_layers.cu wires ling32_engine.hpp & ling32_spec.hpp
//   - Verifies zero circular #include cycles among the ling32 headers
//   - Verifies key architectural constants/guards and live header compilation when CUDA/HIP headers exist

#include <cassert>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || \
    (defined(__has_include) && __has_include(<cuda_runtime.h>))
#define L32_HAS_CUDA_RUNTIME 1
#include "ling32_engine.hpp"
#include "ling32_spec.hpp"
#include "ling32_vision_run.hpp"
#else
#define L32_HAS_CUDA_RUNTIME 0
#endif

namespace {

std::string read_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "FAIL: cannot open %s\n", path.c_str());
        assert(false && "required source file missing");
    }
    std::ostringstream oss;
    oss << f.rdbuf();
    return oss.str();
}

void require_contains(const std::string& haystack, const std::string& needle, const char* label) {
    if (haystack.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL [%s]: missing substring: %s\n", label, needle.c_str());
        assert(false && "missing required wiring token");
    }
}

std::vector<std::string> extract_local_includes(const std::string& text) {
    std::vector<std::string> out;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        const size_t pos = line.find("#include \"");
        if (pos == std::string::npos) continue;
        // Skip commented lines.
        const size_t cpos = line.find("//");
        if (cpos != std::string::npos && cpos < pos) continue;
        const size_t start = pos + 10;
        const size_t end = line.find('"', start);
        if (end != std::string::npos) {
            out.push_back(line.substr(start, end - start));
        }
    }
    return out;
}

void check_no_cycle_dfs(const std::string& hdr, std::set<std::string>& visiting, std::set<std::string>& visited) {
    if (visited.count(hdr)) return;
    if (visiting.count(hdr)) {
        std::fprintf(stderr, "FAIL: circular include detected involving %s\n", hdr.c_str());
        assert(false && "circular include detected");
    }
    const std::string full = "engine/src/ling32/" + hdr;
    std::ifstream f(full);
    if (!f) return;  // external header outside engine/src/ling32/
    visiting.insert(hdr);
    std::ostringstream oss;
    oss << f.rdbuf();
    for (const auto& inc : extract_local_includes(oss.str())) {
        if (inc.find('/') == std::string::npos) {
            check_no_cycle_dfs(inc, visiting, visited);
        }
    }
    visiting.erase(hdr);
    visited.insert(hdr);
}

void test_source_wiring() {
    const std::string vision_cpp = read_file("engine/src/ling32/ling32_vision.cpp");
    require_contains(vision_cpp, "#include \"ling32_vision_run.hpp\"", "ling32_vision.cpp");
    require_contains(vision_cpp, "__has_include(<cuda_runtime.h>)", "ling32_vision.cpp guard");
    require_contains(vision_cpp, "ling32_vision_run.hpp wired", "ling32_vision.cpp static_assert");

    const std::string layers_cu = read_file("engine/src/ling32/ling32_layers.cu");
    require_contains(layers_cu, "#include \"ling32_engine.hpp\"", "ling32_layers.cu");
    require_contains(layers_cu, "#include \"ling32_spec.hpp\"", "ling32_layers.cu");
    require_contains(layers_cu, "__has_include(<cuda_runtime.h>)", "ling32_layers.cu guard");
    require_contains(layers_cu, "ling32_engine.hpp wired", "ling32_layers.cu engine static_assert");
    require_contains(layers_cu, "ling32_spec.hpp wired", "ling32_layers.cu spec static_assert");
}

void test_header_contracts() {
    const std::string engine_hpp = read_file("engine/src/ling32/ling32_engine.hpp");
    require_contains(engine_hpp, "#pragma once", "ling32_engine.hpp");
    require_contains(engine_hpp, "#include \"ling32_spec.hpp\"", "ling32_engine.hpp");
    require_contains(engine_hpp, "constexpr int kGfx1101CUs = 60;", "ling32_engine.hpp");
    require_contains(engine_hpp, "constexpr int kGfx1101WaveSize = 32;", "ling32_engine.hpp");
    require_contains(engine_hpp, "class Ling32Engine", "ling32_engine.hpp");

    const std::string spec_hpp = read_file("engine/src/ling32/ling32_spec.hpp");
    require_contains(spec_hpp, "#pragma once", "ling32_spec.hpp");
    require_contains(spec_hpp, "struct SpecParams", "ling32_spec.hpp");
    require_contains(spec_hpp, "struct SpecStats", "ling32_spec.hpp");
    require_contains(spec_hpp, "struct alignas(64) SpecDevState", "ling32_spec.hpp");
    require_contains(spec_hpp, "struct alignas(32) SpecCfgDev", "ling32_spec.hpp");
    require_contains(spec_hpp, "class SpecState", "ling32_spec.hpp");

    const std::string vrun_hpp = read_file("engine/src/ling32/ling32_vision_run.hpp");
    require_contains(vrun_hpp, "#pragma once", "ling32_vision_run.hpp");
    require_contains(vrun_hpp, "#include \"ling32_engine.hpp\"", "ling32_vision_run.hpp");
    require_contains(vrun_hpp, "#include \"ling32_vision_gpu.hpp\"", "ling32_vision_run.hpp");
    require_contains(vrun_hpp, "class VisionRun", "ling32_vision_run.hpp");
    require_contains(vrun_hpp, "inline bool build_mm_prompt(", "ling32_vision_run.hpp");
    require_contains(vrun_hpp, "inline bool prefill_mm(", "ling32_vision_run.hpp");
    require_contains(vrun_hpp, "inline int run_mm_batch(", "ling32_vision_run.hpp");
}

void test_acyclic_include_graph() {
    std::set<std::string> visiting, visited;
    check_no_cycle_dfs("ling32_vision_run.hpp", visiting, visited);
    check_no_cycle_dfs("ling32_engine.hpp", visiting, visited);
    check_no_cycle_dfs("ling32_spec.hpp", visiting, visited);
    assert(visited.count("ling32_vision_run.hpp") == 1);
    assert(visited.count("ling32_engine.hpp") == 1);
    assert(visited.count("ling32_spec.hpp") == 1);
}

#if L32_HAS_CUDA_RUNTIME
void test_live_headers() {
    static_assert(::strata::ling32::kGfx1101CUs == 60);
    static_assert(::strata::ling32::kGfx1101WaveSize == 32);
    static_assert((sizeof(::strata::ling32::SpecDevState) % 64) == 0);
    static_assert(alignof(::strata::ling32::SpecCfgDev) == 32);
    static_assert(sizeof(::strata::ling32::MmPrompt) > 0);
}
#endif

}  // namespace

int main() {
    test_source_wiring();
    test_header_contracts();
    test_acyclic_include_graph();
#if L32_HAS_CUDA_RUNTIME
    test_live_headers();
#endif
    std::printf("PASS: test_ling32_wiring_s11p29 (cuda_runtime=%d)\n", L32_HAS_CUDA_RUNTIME);
    return 0;
}
