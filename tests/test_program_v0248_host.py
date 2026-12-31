"""Exercise the runtime policies without a GPU or model weights."""
import pathlib
import shutil
import subprocess
import tempfile
import unittest


class ProgramPorts(unittest.TestCase):
    def test_lifecycle_and_slot_ownership(self):
        cxx = shutil.which("c++")
        if not cxx:
            self.skipTest("C++ compiler unavailable")
        root = pathlib.Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            src = pathlib.Path(d, "main.cpp")
            exe = pathlib.Path(d, "probe")
            src.write_text(r'''
#include "strata/program/warmup_thread.hpp"
#include "strata/prefill/loan_rules.hpp"
#include "strata/core/peer_coverage.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
using namespace strata;
static_assert(!prefill::loan_rules::owns_lent_slot(-1, -1, 7));
static_assert(!prefill::loan_rules::owns_lent_slot(0, 1, 7));
static_assert(prefill::loan_rules::owns_lent_slot(6, 1, 7));
static_assert(!prefill::loan_rules::owns_lent_slot(7, 1, 7));
int main(int argc, char** argv) {
    if (argc != 2) return 81;
    int map[] = {0,1,2,3};
    auto slot = [&](int64_t l, int64_t e) { return map[2*l + e]; };
    if (!core::primary_covers_experts(2,2,4,slot) || core::primary_covers_experts(2,2,3,slot)) return 82;
    map[2] = -1;
    if (core::primary_covers_experts(2,2,4,slot)) return 83;
    map[2] = 4;
    if (core::primary_covers_experts(2,2,4,slot)) return 84;
    program::warmup::Scope s;
    s.start([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        std::puts("finished"); std::fflush(stdout);
        if (!std::strcmp(argv[1], "worker-exit")) std::exit(17);
    });
    if (!std::strcmp(argv[1], "main-exit")) std::exit(17);
    if (!std::strcmp(argv[1], "relaunch")) {
        s.start([] { std::puts("second"); });
        s.wait(); s.wait();
    }
    return 17;
}''')
            subprocess.run([cxx, "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror",
                            "-I", str(root / "engine/include"), str(src), "-o", str(exe)], check=True)
            for mode in ("return", "worker-exit", "main-exit", "relaunch"):
                with self.subTest(mode=mode):
                    p = subprocess.run([str(exe), mode], capture_output=True, text=True, timeout=5)
                    self.assertEqual(p.returncode, 17, p.stderr)
                    self.assertEqual(p.stdout.splitlines(), ["finished", "second"] if mode == "relaunch" else ["finished"])
