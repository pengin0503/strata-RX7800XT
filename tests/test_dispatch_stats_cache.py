"""CPU-only correctness tests for the common dispatch-counter fast path."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SOURCE = r'''
#include "strata/core/dispatch_stats.hpp"
#include <iostream>
#include <thread>
#include <unordered_set>
#include <vector>
using namespace strata::dispatch;
int main(int argc, char** argv) {
    auto& stats = Stats::get();
    if (argc > 1 && std::string(argv[1]) == "mode") {
        std::cout << stats.fast_count_enabled();
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "wide") {
        kernel(kDense, 1, 7, 2048, 4096, 1);
        kernel(kDense, 1, 7, 2048, 4096, 65537);
        kernel(kDense, 1, 7, 2048, 4096, 131073);
        std::cout << stats.json();
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "hash") {
        Key k;
        k.cat = kDense;
        std::unordered_set<size_t> hashes;
        for (unsigned i = 0; i < 256; ++i) {
            k.n_out = i;
            hashes.insert(KeyHash{}(k));
        }
        std::cout << hashes.size();
        return 0;
    }
    std::vector<std::thread> threads;
    for (unsigned thread = 0; thread < 4; ++thread) {
        threads.emplace_back([&, thread] {
            for (unsigned i = 0; i < 2000; ++i) {
                // Frequent repeated key plus per-thread cold keys and rehashes.
                kernel(kDense, 1, 7, 2048, 4096, 1);
                kernel(kDense, 1, 7, 2048, 10000 + thread*2000 + i, 1);
                { Scope capture(3, 1); kernel(kDense, 1, 7, 2048, 4096, 1); }
                stats.graph_launch(3, 1);
            }
        });
    }
    // A live snapshot must remain parseable while producers add keys.
    const auto live = stats.json();
    for (auto& t : threads) t.join();
    stats.note("completed", 3);
    std::cout << live << "\n---\n" << stats.json();
}
'''


@unittest.skipUnless(shutil.which('g++'), 'g++ required')
class DispatchStatsCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        path = Path(cls.tmp.name)
        src = path / 'test.cpp'
        src.write_text(SOURCE, encoding='utf-8')
        cls.binary = path / 'test'
        include = Path(__file__).resolve().parents[1] / 'engine' / 'include'
        subprocess.run(['g++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                        '-pthread', '-I', str(include), str(src), '-o', str(cls.binary)],
                       check=True, timeout=60)

    def run_mode(self, fast, enabled='1', *args):
        env = dict(os.environ, STRATA_DISPATCH_STATS=enabled, STRATA_DISPATCH_FAST_COUNT=fast)
        env.pop('STRATA_DISPATCH_REPORT', None)
        return subprocess.check_output([str(self.binary), *args], env=env, text=True, timeout=30)

    def test_fast_count_is_explicit_opt_in(self):
        self.assertEqual(self.run_mode('1', '1', 'mode'), '1')
        for fast, enabled in (('0', '1'), ('10', '1'), ('1', '0')):
            self.assertEqual(self.run_mode(fast, enabled, 'mode'), '0')

    def test_wide_columns_do_not_alias(self):
        for fast in ('0', '1'):
            data = json.loads(self.run_mode(fast, '1', 'wide'))
            self.assertEqual({r['ncols']: r['n'] for r in data['counts']},
                             {1: 1, 65537: 1, 131073: 1})

    def test_hash_uses_output_shape(self):
        self.assertGreaterEqual(int(self.run_mode('0', '1', 'hash')), 250)

    def test_concurrent_counts_and_rehash(self):
        for fast in ('0', '1'):
            with self.subTest(fast=fast):
                live, final = self.run_mode(fast).split('\n---\n')
                json.loads(live)
                data = json.loads(final)
                self.assertEqual(data['launches'], {'T3/k1': 8000})
                counts = {(tuple(r['scope']), r.get('n_out')): r['n']
                          for r in data['counts'] if r['cat'] == 1}
                self.assertEqual(counts[(-1, -1), 4096], 8000)
                self.assertEqual(counts[(3, 1), 4096], 8000)
                self.assertEqual(len(counts), 8002)
                self.assertTrue(all(counts[(-1, -1), i] == 1 for i in range(10000, 18000)))
                self.assertEqual([r['n'] for r in data['counts'] if r.get('key') == 'completed'], [3])

    def test_disabled_still_empty(self):
        _, final = self.run_mode('1', '0').split('\n---\n')
        self.assertEqual(json.loads(final), {'launches': {}, 'counts': []})


if __name__ == '__main__':
    unittest.main()
