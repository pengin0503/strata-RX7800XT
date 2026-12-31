"""Pytest harness compiling & running a C++17 ASan/UBSan test binary for ConversationDisk opt-in port."""

from concurrent.futures import ThreadPoolExecutor
import functools
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


CPP_TEST_SOURCE = r'''
#include "strata/core/conversation_disk.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace strata::core;

namespace {

int g_checks = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) throw std::runtime_error(msg);
}

SavedConversation make_image(std::vector<int32_t> ids, size_t cp_tokens = 0, size_t gdn_bytes = 4096,
                             uint8_t fill_byte = 0x3cu) {
    SavedConversation img;
    img.geometry.fill(1);
    img.live.ids = ids;
    img.live.gdn.assign(gdn_bytes, fill_byte);
    img.live.ple.assign(64, 0x11u);
    img.live.tails.assign(32, 0x22u);
    img.live.dead.assign(16, 0x33u);
    img.live.block_pos.assign(16, 0x44u);
    if (cp_tokens > 0 && cp_tokens <= ids.size()) {
        ConversationCheckpoint cp;
        cp.ids.assign(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(cp_tokens));
        cp.gdn.assign(gdn_bytes / 2, 0x5au);
        cp.ple.assign(32, 0x66u);
        cp.tails.assign(16, 0x77u);
        cp.dead.assign(8, 0x88u);
        cp.block_pos.assign(8, 0x99u);
        cp.used = 1;
        img.checkpoints.push_back(std::move(cp));
    }
    ConversationKv kv;
    kv.format = 1;
    kv.cells = static_cast<int64_t>(ids.size());
    kv.heads = 2;
    kv.head_dim = 64;
    kv.page_size = 16;
    kv.k.resize(2048, 0xaau);
    kv.v.resize(2048, 0xbbu);
    img.kv.push_back(std::move(kv));
    return img;
}

fs::path temp_dir(const char* suffix) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path p = fs::temp_directory_path() /
                 ("strata_conv_disk_optin_" + std::string(suffix) + "_" + std::to_string(static_cast<long long>(now)));
    std::error_code ec;
    fs::remove_all(p, ec);
    return p;
}

size_t count_entries(const fs::path& dir) {
    std::error_code ec;
    if (!fs::exists(dir, ec)) return 0;
    size_t n = 0;
    for (fs::recursive_directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        ++n;
    }
    return n;
}

void unset_drive_temp() {
#if !defined(_WIN32)
    ::unsetenv("STRATA_DRIVE_TEMP");
#else
    _putenv_s("STRATA_DRIVE_TEMP", "");
#endif
}

void set_drive_temp(const std::string& val) {
#if !defined(_WIN32)
    ::setenv("STRATA_DRIVE_TEMP", val.c_str(), 1);
#else
    _putenv_s("STRATA_DRIVE_TEMP", val.c_str());
#endif
}

void test_default_off_zero_ssd_invariant() {
    unset_drive_temp();

    // 1a. Default options have opt_in_enabled == false and fail require_explicit_opt_in().
    ConversationDiskOptions def_opt;
    check(!def_opt.opt_in_enabled, "default_off: opt_in_enabled must default to false");
    std::string reason;
    check(!ConversationDisk::require_explicit_opt_in(def_opt, &reason),
          "default_off: require_explicit_opt_in must fail when default OFF");
    check(reason.find("0-SSD") != std::string::npos, "default_off: reason mentions 0-SSD guard");

    // 1b. Attempting open() with default OFF and a non-existent directory creates ZERO dirs/files.
    const fs::path nonexistent = temp_dir("default_off_nonexistent");
    {
        ConversationDisk disk;
        ConversationDiskOptions opt;
        opt.dir = nonexistent;
        opt.fingerprint = "fp-default-off";
        opt.budget = 64u << 20;
        // opt.opt_in_enabled intentionally left false!
        std::string err;
        check(!disk.open(std::move(opt), err), "default_off: open must refuse when opt_in_enabled=false");
        check(!err.empty(), "default_off: open sets diagnostic error");
        check(!disk.enabled(), "default_off: disk remains disabled");
        check(!fs::exists(nonexistent), "default_off: ZERO directories created");

        // All mutating/query operations perform ZERO I/O and refuse cleanly.
        std::string why;
        check(!disk.can_enqueue(4096, 16, &why), "default_off: can_enqueue returns false");
        check(!disk.enqueue(make_image({1, 2, 3, 4}), "evicted", err), "default_off: enqueue returns false");
        size_t written = 123;
        check(!disk.save(make_image({1, 2, 3, 4}), written, err), "default_off: save returns false");
        check(written == 0, "default_off: save writes 0 bytes");
        check(disk.expire() == 0, "default_off: expire returns 0");
        check(disk.size() == 0 && disk.folder_bytes() == 0 && disk.queued_bytes() == 0,
              "default_off: counters remain zero");
        const auto m = disk.best(std::vector<int32_t>{1, 2, 3, 4, 5}, {}, true);
        check(m.tokens == 0, "default_off: best returns empty match");
        SavedConversation out;
        check(!disk.load(m, out, err), "default_off: load returns false");
        disk.flush();
        disk.close();
        check(!fs::exists(nonexistent), "default_off: directory STILL does not exist after all ops");
    }

    // 1c. Even with an existing empty directory and STRATA_DRIVE_TEMP set, default OFF writes ZERO files.
    const fs::path existing = temp_dir("default_off_existing");
    fs::create_directories(existing);
    set_drive_temp(existing.string());
    {
        ConversationDisk disk;
        ConversationDiskOptions opt;
        opt.dir = existing;
        opt.fingerprint = "fp-default-off-2";
        opt.budget = 64u << 20;
        std::string err;
        check(!disk.open(std::move(opt), err), "default_off_existing: open refused even when STRATA_DRIVE_TEMP set");
        check(!disk.enabled(), "default_off_existing: disabled");
        check(count_entries(existing) == 0, "default_off_existing: ZERO files created");
    }
    unset_drive_temp();
    fs::remove_all(existing);

    // 1d. opt_in_enabled == true with empty dir and unset STRATA_DRIVE_TEMP is refused cleanly.
    {
        ConversationDisk disk;
        ConversationDiskOptions opt;
        opt.opt_in_enabled = true;
        opt.fingerprint = "fp-no-dir";
        opt.budget = 64u << 20;
        std::string err;
        check(!disk.open(std::move(opt), err), "opt_in_no_dir: open refused when dir empty and STRATA_DRIVE_TEMP unset");
        check(!disk.enabled(), "opt_in_no_dir: disabled");
    }

    // 1e. opt_in_enabled == true with empty dir and STRATA_DRIVE_TEMP set resolves STRATA_DRIVE_TEMP.
    const fs::path env_dir = temp_dir("opt_in_env_dir");
    set_drive_temp(env_dir.string());
    {
        ConversationDisk disk;
        ConversationDiskOptions opt;
        opt.opt_in_enabled = true;
        opt.fingerprint = "fp-env-dir";
        opt.budget = 64u << 20;
        std::string err;
        check(disk.open(std::move(opt), err), "opt_in_env_dir: open succeeds using STRATA_DRIVE_TEMP");
        check(disk.enabled(), "opt_in_env_dir: enabled");
        check(disk.enqueue(make_image({7, 8, 9, 10}, 2), "evicted", err), "opt_in_env_dir: enqueue succeeds");
        disk.flush();
        check(disk.size() == 1, "opt_in_env_dir: persisted 1 file");
        check(count_entries(env_dir) == 1, "opt_in_env_dir: 1 file in STRATA_DRIVE_TEMP");
    }
    unset_drive_temp();
    fs::remove_all(env_dir);
}

void test_queue_arithmetic() {
    check(conversation_queue_takes(0, 0, 0), "queue_takes: zero fits zero");
    check(!conversation_queue_takes(0, 1, 0), "queue_takes: 1 exceeds 0");
    check(conversation_queue_takes(100, 50, 150), "queue_takes: exact cap fits");
    check(!conversation_queue_takes(100, 51, 150), "queue_takes: over cap refused");
    check(!conversation_queue_takes(UINT64_MAX - 10, 20, UINT64_MAX), "queue_takes: overflow-safe");
}

void test_async_eviction_and_readback_integrity() {
    const fs::path dir = temp_dir("async_roundtrip");
    const std::vector<int32_t> expected_ids{10, 20, 30, 40, 50, 60};
    std::vector<uint8_t> expected_gdn;
    std::vector<uint8_t> expected_kv_k(2048, 0xaau);
    std::vector<uint8_t> expected_kv_v(2048, 0xbbu);

    {
        ConversationDisk disk;
        std::atomic<int> done_calls{0};
        ConversationDiskOptions opt;
        opt.opt_in_enabled = true;
        opt.dir = dir;
        opt.fingerprint = "test-fp-async";
        opt.budget = 64u << 20;
        opt.queue_budget = 16u << 20;
        opt.on_async_done = [&](size_t, const std::string&, size_t written, double, size_t, size_t,
                                const std::string& err) {
            if (err.empty() && written > 0) done_calls.fetch_add(1, std::memory_order_relaxed);
        };
        std::string err;
        check(disk.open(std::move(opt), err), "async: open");
        check(disk.enabled(), "async: enabled");

        auto img = make_image(expected_ids, 4, 4096, 0x5cu);
        expected_gdn = img.live.gdn;
        check(disk.enqueue(std::move(img), "evicted", err), "async: enqueue");
        disk.flush();

        check(disk.queued_bytes() == 0, "async: queued_bytes zero after flush");
        check(done_calls.load() == 1, "async: on_async_done called once");
        check(disk.size() == 1, "async: one entry indexed");

        const std::vector<int32_t> q{10, 20, 30, 40, 50, 60, 70};
        const auto m = disk.best(q, {}, true);
        check(m.tokens == 6 && m.live && !m.queued && !m.path.empty(), "async: best matches flushed file");

        SavedConversation loaded;
        check(disk.load(m, loaded, err), "async: load(Match)");
        check(loaded.live.ids == expected_ids, "async: ids match");
        check(loaded.live.gdn == expected_gdn, "async: gdn bytes match");
        check(loaded.checkpoints.size() == 1 && loaded.checkpoints[0].ids.size() == 4, "async: checkpoint intact");
        check(loaded.kv.size() == 1 && loaded.kv[0].k.size() == 2048 && loaded.kv[0].v.size() == 2048,
              "async: kv sizes intact");
        std::vector<uint8_t> k_read(2048), v_read(2048);
        check(loaded.kv[0].k.read(k_read.data(), 0, 2048) && k_read == expected_kv_k, "async: kv.k bytes intact");
        check(loaded.kv[0].v.read(v_read.data(), 0, 2048) && v_read == expected_kv_v, "async: kv.v bytes intact");

        disk.touch(m);
        check(disk.origin(m) != nullptr, "async: origin(Match) valid");
        const auto st = disk.stats();
        check(st.written == 1 && st.failed == 0 && st.queued == 1, "async: stats match");
    }

    // Re-open on same directory and verify persistence across restarts.
    {
        ConversationDisk reopened;
        ConversationDiskOptions opt;
        opt.opt_in_enabled = true;
        opt.dir = dir;
        opt.fingerprint = "test-fp-async";
        opt.budget = 64u << 20;
        std::string err;
        check(reopened.open(std::move(opt), err), "reopen: open");
        check(reopened.size() == 1, "reopen: indexed existing file");
        const auto m = reopened.best(std::vector<int32_t>{10, 20, 30, 40, 50, 60, 99}, {}, true);
        check(m.tokens == 6 && m.live, "reopen: best matches persisted file");
        SavedConversation loaded;
        check(reopened.load(m, loaded, err), "reopen: load succeeds");
        check(loaded.live.gdn == expected_gdn, "reopen: gdn matches after restart");
    }

    fs::remove_all(dir);
}

void test_seal_large_header_and_reopen() {
    const fs::path dir = temp_dir("large_header");
    // Exceed the buffered-write threshold and put the checksum trailer
    // beyond an integral page boundary, with nonempty state following it.
    constexpr size_t n = 262151;
    std::vector<int32_t> ids(n);
    for (size_t i = 0; i < n; ++i) ids[i] = static_cast<int32_t>((i * 17) % 248320);
    auto img = make_image(ids, n - 103);
    img.live.imgs = {{17, 0xffbbee0011223300ull}, {n - 3, 0xeeccbbaa88556600ull}};
    ConversationDiskOptions opt;
    opt.opt_in_enabled = true;
    opt.dir = dir;
    opt.fingerprint = "large-header-seal";
    opt.budget = 64u << 20;
    std::string err;
    {
        ConversationDisk disk;
        size_t written = 0;
        check(disk.open(opt, err), "large_header: open");
        check(disk.save(img, written, err) && written > n * sizeof(int32_t), "large_header: save");
        check(disk.folder_bytes() == written, "large_header: accounting excludes internal seal write");
    }
    {
        ConversationDisk disk;
        check(disk.open(opt, err), "large_header: reopen");
        check(disk.size() == 1, "large_header: validated persistent header");
        auto prompt = ids;
        prompt.push_back(20);
        const auto match = disk.best(prompt, img.live.imgs, true);
        check(match.tokens == static_cast<int64_t>(n) && match.live, "large_header: live prefix");
        SavedConversation out;
        check(disk.load(match, out, err), "large_header: validated checksummed body");
        check(out.live.ids == ids && out.live.imgs == img.live.imgs && out.live.gdn == img.live.gdn,
              "large_header: metadata and GDN exact");
        check(out.checkpoints.size() == 1 && out.checkpoints[0].ids == img.checkpoints[0].ids &&
              out.checkpoints[0].imgs.size() == 1 && out.checkpoints[0].imgs[0] == img.live.imgs[0],
              "large_header: checkpoint tokens and earlier image");
        check(out.kv.size() == 1 && out.kv[0].k.size() == img.kv[0].k.size(), "large_header: K/V intact");
    }
    fs::remove_all(dir);
}

void test_zero_io_reclaim_and_supersede_drop() {
    const fs::path dir = temp_dir("pending_reclaim");
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool in_hook = false;
    bool release = false;

    {
        ConversationDisk disk;
        ConversationDiskOptions opt;
        opt.opt_in_enabled = true;
        opt.dir = dir;
        opt.fingerprint = "test-fp-pending";
        opt.budget = 64u << 20;
        opt.queue_budget = 16u << 20;
        opt.before_async_write = [&] {
            std::unique_lock<std::mutex> lk(gate_mu);
            in_hook = true;
            gate_cv.notify_all();
            gate_cv.wait(lk, [&] { return release; });
        };
        std::string err;
        check(disk.open(std::move(opt), err), "pending: open");

        // Job 1 enters writer_loop and blocks at before_async_write.
        check(disk.enqueue(make_image({1, 2, 3, 4}, 2), "evicted", err), "pending: enqueue job 1");
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&] { return in_hook; });
        }

        // Job 2 sits in queue_ and is reclaimed directly from RAM with 0 disk I/O.
        check(disk.enqueue(make_image({100, 101, 102, 103, 104}, 3), "evicted", err), "pending: enqueue job 2");
        const std::vector<int32_t> q2{100, 101, 102, 103, 104, 105};
        const auto m2 = disk.best(q2, {}, true);
        check(m2.queued && m2.tokens == 5 && m2.live, "pending: best finds queued job 2");
        check(disk.load_bytes(m2) == 0, "pending: queued job load_bytes is 0");
        SavedConversation reclaimed;
        check(disk.load(m2, reclaimed, err), "pending: zero-IO reclaim succeeds while writer blocked");
        check(reclaimed.live.ids.size() == 5, "pending: reclaimed ids intact");
        check(disk.origin(m2) == nullptr, "pending: reclaimed RAM entry has null disk origin");

        // Supersede drop inside pending queue: turn A (cp=4, live=6) then turn B (cp=4, live=8).
        check(disk.enqueue(make_image({200, 201, 202, 203, 204, 205}, 4), "evicted", err), "pending: enqueue turn A");
        const uint64_t q_after_a = disk.queued_bytes();
        check(disk.enqueue(make_image({200, 201, 202, 203, 204, 205, 206, 207}, 4), "evicted", err),
              "pending: enqueue turn B supersedes A");
        check(disk.queued_bytes() <= q_after_a + 1024, "pending: superseded turn A dropped from queue");

        {
            std::lock_guard<std::mutex> lk(gate_mu);
            release = true;
        }
        gate_cv.notify_all();
        disk.flush();

        // Job 1 + Turn B = 2 files persisted (Job 2 reclaimed; Turn A superseded).
        check(disk.size() == 2, "pending: exactly 2 files persisted (job 1 + turn B)");
        check(disk.queued_bytes() == 0, "pending: queue drained");
    }

    fs::remove_all(dir);
}

void test_backpressure_limits_and_sync_fallback() {
    const fs::path dir = temp_dir("limits");
    {
        ConversationDisk disk;
        ConversationDiskOptions opt;
        opt.opt_in_enabled = true;
        opt.dir = dir;
        opt.fingerprint = "test-fp-limits";
        opt.budget = 64u << 20;
        opt.queue_budget = 1024;  // smaller than a single image
        opt.min_tokens = 10;
        std::string err;
        check(disk.open(std::move(opt), err), "limits: open");

        check(!disk.can_enqueue(256, 4), "limits: can_enqueue rejects short");
        check(!disk.enqueue(make_image({1, 2, 3, 4}), "evicted", err), "limits: short conversation skipped");
        check(disk.stats().skipped_short == 1, "limits: skipped_short incremented");

        auto big_img = make_image({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
        check(!disk.can_enqueue(big_img.bytes(), 11), "limits: can_enqueue rejects over queue_budget");
        check(!disk.enqueue(std::move(big_img), "evicted", err), "limits: over queue_budget refused");
        check(disk.stats().refused_queue == 1, "limits: refused_queue incremented");

        check(disk.enqueue(make_image({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}), "exit", err, /*flush_if_full=*/true),
              "limits: flush_if_full persists even when image exceeds queue_budget");
        check(disk.size() == 1, "limits: flush_if_full wrote entry");
    }
    {
        ConversationDisk sync_disk;
        ConversationDiskOptions opt;
        opt.opt_in_enabled = true;
        opt.dir = dir;
        opt.fingerprint = "test-fp-sync";
        opt.budget = 64u << 20;
        opt.queue_budget = 0;  // synchronous fallback
        std::string err;
        check(sync_disk.open(std::move(opt), err), "sync: open");
        check(sync_disk.enqueue(make_image({5, 6, 7, 8, 9}, 3), "evicted", err), "sync: enqueue writes sync");
        check(sync_disk.size() == 1 && sync_disk.queued_bytes() == 0, "sync: persisted synchronously");
    }
    fs::remove_all(dir);
}

void test_error_handling_and_graceful_shutdown() {
    // 5a. Corrupted file checksum detection and automatic deletion.
    const fs::path dir = temp_dir("corrupt");
    {
        ConversationDisk disk;
        ConversationDiskOptions opt;
        opt.opt_in_enabled = true;
        opt.dir = dir;
        opt.fingerprint = "test-fp-corrupt";
        opt.budget = 64u << 20;
        std::string err;
        check(disk.open(std::move(opt), err), "corrupt: open");
        check(disk.enqueue(make_image({41, 42, 43, 44, 45}, 2), "evicted", err), "corrupt: enqueue");
        disk.flush();
        const auto m = disk.best(std::vector<int32_t>{41, 42, 43, 44, 45, 46}, {}, true);
        check(m.tokens == 5 && !m.path.empty(), "corrupt: best found file");

        // Flip a byte near the end of the body to trigger checksum mismatch.
        {
            std::fstream f(m.path, std::ios::in | std::ios::out | std::ios::binary);
            check(f.good(), "corrupt: opened file for bitflip");
            f.seekg(0, std::ios::end);
            const std::streamoff sz = static_cast<std::streamoff>(f.tellg());
            check(sz > 128, "corrupt: file non-trivial size");
            f.seekg(sz - 64);
            char b = 0;
            f.read(&b, 1);
            b = static_cast<char>(b ^ 0xff);
            f.seekp(sz - 64);
            f.write(&b, 1);
        }

        SavedConversation loaded;
        check(!disk.load(m, loaded, err), "corrupt: load rejects damaged file");
        check(err.find("checksum") != std::string::npos, "corrupt: error mentions checksum");
        check(!fs::exists(m.path), "corrupt: damaged file automatically deleted");
        check(disk.size() == 0, "corrupt: entry removed from index");
    }

    // 5b. discard_bad removes only the bad origin file.
    {
        ConversationDisk disk;
        ConversationDiskOptions opt;
        opt.opt_in_enabled = true;
        opt.dir = dir;
        opt.fingerprint = "test-fp-discard";
        opt.budget = 64u << 20;
        std::string err;
        check(disk.open(std::move(opt), err), "discard: open");
        check(disk.enqueue(make_image({11, 12, 13, 14}), "evicted", err), "discard: enqueue 1");
        check(disk.enqueue(make_image({21, 22, 23, 24}), "evicted", err), "discard: enqueue 2");
        disk.flush();
        check(disk.size() == 2, "discard: 2 entries");
        const auto m1 = disk.best(std::vector<int32_t>{11, 12, 13, 14, 15}, {}, true);
        const auto orig1 = disk.origin(m1);
        check(orig1 != nullptr, "discard: origin valid");
        disk.discard_bad(orig1);
        check(disk.size() == 1, "discard: only matching entry removed");
        check(!fs::exists(orig1->path), "discard: matching file deleted");
    }

    // 5c. Symlink directory rejected by open().
#if !defined(_WIN32)
    {
        const fs::path link_path = temp_dir("symlink_reject");
        fs::create_symlink(dir, link_path);
        ConversationDisk disk;
        ConversationDiskOptions opt;
        opt.opt_in_enabled = true;
        opt.dir = link_path;
        opt.fingerprint = "test-fp-sym";
        opt.budget = 64u << 20;
        std::string err;
        check(!disk.open(std::move(opt), err), "symlink: open rejects symlink dir");
        check(err.find("symbolic link") != std::string::npos, "symlink: error mentions symbolic link");
        fs::remove(link_path);
    }
#endif

    // 5d. Requesting compress=true without c-blosc2 fails cleanly.
    if (!conversation_disk_can_compress()) {
        ConversationDisk disk;
        ConversationDiskOptions opt;
        opt.opt_in_enabled = true;
        opt.dir = dir;
        opt.fingerprint = "test-fp-noblosc";
        opt.budget = 64u << 20;
        opt.compress = true;
        std::string err;
        check(!disk.open(std::move(opt), err), "noblosc: open rejects compress=true");
        check(err.find("c-blosc2") != std::string::npos, "noblosc: error mentions c-blosc2");
    }

    // 5e. Graceful destructor flush/shutdown with in-flight async writes.
    {
        ConversationDisk disk;
        ConversationDiskOptions opt;
        opt.opt_in_enabled = true;
        opt.dir = dir;
        opt.fingerprint = "test-fp-shutdown";
        opt.budget = 64u << 20;
        std::string err;
        check(disk.open(std::move(opt), err), "shutdown: open");
        for (int i = 0; i < 4; ++i) {
            check(disk.enqueue(make_image({300 + i * 10, 301 + i * 10, 302 + i * 10, 303 + i * 10}), "evicted", err),
                  "shutdown: enqueue");
        }
        // Destructor calls close() -> flush() -> join writer thread cleanly.
    }

    fs::remove_all(dir);
}

}  // namespace

void test_pending_payload_and_throwing_callbacks() {
    const fs::path dir=temp_dir("pending_payload");
    ConversationDisk disk;ConversationDiskOptions opt;opt.opt_in_enabled=true;opt.dir=dir;
    opt.fingerprint="pending";opt.budget=64u<<20;opt.queue_budget=16u<<20;
    std::atomic<bool> throw_before{false};
    opt.before_async_write=[&]{if(throw_before.exchange(false))throw std::runtime_error("injected before");};
    opt.on_async_done=[](size_t,const std::string&,size_t,double,size_t,size_t,const std::string&){throw std::runtime_error("injected notify");};
    std::string err;check(disk.open(std::move(opt),err),"pending: open explicit test dir");
    auto invalid=make_image({1,2,3});std::promise<int> failed;invalid.kv.front().host_transfer=failed.get_future().share();failed.set_value(1);
    size_t written=9;
    check(!disk.save(invalid,written,err)&&!written&&disk.size()==0,"pending: failed KV receipt never publishes a file");
    auto split=make_image({1,2,3});split.stage_images.emplace_back();
    check(!disk.enqueue(std::move(split),"evicted",err)&&disk.size()==0,"pending: unsupported stage images refused before queue");
    throw_before=true;
    check(disk.enqueue(make_image({1,2,3}),"evicted",err),"pending: first job queued");disk.flush();
    check(disk.stats().failed==1 && disk.queued_bytes()==0 && disk.size()==0,"pending: throwing before hook drains failed job despite throwing notify");
    auto good=make_image({4,5,6},2);good.live.gdn[0]=0;good.live.gdn_completion=[](const void* p){*const_cast<uint8_t*>(static_cast<const uint8_t*>(p))=77;};
    good.checkpoints.front().gdn[0]=0;good.checkpoints.front().gdn_completion=[](const void* p){*const_cast<uint8_t*>(static_cast<const uint8_t*>(p))=81;};
    check(disk.enqueue(std::move(good),"evicted",err),"pending: next valid job queued");disk.flush();
    auto match=disk.best(std::vector<int32_t>{4,5,6,7},{},true);SavedConversation loaded;
    check(disk.load(match,loaded,err)&&loaded.live.gdn[0]==77&&loaded.checkpoints.front().gdn[0]==81,"pending: exact completed recurrence persisted after prior hook failure");
    check(disk.queued_bytes()==0 && disk.stats().written==1,"pending: throwing notification cannot strand successful job");
    disk.close();std::error_code ec;fs::remove_all(dir,ec);
}

int main() {
    try {
        test_default_off_zero_ssd_invariant();
        test_queue_arithmetic();
        test_async_eviction_and_readback_integrity();
        test_seal_large_header_and_reopen();
        test_zero_io_reclaim_and_supersede_drop();
        test_backpressure_limits_and_sync_fallback();
        test_error_handling_and_graceful_shutdown();
        test_pending_payload_and_throwing_callbacks();
        std::printf("ALL XESTRATA CONVERSATION_DISK OPT-IN TESTS PASSED (%d checks)\n", g_checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "conversation_disk opt-in test FAILED: %s\n", e.what());
        return 1;
    }
}
'''


@functools.lru_cache(maxsize=1)
def _compiler_supports_sanitizers() -> bool:
    gpp = shutil.which("g++")
    if not gpp:
        return False
    with tempfile.TemporaryDirectory() as tmpdir:
        ext = ".exe" if os.name == "nt" else ""
        binary = os.path.join(tmpdir, f"san_probe{ext}")
        proc = subprocess.run(
            [
                gpp,
                "-std=c++17",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-x",
                "c++",
                "-",
                "-o",
                binary,
            ],
            input="int main() { return 0; }\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            return False
        run = subprocess.run([binary], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        return run.returncode == 0


class TestXeStrataConversationDiskOptIn(unittest.TestCase):
    gpp: str | None = None
    san_ok: bool = False
    results: dict[str, tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str] | None]] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.gpp = shutil.which("g++")
        cls.results = {}
        if not cls.gpp:
            return
        repo_root = Path(__file__).resolve().parent.parent
        disk_hpp = repo_root / "engine" / "include" / "strata" / "core" / "conversation_disk.hpp"
        disk_cpp = repo_root / "engine" / "src" / "core" / "conversation_disk.cpp"
        if not disk_hpp.is_file() or not disk_cpp.is_file():
            return
        cls.san_ok = _compiler_supports_sanitizers()
        variants: list[tuple[str, list[str]]] = [("release_O2_Werror", ["-O2"])]
        if cls.san_ok:
            variants.append(("asan_ubsan", ["-O0", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]))

        with tempfile.TemporaryDirectory(prefix="strata_conv_disk_suite_") as tmpdir:
            test_cpp = os.path.join(tmpdir, "test_conversation_disk_optin.cpp")
            with open(test_cpp, "w", encoding="utf-8") as f:
                f.write(CPP_TEST_SOURCE)
            ext = ".exe" if os.name == "nt" else ""

            def _compile_obj(extra_flags: list[str], src_path: str, obj_path: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    [
                        cls.gpp,
                        "-std=c++17",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-pthread",
                        *extra_flags,
                        f"-I{repo_root / 'engine' / 'include'}",
                        f"-I{repo_root / 'engine' / 'src' / 'core'}",
                        "-c",
                        src_path,
                        "-o",
                        obj_path,
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )

            # Compile all object files across release & ASan/UBSan concurrently
            obj_jobs: dict[tuple[str, str], tuple[str, list[str], str]] = {}
            for label, extra_flags in variants:
                obj_jobs[(label, "disk")] = (str(disk_cpp), extra_flags, os.path.join(tmpdir, f"disk_{label}.o"))
                obj_jobs[(label, "test")] = (test_cpp, extra_flags, os.path.join(tmpdir, f"test_{label}.o"))

            max_workers = min(len(obj_jobs), max(2, os.cpu_count() or 2))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {
                    key: pool.submit(_compile_obj, flags, src, obj)
                    for key, (src, flags, obj) in obj_jobs.items()
                }
                obj_procs = {key: fut.result() for key, fut in futs.items()}

            def _link_and_run(label: str, extra_flags: list[str]) -> tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str] | None]:
                p_disk = obj_procs[(label, "disk")]
                p_test = obj_procs[(label, "test")]
                if p_disk.returncode != 0 or p_disk.stderr.strip():
                    return p_disk, None
                if p_test.returncode != 0 or p_test.stderr.strip():
                    return p_test, None
                binary = os.path.join(tmpdir, f"test_conversation_disk_{label}{ext}")
                link_proc = subprocess.run(
                    [
                        cls.gpp,
                        "-pthread",
                        *extra_flags,
                        obj_jobs[(label, "disk")][2],
                        obj_jobs[(label, "test")][2],
                        "-o",
                        binary,
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
                if link_proc.returncode != 0 or link_proc.stderr.strip():
                    return link_proc, None
                run_tmp = os.path.join(tmpdir, f"run_{label}")
                os.makedirs(run_tmp, exist_ok=True)
                run_env = os.environ.copy()
                run_env["TMPDIR"] = run_tmp
                run_env["TEMP"] = run_tmp
                run_env["TMP"] = run_tmp
                run_proc = subprocess.run(
                    [binary],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=run_env,
                    check=False,
                )
                return link_proc, run_proc

            with ThreadPoolExecutor(max_workers=len(variants)) as pool:
                run_futs = {
                    label: pool.submit(_link_and_run, label, flags)
                    for label, flags in variants
                }
                for label, fut in run_futs.items():
                    cls.results[label] = fut.result()

    def _assert_variant(self, label: str) -> None:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        repo_root = Path(__file__).resolve().parent.parent
        disk_hpp = repo_root / "engine" / "include" / "strata" / "core" / "conversation_disk.hpp"
        disk_cpp = repo_root / "engine" / "src" / "core" / "conversation_disk.cpp"
        self.assertTrue(disk_hpp.is_file(), f"Missing header: {disk_hpp}")
        self.assertTrue(disk_cpp.is_file(), f"Missing source: {disk_cpp}")
        compile_proc, run_proc = self.results[label]
        self.assertEqual(
            compile_proc.returncode,
            0,
            f"[{label}] g++ compilation failed:\nSTDOUT:\n{compile_proc.stdout}\nSTDERR:\n{compile_proc.stderr}",
        )
        self.assertEqual(
            compile_proc.stderr.strip(),
            "",
            f"[{label}] Expected zero compiler warnings, got:\n{compile_proc.stderr}",
        )
        self.assertIsNotNone(run_proc)
        assert run_proc is not None
        self.assertEqual(
            run_proc.returncode,
            0,
            f"[{label}] C++ test binary failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}",
        )
        self.assertIn("ALL XESTRATA CONVERSATION_DISK OPT-IN TESTS PASSED", run_proc.stdout)
        print(f"[{label}] {run_proc.stdout.strip()}")

    def test_release_strict_werror(self) -> None:
        self._assert_variant("release_O2_Werror")

    def test_asan_ubsan(self) -> None:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        if not self.san_ok:
            self.skipTest("ASan/UBSan not supported by host g++")
        self._assert_variant("asan_ubsan")


if __name__ == "__main__":
    unittest.main()
