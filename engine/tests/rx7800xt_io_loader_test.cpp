// engine/tests/rx7800xt_io_loader_test.cpp
// R52 Stream 8 verification:
//   1. DirectFile aligned I/O edge cases & contiguous read coalescing (Linux AIO + POSIX pool fallback).
//   2. Platform memory helpers: env parsing (no atoi/static-getenv), 0-SSD swap safety caps, readahead hints.
//   3. StrataFileReader: 4 KiB & 16 KiB layouts, single-pass O(1) manifest lookup parity vs strata_manifest_top_value,
//      coalesced Section 3 + vram_load_order preadv, ZSTD known-size & streaming fallback, and buffer-reuse/OOB guards.

#include "strata/artifact/strata_layout.hpp"
#include "strata/artifact/strata_reader.hpp"
#include "strata/platform/direct_file.hpp"
#include "strata/platform/memory.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    std::printf("  %-74s %s\n", msg, cond ? "PASS" : "FAIL");
    if (!cond) ++g_failures;
}

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v != nullptr) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

// RFC 8878 ZSTD raw-block encoder (no ZSTD_compress link dependency; works with decode-only strata_zstd_dec).
std::vector<uint8_t> make_zstd_raw_frame(const std::string& payload, bool include_content_size) {
    std::vector<uint8_t> out;
    out.reserve(payload.size() + 32);
    // Magic: 0xFD2FB528 little-endian
    const uint8_t magic[4] = {0x28, 0xB5, 0x2F, 0xFD};
    out.insert(out.end(), magic, magic + 4);
    if (include_content_size) {
        // FHD: FCS_Flag=2 (4-byte FCS), Single_Segment=1 => 0xA0
        out.push_back(0xA0);
        const uint32_t sz = static_cast<uint32_t>(payload.size());
        out.push_back(static_cast<uint8_t>(sz & 0xFFu));
        out.push_back(static_cast<uint8_t>((sz >> 8) & 0xFFu));
        out.push_back(static_cast<uint8_t>((sz >> 16) & 0xFFu));
        out.push_back(static_cast<uint8_t>((sz >> 24) & 0xFFu));
    } else {
        // FHD: FCS_Flag=0, Single_Segment=0 => 0x00, Window_Descriptor=0x40 (16 KiB window)
        // ZSTD_getFrameContentSize returns ZSTD_CONTENTSIZE_UNKNOWN -> exercises streaming ZSTD_decompressStream.
        out.push_back(0x00);
        out.push_back(0x40);
    }
    constexpr size_t kMaxBlock = 64u << 10;
    size_t off = 0;
    do {
        const size_t chunk = std::min(payload.size() - off, kMaxBlock);
        const uint32_t last = (off + chunk == payload.size()) ? 1u : 0u;
        const uint32_t hdr = (static_cast<uint32_t>(chunk) << 3) | last;  // Block_Type = 0 (Raw)
        out.push_back(static_cast<uint8_t>(hdr & 0xFFu));
        out.push_back(static_cast<uint8_t>((hdr >> 8) & 0xFFu));
        out.push_back(static_cast<uint8_t>((hdr >> 16) & 0xFFu));
        out.insert(out.end(), payload.begin() + static_cast<std::ptrdiff_t>(off),
                   payload.begin() + static_cast<std::ptrdiff_t>(off + chunk));
        off += chunk;
    } while (off < payload.size());
    return out;
}

uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

std::string make_temp_path(const char* prefix) {
#if !defined(_WIN32)
    std::string tmpl = std::string("/tmp/") + prefix + "-XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    int fd = mkstemp(buf.data());
    if (fd >= 0) close(fd);
    return std::string(buf.data());
#else
    return std::string(prefix) + ".tmp";
#endif
}

void run_direct_file_suite(bool disable_aio, const char* label) {
    std::printf("[DirectFile - %s]\n", label);
    set_env_var("STRATA_AIO_DISABLE", disable_aio ? "1" : "0");
    set_env_var("STRATA_IO_THREADS", "4");

    using strata::platform::Completion;
    using strata::platform::DirectFile;
    using strata::platform::ReadReq;

    // Allocation edge cases
    check(DirectFile::alloc_aligned(0) == nullptr, "alloc_aligned(0) returns nullptr");
    check(DirectFile::alloc_aligned((std::numeric_limits<size_t>::max)()) == nullptr,
          "alloc_aligned(SIZE_MAX) returns nullptr without overflow");
    DirectFile::free_aligned(nullptr);

    void* huge_buf = DirectFile::alloc_aligned(2ull << 20);
    check(huge_buf != nullptr && (reinterpret_cast<uintptr_t>(huge_buf) % DirectFile::alignment()) == 0,
          "alloc_aligned(2 MiB) succeeds and is aligned");
    DirectFile::free_aligned(huge_buf);

    const std::string path = make_temp_path("strata-r52-s8-dio");
    // 10 full 4 KiB pages + 333-byte EOF tail
    constexpr size_t kFullPages = 10;
    constexpr size_t kTail = 333;
    constexpr size_t kTotalBytes = kFullPages * 4096 + kTail;
    std::vector<uint8_t> expected(kTotalBytes);
    for (size_t i = 0; i < kTotalBytes; ++i) {
        expected[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    {
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(expected.data()), static_cast<std::streamsize>(expected.size()));
    }

    DirectFile df;
    std::string err;
    check(df.open(path, err), "DirectFile::open succeeds");
    check(df.size() == kTotalBytes, "DirectFile::size matches written file");
    const uint32_t align = df.sector_alignment();
    check(align >= 4096u && (align & (align - 1u)) == 0u, "sector_alignment is power-of-two >= 4096");

    constexpr size_t kBufPages = 16;
    uint8_t* buf = static_cast<uint8_t*>(DirectFile::alloc_aligned(kBufPages * 4096));
    check(buf != nullptr, "alloc_aligned(64 KiB) succeeds");

    // Zero-byte, null, unaligned, and reserved tag guards
    check(df.submit_batch(nullptr, 0, err) == 0, "submit_batch(nullptr, 0) returns 0");
    check(df.submit_batch(nullptr, -1, err) == 0, "submit_batch(nullptr, -1) returns 0");
    check(df.submit_batch(nullptr, 1, err) == 0, "submit_batch(nullptr, 1) rejected");
    check(!df.submit(0, buf, 0, 1, err), "zero-length read rejected");
    check(!df.submit(0, nullptr, 4096, 2, err), "null buffer read rejected");
    check(!df.submit(1, buf, 4096, 3, err), "unaligned offset rejected");
    check(!df.submit(0, buf + 1, 4096, 4, err), "unaligned buffer rejected");
    check(!df.submit(0, buf, 4095, 5, err), "unaligned length rejected");
    check(!df.submit(0, buf, 4096, DirectFile::WAKE_TAG, err), "WAKE_TAG rejected");

    // Coalesced batch: 6 contiguous pages [0..5], then 1 non-contiguous page [9], then 4 contiguous pages [8..11]
    // straddling EOF (page 10 = 333 B, page 11 = 0 B)!
    std::memset(buf, 0xCC, kBufPages * 4096);
    std::vector<ReadReq> batch;
    for (uint32_t i = 0; i < 6; ++i) {
        batch.push_back(ReadReq{static_cast<uint64_t>(i) * 4096u, buf + i * 4096u, 4096u, 100u + i});
    }
    // Non-contiguous single read at page 9 -> buf page 6
    batch.push_back(ReadReq{9ull * 4096u, buf + 6 * 4096u, 4096u, 200u});
    // Contiguous 4-page run [8..11] into buf pages [7..10] straddling EOF
    for (uint32_t i = 0; i < 4; ++i) {
        batch.push_back(ReadReq{static_cast<uint64_t>(8u + i) * 4096u, buf + (7u + i) * 4096u, 4096u, 300u + i});
    }

    const int queued = df.submit_batch(batch.data(), static_cast<int>(batch.size()), err);
    check(queued == static_cast<int>(batch.size()), "mixed coalesced + single batch queues all 11 requests");

    // Drain in small max=2 steps to verify coalesced overflow queuing and 1:1 completion delivery
    std::vector<Completion> comps;
    comps.reserve(batch.size());
    while (comps.size() < batch.size()) {
        Completion tmp[2];
        const int n = df.wait(tmp, 2, 5000);
        if (n <= 0) break;
        for (int i = 0; i < n; ++i) comps.push_back(tmp[i]);
    }
    check(comps.size() == batch.size(), "received exact 1:1 completion count (11) when draining max=2");

    bool all_ok = true;
    for (const Completion& c : comps) {
        if (!c.ok) all_ok = false;
        if (c.tag >= 100u && c.tag < 106u) {
            if (c.bytes != 4096u) all_ok = false;
        } else if (c.tag == 200u) {
            if (c.bytes != 4096u) all_ok = false;
        } else if (c.tag == 300u || c.tag == 301u) {
            if (c.bytes != 4096u) all_ok = false;
        } else if (c.tag == 302u) {
            if (c.bytes != kTail) all_ok = false;
        } else if (c.tag == 303u) {
            if (c.bytes != 0u) all_ok = false;
        } else {
            all_ok = false;
        }
    }
    check(all_ok, "all coalesced/EOF/past-EOF completions have exact byte counts");

    // Verify byte-for-byte data parity
    bool data_ok = (std::memcmp(buf, expected.data(), 6 * 4096) == 0) &&
                   (std::memcmp(buf + 6 * 4096, expected.data() + 9 * 4096, 4096) == 0) &&
                   (std::memcmp(buf + 7 * 4096, expected.data() + 8 * 4096, 2 * 4096 + kTail) == 0);
    check(data_ok, "coalesced read payload matches file bytes identically");

    // Mixed wake + coalesced batch
    std::vector<ReadReq> wake_batch;
    for (uint32_t i = 0; i < 4; ++i) {
        wake_batch.push_back(ReadReq{static_cast<uint64_t>(i) * 4096u, buf + i * 4096u, 4096u, 500u + i});
    }
    check(df.submit_batch(wake_batch.data(), 4, err) == 4, "coalesced batch with concurrent wake queued");
    df.wake();
    int got_reads = 0, got_wakes = 0;
    for (int iter = 0; iter < 16 && (got_reads < 4 || got_wakes < 1); ++iter) {
        Completion tmp[3];
        const int n = df.wait(tmp, 3, 5000);
        for (int i = 0; i < n; ++i) {
            if (tmp[i].tag == DirectFile::WAKE_TAG) ++got_wakes;
            else if (tmp[i].tag >= 500u && tmp[i].tag < 504u && tmp[i].ok && tmp[i].bytes == 4096u) ++got_reads;
        }
    }
    check(got_reads == 4 && got_wakes == 1, "coalesced batch + wake delivered 4 reads + 1 wake");

    df.close();
    check(!df.is_open(), "DirectFile::close marks closed");
    check(!df.submit(0, buf, 4096, 1, err), "submit on closed DirectFile rejected");

    DirectFile::free_aligned(buf);
#if !defined(_WIN32)
    unlink(path.c_str());
#endif
    set_env_var("STRATA_AIO_DISABLE", nullptr);
    set_env_var("STRATA_IO_THREADS", nullptr);
}

void test_memory_helpers() {
    std::printf("[Platform Memory Helpers]\n");

    const uint64_t phys = strata::platform::total_physical_memory();
    check(phys > 0, "total_physical_memory() returns non-zero");
    check(strata::platform::total_physical_memory() == phys, "total_physical_memory() cached value is stable");

    // Dynamic env parsing (proves no static const getenv and no raw atoi)
    set_env_var("STRATA_READ_AHEAD", nullptr);
    check(strata::platform::read_ahead_enabled(), "read_ahead_enabled() defaults true when unset");
    set_env_var("STRATA_READ_AHEAD", "");
    check(strata::platform::read_ahead_enabled(), "read_ahead_enabled() true when empty");
    set_env_var("STRATA_READ_AHEAD", "0");
    check(!strata::platform::read_ahead_enabled(), "read_ahead_enabled() false when STRATA_READ_AHEAD=0");
    set_env_var("STRATA_READ_AHEAD", "1");
    check(strata::platform::read_ahead_enabled(), "read_ahead_enabled() true when STRATA_READ_AHEAD=1");
    set_env_var("STRATA_READ_AHEAD", "invalid_text");
    check(strata::platform::read_ahead_enabled(), "read_ahead_enabled() safely defaults true on non-numeric string");
    set_env_var("STRATA_READ_AHEAD", "999999999999999999999999999999");
    check(strata::platform::read_ahead_enabled(), "read_ahead_enabled() handles strtol ERANGE safely");
    set_env_var("STRATA_READ_AHEAD", nullptr);

    // Zero-byte and null guards
    auto r0 = strata::platform::lock_resident(nullptr, 4096);
    check(!r0.ok && r0.locked_bytes == 0, "lock_resident(nullptr, 4096) rejected");
    std::vector<uint8_t> small_buf(8192, 0xAB);
    auto r1 = strata::platform::lock_resident(small_buf.data(), 0);
    check(!r1.ok && r1.locked_bytes == 0, "lock_resident(buf, 0) rejected");

    // Hard 0-SSD swap safety guard: >= physical RAM unconditionally refused
    auto r_big = strata::platform::lock_resident(small_buf.data(), phys);
    check(!r_big.ok && r_big.note.find("swap thrash") != std::string::npos,
          "lock_resident(>= phys RAM) unconditionally refused for 0-SSD safety");

    // Opt-in STRATA_HOST_PIN_CAP_ENFORCE=1 guard
    {
        const uint64_t over_cap = (phys / 4) * 3 + (1ull << 20);
        if (over_cap < phys) {
            set_env_var("STRATA_HOST_PIN_CAP_ENFORCE", "1");
            auto r_cap = strata::platform::lock_resident(small_buf.data(), over_cap);
            check(!r_cap.ok && r_cap.note.find("safe DDR5 pin cap") != std::string::npos,
                  "STRATA_HOST_PIN_CAP_ENFORCE=1 blocks requests above safe cap");
            set_env_var("STRATA_HOST_PIN_CAP_ENFORCE", nullptr);
        }
    }

    // lock_resident_ranges guards
    auto r_empty = strata::platform::lock_resident_ranges({{nullptr, 4096}, {small_buf.data(), 0}});
    check(!r_empty.ok && r_empty.locked_bytes == 0, "lock_resident_ranges ignores null/zero entries");
    auto r_ovf = strata::platform::lock_resident_ranges({
        {small_buf.data(), (std::numeric_limits<uint64_t>::max)()},
        {small_buf.data(), 1u},
    });
    check(!r_ovf.ok && r_ovf.note.find("overflow") != std::string::npos,
          "lock_resident_ranges catches uint64 sum overflow");

    // unlock_resident null/zero safety
    strata::platform::unlock_resident(nullptr, 4096);
    strata::platform::unlock_resident(small_buf.data(), 0);

    // advise_willneed zero-byte, null, bad-fd, and large-range swap-safety clamp checks
    strata::platform::advise_willneed(nullptr, 4096);
    strata::platform::advise_willneed(small_buf.data(), 0);
    strata::platform::advise_willneed(small_buf.data(), small_buf.size());
    strata::platform::advise_willneed(-1, 0, 4096);

#if !defined(_WIN32)
    const std::string fpath = make_temp_path("strata-r52-s8-adv");
    {
        std::ofstream ofs(fpath, std::ios::binary);
        std::vector<uint8_t> zeros(64u << 10, 0x55);
        ofs.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(zeros.size()));
    }
    int fd = ::open(fpath.c_str(), O_RDONLY | O_CLOEXEC);
    check(fd >= 0, "opened temp file for fd advise_willneed test");
    if (fd >= 0) {
        strata::platform::advise_willneed(fd, 0, 0);
        strata::platform::advise_willneed(fd, 0, 64u << 10);
        // Oversized hint (exceeding RAM) must clamp cleanly without overflow or stall
        strata::platform::advise_willneed(fd, 0, (std::numeric_limits<uint64_t>::max)());
        ::close(fd);
    }
    unlink(fpath.c_str());

    const auto io = strata::platform::proc_io_sample();
    check(io.valid, "proc_io_sample() valid on Linux");
#endif
}

void build_synthetic_strata_file(const std::string& path, bool layout_16k, bool streaming_zstd,
                                 strata::artifact::StrataProfile profile, const std::string& manifest,
                                 const std::vector<strata::artifact::StrataExpertEntry>& experts,
                                 const std::vector<uint16_t>& vram_order,
                                 const std::vector<uint8_t>& sec4_payload) {
    using namespace strata::artifact;
    const uint64_t page = layout_16k ? STRATA_PAGE_SIZE_16K : STRATA_PAGE_SIZE;
    const size_t table_off = layout_16k ? STRATA_TABLE_OFFSET_16K : STRATA_TABLE_OFFSET_4K;

    const std::vector<uint8_t> s0 = make_zstd_raw_frame(manifest, !streaming_zstd);
    const bool has_order = !vram_order.empty();
    std::vector<uint8_t> s3;
    s3.resize(experts.size() * sizeof(StrataExpertEntry) + (has_order ? vram_order.size() * sizeof(uint16_t) : 0));
    if (!experts.empty()) {
        std::memcpy(s3.data(), experts.data(), experts.size() * sizeof(StrataExpertEntry));
    }
    if (has_order) {
        std::memcpy(s3.data() + experts.size() * sizeof(StrataExpertEntry), vram_order.data(),
                    vram_order.size() * sizeof(uint16_t));
    }
    const uint64_t s3_len_on_disk = layout_16k ? align_up(s3.size(), page) : s3.size();

    const uint64_t off0 = page;
    const uint64_t off3 = align_up(off0 + s0.size(), page);
    const uint64_t off4 = align_up(off3 + s3_len_on_disk, page);
    const uint64_t total_size = align_up(off4 + sec4_payload.size(), page);

    std::vector<uint8_t> file(static_cast<size_t>(total_size), 0);
    const uint8_t magic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0x00, 0x01};
    std::memcpy(file.data(), magic, 8);
    const uint32_t flags = 1u;
    const uint16_t prof = static_cast<uint16_t>(profile);
    const uint16_t nsec = STRATA_NUM_SECTIONS;
    std::memcpy(file.data() + 8, &flags, 4);
    std::memcpy(file.data() + 12, &prof, 2);
    std::memcpy(file.data() + 14, &nsec, 2);

    StrataSectionEntry secs[STRATA_NUM_SECTIONS]{};
    for (uint32_t i = 0; i < STRATA_NUM_SECTIONS; ++i) secs[i].section_id = i;
    secs[0].file_offset = off0;
    secs[0].byte_length = s0.size();
    secs[3].file_offset = off3;
    secs[3].byte_length = s3_len_on_disk;
    secs[3].flags = has_order ? 1u : 0u;
    secs[4].file_offset = off4;
    secs[4].byte_length = sec4_payload.size();

    std::memcpy(file.data() + table_off, secs, sizeof(secs));
    std::memcpy(file.data() + off0, s0.data(), s0.size());
    if (!s3.empty()) std::memcpy(file.data() + off3, s3.data(), s3.size());
    if (!sec4_payload.empty()) {
        std::memcpy(file.data() + off4, sec4_payload.data(), sec4_payload.size());
    }

    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
}

void test_strata_reader() {
    std::printf("[StrataFileReader - O(1) Index Parity, Coalesced Section 3 & Buffer Reuse]\n");
    using namespace strata::artifact;

    const std::string manifest =
        "{"
        "\"nested\":{\"arch\":\"nested_trap\",\"num_physical_layers\":999,\"escaped\":\"nope\"},"
        "\"arch\":\"qwen35_moe\","
        "\"escaped_title\":\"hello \\\"world\\\" \\\\ path\","
        "\"num_physical_layers\":2,"
        "\"num_experts_per_layer\":3,"
        "\"zero_val\":0,"
        "\"max_u64\":18446744073709551615,"
        "\"overflow_u64\":18446744073709551616,"
        "\"neg_val\":-5,"
        "\"flag_bool\":true,"
        "\"dup_key\":\"first_wins\","
        "\"dup_key\":\"second_ignored\","
        "\"mixed_dup\":123,"
        "\"mixed_dup\":\"should_not_match_string\","
        "\"chat_template\":\"" + std::string(4096, 'T') + "\""
        "}";

    std::vector<uint8_t> sec4(16384);
    for (size_t i = 0; i < sec4.size(); ++i) sec4[i] = static_cast<uint8_t>((i * 29u + 3u) & 0xFFu);

    std::vector<StrataExpertEntry> experts(6);
    std::vector<uint16_t> order(6);
    for (size_t i = 0; i < 6; ++i) {
        experts[i] = {};
        experts[i].expert_id = static_cast<uint16_t>(i);
        experts[i].body_offset = static_cast<uint64_t>(i * 2048u);
        experts[i].body_bytes = (i == 5) ? 0u : static_cast<uint32_t>(1024u + i * 256u);
        order[i] = static_cast<uint16_t>(5u - i);
    }

    // Test both 4 KiB layout (known ZSTD FCS) and 16 KiB layout (streaming ZSTD fallback)
    for (int mode = 0; mode < 2; ++mode) {
        const bool is_16k = (mode == 1);
        const std::string path = make_temp_path(is_16k ? "strata-r52-s8-16k" : "strata-r52-s8-4k");
        build_synthetic_strata_file(path, is_16k, is_16k, StrataProfile::Tiered, manifest, experts, order, sec4);

        StrataFileReader rd;
        std::string err;
        check(rd.open(path, err), is_16k ? "open 16 KiB layout + streaming ZSTD succeeds"
                                         : "open 4 KiB layout + known-size ZSTD succeeds");
        check(rd.header().layout == (is_16k ? StrataLayout::Page16K : StrataLayout::Page4K),
              "detected layout matches file format");
        check(rd.expert_directory().size() == 6 && rd.vram_load_order().size() == 6,
              "Section 3 coalesced read loaded 6 experts + 6 vram_load_order entries");
        bool sec3_match = true;
        for (size_t i = 0; i < 6; ++i) {
            if (std::memcmp(&rd.expert_directory()[i], &experts[i], sizeof(StrataExpertEntry)) != 0 ||
                rd.vram_load_order()[i] != order[i]) {
                sec3_match = false;
            }
        }
        check(sec3_match, "Section 3 experts and vram_load_order match bit-for-bit");
        check(!rd.is_vision_shard(), "non-vision shard reports is_vision_shard() == false");

        // Exhaustive parity check against strata_manifest_top_value()
        const char* keys[] = {
            "arch", "escaped_title", "num_physical_layers", "num_experts_per_layer",
            "zero_val", "max_u64", "overflow_u64", "neg_val", "flag_bool",
            "dup_key", "mixed_dup", "chat_template", "absent_key", "nested", "escaped"
        };
        bool str_parity = true;
        bool uint_parity = true;
        for (const char* k : keys) {
            std::string got_s, ref_s;
            const bool got_ok = rd.manifest_top_string(k, got_s);
            const bool ref_ok = strata_manifest_top_value(rd.manifest_json(), k, true, ref_s);
            if (got_ok != ref_ok || (got_ok && got_s != ref_s)) str_parity = false;

            uint64_t got_u = 0;
            const bool got_uok = rd.manifest_top_uint(k, got_u);
            std::string ref_t;
            bool ref_uok = false;
            uint64_t ref_u = 0;
            if (strata_manifest_top_value(rd.manifest_json(), k, false, ref_t) && !ref_t.empty() && ref_t[0] != '-') {
                errno = 0;
                char* end = nullptr;
                const unsigned long long v = std::strtoull(ref_t.c_str(), &end, 10);
                if (errno != ERANGE && end != ref_t.c_str() && *end == '\0') {
                    ref_uok = true;
                    ref_u = static_cast<uint64_t>(v);
                }
            }
            if (got_uok != ref_uok || (got_uok && got_u != ref_u)) uint_parity = false;
        }
        check(str_parity, "O(1) manifest_top_string 100% parity with strata_manifest_top_value");
        check(uint_parity, "O(1) manifest_top_uint 100% parity with strata_manifest_top_value");

        // Null key guard
        std::string tmp_s;
        uint64_t tmp_u = 0;
        check(!rd.manifest_top_string(nullptr, tmp_s) && !rd.manifest_top_uint(nullptr, tmp_u),
              "null key returns false safely");

        // Reuse output vector across growing, shrinking, and zero-byte expert reads
        std::vector<uint8_t> body;
        bool body_ok = true;
        for (size_t idx : {size_t{4}, size_t{0}, size_t{3}, size_t{5}, size_t{2}}) {
            if (!rd.read_expert_body(idx, body, err)) {
                body_ok = false;
                break;
            }
            if (body.size() != experts[idx].body_bytes) {
                body_ok = false;
                break;
            }
            if (!body.empty() &&
                std::memcmp(body.data(), sec4.data() + experts[idx].body_offset, body.size()) != 0) {
                body_ok = false;
                break;
            }
        }
        check(body_ok, "read_expert_body buffer reuse (grow/shrink/zero-byte) matches bit-for-bit");
        check(!rd.read_expert_body(6, body, err), "read_expert_body OOB index rejected");
        check(rd.read_at(0, nullptr, 0, err), "read_at zero-byte guard returns true");
        check(!rd.read_at(0, nullptr, 16, err), "read_at null buffer with non-zero bytes rejected");
        check(!rd.read_at(rd.file_size() + 1, body.data(), 1, err), "read_at past EOF rejected");

        rd.close();
        check(!rd.is_open(), "close() marks reader closed");
        check(!rd.manifest_top_string("arch", tmp_s) && !rd.manifest_top_uint("zero_val", tmp_u),
              "post-close manifest lookups return false");
#if !defined(_WIN32)
        unlink(path.c_str());
#endif
    }

    // Vision shard detection via manifest arch
    {
        const std::string vpath = make_temp_path("strata-r52-s8-vis");
        build_synthetic_strata_file(vpath, false, false, StrataProfile::Tiered,
                                    "{\"arch\":\"inkling2_vision\"}", {}, {}, {});
        StrataFileReader rd;
        std::string err;
        check(rd.open(vpath, err) && rd.is_vision_shard(),
              "is_vision_shard() detects inkling2_vision via O(1) index");
        rd.close();
#if !defined(_WIN32)
        unlink(vpath.c_str());
#endif
    }
}

}  // namespace

int main() {
    run_direct_file_suite(false, "Linux AIO");
    run_direct_file_suite(true, "POSIX Pool Fallback");
    test_memory_helpers();
    test_strata_reader();

    if (g_failures != 0) {
        std::printf("\nFAILED: %d check(s) failed.\n", g_failures);
        return 1;
    }
    std::printf("\nALL CHECKS PASSED.\n");
    return 0;
}
