from concurrent.futures import ThreadPoolExecutor
import functools
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
ENGINE_INCLUDE = REPO_ROOT / "engine" / "include"


@functools.lru_cache(maxsize=4)
def _compiler_supports_sanitizers(gpp: str | None) -> bool:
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


MEDIA_CACHE_CPP = r"""
#include "strata/program/media_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

bool expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "media_cache_test FAIL: %s\n", msg);
        return false;
    }
    return true;
}

strata::program::MediaBlock make_block(float base, int64_t nx = 2, int64_t ny = 1, int64_t dim = 2) {
    strata::program::MediaBlock b;
    b.nx = nx;
    b.ny = ny;
    b.n_rows = nx * ny;
    b.dim = dim;
    std::vector<float> vals(static_cast<size_t>(b.n_rows * b.dim));
    for (size_t i = 0; i < vals.size(); ++i) vals[i] = base + static_cast<float>(i);
    b.rows = std::make_shared<const std::vector<float>>(std::move(vals));
    return b;
}

}  // namespace

int main() {
    using namespace strata::program;

    // 1. ENC / ENCM / ENCB / ENCMB command parsing
    if (!expect(is_enc_command("ENC a.png a.sve") &&
                is_enc_command("ENCM a.png a.sve") &&
                is_enc_command("ENCB 1024 256 a.png a.sve") &&
                is_enc_command("ENCMB 1024 256 a.png a.sve") &&
                !is_enc_command("GENI 1 2 3") &&
                !is_enc_command("ENC"),
                "is_enc_command classification")) return 1;

    EncCommand cmd;
    std::string err;
    if (!expect(parse_enc_command("ENCMB 2048 512 in1.png out1.sve in2.png out2.sve", cmd, err),
                "parse ENCMB 2 jobs")) return 1;
    if (!expect(cmd.retain && cmd.has_budget && cmd.max_tokens == 2048 && cmd.min_tokens == 512 &&
                cmd.jobs.size() == 2 && cmd.jobs[0].first == "in1.png" && cmd.jobs[1].second == "out2.sve",
                "ENCMB fields")) return 1;

    if (!expect(!parse_enc_command("ENC odd.png", cmd, err), "reject odd path count")) return 1;
    if (!expect(!parse_enc_command("ENCB 100 200 a.png a.sve", cmd, err), "reject min > max")) return 1;
    if (!expect(!parse_enc_command("ENCB 0 0 a.png a.sve", cmd, err), "reject max <= 0")) return 1;
    if (!expect(!parse_enc_command("BAD a.png a.sve", cmd, err), "reject unknown verb")) return 1;

    // 2. Bounded LRU budget: hit, miss, LRU refresh, eviction, immutable shared_ptr ownership
    constexpr size_t kBlockBytes = 4 * sizeof(float);  // 16 bytes
    MediaCache cache(2 * kBlockBytes);
    if (!expect(cache.budget() == 2 * kBlockBytes && cache.bytes() == 0 && cache.size() == 0,
                "initial cache state")) return 1;

    // Reject null / empty / oversized blocks
    MediaBlock null_blk;
    if (!expect(cache.put(null_blk).empty(), "reject null rows")) return 1;
    MediaBlock empty_blk;
    empty_blk.rows = std::make_shared<const std::vector<float>>();
    if (!expect(cache.put(empty_blk).empty(), "reject empty rows")) return 1;
    if (!expect(cache.put(make_block(1.0f, 4, 2, 2)).empty(), "reject block exceeding budget")) return 1;

    const std::string h1 = cache.put(make_block(1.0f));
    const std::string h2 = cache.put(make_block(10.0f));
    if (!expect(!h1.empty() && !h2.empty() && h1 != h2 && cache.size() == 2 && cache.bytes() == 2 * kBlockBytes,
                "inserted h1 and h2 within budget")) return 1;

    // Hold shared_ptr to h2 before it is evicted
    MediaBlock held_h2;
    if (!expect(cache.get(h2, held_h2) && (*held_h2.rows)[0] == 10.0f, "hit h2")) return 1;

    // Refresh h1 so h2 becomes LRU victim
    MediaBlock got1;
    if (!expect(cache.get(h1, got1) && (*got1.rows)[0] == 1.0f, "hit h1 refreshes LRU")) return 1;

    const std::string h3 = cache.put(make_block(20.0f));  // must evict h2
    MediaBlock tmp;
    if (!expect(!h3.empty() && cache.evictions() == 1 && cache.size() == 2 && cache.bytes() == 2 * kBlockBytes,
                "h3 evicted 1 entry and stayed within budget")) return 1;
    if (!expect(!cache.get(h2, tmp) && cache.get(h1, tmp) && cache.get(h3, tmp),
                "h2 evicted, h1 and h3 retained")) return 1;
    if (!expect((*held_h2.rows)[0] == 10.0f && (*held_h2.rows)[3] == 13.0f,
                "held shared_ptr survives eviction intact")) return 1;

    // 3. Content-hash caching & deduplication
    const std::string payload_a = "image_bytes_alpha";
    const std::string payload_b = "image_bytes_beta";
    const std::string payload_c = "image_bytes_gamma";
    const uint64_t hash_a = media_content_hash(payload_a.data(), payload_a.size());
    const uint64_t hash_b = media_content_hash(payload_b.data(), payload_b.size());
    const uint64_t hash_c = media_content_hash(payload_c.data(), payload_c.size());
    if (!expect(hash_a != hash_b && hash_b != hash_c, "distinct content hashes")) return 1;

    cache.clear();
    if (!expect(cache.size() == 0 && cache.bytes() == 0, "clear resets size and bytes")) return 1;

    const std::string ha1 = cache.put_hashed(hash_a, make_block(100.0f));
    const std::string ha2 = cache.put_hashed(hash_a, make_block(999.0f));  // dedup hit!
    if (!expect(!ha1.empty() && ha1 == ha2 && cache.size() == 1 && cache.bytes() == kBlockBytes,
                "put_hashed deduplicates identical hash")) return 1;

    const std::string hb = cache.put_hashed(hash_b, make_block(200.0f));
    std::string found_id;
    MediaBlock found_blk;
    if (!expect(cache.get_by_hash(hash_a, found_id, found_blk) && found_id == ha1 && (*found_blk.rows)[0] == 100.0f,
                "get_by_hash hit refreshes hash_a")) return 1;

    // Inserting hash_c evicts hash_b (and cleans hash_b from hash_index_)
    const std::string hc = cache.put_hashed(hash_c, make_block(300.0f));
    if (!expect(!hc.empty() && !cache.get_by_hash(hash_b, found_id, found_blk) &&
                cache.get_by_hash(hash_a, found_id, found_blk) &&
                cache.get_by_hash(hash_c, found_id, found_blk),
                "eviction removes stale hash_index entry")) return 1;

    // 4. SVM1 manifest & legacy SVE1 reader
    const auto dir = std::filesystem::temp_directory_path() / "strata_repo_media_cache_test";
    std::filesystem::create_directories(dir);
    const auto svm_ok = dir / "ok.svm";
    {
        std::ofstream f(svm_ok, std::ios::binary);
        f << "SVM1\n" << ha1 << "\r\n\n" << hc << "\n";
    }
    std::vector<MediaBlock> blocks;
    if (!expect(read_geni_media_file(svm_ok.string(), 2, cache, blocks, err) &&
                blocks.size() == 2 && (*blocks[0].rows)[0] == 100.0f && (*blocks[1].rows)[0] == 300.0f,
                "SVM1 manifest resolves handles")) return 1;

    const auto svm_miss = dir / "miss.svm";
    {
        std::ofstream f(svm_miss, std::ios::binary);
        f << "SVM1\n" << hb << "\n";
    }
    if (!expect(!read_geni_media_file(svm_miss.string(), 2, cache, blocks, err) &&
                err == "media cache miss",
                "SVM1 evicted handle reports media cache miss")) return 1;

    const auto sve_ok = dir / "legacy.sve";
    {
        std::ofstream f(sve_ok, std::ios::binary);
        int32_t hdr[5] = {kSve1Magic, 2, 2, 1, 2};
        float vals[4] = {3.0f, 4.0f, 5.0f, 6.0f};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }
    if (!expect(read_geni_media_file(sve_ok.string(), 2, cache, blocks, err) &&
                blocks.size() == 1 && (*blocks[0].rows)[0] == 3.0f && blocks[0].nx == 2 && blocks[0].ny == 1,
                "legacy SVE1 file reader")) return 1;
    if (!expect(!read_geni_media_file(sve_ok.string(), 4, cache, blocks, err),
                "SVE1 rejects mismatched expected_dim")) return 1;

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    std::printf("MEDIA_CACHE_TEST_OK (%d checks)\n", g_checks);
    return 0;
}
"""


MESSAGE_BOUNDARY_CPP = r"""
#include "strata/program/message_boundary.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int g_checks = 0;

bool expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "message_boundary_ext_test FAIL: %s\n", msg);
        return false;
    }
    return true;
}

}  // namespace

int main() {
    using namespace strata::program;

    // 1. Existing message_checkpoint_boundary backward compatibility
    constexpr int64_t turn_tok = 248045;
    std::vector<int64_t> ids(33100, 7);
    ids[0] = ids[12] = ids[32800] = ids[33000] = turn_tok;
    if (!expect(message_checkpoint_boundary(ids, 0, 33000, turn_tok) == 32800, "existing checkpoint hit")) return 1;
    if (!expect(message_checkpoint_boundary(ids, 32800, 33000, turn_tok) == -1, "resume at checkpoint returns -1")) return 1;

    // 2. last_turn_boundary & root_turn_boundary (int64_t and uint32_t)
    std::vector<uint32_t> turns = {10, 1, 2, 10, 99, 3, 10, 4, 5};
    if (!expect(last_turn_boundary(turns, 0, 10, -1) == 6, "last_turn_boundary without tail_role")) return 1;
    if (!expect(last_turn_boundary(turns, 0, 10, 99) == 3, "last_turn_boundary steps back to tail_role")) return 1;
    if (!expect(root_turn_boundary(turns, 9, 10, 3) == 3, "root_turn_boundary hits >= minimum")) return 1;
    if (!expect(root_turn_boundary(turns, 9, 10, 4) == -1, "root_turn_boundary rejects < minimum")) return 1;

    // 3. Single-image media_end_boundary & media_prefix_boundary
    struct ImgKey { int64_t start = 0; };
    constexpr int64_t kImgPad = 248056;
    constexpr int64_t kVidPad = 248057;

    std::vector<int64_t> one_img(40, 5);
    for (int i = 10; i < 20; ++i) one_img[i] = kImgPad;
    std::vector<ImgKey> k1 = {{10}};
    if (!expect(media_end_boundary(k1, one_img, kImgPad) == 20, "single image end boundary == 20")) return 1;
    if (!expect(media_prefix_boundary(k1, 0, 40) == -1, "single image has no pre-replacement prefix boundary")) return 1;

    // 4. Multi-image pre-replacement image prefix reuse scenario:
    // Request A has Image 1 at [10, 20) and Image 2 at [35, 50).
    // Checkpoint at media_prefix_boundary == 35 preserves Image 1 without splitting Image 2.
    // When Request B replaces Image 2 with Image 2' at [35, 60), the prefix [0, 35) is reused cleanly.
    std::vector<int64_t> req_a(80, 5);
    for (int i = 10; i < 20; ++i) req_a[i] = kImgPad;
    for (int i = 35; i < 50; ++i) req_a[i] = kImgPad;
    std::vector<ImgKey> k2 = {{10}, {35}};

    const int64_t pre_replace_cut = media_prefix_boundary(k2, 0, 80);
    const int64_t end_cut = media_end_boundary(k2, req_a, kImgPad);
    if (!expect(pre_replace_cut == 35, "multi-image prefix boundary cuts right before final image")) return 1;
    if (!expect(end_cut == 50, "multi-image end boundary == 50")) return 1;
    if (!expect(media_prefix_boundary(k2, 20, 80) == 35, "prefix boundary above floor 20")) return 1;
    if (!expect(media_prefix_boundary(k2, 35, 80) == -1, "prefix boundary requires at > floor")) return 1;
    if (!expect(media_prefix_boundary(k2, 0, 35) == -1, "prefix boundary requires at < below")) return 1;

    // 5. Video pad support & invalid boundary guards
    std::vector<int64_t> mixed_vid(40, 5);
    for (int i = 12; i < 16; ++i) mixed_vid[i] = kImgPad;
    for (int i = 16; i < 22; ++i) mixed_vid[i] = kVidPad;
    std::vector<ImgKey> kv = {{12}};
    if (!expect(media_end_boundary(kv, mixed_vid, kImgPad, kVidPad) == 22, "video_pad extends media_end_boundary")) return 1;
    if (!expect(media_end_boundary(std::vector<ImgKey>{}, mixed_vid, kImgPad) == -1, "empty imgs returns -1")) return 1;
    if (!expect(media_end_boundary(std::vector<ImgKey>{{999}}, mixed_vid, kImgPad) == -1, "oob start returns -1")) return 1;
    if (!expect(media_end_boundary(std::vector<ImgKey>{{0}}, mixed_vid, kImgPad) == -1, "non-pad start returns -1")) return 1;

    std::printf("MESSAGE_BOUNDARY_TEST_OK (%d checks)\n", g_checks);
    return 0;
}
"""


VISION_LOAN_CMD_CPP = r"""
#include "strata/program/vision_loan_cmd.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_checks = 0;

bool expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "vision_loan_cmd_test FAIL: %s\n", msg);
        return false;
    }
    return true;
}

struct MockVisionEncoder {
    bool is_staged = true;
    int64_t patch_sz = 14;
    int64_t merge_sz = 2;
    bool fail_attach = false;
    bool throw_encode = false;
    int64_t out_dim = 4;

    int attach_calls = 0;
    int detach_calls = 0;
    int encode_calls = 0;

    bool staged() const { return is_staged; }
    int64_t patch() const { return patch_sz; }
    int64_t merge() const { return merge_sz; }

    std::vector<uint64_t> staged_block_sizes(int64_t max_patches) const {
        return {static_cast<uint64_t>(max_patches) * 64ull, 1024ull};
    }

    bool attach(void* /*stream*/, const std::vector<std::pair<uint8_t*, uint64_t>>& /*spans*/,
                int64_t /*max_patches*/, std::string& err) {
        ++attach_calls;
        if (fail_attach) {
            err = "mock attach failure";
            return false;
        }
        return true;
    }

    void detach() { ++detach_calls; }

    strata::program::VisionLoanOut encode(const float* /*rgb*/, int64_t w, int64_t h) {
        ++encode_calls;
        if (throw_encode) throw std::runtime_error("mock encode OOM");
        const int64_t align = patch_sz * merge_sz;
        strata::program::VisionLoanOut out;
        out.grid_w = w / align;
        out.grid_h = h / align;
        out.rows = out.grid_w * out.grid_h;
        out.dim = out_dim;
        out.main.resize(static_cast<size_t>(out.rows * out.dim));
        for (size_t i = 0; i < out.main.size(); ++i) {
            out.main[i] = static_cast<float>(encode_calls * 100) + static_cast<float>(i);
        }
        return out;
    }
};

}  // namespace

int main() {
    using namespace strata::program;

    const auto dir = std::filesystem::temp_directory_path() / "strata_repo_vision_loan_cmd_test";
    std::filesystem::create_directories(dir);
    const std::string out1 = (dir / "img1.sve").string();
    const std::string out2 = (dir / "img2.sve").string();

    // 1. Default opt-in OFF check
    VisionLoanCmd default_cmd;
    if (!expect(!default_cmd.enabled() && !VisionLoanCmdConfig{}.enabled,
                "VisionLoanCmd defaults to OFF")) return 1;

    MockVisionEncoder vis;
    MediaCache cache(1ull << 20);
    int prep_calls = 0;
    int borrow_calls = 0;
    int return_calls = 0;

    auto ok_prep = [&](const std::string& img_path, int64_t align, int64_t eff_min, int64_t eff_max,
                       VisionLoanSize& sz, std::vector<float>& rgb, std::string& err) -> bool {
        ++prep_calls;
        if (img_path == "bad.png") {
            err = "cannot decode bad.png";
            return false;
        }
        sz = vision_reader_size(56, 28, align, eff_min, eff_max);
        rgb.assign(static_cast<size_t>(sz.w * sz.h * 3), 0.5f);
        return true;
    };

    uint8_t dummy_arena[4096] = {};
    auto ok_borrow = [&](const std::vector<uint64_t>& /*blocks*/,
                         std::vector<std::pair<uint8_t*, uint64_t>>& spans,
                         void*& stream, std::string& /*err*/) -> bool {
        ++borrow_calls;
        spans = {{dummy_arena, sizeof(dummy_arena)}};
        stream = nullptr;
        return true;
    };
    auto ok_return = [&](std::string& /*err*/) -> bool {
        ++return_calls;
        return true;
    };

    // Calling execute while disabled must refuse without preprocessing or borrowing GPU memory
    VisionLoanCmdResult r_off = default_cmd.execute(
        "ENCM a.png " + out1, vis, true, cache, ok_prep, ok_borrow, ok_return);
    if (!expect(!r_off.ok && r_off.error.find("disabled") != std::string::npos &&
                prep_calls == 0 && borrow_calls == 0 && return_calls == 0,
                "disabled VisionLoanCmd refuses without touching GPU")) return 1;

    // 2. Enable opt-in & test batch ENCMB (single borrow/return cycle for 2 images + MediaCache retention)
    VisionLoanCmdConfig cfg;
    cfg.enabled = true;
    cfg.default_max_tokens = 256;
    cfg.default_min_tokens = 1;
    cfg.expected_embd = 4;
    VisionLoanCmd cmd(cfg);
    if (!expect(cmd.enabled(), "VisionLoanCmd enabled after opt-in")) return 1;

    // CPU-first prep failure must never borrow GPU memory
    VisionLoanCmdResult r_bad_img = cmd.execute(
        "ENCM a.png " + out1 + " bad.png " + out2, vis, true, cache, ok_prep, ok_borrow, ok_return);
    if (!expect(!r_bad_img.ok && r_bad_img.error.find("bad.png") != std::string::npos &&
                borrow_calls == 0 && return_calls == 0,
                "CPU-first prep failure avoids GPU loan")) return 1;

    // ENCB max_tokens > startup default_max_tokens rejected before prep or borrow
    prep_calls = 0;
    VisionLoanCmdResult r_over_cap = cmd.execute(
        "ENCMB 512 1 a.png " + out1, vis, true, cache, ok_prep, ok_borrow, ok_return);
    if (!expect(!r_over_cap.ok && r_over_cap.error.find("exceeds startup") != std::string::npos &&
                prep_calls == 0 && borrow_calls == 0,
                "ENCB over startup cap rejected early")) return 1;

    // Successful 2-image ENCMB batch in ONE loan cycle
    VisionLoanCmdResult r_ok = cmd.execute(
        "ENCMB 128 1 a.png " + out1 + " b.png " + out2, vis, true, cache, ok_prep, ok_borrow, ok_return);
    if (!expect(r_ok.ok && r_ok.replies.size() == 2 &&
                borrow_calls == 1 && return_calls == 1 &&
                vis.attach_calls == 1 && vis.detach_calls == 1 && vis.encode_calls == 2 &&
                cache.size() == 2,
                "2-image ENCMB runs in 1 borrow/return cycle and populates MediaCache")) return 1;

    // Extract media handles from replies and verify SVM1 manifest + SVE1 outputs
    auto extract_handle = [](const std::string& reply) -> std::string {
        const size_t pos = reply.find(" media=");
        return pos == std::string::npos ? std::string{} : reply.substr(pos + 7);
    };
    const std::string h1 = extract_handle(r_ok.replies[0]);
    const std::string h2 = extract_handle(r_ok.replies[1]);
    if (!expect(!h1.empty() && !h2.empty() && h1 != h2, "replies contain distinct media handles")) return 1;

    const auto svm_path = dir / "batch.svm";
    {
        std::ofstream f(svm_path, std::ios::binary);
        f << "SVM1\n" << h1 << "\n" << h2 << "\n";
    }
    std::vector<MediaBlock> resolved;
    std::string err;
    if (!expect(read_geni_media_file(svm_path.string(), 4, cache, resolved, err) &&
                resolved.size() == 2 && (*resolved[0].rows)[0] == 100.0f && (*resolved[1].rows)[0] == 200.0f,
                "SVM1 manifest resolves ENCMB cached handles")) return 1;

    std::vector<MediaBlock> from_sve1;
    if (!expect(read_geni_media_file(out1, 4, cache, from_sve1, err) &&
                from_sve1.size() == 1 && (*from_sve1[0].rows)[0] == 100.0f,
                "written SVE1 file matches encoded payload")) return 1;

    // 3. RAII LoanGuard cleanup on attach failure
    vis = MockVisionEncoder{};
    vis.fail_attach = true;
    borrow_calls = return_calls = 0;
    VisionLoanCmdResult r_att = cmd.execute(
        "ENC a.png " + out1, vis, true, cache, ok_prep, ok_borrow, ok_return);
    if (!expect(!r_att.ok && r_att.error == "mock attach failure" &&
                borrow_calls == 1 && vis.detach_calls == 1 && return_calls == 1,
                "LoanGuard detaches and returns on attach failure")) return 1;

    // 4. RAII LoanGuard cleanup on encode exception
    vis = MockVisionEncoder{};
    vis.throw_encode = true;
    borrow_calls = return_calls = 0;
    VisionLoanCmdResult r_exc = cmd.execute(
        "ENC a.png " + out1, vis, true, cache, ok_prep, ok_borrow, ok_return);
    if (!expect(!r_exc.ok && r_exc.error == "mock encode OOM" &&
                borrow_calls == 1 && vis.detach_calls == 1 && return_calls == 1,
                "LoanGuard detaches and returns on encode exception")) return 1;

    // 5. vision_dyn_ready == false returns no_room without borrowing
    vis = MockVisionEncoder{};
    borrow_calls = return_calls = 0;
    VisionLoanCmdResult r_not_ready = cmd.execute(
        "ENC a.png " + out1, vis, false, cache, ok_prep, ok_borrow, ok_return);
    if (!expect(!r_not_ready.ok && r_not_ready.error.find("no_room") != std::string::npos &&
                borrow_calls == 0 && return_calls == 0,
                "unloaded encoder returns no_room without borrowing")) return 1;

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    std::printf("VISION_LOAN_CMD_TEST_OK (%d checks)\n", g_checks);
    return 0;
}
"""




class TestXeStrataMediaCache(unittest.TestCase):
    gpp: str | None = None
    results: dict[str, tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str] | None, str]] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.gpp = shutil.which("g++")
        cls.results = {}
        if not cls.gpp:
            return
        use_san = _compiler_supports_sanitizers(cls.gpp)
        existing_test = REPO_ROOT / "engine" / "src" / "program" / "message_boundary_test.cpp"
        jobs: list[tuple[str, str]] = [
            ("test_xestrata_media_cache_bin", MEDIA_CACHE_CPP),
            ("test_xestrata_message_boundary_bin", MESSAGE_BOUNDARY_CPP),
            ("test_xestrata_vision_loan_cmd_bin", VISION_LOAN_CMD_CPP),
        ]
        if existing_test.is_file():
            jobs.insert(0, ("existing_message_boundary_test", existing_test.read_text(encoding="utf-8")))

        def _compile_and_run(name: str, src_code: str) -> tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str] | None, str]:
            with tempfile.TemporaryDirectory() as tmpdir:
                ext = ".exe" if os.name == "nt" else ""
                src_path = Path(tmpdir) / f"{name}.cpp"
                bin_path = Path(tmpdir) / f"{name}{ext}"
                src_path.write_text(src_code, encoding="utf-8")
                cmd = [
                    cls.gpp,
                    "-std=c++17",
                    "-O0" if use_san else "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{ENGINE_INCLUDE}",
                ]
                if use_san:
                    cmd.extend(["-fsanitize=address,undefined", "-fno-omit-frame-pointer"])
                cmd.extend([str(src_path), "-o", str(bin_path)])
                comp = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
                run = None
                if comp.returncode == 0 and not comp.stderr.strip():
                    run = subprocess.run([str(bin_path)], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
                return comp, run, " ".join(cmd)

        max_workers = min(len(jobs), max(2, os.cpu_count() or 2))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {name: pool.submit(_compile_and_run, name, src) for name, src in jobs}
            for name, fut in futs.items():
                cls.results[name] = fut.result()

    def _assert_cpp_result(self, name: str) -> str:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        comp, run, cmd_str = self.results[name]
        self.assertEqual(
            comp.returncode,
            0,
            f"g++ compilation failed for {name}:\n"
            f"CMD: {cmd_str}\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
        )
        self.assertEqual(
            comp.stderr.strip(),
            "",
            f"Expected zero compiler warnings, got:\n{comp.stderr}",
        )
        self.assertIsNotNone(run)
        assert run is not None
        self.assertEqual(
            run.returncode,
            0,
            f"C++ test binary {name} failed (rc={run.returncode}):\n"
            f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        return run.stdout

    def test_existing_message_boundary_backward_compat(self) -> None:
        existing_test = REPO_ROOT / "engine" / "src" / "program" / "message_boundary_test.cpp"
        self.assertTrue(existing_test.is_file(), f"Missing existing test: {existing_test}")
        stdout = self._assert_cpp_result("existing_message_boundary_test")
        self.assertIn("message_boundary_test OK", stdout)

    def test_media_cache_hit_miss_eviction_and_hash_asan_ubsan(self) -> None:
        stdout = self._assert_cpp_result("test_xestrata_media_cache_bin")
        self.assertIn("MEDIA_CACHE_TEST_OK", stdout)

    def test_message_boundary_image_prefix_reuse_asan_ubsan(self) -> None:
        stdout = self._assert_cpp_result("test_xestrata_message_boundary_bin")
        self.assertIn("MESSAGE_BOUNDARY_TEST_OK", stdout)

    def test_vision_loan_cmd_opt_in_and_raii_asan_ubsan(self) -> None:
        stdout = self._assert_cpp_result("test_xestrata_vision_loan_cmd_bin")
        self.assertIn("VISION_LOAN_CMD_TEST_OK", stdout)


if __name__ == "__main__":
    unittest.main()
