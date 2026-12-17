#!/usr/bin/env python3
"""Invariants and C++20 behavioral tests for Engine Mix Main, GGUF LoRA,
LongCtx YaRN/LeanSparse & Track 1-4 Runtime Facade.

Covers:
  - engine/src/mix/mix_main.cpp
  - engine/src/mix/mix_gguf_lora.hpp
  - engine/src/mix/mix_longctx_yarn_leansparse.hpp
  - engine/src/mix/mix_track1_4_runtime_facade.hpp
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

_DEFAULT_ROOT = Path(__file__).resolve().parent.parent
WORK_ROOT = Path(os.environ.get("STRATA_WORK_ROOT", str(_DEFAULT_ROOT))).resolve()
REPO_ROOT = Path(os.environ.get("STRATA_REPO_ROOT", str(WORK_ROOT))).resolve()
MIX_DIR = WORK_ROOT / "engine" / "src" / "mix"

OWNED_FILES = (
    "mix_main.cpp",
    "mix_gguf_lora.hpp",
    "mix_longctx_yarn_leansparse.hpp",
    "mix_track1_4_runtime_facade.hpp",
)

_CPP_HARNESS_SRC = r"""
#include "mix_longctx_yarn_leansparse.hpp"
#include "mix_gguf_lora.hpp"
#include "mix_track1_4_runtime_facade.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

static void write_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
static void write_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
static void write_f32(std::ofstream& f, float v)    { f.write(reinterpret_cast<const char*>(&v), 4); }
static void write_str(std::ofstream& f, const std::string& s) {
    write_u64(f, s.size());
    if (!s.empty()) f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

static std::string write_synthetic_lora_gguf(const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    assert(f.good());
    f.write("GGUF", 4);
    write_u32(f, 3u);       // version
    write_u64(f, 2u);       // n_tensors: blk.0.attn_q.weight.lora_a & .lora_b
    write_u64(f, 2u);       // n_kv: adapter.lora.alpha + override

    write_str(f, "adapter.lora.alpha");
    write_u32(f, 6u);       // F32
    write_f32(f, 16.0f);

    write_str(f, "blk.0.attn_q.alpha");
    write_u32(f, 6u);       // F32
    write_f32(f, 32.0f);

    // Tensor 0: lora_a [k_in=4, rank=2] F16 (16 bytes)
    write_str(f, "blk.0.attn_q.weight.lora_a");
    write_u32(f, 2u);
    write_u64(f, 4u);
    write_u64(f, 2u);
    write_u32(f, 1u);       // F16
    write_u64(f, 0u);       // offset 0

    // Tensor 1: lora_b [rank=2, n_out=4] F16 (16 bytes) at offset 32
    write_str(f, "blk.0.attn_q.weight.lora_b");
    write_u32(f, 2u);
    write_u64(f, 2u);
    write_u64(f, 4u);
    write_u32(f, 1u);       // F16
    write_u64(f, 32u);      // offset 32

    // Pad to 32-byte alignment
    const auto pos = static_cast<size_t>(f.tellp());
    const size_t pad = (32u - (pos % 32u)) % 32u;
    for (size_t i = 0; i < pad; ++i) f.put('\0');

    // Payload: 8 F16s + 16 pad bytes + 8 F16s
    const uint16_t a_val = strata::kernels::lm_head_lora::f16_bits_from_f32(0.5f);
    const uint16_t b_val = strata::kernels::lm_head_lora::f16_bits_from_f32(0.25f);
    for (int i = 0; i < 8; ++i) f.write(reinterpret_cast<const char*>(&a_val), 2);
    for (int i = 0; i < 16; ++i) f.put('\0');
    for (int i = 0; i < 8; ++i) f.write(reinterpret_cast<const char*>(&b_val), 2);
    f.close();
    return path;
}

int main(int argc, char** argv) {
    using namespace strata::mix;
    const std::string tmp_dir = (argc > 1) ? argv[1] : "/tmp";

    // 1. YaRN RoPE buffer reuse & precomputed cos/sin bit-exact parity
    YarnRopeConfig ycfg;
    ycfg.dim = 64;
    ycfg.orig_ctx = 262144;
    ycfg.target_ctx = 1048576;
    YarnRopeSchedule sched;
    compute_yarn_inv_freqs_into(ycfg, sched);
    const float* inv_ptr = sched.inv_freqs.data();
    compute_yarn_inv_freqs_into(ycfg, sched);
    assert(sched.inv_freqs.data() == inv_ptr);

    std::vector<float> v1(64), v2(64), cos_t(32), sin_t(32);
    for (size_t i = 0; i < 64; ++i) v1[i] = v2[i] = std::sin(static_cast<float>(i) * 0.41f) * 2.5f;
    apply_yarn_rope_inplace(v1.data(), 64, 77777u, sched, true);
    precompute_yarn_cos_sin(77777u, sched, cos_t.data(), sin_t.data(), true);
    apply_yarn_rope_precomputed_inplace(v2.data(), 64, cos_t.data(), sin_t.data());
    assert(std::memcmp(v1.data(), v2.data(), 64 * sizeof(float)) == 0);

    // 2. LeanSparseQuantizer INT8/INT4 _into buffer reuse & partial-scale tail zeroing
    for (size_t gs : {size_t{64}, size_t{7}, size_t{1}}) {
        std::vector<float> src(99);
        for (size_t i = 0; i < src.size(); ++i) src[i] = std::cos(static_cast<float>(i) * 0.23f) * 4.0f;
        src[0] = std::numeric_limits<float>::quiet_NaN();
        src[1] = std::numeric_limits<float>::infinity();

        QuantizedInt8Vector q8;
        LeanSparseQuantizer::quantize_int8_into(src.data(), src.size(), q8, gs);
        const int8_t* p8 = q8.data.data();
        LeanSparseQuantizer::quantize_int8_into(src.data(), src.size(), q8, gs);
        assert(q8.data.data() == p8);

        QuantizedInt4Vector q4;
        LeanSparseQuantizer::quantize_int4_into(src.data(), src.size(), q4, gs);
        const uint8_t* p4 = q4.packed.data();
        LeanSparseQuantizer::quantize_int4_into(src.data(), src.size(), q4, gs);
        assert(q4.packed.data() == p4);

        // Truncate scales to test tail zeroing
        auto q4_trunc = q4;
        if (q4_trunc.scales.size() > 1) q4_trunc.scales.resize(1);
        std::vector<float> out(src.size(), 999.0f);
        LeanSparseQuantizer::dequantize_int4_into(q4_trunc, out.data());
        for (size_t i = q4_trunc.group_size; i < out.size(); ++i) assert(out[i] == 0.0f);
    }

    // 3. ColdRopeProtectedKvCodec encode_cold_into / decode_cold_into bit-exactness
    float kv[256];
    for (size_t i = 0; i < 256; ++i) kv[i] = std::sin(static_cast<float>(i) * 0.17f) * 1.9f;
    const auto enc1 = ColdRopeProtectedKvCodec::encode_cold(kv);
    ColdKvCompressedVector enc2{};
    ColdRopeProtectedKvCodec::encode_cold_into(kv, enc2);
    assert(std::memcmp(&enc1, &enc2, sizeof(enc1)) == 0);
    const auto dec1 = ColdRopeProtectedKvCodec::decode_cold(enc1);
    float dec2[256];
    ColdRopeProtectedKvCodec::decode_cold_into(enc2, dec2);
    assert(std::memcmp(dec1.data(), dec2, sizeof(dec2)) == 0);

    // 4. GGUF LoRA inspect, load, alpha override lookup, and cosine overlap
    const std::string lora_path = write_synthetic_lora_gguf(tmp_dir + "/test_lora.gguf");
    GgufLoraInspectReport rep{};
    std::string err;
    assert(GgufLoraHost::inspect_file(lora_path, 4, rep, err));
    assert(rep.matched_pairs == 1 && rep.attn_q == 1 && rep.max_rank == 2);

    GgufLoraHost host_a, host_b;
    assert(host_a.load_from_file(lora_path, 4, err, 0.5f, true));
    assert(host_b.load_from_file(lora_path, 4, err, 0.5f, true));
    // Verify alpha override blk.0.attn_q.alpha = 32.0f took precedence over default 16.0f
    assert(std::fabs(host_a.layers[0].attn_q.alpha - 32.0f) < 1e-6f);
    assert(std::fabs(host_a.layers[0].attn_q.eff_scale - 8.0f) < 1e-6f);  // 0.5 * 32 / 2
    assert(std::fabs(GgufLoraHost::compute_cosine_overlap(host_a, host_b) - 1.0) < 1e-9);

    // 5. Track14RuntimeFacade dynamic process env & hard-lock validation
#ifndef _WIN32
    unsetenv("STRATA_MIX_ENABLE_YARN_LEANSPARSE");
    unsetenv("STRATA_HC_Q8");
    unsetenv("STRATA_KV_FP8");
    {
        auto r0 = parse_config_from_process_env();
        assert(r0.validation.ok);
        assert(!r0.config.enable_yarn_leansparse);
    }
    setenv("STRATA_MIX_ENABLE_YARN_LEANSPARSE", "1", 1);
    {
        auto r1 = parse_config_from_process_env();
        assert(r1.validation.ok);
        assert(r1.config.enable_yarn_leansparse);
    }
    setenv("STRATA_HC_Q8", "1", 1);
    {
        auto r2 = parse_config_from_process_env();
        assert(!r2.validation.ok);
        assert(r2.validation.has_error(ValidationErrorCode::HardLockHcQ8Enabled));
    }
    unsetenv("STRATA_HC_Q8");
    unsetenv("STRATA_MIX_ENABLE_YARN_LEANSPARSE");
#endif

    // Verify _into zero-churn buffer reuse
    Track14RuntimeConfig cfg{};
    Track14RuntimeFacade facade(cfg);
    facade.begin_turn("test prompt", {10, 20, 30, 10, 20});
    SpeculativeProposal prop;
    facade.propose_speculative_step_into(4, prop);
    std::mt19937_64 rng(7);
    std::vector<TokenId> draft = {1};
    std::vector<std::vector<float>> dprobs = {{0.2f, 0.8f}};
    std::vector<std::vector<float>> tprobs = {{0.2f, 0.8f}, {0.9f, 0.1f}};
    VerifyStepResult vr;
    facade.verify_and_observe_step_into(DrafterKind::MTP, draft, dprobs, tprobs, rng, vr);
    const auto* tok_ptr = vr.speculative.tokens.data();
    facade.verify_and_observe_step_into(DrafterKind::MTP, draft, dprobs, tprobs, rng, vr);
    assert(vr.speculative.tokens.data() == tok_ptr);

    std::cout << "PASS\n";
    return 0;
}
"""


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def _harness_cache_key(gxx: str, inc_work_mix: Path, inc_repo_mix: Path, inc_repo_hdr: Path) -> str:
    h = hashlib.sha256()
    h.update(b"strata_mix_s7_o1_v1\0")
    h.update(gxx.encode("utf-8"))
    h.update(b"\0")
    h.update(_CPP_HARNESS_SRC.encode("utf-8"))
    header_dirs = [inc_work_mix, inc_repo_mix, inc_repo_hdr / "strata"]
    seen: set[Path] = set()
    for d in header_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*.hpp")):
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            h.update(b"\0")
            h.update(str(rp).encode("utf-8"))
            h.update(b"\0")
            h.update(rp.read_bytes())
    return h.hexdigest()[:24]


class MixMainFacadeInvariantsTest(unittest.TestCase):
    _sources: dict[str, str] = {}
    _tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    _bin_path: Path | None = None
    _compile_skip_reason: str | None = None
    _compile_error: str | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._sources = {}
        for name in OWNED_FILES:
            path = MIX_DIR / name
            if path.is_file():
                cls._sources[name] = path.read_text(encoding="utf-8")

        cls._tmp_dir = tempfile.TemporaryDirectory(prefix="strata_mix_s7_")
        cls._bin_path = None
        cls._compile_skip_reason = None
        cls._compile_error = None

        gxx = shutil.which("g++")
        if not gxx:
            cls._compile_skip_reason = "g++ not available in PATH"
            return

        inc_work_mix = WORK_ROOT / "engine" / "src" / "mix"
        inc_repo_mix = REPO_ROOT / "engine" / "src" / "mix"
        inc_repo_hdr = REPO_ROOT / "engine" / "include"
        if not (inc_repo_hdr / "strata" / "kernels" / "lm_head_lora.hpp").is_file():
            cls._compile_skip_reason = f"Engine include dir not found at {inc_repo_hdr}"
            return

        cache_dir = Path(tempfile.gettempdir()) / "strata_mix_s7_cache"
        cache_key = _harness_cache_key(gxx, inc_work_mix, inc_repo_mix, inc_repo_hdr)
        cached_bin = cache_dir / f"test_mix_s7_{cache_key}"
        if cached_bin.is_file() and os.access(cached_bin, os.X_OK):
            cls._bin_path = cached_bin
            return

        td_path = Path(cls._tmp_dir.name)
        cpp_file = td_path / "test_mix_s7.cpp"
        bin_file = td_path / "test_mix_s7"
        cpp_file.write_text(_CPP_HARNESS_SRC, encoding="utf-8")

        cmd = [
            gxx,
            "-std=c++20",
            "-O1",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{inc_work_mix}",
            f"-I{inc_repo_mix}",
            f"-I{inc_repo_hdr}",
            str(cpp_file),
            "-o",
            str(bin_file),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if comp.returncode != 0:
            cls._compile_error = f"g++ compile failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}"
            return

        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_cached = cache_dir / f".test_mix_s7_{cache_key}.{os.getpid()}.tmp"
            shutil.copy2(bin_file, tmp_cached)
            os.replace(tmp_cached, cached_bin)
            cls._bin_path = cached_bin
        except OSError:
            cls._bin_path = bin_file

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp_dir is not None:
            cls._tmp_dir.cleanup()
            cls._tmp_dir = None

    def test_owned_files_exist(self) -> None:
        for name in OWNED_FILES:
            path = MIX_DIR / name
            self.assertTrue(path.is_file(), f"Missing owned file: {path}")

    def test_env_hygiene_no_raw_atoi_or_static_latched_getenv(self) -> None:
        raw_atoi_re = re.compile(r"\b(?:std::)?(?:atoi|atoll|atol|atof)\s*\(")
        unchecked_strtof_re = re.compile(r"\b(?:std::)?strtof\s*\([^,]+,\s*nullptr\s*\)")
        static_getenv_re = re.compile(
            r"\bstatic\s+(?:const\s+)?(?:bool|int|long|size_t|float|double|uint\d+_t|int\d+_t|auto|const\s+char\*)\s+\w+\s*=\s*[^;]*\bgetenv\s*\("
        )
        for name in OWNED_FILES:
            code = _strip_comments(self._sources[name])
            self.assertIsNone(
                raw_atoi_re.search(code),
                f"Forbidden raw atoi/atoll/atol/atof found in {name}",
            )
            self.assertIsNone(
                unchecked_strtof_re.search(code),
                f"Forbidden unchecked strtof(..., nullptr) found in {name}",
            )
            self.assertIsNone(
                static_getenv_re.search(code),
                f"Forbidden static-latched getenv found in {name}",
            )

    def test_mix_main_optimization_and_optin_invariants(self) -> None:
        src = self._sources["mix_main.cpp"]
        # Strict env parsers & dynamic getenv helpers
        self.assertIn("bool parse_env_i64(", src)
        self.assertIn("bool parse_env_f32(", src)
        self.assertIn("bool parse_env_truthy_str(", src)
        self.assertIn("bool parse_env_falsy_str(", src)
        # Zero-alloc /proc/vmstat early-exit reader
        self.assertIn('std::fopen("/proc/vmstat", "r")', src)
        self.assertIn("found_in && ", src)
        # Flat O(1) BpeByteDecoder + reusable scratch decode
        self.assertIn("std::array<int16_t, 512> u2b{};", src)
        self.assertNotIn("std::unordered_map<uint32_t, uint8_t> u2b;", src)
        self.assertIn("void decode_token_into(std::string_view tok, std::string& out) const", src)
        self.assertIn("std::string decode_buf;", src)
        # Zero-stringstream parse_csv_ids
        self.assertIn("std::vector<int32_t> parse_csv_ids(std::string_view s)", src)
        self.assertIn("std::from_chars(first, last, val, 10)", src)
        self.assertNotIn("std::stringstream ss(s);", src)
        # Zero-alloc CLI argv view
        self.assertIn("const std::string_view a = argv[i];", src)
        # UniversalGraphBucketCache pre-reserve & default-OFF invariant
        self.assertIn("if (entries.capacity() < cap) entries.reserve(cap);", src)
        self.assertIn('env_truthy(std::getenv("STRATA_UNIVERSAL_GRAPH_BUCKETS"))', src)
        self.assertIn("track14_cfg.enable_composite_drafter = false;", src)
        self.assertIn("track14_cfg.enable_quality_guards = false;", src)

    def test_mix_gguf_lora_optimization_invariants(self) -> None:
        src = self._sources["mix_gguf_lora.hpp"]
        self.assertIn("struct TransparentStringHash", src)
        self.assertIn("using AlphaOverrideMap =", src)
        self.assertIn("inline bool parse_finite_float(std::string_view raw, float& out_val) noexcept", src)
        self.assertIn("std::string_view base;", src)
        self.assertIn("std::string_view suffix;", src)
        self.assertIn("static std::string_view strip_weight_suffix(std::string_view s) noexcept", src)
        self.assertIn("read_str_into(k);", src)
        self.assertIn("struct FrobeniusWorkspace", src)
        self.assertIn("static double frobenius_dot_resolved(", src)
        self.assertNotIn("std::vector<bool> layer_has_split(", src)

    def test_mix_longctx_yarn_leansparse_optimization_invariants(self) -> None:
        src = self._sources["mix_longctx_yarn_leansparse.hpp"]
        self.assertIn("inline void compute_yarn_inv_freqs_into(", src)
        self.assertIn("inline void precompute_yarn_cos_sin(", src)
        self.assertIn("inline void apply_yarn_rope_precomputed_inplace(", src)
        self.assertIn("static void quantize_int8_into(", src)
        self.assertIn("static void quantize_int4_into(", src)
        self.assertIn("static void encode_cold_into(", src)
        self.assertIn("static void decode_cold_into(", src)
        # No upfront full-buffer zeroing before full overwrite in dequantize_*_into
        self.assertNotIn("std::fill_n(out, qvec.dim, 0.0f);", src)

    def test_mix_track1_4_runtime_facade_optimization_invariants(self) -> None:
        src = self._sources["mix_track1_4_runtime_facade.hpp"]
        self.assertIn("inline void append_delim_list(", src)
        self.assertIn("inline EnvParseResult parse_config_from_lookup(", src)
        self.assertIn("inline const char* getenv_dynamic(const char* key) noexcept", src)
        self.assertIn("void propose_speculative_step_into(", src)
        self.assertIn("void verify_and_observe_step_into(", src)
        # parse_config_from_process_env must bypass EnvMap allocation
        m = re.search(
            r"inline EnvParseResult parse_config_from_process_env\(\)\s*\{([^}]*)\}",
            src,
            flags=re.S,
        )
        self.assertIsNotNone(m, "parse_config_from_process_env not found")
        assert m is not None
        self.assertNotIn("read_known_process_env", m.group(1))
        self.assertIn("parse_config_from_lookup", m.group(1))
        # Default-OFF opt-in invariants
        self.assertIn("bool enable_lossless_sampler = false;", src)
        self.assertIn("bool enable_serve_session = false;", src)
        self.assertIn("bool enable_yarn_leansparse = false;", src)

    def test_cpp20_compile_and_behavioral_parity(self) -> None:
        if self._compile_skip_reason is not None:
            self.skipTest(self._compile_skip_reason)
        if self._compile_error is not None:
            self.fail(self._compile_error)
        assert self._bin_path is not None and self._tmp_dir is not None

        run = subprocess.run(
            [str(self._bin_path), self._tmp_dir.name],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            run.returncode,
            0,
            f"test binary failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
