# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pytest harness compiling & running C++17 ASan/UBSan tests for engine/include/strata/core/script_guard.hpp
ported from MistVVK/XeStrata (tag xe0.2.23-3, HEAD 4fab388)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIR = REPO_ROOT / "engine" / "include"

CPP_TEST_SOURCE = r"""
#include "strata/core/script_guard.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

bool expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "xestrata_script_guard_test FAIL: %s\n", msg);
        return false;
    }
    return true;
}

std::string to_hex(const std::string& raw) {
    static const char* kHex = "0123456789abcdef";
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char c : raw) {
        out.push_back(kHex[(c >> 4) & 0xFu]);
        out.push_back(kHex[c & 0xFu]);
    }
    return out;
}

bool write_file(const std::string& path, const std::string& content) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f << content;
    return static_cast<bool>(f);
}

bool test_opt_in_default_off() {
    using namespace strata::core;

    ScriptGuard guard;
    if (!expect(!guard.active(), "default ScriptGuard must be inactive (default OFF)")) return false;
    if (!expect(!guard.has_soft_bias(), "default ScriptGuard has no soft bias")) return false;
    if (!expect(!guard.in_code(), "default ScriptGuard not in_code")) return false;
    if (!expect(!guard.consume_code_toggle(), "default ScriptGuard no code toggle")) return false;

    std::vector<float> bias;
    guard.apply_bans(bias, 64);
    if (!expect(bias.empty(), "inactive apply_bans must be a no-op")) return false;

    int32_t win[2] = {0, 1};
    uint32_t rows[4] = {0x12345678u, 0x12345678u, 0x12345678u, 0x12345678u};
    if (!expect(!guard.fill(win, 2, rows, false), "inactive fill must return false")) return false;
    if (!expect(rows[0] == 0x12345678u, "inactive fill must not modify rows")) return false;

    guard.commit(win, 2);
    if (!expect(!guard.active(), "commit on inactive guard keeps it inactive")) return false;

    // ScriptDriftConfig must also default to OFF.
    ScriptDriftConfig cfg;
    if (!expect(!cfg.enabled, "ScriptDriftConfig default enabled must be false")) return false;
    const auto off_res = detect_script_drift(
        u8"日本語のテキストに突然 привет 안녕 สวัสดี مرحبا が混入", cfg);
    if (!expect(!off_res.drifted, "drift detector must not fire when disabled")) return false;

    // Environment helper: default OFF for unset/empty/falsey, ON only when explicitly set.
    if (!expect(!script_guard_env_enabled(nullptr), "nullptr env -> OFF")) return false;
    if (!expect(!script_guard_env_enabled(""), "empty env -> OFF")) return false;
    if (!expect(!script_guard_env_enabled("0"), "0 -> OFF")) return false;
    if (!expect(!script_guard_env_enabled("off"), "off -> OFF")) return false;
    if (!expect(!script_guard_env_enabled("FALSE"), "FALSE -> OFF")) return false;
    if (!expect(!script_guard_env_enabled("no"), "no -> OFF")) return false;
    if (!expect(!script_guard_env_enabled("none"), "none -> OFF")) return false;
    if (!expect(script_guard_env_enabled("ja"), "ja -> ON")) return false;
    if (!expect(script_guard_env_enabled("1"), "1 -> ON")) return false;
    if (!expect(script_guard_env_enabled("true"), "true -> ON")) return false;

    return true;
}

bool test_japanese_cjk_latin_vs_script_drift() {
    using namespace strata::core;

    ScriptDriftConfig cfg;
    cfg.enabled = true;
    cfg.target_lang = "ja";
    cfg.allow_latin = true;
    cfg.allow_context = true;

    // Normal Japanese + CJK + Latin + digits + punctuation mixed text MUST be cleanly allowed.
    const std::string clean_ja_mixed =
        u8"RX 7800 XT (16GB VRAM, gfx1101) で ROCm 10.2 と Python 3.12 を実行します。"
        u8"漢字・ひらがな・カタカナ・全角記号「」、英数字 ABCxyz_123 の混在は正常です。";
    const auto ok_res = detect_script_drift(clean_ja_mixed, cfg);
    if (!expect(!ok_res.drifted && ok_res.offending_count == 0,
                "normal Japanese/CJK + Latin mixed text must be allowed")) {
        return false;
    }

    // Sudden Cyrillic bleed in Japanese output.
    const auto cyr = detect_script_drift(u8"これは日本語ですが突然 привет と出力されました。", cfg);
    if (!expect(cyr.drifted && cyr.offending_script == ScriptKind::Cyrillic && cyr.offending_count == 6,
                "Cyrillic bleed in Japanese must be detected")) {
        return false;
    }

    // Sudden Hangul bleed in Japanese output.
    const auto hangul = detect_script_drift(u8"GPUメモリは十分ですが 안녕하세요 が出ました。", cfg);
    if (!expect(hangul.drifted && hangul.offending_script == ScriptKind::Hangul && hangul.offending_count == 5,
                "Hangul bleed in Japanese must be detected")) {
        return false;
    }

    // Sudden Thai bleed in Japanese output.
    const auto thai = detect_script_drift(u8"推論速度が向上して กขค に変わりました。", cfg);
    if (!expect(thai.drifted && thai.offending_script == ScriptKind::Thai && thai.offending_count == 3,
                "Thai bleed in Japanese must be detected")) {
        return false;
    }

    // Sudden Arabic bleed in Japanese output.
    const auto arabic = detect_script_drift(u8"設定値は مرحبا です。", cfg);
    if (!expect(arabic.drifted && arabic.offending_script == ScriptKind::Arabic && arabic.offending_count == 5,
                "Arabic bleed in Japanese must be detected")) {
        return false;
    }

    // Context allow-list permits explicitly quoted foreign code points.
    std::vector<uint32_t> quoted_cps;
    if (!expect(decode_utf8_codepoints(u8"안녕", quoted_cps) && quoted_cps.size() == 2,
                "decode UTF-8 Hangul for context allow")) {
        return false;
    }
    cfg.allowed_codepoints = quoted_cps;
    const auto quoted_ok = detect_script_drift(u8"韓国語の「안녕」は挨拶です。", cfg);
    if (!expect(!quoted_ok.drifted, "context-allowed Hangul should pass")) return false;

    // Disabling allow_context re-flags it.
    cfg.allow_context = false;
    const auto quoted_blocked = detect_script_drift(u8"韓国語の「안녕」は挨拶です。", cfg);
    if (!expect(quoted_blocked.drifted && quoted_blocked.offending_script == ScriptKind::Hangul,
                "disabling allow_context must block quoted Hangul")) {
        return false;
    }

    // English target allows Latin and flags CJK/Cyrillic.
    ScriptDriftConfig en_cfg;
    en_cfg.enabled = true;
    en_cfg.target_lang = "en";
    if (!expect(!detect_script_drift("Hello world! RX 7800 XT @ 250W.", en_cfg).drifted,
                "clean English allowed")) {
        return false;
    }
    if (!expect(detect_script_drift("Hello 日本語", en_cfg).drifted,
                "CJK bleed in English detected")) {
        return false;
    }

    return true;
}

bool test_table_bans_and_utf8_byte_mask(const std::string& tmp_dir) {
    using namespace strata::core;

    // Vocabulary of 64 tokens:
    //  token 5: Cyrillic 'Д' (U+0414, UTF-8: D0 94) - single banned token
    //  token 6: Hangul '한' (U+D55C, UTF-8: ED 95 9C) + '글' (U+AE00) - multi-cp banned token
    //  token 7: Japanese 'あ' (U+3042) + Latin 'A' - allowed (not in table)
    //  token 10: byte 0xD0 (lead byte of Cyrillic 'Д' D0 94)
    //  token 11: byte 0x94 (continuation byte completing 'Д')
    //  token 12: byte 0xED (lead byte of Hangul '한' ED 95 9C)
    //  token 13: byte 0x95 (middle byte of '한')
    //  token 14: byte 0x9C (final byte completing '한')
    //  token 15: byte 0xE0 (lead byte of Thai 'ก' E0 B8 81)
    //  token 16: byte 0xB8 (middle byte of 'ก')
    //  token 17: byte 0x81 (final byte completing 'ก')
    //  token 20: normal ASCII token "hello" (not in 't' table -> resets pending)
    const std::string table_path = tmp_dir + "/ja_v1.table";
    const std::string table_text =
        "xestrata-script-table 1 64\n"
        "k 5 0414\n"
        "k 6 d55c,ae00\n"
        "t 10 d0\n"
        "t 11 94\n"
        "t 12 ed\n"
        "t 13 95\n"
        "t 14 9c\n"
        "t 15 e0\n"
        "t 16 b8\n"
        "t 17 81\n"
        "b d0 0414 11\n"
        "b ed95 d55c 14\n"
        "b e0b8 0e01 17\n";
    if (!expect(write_file(table_path, table_text), "write v1 table")) return false;

    ScriptGuard guard;
    std::string err;
    if (!expect(guard.start(to_hex(table_path), "", "", 64, err), "start v1 table")) return false;
    if (!expect(guard.active() && guard.words() == 2, "active and words == 2 for n_vocab=64")) return false;
    if (!expect(!guard.has_soft_bias(), "v1 table has no soft bias")) return false;

    // Apply hard bans: tokens 5 & 6 -> -inf, token 7 (Japanese/Latin) -> 0.0f.
    std::vector<float> bias;
    guard.apply_bans(bias, 64);
    if (!expect(bias.size() == 64, "bias size == 64")) return false;
    if (!expect(std::isinf(bias[5]) && bias[5] < 0.0f, "token 5 Cyrillic banned")) return false;
    if (!expect(std::isinf(bias[6]) && bias[6] < 0.0f, "token 6 Hangul banned")) return false;
    if (!expect(bias[7] == 0.0f, "token 7 Japanese/Latin allowed")) return false;

    // Verify byte-level UTF-8 completion mask across a speculative window:
    // window[0] = 20 (already committed), window[1] = 10 (0xD0 -> bans token 11 at row 1),
    // window[2] = 12 (0xED -> incomplete 1/3, no ban yet), window[3] = 13 (0x95 -> prefix ED 95 bans token 14 at row 3).
    int32_t win[4] = {20, 10, 12, 13};
    std::vector<uint32_t> rows(4 * 2, 0u);
    if (!expect(guard.fill(win, 4, rows.data(), false), "fill returns true when bans exist")) return false;
    // Row 0: no pending -> all ones
    if (!expect(rows[0] == ~0u && rows[1] == ~0u, "row 0 unmasked")) return false;
    // Row 1: after 0xD0 -> token 11 cleared
    if (!expect((rows[2] & (1u << 11)) == 0u, "row 1 clears Cyrillic completion token 11")) return false;
    if (!expect((rows[2] & (1u << 7)) != 0u, "row 1 keeps Japanese/Latin token 7")) return false;
    // Row 2: after 0xED -> no ban yet
    if (!expect(rows[4] == ~0u, "row 2 unmasked")) return false;
    // Row 3: after 0xED 0x95 -> token 14 cleared
    if (!expect((rows[6] & (1u << 14)) == 0u, "row 3 clears Hangul completion token 14")) return false;

    // Test and_into=true preserves existing grammar mask bits while clearing script-banned bits.
    std::vector<uint32_t> grammar_rows(4 * 2, ~0u);
    grammar_rows[2] &= ~(1u << 3);  // grammar already banned token 3 on row 1
    if (!expect(guard.fill(win, 4, grammar_rows.data(), true), "fill with and_into=true")) return false;
    if (!expect((grammar_rows[2] & (1u << 3)) == 0u, "and_into preserves grammar ban")) return false;
    if (!expect((grammar_rows[2] & (1u << 11)) == 0u, "and_into applies script ban")) return false;

    // Commit Thai prefix (0xE0, 0xB8) and verify row 0 immediately masks token 17.
    int32_t thai_prefix[2] = {15, 16};
    guard.commit(thai_prefix, 2);
    int32_t single_win[1] = {16};
    std::vector<uint32_t> thai_rows(2, 0u);
    if (!expect(guard.fill(single_win, 1, thai_rows.data(), false), "Thai pending prefix masks row 0")) return false;
    if (!expect((thai_rows[0] & (1u << 17)) == 0u, "row 0 clears Thai completion token 17")) return false;

    // Commit normal whole-char token 20 -> clears pending, fill returns false.
    int32_t reset_tok[1] = {20};
    guard.commit(reset_tok, 1);
    if (!expect(!guard.fill(single_win, 1, thai_rows.data(), false), "normal token clears pending state")) {
        return false;
    }

    // Test script_allow: allow Cyrillic 0414 and partial Hangul d55c (token 6 still banned because ae00 not allowed).
    if (!expect(guard.start(to_hex(table_path), "0414,d55c", "d0", 64, err), "start with allow+pending")) return false;
    bias.clear();
    guard.apply_bans(bias, 64);
    if (!expect(bias[5] == 0.0f, "allowed Cyrillic token 5 unbanned")) return false;
    if (!expect(std::isinf(bias[6]) && bias[6] < 0.0f, "partial allow keeps multi-cp token 6 banned")) return false;
    // Pending 0xD0 with 0414 allowed -> fill returns false!
    if (!expect(!guard.fill(single_win, 1, thai_rows.data(), false), "allowed cp lifts byte-prefix ban")) {
        return false;
    }

    // Allowing both d55c and ae00 lifts token 6.
    if (!expect(guard.start(to_hex(table_path), "d55c,ae00", "", 64, err), "start allowing both Hangul cps")) {
        return false;
    }
    bias.clear();
    guard.apply_bans(bias, 64);
    if (!expect(bias[6] == 0.0f, "all cps allowed unbans token 6")) return false;

    guard.stop();
    if (!expect(!guard.active(), "stop() deactivates guard")) return false;

    return true;
}

bool test_v2_soft_bias_and_fenced_code_blocks(const std::string& tmp_dir) {
    using namespace strata::core;

    // v2 table with hard ban (token 5), soft biases (token 8: -1.3, token 9: +0.5),
    // and backtick tokens (token 30: "`", token 31: "``", token 32: "a`").
    const std::string table_path = tmp_dir + "/ja_v2.table";
    const std::string table_text =
        "xestrata-script-table 2 64\n"
        "k 5 0414\n"
        "s -1.3 8\n"
        "s 0.5 9,5\n"
        "q 30 60\n"
        "q 31 6060\n"
        "q 32 6160\n";
    if (!expect(write_file(table_path, table_text), "write v2 table")) return false;

    ScriptGuard guard;
    std::string err;
    if (!expect(guard.start(to_hex(table_path), "", "", 64, err, false), "start v2 table")) return false;
    if (!expect(guard.has_soft_bias(), "v2 table reports has_soft_bias")) return false;
    if (!expect(!guard.in_code(), "starts outside code block")) return false;

    // Outside code block: soft biases apply, hard ban stays -inf (not NaN/corrupted by +0.5).
    std::vector<float> bias;
    guard.apply_bans(bias, 64);
    if (!expect(std::isinf(bias[5]) && bias[5] < 0.0f, "hard ban stays -inf even if in soft list")) return false;
    if (!expect(std::fabs(bias[8] - (-1.3f)) < 1e-5f, "soft penalty applied outside code")) return false;
    if (!expect(std::fabs(bias[9] - 0.5f) < 1e-5f, "soft boost applied outside code")) return false;

    // Commit split fence: "a`" (1 tick) + "``" (2 more ticks -> 3 total -> enters code block).
    // An extra 4th backtick immediately after does NOT double-toggle.
    int32_t enter_fence[3] = {32, 31, 30};
    guard.commit(enter_fence, 3);
    if (!expect(guard.in_code(), "split triple-backtick enters fenced code block")) return false;
    if (!expect(guard.consume_code_toggle(), "consume_code_toggle returns true once")) return false;
    if (!expect(!guard.consume_code_toggle(), "consume_code_toggle resets after read")) return false;

    // Inside code block: soft biases suppressed, hard ban still active.
    bias.clear();
    guard.apply_bans(bias, 64);
    if (!expect(std::isinf(bias[5]) && bias[5] < 0.0f, "hard ban remains active inside code block")) return false;
    if (!expect(bias[8] == 0.0f && bias[9] == 0.0f, "soft biases suppressed inside code block")) return false;

    // Commit code body token (token 20 resets tick_run_), then closing fence "`", "`", "`" -> exits code block.
    int32_t exit_fence[4] = {20, 30, 30, 30};
    guard.commit(exit_fence, 4);
    if (!expect(!guard.in_code(), "closing triple-backtick exits fenced code block")) return false;
    if (!expect(guard.consume_code_toggle(), "closing fence sets code_toggle")) return false;

    // Outside code block again: soft biases restored.
    bias.clear();
    guard.apply_bans(bias, 64);
    if (!expect(std::fabs(bias[8] - (-1.3f)) < 1e-5f, "soft penalty restored after exiting code")) return false;

    return true;
}

bool test_error_handling(const std::string& tmp_dir) {
    using namespace strata::core;

    ScriptGuard guard;
    std::string err;

    // Bad hex path.
    if (!expect(!guard.start("zz", "", "", 64, err) && !guard.active(), "reject bad hex path")) return false;
    // Missing file.
    if (!expect(!guard.start(to_hex(tmp_dir + "/missing.table"), "", "", 64, err) && !guard.active(),
                "reject missing table")) {
        return false;
    }
    // Wrong vocab size.
    const std::string bad_vocab = tmp_dir + "/bad_vocab.table";
    write_file(bad_vocab, "xestrata-script-table 1 128\n");
    if (!expect(!guard.start(to_hex(bad_vocab), "", "", 64, err) && !guard.active(),
                "reject mismatched n_vocab")) {
        return false;
    }
    // v2 directive 's' inside v1 table.
    const std::string bad_v1 = tmp_dir + "/bad_v1.table";
    write_file(bad_v1, "xestrata-script-table 1 64\ns -1.0 1\n");
    if (!expect(!guard.start(to_hex(bad_v1), "", "", 64, err) && !guard.active(),
                "reject v2 directive in v1 table")) {
        return false;
    }
    // Out-of-range token id.
    const std::string bad_id = tmp_dir + "/bad_id.table";
    write_file(bad_id, "xestrata-script-table 1 64\nk 99 0414\n");
    if (!expect(!guard.start(to_hex(bad_id), "", "", 64, err) && !guard.active(),
                "reject out-of-range token id")) {
        return false;
    }

    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <case> <tmp_dir>\n", argv[0]);
        return 2;
    }
    const std::string kase = argv[1];
    const std::string tmp_dir = argv[2];
    bool ok = false;
    if (kase == "opt_in_default_off") {
        ok = test_opt_in_default_off();
    } else if (kase == "ja_cjk_latin_drift") {
        ok = test_japanese_cjk_latin_vs_script_drift();
    } else if (kase == "table_bans_utf8_mask") {
        ok = test_table_bans_and_utf8_byte_mask(tmp_dir);
    } else if (kase == "v2_soft_bias_code_fence") {
        ok = test_v2_soft_bias_and_fenced_code_blocks(tmp_dir);
    } else if (kase == "error_handling") {
        ok = test_error_handling(tmp_dir);
    } else {
        std::fprintf(stderr, "unknown case: %s\n", kase.c_str());
        return 2;
    }
    if (!ok) return 1;
    std::printf("[%s] OK (%d checks)\n", kase.c_str(), g_checks);
    return 0;
}
"""



def _compiler_supports_sanitizers(gpp: Optional[str]) -> bool:
    if not gpp:
        return False
    with tempfile.TemporaryDirectory(prefix="strata_san_probe_") as td:
        ext = ".exe" if os.name == "nt" else ""
        src = Path(td) / "probe.cpp"
        binary = Path(td) / f"probe{ext}"
        src.write_text("int main() { return 0; }\n", encoding="utf-8")
        proc = subprocess.run(
            [
                gpp,
                "-std=c++17",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                str(src),
                "-o",
                str(binary),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            return False
        run = subprocess.run([str(binary)], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        return run.returncode == 0


class TestXeStrataScriptGuard(unittest.TestCase):
    gpp: Optional[str] = None
    san_ok: bool = False
    temp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
    bin_path: Optional[Path] = None
    tmp_path: Optional[Path] = None
    compile_proc: Optional[subprocess.CompletedProcess[str]] = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.gpp = shutil.which("g++")
        if not cls.gpp:
            return
        cls.san_ok = _compiler_supports_sanitizers(cls.gpp)
        if not cls.san_ok:
            return
        cls.temp_dir = tempfile.TemporaryDirectory(prefix="xestrata_script_guard_")
        cls.tmp_path = Path(cls.temp_dir.name)
        ext = ".exe" if os.name == "nt" else ""
        src_path = cls.tmp_path / "test_script_guard.cpp"
        cls.bin_path = cls.tmp_path / f"test_script_guard{ext}"
        src_path.write_text(CPP_TEST_SOURCE, encoding="utf-8")

        compile_cmd = [
            cls.gpp,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            f"-I{INCLUDE_DIR}",
            str(src_path),
            "-o",
            str(cls.bin_path),
        ]
        cls.compile_proc = subprocess.run(compile_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.temp_dir is not None:
            cls.temp_dir.cleanup()

    def _require_compiled(self) -> tuple[Path, Path]:
        if not self.gpp:
            self.skipTest("g++ not available on this host")
        if not self.san_ok or self.compile_proc is None or self.bin_path is None or self.tmp_path is None:
            self.skipTest("ASan/UBSan not supported by host g++")
        self.assertEqual(
            self.compile_proc.returncode,
            0,
            f"C++17 ASan/UBSan compilation failed:\nSTDOUT:\n{self.compile_proc.stdout}\nSTDERR:\n{self.compile_proc.stderr}",
        )
        self.assertEqual(
            self.compile_proc.stderr.strip(),
            "",
            f"Expected zero compiler warnings, got:\n{self.compile_proc.stderr}",
        )
        return self.bin_path, self.tmp_path

    def _run_case(self, case_name: str) -> str:
        binary, tmp_dir = self._require_compiled()
        env = os.environ.copy()
        env.setdefault("ASAN_OPTIONS", "detect_leaks=1:halt_on_error=1")
        env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
        proc = subprocess.run(
            [str(binary), case_name, str(tmp_dir)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"ASan/UBSan test '{case_name}' failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn(f"[{case_name}] OK", proc.stdout)
        return proc.stdout

    def test_header_exists_and_compiles_cleanly_with_asan_ubsan(self) -> None:
        self.assertTrue((INCLUDE_DIR / "strata" / "core" / "script_guard.hpp").is_file())
        binary, _ = self._require_compiled()
        self.assertTrue(binary.is_file())

    def test_opt_in_default_off_semantics(self) -> None:
        self._run_case("opt_in_default_off")

    def test_japanese_cjk_latin_mixed_allowed_and_script_drift_detected(self) -> None:
        self._run_case("ja_cjk_latin_drift")

    def test_table_bans_and_utf8_byte_completion_masks(self) -> None:
        self._run_case("table_bans_utf8_mask")

    def test_v2_soft_bias_and_fenced_code_block_tracking(self) -> None:
        self._run_case("v2_soft_bias_code_fence")

    def test_malformed_table_and_error_handling(self) -> None:
        self._run_case("error_handling")


if __name__ == "__main__":
    unittest.main()
