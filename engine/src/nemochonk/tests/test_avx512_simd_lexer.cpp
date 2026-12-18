#include "../cpu/nemochonk_avx512_simd_lexer.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace strata::nemochonk::cpu;

int g_failures = 0;

void check_true(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
    ++g_failures;
  }
}

#define EXPECT_TRUE(cond) check_true((cond), #cond, __LINE__)

// Independent naive scalar reference for JSON/SSE structural scanning.
std::vector<uint32_t> naive_json_structural_scan(const uint8_t* data, size_t len) {
  std::vector<uint32_t> pos;
  if (!data) {
    return pos;
  }
  for (size_t i = 0U; i < len; ++i) {
    const uint8_t b = data[i];
    if (b == '{' || b == '}' || b == '[' || b == ']' || b == ':' ||
        b == ',' || b == '"' || b == '\\' || b == '\n' || b == '\0') {
      pos.push_back(static_cast<uint32_t>(i));
    }
  }
  return pos;
}

void test_json_structural_boundaries_and_parity() {
  // Null and empty inputs must clear out_positions safely
  std::vector<uint32_t> out = {1U, 2U, 3U};
  scan_json_structural_mask(nullptr, 0U, out);
  EXPECT_TRUE(out.empty());

  out = {42U};
  scan_json_structural_mask(nullptr, 16U, out);
  EXPECT_TRUE(out.empty());

  // Exact 64-byte boundary lengths: 0, 1, 63, 64, 65, 128, 4096
  const size_t lengths[] = {0U, 1U, 63U, 64U, 65U, 128U, 4096U};
  const uint8_t struct_chars[] = {
      '{', '}', '[', ']', ':', ',', '"', '\\', '\n', '\0'};

  std::mt19937 rng(0x5EED1234U);
  for (size_t len : lengths) {
    std::vector<uint8_t> buf(len, static_cast<uint8_t>('a'));
    // Place structural bytes at start, around 63/64/65, and end when in bounds
    if (len > 0U) {
      buf[0U] = '{';
      buf[len - 1U] = '}';
    }
    if (len > 63U) buf[63U] = '"';
    if (len > 64U) buf[64U] = ':';
    if (len > 65U) buf[65U] = '\\';
    if (len > 127U) buf[127U] = '\n';

    // Sprinkle deterministic pseudo-random bytes including all 10 structural chars
    for (size_t i = 0U; i < len; ++i) {
      const uint32_t r = static_cast<uint32_t>(rng());
      if ((r & 7U) == 0U) {
        buf[i] = struct_chars[r % sizeof(struct_chars)];
      } else if ((r & 7U) == 1U) {
        buf[i] = static_cast<uint8_t>(0x20U + (r % 95U));
      }
    }

    std::vector<uint32_t> fast_pos;
    std::vector<uint32_t> scalar_pos;
    scan_json_structural_mask(buf.data(), buf.size(), fast_pos);
    scan_json_structural_mask_scalar(buf.data(), buf.size(), scalar_pos);
    const std::vector<uint32_t> naive_pos =
        naive_json_structural_scan(buf.data(), buf.size());

    EXPECT_TRUE(fast_pos == naive_pos);
    EXPECT_TRUE(scalar_pos == naive_pos);
  }

  // SSE + JSON framing smoke test
  const std::string_view sse =
      "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"content\":\"hi\\n\"}}]}\n\n";
  std::vector<uint32_t> sse_pos;
  scan_json_structural_mask(sse, sse_pos);
  const std::vector<uint32_t> sse_expected = naive_json_structural_scan(
      reinterpret_cast<const uint8_t*>(sse.data()), sse.size());
  EXPECT_TRUE(sse_pos == sse_expected);
  EXPECT_TRUE(!sse_pos.empty());
  EXPECT_TRUE(sse[sse_pos.back()] == '\n');
}

void test_embedded_nul_guard() {
  EXPECT_TRUE(!has_embedded_nul_fast(nullptr, 0U));
  EXPECT_TRUE(!has_embedded_nul_fast(nullptr, 64U));

  // Clean buffers across 64-byte boundaries
  const size_t lengths[] = {0U, 1U, 63U, 64U, 65U, 128U, 4096U};
  for (size_t len : lengths) {
    std::vector<uint8_t> clean(len, static_cast<uint8_t>('X'));
    EXPECT_TRUE(!has_embedded_nul_fast(clean.data(), clean.size()));
    EXPECT_TRUE(!has_embedded_nul_scalar(clean.data(), clean.size()));
  }

  // NUL-byte injection at exact requested offsets: 0, 63, 64, 1000 (plus 65, 128, 4095)
  const size_t nul_offsets[] = {0U, 63U, 64U, 65U, 128U, 1000U, 4095U};
  for (size_t off : nul_offsets) {
    const size_t total = (off + 1U > 1024U) ? (off + 1U) : 1024U;
    std::vector<uint8_t> buf(total, static_cast<uint8_t>('A'));
    buf[off] = 0x00U;
    EXPECT_TRUE(has_embedded_nul_fast(buf.data(), buf.size()));
    EXPECT_TRUE(has_embedded_nul_scalar(buf.data(), buf.size()));
  }

  // Single-byte NUL and 64-byte exact NUL at index 63
  const uint8_t single_nul[1] = {0x00U};
  EXPECT_TRUE(has_embedded_nul_fast(single_nul, 1U));

  std::vector<uint8_t> exact64(64U, static_cast<uint8_t>('Z'));
  exact64[63U] = 0x00U;
  EXPECT_TRUE(has_embedded_nul_fast(exact64.data(), exact64.size()));

  // High-bit bytes (0x80..0xFF) must never false-positive as NUL in SWAR or SIMD
  std::vector<uint8_t> high_bytes(255U);
  for (size_t i = 0U; i < 255U; ++i) {
    high_bytes[i] = static_cast<uint8_t>(i + 1U);
  }
  EXPECT_TRUE(!has_embedded_nul_fast(high_bytes.data(), high_bytes.size()));
  EXPECT_TRUE(!has_embedded_nul_scalar(high_bytes.data(), high_bytes.size()));
}

void test_utf8_validation() {
  // Empty is valid; nullptr with non-zero length is invalid
  EXPECT_TRUE(validate_utf8_fast(nullptr, 0U));
  EXPECT_TRUE(!validate_utf8_fast(nullptr, 4U));

  // Pure ASCII across 64-byte boundaries
  const size_t lengths[] = {0U, 1U, 63U, 64U, 65U, 128U, 4096U};
  for (size_t len : lengths) {
    std::string ascii(len, 'k');
    EXPECT_TRUE(validate_utf8_fast(ascii));
    EXPECT_TRUE(validate_utf8_scalar(
        reinterpret_cast<const uint8_t*>(ascii.data()), ascii.size()));
  }

  // Valid Japanese prose + ASCII + 4-byte emoji crossing 64-byte boundaries
  const std::string jp_prose =
      "NemoChonk-Nano-95B-A7B Zen 5 AVX-512BW検証: "
      "日本語の自然言語処理と高速な字句解析を64バイト境界を跨いでテストします。"
      "漢字・ひらがな・カタカナ・絵文字🚀🔥✨🇯🇵すべて正しくUTF-8として受理されること！";
  EXPECT_TRUE(jp_prose.size() > 128U);
  EXPECT_TRUE(validate_utf8_fast(jp_prose));
  EXPECT_TRUE(validate_utf8_scalar(
      reinterpret_cast<const uint8_t*>(jp_prose.data()), jp_prose.size()));

  // Place a 3-byte Japanese char ("あ" = E3 81 82) straddling byte 63..65
  std::string straddle_jp(63U, 'a');
  straddle_jp += "\xE3\x81\x82";
  straddle_jp.append(64U, 'b');
  EXPECT_TRUE(validate_utf8_fast(straddle_jp));

  // Place a 4-byte emoji ("🚀" = F0 9F 9A 80) straddling byte 62..65
  std::string straddle_emoji(62U, 'a');
  straddle_emoji += "\xF0\x9F\x9A\x80";
  straddle_emoji.append(64U, 'c');
  EXPECT_TRUE(validate_utf8_fast(straddle_emoji));

  // Valid RFC 3629 boundary code points:
  // U+0080 (C2 80), U+07FF (DF BF), U+0800 (E0 A0 80), U+D7FF (ED 9F BF),
  // U+E000 (EE 80 80), U+FFFF (EF BF BF), U+10000 (F0 90 80 80), U+10FFFF (F4 8F BF BF)
  const std::vector<std::vector<uint8_t>> valid_seqs = {
      {0x00U},
      {0x7FU},
      {0xC2U, 0x80U},
      {0xDFU, 0xBFU},
      {0xE0U, 0xA0U, 0x80U},
      {0xEDU, 0x9FU, 0xBFU},
      {0xEEU, 0x80U, 0x80U},
      {0xEFU, 0xBFU, 0xBFU},
      {0xF0U, 0x90U, 0x80U, 0x80U},
      {0xF4U, 0x8FU, 0xBFU, 0xBFU},
  };
  for (const auto& seq : valid_seqs) {
    EXPECT_TRUE(validate_utf8_fast(seq.data(), seq.size()));
    EXPECT_TRUE(validate_utf8_scalar(seq.data(), seq.size()));
  }

  // Invalid UTF-8 sequences: overlongs, UTF-16 surrogates, >U+10FFFF, stray continuations, truncated
  const std::vector<std::vector<uint8_t>> invalid_seqs = {
      {0x80U},                                // stray continuation
      {0xBFU},                                // stray continuation
      {0xC0U, 0x80U},                         // overlong NUL (2-byte)
      {0xC1U, 0xBFU},                         // overlong 0x7F (2-byte)
      {0xE0U, 0x80U, 0x80U},                  // overlong 3-byte
      {0xE0U, 0x9FU, 0xBFU},                  // overlong 3-byte (U+07FF)
      {0xEDU, 0xA0U, 0x80U},                  // UTF-16 high surrogate U+D800
      {0xEDU, 0xADU, 0xBFU},                  // UTF-16 surrogate U+DB7F
      {0xEDU, 0xBFU, 0xBFU},                  // UTF-16 low surrogate U+DFFF
      {0xF0U, 0x80U, 0x80U, 0x80U},           // overlong 4-byte
      {0xF0U, 0x8FU, 0xBFU, 0xBFU},           // overlong 4-byte (U+FFFF)
      {0xF4U, 0x90U, 0x80U, 0x80U},           // > U+10FFFF (U+110000)
      {0xF5U, 0x80U, 0x80U, 0x80U},           // invalid lead 0xF5
      {0xFFU},                                // invalid byte 0xFF
      {0xC2U},                                // truncated 2-byte
      {0xE3U, 0x81U},                         // truncated 3-byte
      {0xF0U, 0x9FU, 0x9AU},                  // truncated 4-byte
      {0xE3U, 0x20U, 0x82U},                  // bad continuation byte
  };
  for (const auto& bad : invalid_seqs) {
    // Standalone
    EXPECT_TRUE(!validate_utf8_fast(bad.data(), bad.size()));
    EXPECT_TRUE(!validate_utf8_scalar(bad.data(), bad.size()));

    // Embedded after 64 ASCII bytes (past first AVX-512 fast-path lane)
    std::vector<uint8_t> prefixed;
    prefixed.reserve(64U + bad.size() + 64U);
    prefixed.assign(64U, static_cast<uint8_t>('a'));
    for (uint8_t b : bad) {
      prefixed.push_back(b);
    }
    for (size_t i = 0U; i < 64U; ++i) {
      prefixed.push_back(static_cast<uint8_t>('z'));
    }
    EXPECT_TRUE(!validate_utf8_fast(prefixed.data(), prefixed.size()));
    EXPECT_TRUE(!validate_utf8_scalar(prefixed.data(), prefixed.size()));
  }
}

void test_reasoning_tool_tags() {
  // Empty and short strings
  EXPECT_TRUE(scan_reasoning_tool_tags("").empty());
  EXPECT_TRUE(scan_reasoning_tool_tags("[ARG]").empty());

  // Mistral v15 full sequence
  const std::string mistral =
      "[THINK]Checking weather in Osaka.[/THINK]"
      "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Osaka\"}";
  const auto m_tags = scan_reasoning_tool_tags(mistral);
  EXPECT_TRUE(m_tags.size() == 4U);
  EXPECT_TRUE(m_tags[0].kind == ReasoningToolTagKind::kMistralThinkOpen);
  EXPECT_TRUE(m_tags[0].offset == 0U && m_tags[0].length == 7U);
  EXPECT_TRUE(m_tags[1].kind == ReasoningToolTagKind::kMistralThinkClose);
  EXPECT_TRUE(mistral.substr(m_tags[1].offset, m_tags[1].length) == "[/THINK]");
  EXPECT_TRUE(m_tags[2].kind == ReasoningToolTagKind::kMistralToolCalls);
  EXPECT_TRUE(mistral.substr(m_tags[2].offset, m_tags[2].length) == "[TOOL_CALLS]");
  EXPECT_TRUE(m_tags[3].kind == ReasoningToolTagKind::kMistralArgs);
  EXPECT_TRUE(mistral.substr(m_tags[3].offset, m_tags[3].length) == "[ARGS]");
  EXPECT_TRUE(m_tags == scan_reasoning_tool_tags_scalar(mistral));

  // Qwen4 full sequence
  const std::string qwen =
      "<think>Plan tool invocation</think>\n"
      "<tool_call>{\"name\":\"search\",\"arguments\":{\"q\":\"zen5\"}}</tool_call>";
  const auto q_tags = scan_reasoning_tool_tags(qwen);
  EXPECT_TRUE(q_tags.size() == 4U);
  EXPECT_TRUE(q_tags[0].kind == ReasoningToolTagKind::kQwenThinkOpen);
  EXPECT_TRUE(q_tags[1].kind == ReasoningToolTagKind::kQwenThinkClose);
  EXPECT_TRUE(q_tags[2].kind == ReasoningToolTagKind::kQwenToolCallOpen);
  EXPECT_TRUE(q_tags[3].kind == ReasoningToolTagKind::kQwenToolCallClose);
  for (const auto& t : q_tags) {
    EXPECT_TRUE(qwen.substr(t.offset, t.length) == reasoning_tool_tag_name(t.kind));
  }
  EXPECT_TRUE(q_tags == scan_reasoning_tool_tags_scalar(qwen));

  // Combined Mistral v15 + Qwen4 + near-miss false positives + 64-byte boundary straddles
  std::string combined(60U, 'x');  // offset 60: "[TOOL_CALLS]" straddles 64-byte boundary (60..71)
  combined += "[TOOL_CALLS]";
  combined += "[THINK";            // truncated near-miss
  combined += "<think";            // truncated near-miss
  combined += "[think]";           // wrong case near-miss
  combined += "<THINK>";           // wrong case near-miss
  combined += "<tool_calls>";      // wrong tag near-miss
  while (combined.size() < 126U) {
    combined.push_back('y');
  }
  combined += "</tool_call>";      // straddles 128-byte boundary (126..137)
  combined.append(1000U, '.');
  combined += "[THINK]ok[/THINK]<think>ok</think>[ARGS]<tool_call>";

  const auto c_fast = scan_reasoning_tool_tags(combined);
  const auto c_scalar = scan_reasoning_tool_tags_scalar(combined);
  EXPECT_TRUE(c_fast == c_scalar);
  EXPECT_TRUE(c_fast.size() == 8U);
  EXPECT_TRUE(c_fast[0].kind == ReasoningToolTagKind::kMistralToolCalls && c_fast[0].offset == 60U);
  EXPECT_TRUE(c_fast[1].kind == ReasoningToolTagKind::kQwenToolCallClose && c_fast[1].offset == 126U);
  EXPECT_TRUE(c_fast[2].kind == ReasoningToolTagKind::kMistralThinkOpen);
  EXPECT_TRUE(c_fast[3].kind == ReasoningToolTagKind::kMistralThinkClose);
  EXPECT_TRUE(c_fast[4].kind == ReasoningToolTagKind::kQwenThinkOpen);
  EXPECT_TRUE(c_fast[5].kind == ReasoningToolTagKind::kQwenThinkClose);
  EXPECT_TRUE(c_fast[6].kind == ReasoningToolTagKind::kMistralArgs);
  EXPECT_TRUE(c_fast[7].kind == ReasoningToolTagKind::kQwenToolCallOpen);
}


void test_p1_misaligned_null_and_4mib_boundary() {
  // Misaligned pointer offsets (+1, +7, +15, +63) across AVX-512 64-byte chunks.
  const size_t offsets[] = {1U, 7U, 15U, 63U};
  for (size_t off : offsets) {
    std::vector<uint8_t> raw(off + 256U, static_cast<uint8_t>('a'));
    raw[off + 0U] = '{';
    raw[off + 63U] = '"';
    raw[off + 64U] = ':';
    raw[off + 129U] = '}';
    const uint8_t* ptr = raw.data() + off;
    const size_t len = 256U;

    std::vector<uint32_t> fast_pos;
    std::vector<uint32_t> scalar_pos;
    scan_json_structural_mask(ptr, len, fast_pos);
    scan_json_structural_mask_scalar(ptr, len, scalar_pos);
    EXPECT_TRUE(fast_pos == scalar_pos);
    EXPECT_TRUE(fast_pos.size() == 4U);
    EXPECT_TRUE(!has_embedded_nul_fast(ptr, len));
    EXPECT_TRUE(validate_utf8_fast(ptr, len));

    raw[off + 130U] = 0x00U;
    EXPECT_TRUE(has_embedded_nul_fast(ptr, len));
    EXPECT_TRUE(has_embedded_nul_scalar(ptr, len));
  }

  // nullptr with len > 0 on scalar helpers.
  EXPECT_TRUE(!has_embedded_nul_scalar(nullptr, 64U));
  EXPECT_TRUE(!validate_utf8_scalar(nullptr, 4U));
  EXPECT_TRUE(validate_utf8_scalar(nullptr, 0U));

  // 4 MiB HTTP payload cap boundary scan parity.
  constexpr size_t kFourMiB = 4U * 1024U * 1024U;
  std::vector<uint8_t> big(kFourMiB, static_cast<uint8_t>('x'));
  big[0U] = '{';
  big[kFourMiB - 1U] = '}';
  EXPECT_TRUE(!has_embedded_nul_fast(big.data(), big.size()));
  EXPECT_TRUE(validate_utf8_fast(big.data(), big.size()));
  std::vector<uint32_t> big_pos;
  scan_json_structural_mask(big.data(), big.size(), big_pos);
  EXPECT_TRUE(big_pos.size() == 2U && big_pos[0] == 0U && big_pos[1] == kFourMiB - 1U);
}

}  // namespace

int main() {
  test_json_structural_boundaries_and_parity();
  test_embedded_nul_guard();
  test_utf8_validation();
  test_reasoning_tool_tags();
  test_p1_misaligned_null_and_4mib_boundary();

  if (g_failures != 0) {
    std::fprintf(stderr, "FAILED: %d check(s) failed (isa=%s)\n",
                 g_failures, active_simd_lexer_isa_name());
    return 1;
  }
  std::printf("PASS: test_avx512_simd_lexer (isa=%s)\n",
              active_simd_lexer_isa_name());
  return 0;
}
