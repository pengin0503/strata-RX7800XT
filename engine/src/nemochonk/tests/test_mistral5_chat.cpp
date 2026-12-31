#include "nemochonk_mistral5_chat.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace strata::nemochonk;

bool is_valid_utf8(std::string_view s) {
  size_t i = 0;
  while (i < s.size()) {
    const unsigned char b0 = static_cast<unsigned char>(s[i]);
    if ((b0 & 0x80U) == 0U) {
      ++i;
      continue;
    }
    size_t len = 0;
    if ((b0 & 0xE0U) == 0xC0U) len = 2;
    else if ((b0 & 0xF0U) == 0xE0U) len = 3;
    else if ((b0 & 0xF8U) == 0xF0U) len = 4;
    else return false;
    if (i + len > s.size()) return false;
    for (size_t k = 1; k < len; ++k) {
      if ((static_cast<unsigned char>(s[i + k]) & 0xC0U) != 0x80U) return false;
    }
    i += len;
  }
  return true;
}

void test_multiturn_prompt_formatting() {
  std::vector<Mistral5ChatMessage> msgs;
  msgs.push_back(Mistral5ChatMessage{"system", "You are NemoChonk-Nano.", "", {}, "", ""});
  msgs.push_back(Mistral5ChatMessage{"user", "What is the weather in Miyazaki?", "", {}, "", ""});

  Mistral5ChatMessage asst_tool{};
  asst_tool.role = "assistant";
  asst_tool.reasoning_content = "Check weather tool first.";
  asst_tool.tool_calls.push_back(Mistral5ToolCall{"call_01", "get_weather", "{\"city\":\"Miyazaki\"}"});
  msgs.push_back(asst_tool);

  Mistral5ChatMessage tool_res{};
  tool_res.role = "tool";
  tool_res.tool_call_id = "call_01";
  tool_res.name = "get_weather";
  tool_res.content = "{\"temp_c\":18,\"condition\":\"sunny\"}";
  msgs.push_back(tool_res);

  msgs.push_back(Mistral5ChatMessage{"assistant", "It is 18C and sunny in Miyazaki.", "", {}, "", ""});
  msgs.push_back(Mistral5ChatMessage{"user", "Thanks! Any surf tips?", "", {}, "", ""});

  Mistral5FormatOptions opts{};
  opts.include_bos = true;
  opts.include_assistant_reasoning = false;
  opts.available_tools.push_back(Mistral5ToolDefinition{
      "get_weather",
      "Fetch current weather",
      "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}"});

  const std::string prompt = Mistral5ChatFormatter::format_prompt(msgs, opts);
  assert(prompt.rfind("<s>[SYSTEM_PROMPT]You are NemoChonk-Nano.[/SYSTEM_PROMPT]", 0) == 0);
  assert(prompt.find("[AVAILABLE_TOOLS][{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"") != std::string::npos);
  assert(prompt.find("[/AVAILABLE_TOOLS][INST]What is the weather in Miyazaki?[/INST]") != std::string::npos);
  // Historical reasoning omitted by default.
  assert(prompt.find("[THINK]") == std::string::npos);
  assert(prompt.find("[TOOL_CALLS][{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Miyazaki\"},\"id\":\"call_01\"}]</s>") != std::string::npos);
  assert(prompt.find("[TOOL_RESULTS][{\"call_id\":\"call_01\",\"name\":\"get_weather\",\"content\":\"{\\\"temp_c\\\":18,\\\"condition\\\":\\\"sunny\\\"}\"}][/TOOL_RESULTS]") != std::string::npos);
  assert(prompt.find("It is 18C and sunny in Miyazaki.</s>[INST]Thanks! Any surf tips?[/INST]") != std::string::npos);

  // Verify include_assistant_reasoning = true preserves [THINK]...[/THINK].
  opts.include_assistant_reasoning = true;
  opts.effort_hint = Mistral5Effort::High;
  const std::string prompt_with_think = Mistral5ChatFormatter::format_prompt(msgs, opts);
  assert(prompt_with_think.find("Reasoning effort: high[/SYSTEM_PROMPT]") != std::string::npos);
  assert(prompt_with_think.find("[THINK]Check weather tool first.[/THINK]") != std::string::npos);
}

void test_streaming_char_by_char_think_and_tool_calls_utf8() {
  const std::string raw =
      "[THINK]宮崎県の天気と波の高さを確認します。[TODO] 関数を呼ぶ。[/THINK]"
      "お調べしますね！[TOOL_CALLS][{\"name\":\"get_weather\",\"id\":\"call_jp_1\","
      "\"arguments\":{\"city\":\"宮崎\",\"unit\":\"celsius\"}}]</s>";

  Mistral5StreamParser parser;
  std::string out_reasoning;
  std::string out_content;
  std::vector<Mistral5ToolCall> out_calls;

  // Feed 1 byte at a time, splitting both ASCII tags and 3-byte Japanese UTF-8 characters.
  for (size_t i = 0; i < raw.size(); ++i) {
    const Mistral5StreamDelta d = parser.feed(std::string_view(raw.data() + i, 1U));
    assert(is_valid_utf8(d.reasoning_content));
    assert(is_valid_utf8(d.content));
    out_reasoning += d.reasoning_content;
    out_content += d.content;
    for (const auto& tc : d.tool_calls) {
      out_calls.push_back(tc);
    }
  }
  const Mistral5StreamDelta tail = parser.flush();
  assert(is_valid_utf8(tail.reasoning_content));
  assert(is_valid_utf8(tail.content));
  out_reasoning += tail.reasoning_content;
  out_content += tail.content;
  for (const auto& tc : tail.tool_calls) {
    out_calls.push_back(tc);
  }

  assert(parser.eos_seen());
  assert(out_reasoning == "宮崎県の天気と波の高さを確認します。[TODO] 関数を呼ぶ。");
  assert(out_content == "お調べしますね！");
  assert(out_calls.size() == 1U);
  assert(out_calls[0].name == "get_weather");
  assert(out_calls[0].id == "call_jp_1");
  assert(out_calls[0].arguments_json == "{\"city\":\"宮崎\",\"unit\":\"celsius\"}");
  assert(parser.accumulated_reasoning() == out_reasoning);
  assert(parser.accumulated_content() == out_content);
  assert(parser.accumulated_tool_calls().size() == 1U);
}

void test_long_tool_arguments_quote_state() {
  std::string payload = R"([{"name":"test","arguments":{"q":")";
  for (size_t i=0;i<1000;++i) payload += R"(a\"[THINK][/TOOL_CALLS]</s>日本\\)";
  payload += R"("}}])";
  const std::string raw = "[TOOL_CALLS]" + payload + "[/TOOL_CALLS]answer</s>";
  const auto expected = Mistral5StreamParser::parse_tool_calls_payload(payload);
  assert(expected.size() == 1);
  for (size_t chunk : {1U, 7U, 127U, 4096U}) {
    Mistral5StreamParser parser;
    for (size_t i=0;i<raw.size();i+=chunk) parser.feed(std::string_view(raw).substr(i,chunk));
    parser.flush();
    assert(parser.eos_seen());
    assert(parser.accumulated_content() == "answer");
    assert(parser.accumulated_tool_calls().size() == 1);
    assert(parser.accumulated_tool_calls()[0].arguments_json == expected[0].arguments_json);
    parser.reset();
    parser.feed(raw);
    assert(parser.accumulated_tool_calls().size() == 1);
  }
}

void test_streaming_tekken_inline_tool_calls_and_brackets() {
  // Tekken v15 inline format: [TOOL_CALLS]fn[CALL_ID]id[ARGS]{...}
  // Also test ordinary square brackets [1, 2] and [TH] in content so they are not dropped.
  const std::string raw =
      "Array [1, 2] and prefix [TH] stay intact."
      "[TOOL_CALLS]search_docs[CALL_ID]tc_42[ARGS]{\"query\":\"日本語テスト\"}[/TOOL_CALLS]"
      "Done.";

  Mistral5StreamParser parser;
  for (size_t i = 0; i < raw.size(); i += 2U) {
    const size_t n = std::min<size_t>(2U, raw.size() - i);
    const auto d = parser.feed(std::string_view(raw.data() + i, n));
    assert(is_valid_utf8(d.content));
  }
  (void)parser.flush();

  assert(parser.accumulated_content() == "Array [1, 2] and prefix [TH] stay intact.Done.");
  assert(parser.accumulated_tool_calls().size() == 1U);
  assert(parser.accumulated_tool_calls()[0].name == "search_docs");
  assert(parser.accumulated_tool_calls()[0].id == "tc_42");
  assert(parser.accumulated_tool_calls()[0].arguments_json == "{\"query\":\"日本語テスト\"}");
}

void test_effort_controller_guards() {
  Mistral5Effort e = Mistral5Effort::Low;
  assert(parse_mistral5_effort("LOW", e) && e == Mistral5Effort::Low);
  assert(parse_mistral5_effort(" medium ", e) && e == Mistral5Effort::Medium);
  assert(parse_mistral5_effort("High", e) && e == Mistral5Effort::High);
  assert(parse_mistral5_effort("max", e) && e == Mistral5Effort::Max);
  assert(!parse_mistral5_effort("ultra", e));
  assert(mistral5_effort_name(Mistral5Effort::Medium) == "medium");

  // Low/Medium allow max_tokens < 4096 with compliant sampling.
  {
    Mistral5SamplingRequest req{};
    req.effort = Mistral5Effort::Medium;
    req.max_tokens = 1024U;
    req.top_p = 1.0f;
    req.min_p = 0.005f;
    const auto dec = Mistral5EffortController::apply(req);
    assert(dec.compliant);
    assert(!dec.max_tokens_adjusted);
    assert(!dec.sampling_adjusted);
    assert(dec.effective.max_tokens == 1024U);
    assert(dec.warnings.empty());
  }

  // High effort with max_tokens < 4096 and top_p < 1.0 gets guarded and adjusted.
  {
    Mistral5SamplingRequest req{};
    req.effort = Mistral5Effort::High;
    req.max_tokens = 512U;
    req.top_p = 0.9f;
    req.min_p = 0.05f;
    const auto audited = Mistral5EffortController::audit(req);
    assert(!audited.compliant);
    assert(audited.warnings.size() == 3U);

    const auto enforced = Mistral5EffortController::apply(req, /*enforce_recommended_sampling=*/true);
    assert(enforced.max_tokens_adjusted);
    assert(enforced.sampling_adjusted);
    assert(enforced.effective.max_tokens == 4096U);
    assert(std::fabs(enforced.effective.top_p - 1.0f) < 1e-5f);
    assert(std::fabs(enforced.effective.min_p - 0.005f) < 1e-5f);
  }

  // Max effort with max_tokens == 2048 gets raised to 4096; max_tokens == 8192 is preserved.
  {
    Mistral5SamplingRequest req{};
    req.effort = Mistral5Effort::Max;
    req.max_tokens = 2048U;
    const auto enforced = Mistral5EffortController::apply(req);
    assert(enforced.max_tokens_adjusted);
    assert(enforced.effective.max_tokens == 4096U);

    req.max_tokens = 8192U;
    const auto ok_dec = Mistral5EffortController::apply(req);
    assert(ok_dec.compliant);
    assert(!ok_dec.max_tokens_adjusted);
    assert(ok_dec.effective.max_tokens == 8192U);
  }
}

void test_repetition_loop_detector_precision_and_no_false_positives() {
  // 1. Classic "O le le le..." degenerate loop (fed byte-by-byte).
  {
    Mistral5RepetitionLoopDetector det;
    const std::string degenerate = "O le le le le le le le le le le le le";
    bool tripped = false;
    for (char c : degenerate) {
      if (det.feed(std::string_view(&c, 1U)).loop_detected) {
        tripped = true;
        break;
      }
    }
    assert(tripped);
    assert(det.status().kind == RepetitionKind::PeriodicSuffix);
    assert(det.status().period == 3U);
  }

  // 2. 2-bit quantization phrase loop.
  {
    Mistral5RepetitionLoopDetector det;
    const std::string phrase_loop =
        "To solve this equation we need to check the boundary condition. "
        "Therefore we check the boundary condition. "
        "Therefore we check the boundary condition. "
        "Therefore we check the boundary condition. "
        "Therefore we check the boundary condition. "
        "Therefore we check the boundary condition. ";
    assert(det.feed(phrase_loop).loop_detected);
  }

  // 3. Japanese degenerate loop (multi-byte UTF-8 split across 1-byte chunks).
  {
    Mistral5RepetitionLoopDetector det;
    const std::string jp_loop =
        "なるほどなるほどなるほどなるほどなるほどなるほどなるほど";
    bool tripped = false;
    for (char c : jp_loop) {
      if (det.feed(std::string_view(&c, 1U)).loop_detected) {
        tripped = true;
        break;
      }
    }
    assert(tripped);
  }

  // 4. Non-adjacent 4-word N-gram loop in sliding window.
  {
    Mistral5RepetitionLoopDetector det;
    const std::string ngram_loop =
        "Step one: check the cache line alignment carefully. "
        "Step two: check the cache line alignment carefully. "
        "Step three: check the cache line alignment carefully. "
        "Step four: check the cache line alignment carefully. "
        "Step five: check the cache line alignment carefully. ";
    assert(det.feed(ngram_loop).loop_detected);
    assert(det.status().kind == RepetitionKind::NgramFrequency);
  }

  // 5. False-positive freedom: normal English + Japanese + C++ code + markdown dividers + JSON.
  {
    Mistral5RepetitionLoopDetector det;
    const std::string normal_text =
        "NemoChonk-Nano-95B-A7B uses a 72-sublayer hybrid architecture combining 32 GDP "
        "linear-attention layers, 8 DSA sparse-MQA layers, 28 MoE FFN layers, and 4 dense FFN "
        "layers. Its FP8 KV cache requires exactly 5 KiB per token across all 8 DSA layers.\n"
        "----------------------------------------\n"
        "日本語の通常テキストも誤検知しないことを確認します。宮崎県の海岸線は南北に長く、"
        "サーフィンや観光に適した穏やかな気候が特徴です。温度は18度で晴れです。\n"
        "        int sum = 0;\n"
        "        for (int i = 0; i < 10; ++i) { sum += i; }\n"
        "[{\"id\": 1, \"name\": \"alpha\"}, {\"id\": 2, \"name\": \"beta\"}, "
        "{\"id\": 3, \"name\": \"gamma\"}, {\"id\": 4, \"name\": \"delta\"}]\n";
    assert(!det.feed(normal_text).loop_detected);
  }
}

} // namespace

int main() {
  test_multiturn_prompt_formatting();
  test_streaming_char_by_char_think_and_tool_calls_utf8();
  test_streaming_tekken_inline_tool_calls_and_brackets();
  test_long_tool_arguments_quote_state();
  test_effort_controller_guards();
  test_repetition_loop_detector_precision_and_no_false_positives();
  std::cout << "test_mistral5_chat: PASS\n";
  return 0;
}
