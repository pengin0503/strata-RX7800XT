#include "nemochonk_mistral5_v15_template.hpp"

#include <algorithm>
#include <cassert>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace strata::nemochonk;

bool is_valid_utf8(std::string_view s) {
  size_t i = 0U;
  while (i < s.size()) {
    const unsigned char b0 = static_cast<unsigned char>(s[i]);
    if ((b0 & 0x80U) == 0U) {
      ++i;
      continue;
    }
    size_t len = 0U;
    if ((b0 & 0xE0U) == 0xC0U) {
      len = 2U;
    } else if ((b0 & 0xF0U) == 0xE0U) {
      len = 3U;
    } else if ((b0 & 0xF8U) == 0xF0U) {
      len = 4U;
    } else {
      return false;
    }
    if (i + len > s.size()) return false;
    for (size_t k = 1U; k < len; ++k) {
      if ((static_cast<unsigned char>(s[i + k]) & 0xC0U) != 0x80U) {
        return false;
      }
    }
    i += len;
  }
  return true;
}

// Upstream #35028 Test 1: Consecutive user messages merged into a single [INST]...[/INST] separated by \n\n.
void test_consecutive_user_messages() {
  std::vector<V15Message> msgs;
  msgs.push_back(V15Message::make_system("You are NemoChonk."));
  msgs.push_back(V15Message::make_user("First user line."));
  msgs.push_back(V15Message::make_user("Second user line."));
  msgs.push_back(V15Message::make_user("Third user line."));

  V15TemplateOptions opts{};
  opts.reasoning_effort = "high";

  const V15RenderResult res = Mistral5V15Template::render(msgs, opts);
  assert(res.ok);
  const std::string expected =
      "<s>[SYSTEM_PROMPT]You are NemoChonk.[/SYSTEM_PROMPT]"
      "[MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS]"
      "[INST]First user line.\n\nSecond user line.\n\nThird user line.[/INST]";
  assert(res.prompt == expected);

  // Also verify multimodal [IMG] resets state.text so no spurious \n\n precedes text immediately after [IMG].
  std::vector<V15Message> img_msgs;
  V15Message u1{};
  u1.role = "user";
  u1.content_parts = {
      V15ContentPart::make_text("Look at this:"),
      V15ContentPart::make_image(),
  };
  img_msgs.push_back(u1);
  img_msgs.push_back(V15Message::make_user("What is in it?"));

  const V15RenderResult img_res = Mistral5V15Template::render(img_msgs, opts);
  assert(img_res.ok);
  assert(img_res.prompt ==
         "<s>[MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS]"
         "[INST]Look at this:[IMG]What is in it?[/INST]");
}

// Upstream #35028 Test 2: Reversed parallel tool results reordered to match preceding assistant tool_calls IDs.
void test_reversed_parallel_tool_results() {
  std::vector<V15Message> msgs;
  msgs.push_back(V15Message::make_system("Use weather tools when asked."));
  msgs.push_back(V15Message::make_user("Check weather in Tokyo and Paris."));

  std::vector<V15ToolCall> calls;
  calls.push_back(V15ToolCall{"call_tokyo", "get_weather", "{\"city\":\"Tokyo\"}"});
  calls.push_back(V15ToolCall{"call_paris", "get_weather", "{\"city\":\"Paris\"}"});
  msgs.push_back(V15Message::make_assistant("", "Call both cities in parallel.", calls));

  // Supply tool results in REVERSED order relative to assistant's tool_calls.
  msgs.push_back(V15Message::make_tool("call_paris", "{\"city\":\"Paris\",\"temp_c\":14}"));
  msgs.push_back(V15Message::make_tool("call_tokyo", "{\"city\":\"Tokyo\",\"temp_c\":21}"));
  // Plus an unmatched/extra tool result (must appear after matched results in original order).
  msgs.push_back(V15Message::make_tool("call_extra", "{\"note\":\"extra\"}"));

  msgs.push_back(V15Message::make_assistant("Tokyo is 21C and Paris is 14C."));

  V15TemplateOptions opts{};
  opts.reasoning_effort = "low";
  opts.tools.push_back(V15ToolDefinition{
      "get_weather",
      "Get weather by city",
      "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}"});
  opts.tools.push_back(V15ToolDefinition{
      "get_time",
      "",
      ""});

  const V15RenderResult res = Mistral5V15Template::render(msgs, opts);
  assert(res.ok);

  // Verify exact [AVAILABLE_TOOLS] formatting with ", " separator and default empty description/parameters.
  const std::string expected_tools =
      "[AVAILABLE_TOOLS]["
      "{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get weather by city\","
      "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}, "
      "{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"description\":\"\",\"parameters\":{}}}"
      "][/AVAILABLE_TOOLS]";
  assert(res.prompt.find(expected_tools) != std::string::npos);

  // Verify [TOOL_CALLS]<name>[ARGS]<json> for both parallel calls followed by </s>.
  const std::string expected_calls =
      "[THINK]Call both cities in parallel.[/THINK]"
      "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Tokyo\"}"
      "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}</s>";
  assert(res.prompt.find(expected_calls) != std::string::npos);

  // Verify [TOOL_RESULTS] were reordered to Tokyo first, then Paris, then unmatched extra!
  const std::string expected_results =
      "[TOOL_RESULTS]{\"city\":\"Tokyo\",\"temp_c\":21}[/TOOL_RESULTS]"
      "[TOOL_RESULTS]{\"city\":\"Paris\",\"temp_c\":14}[/TOOL_RESULTS]"
      "[TOOL_RESULTS]{\"note\":\"extra\"}[/TOOL_RESULTS]";
  assert(res.prompt.find(expected_results) != std::string::npos);

  // Verify assistant prefix=true omits </s>.
  std::vector<V15Message> prefix_msgs;
  prefix_msgs.push_back(V15Message::make_user("Continue:"));
  prefix_msgs.push_back(V15Message::make_assistant("Here is the start", "", {}, /*is_prefix=*/true));
  const V15RenderResult prefix_res = Mistral5V15Template::render(prefix_msgs);
  assert(prefix_res.ok);
  assert(prefix_res.prompt ==
         "<s>[MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS]"
         "[INST]Continue:[/INST]Here is the start");
  assert(prefix_res.prompt.find("</s>") == std::string::npos);
}

// Upstream #35028 Test 3: Streaming & non-streaming [THINK] + [TOOL_CALLS]<name>[ARGS]<json> (both modes).
void test_streaming_and_non_streaming_think_and_tool_calls() {
  const std::string raw =
      "[THINK]Need weather for two cities. Keep [brackets] intact.[/THINK]"
      "Checking both cities [1, 2] and [TH] now."
      "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Tokyo\",\"meta\":{\"note\":\"contains } and [TOOL_CALLS]\"}}"
      "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\",\"unit\":\"celsius\"}</s>";

  // Mode A: Non-streaming parse.
  const V15ParsedAssistantOutput non_stream = Mistral5V15StreamParser::parse(raw);
  assert(non_stream.eos_seen);
  assert(!non_stream.unclosed_think);
  assert(!non_stream.incomplete_tool_call);
  assert(non_stream.reasoning_content == "Need weather for two cities. Keep [brackets] intact.");
  assert(non_stream.content == "Checking both cities [1, 2] and [TH] now.");
  assert(non_stream.tool_calls.size() == 2U);
  assert(non_stream.tool_calls[0].name == "get_weather");
  assert(non_stream.tool_calls[0].arguments_json ==
         "{\"city\":\"Tokyo\",\"meta\":{\"note\":\"contains } and [TOOL_CALLS]\"}}");
  assert(non_stream.tool_calls[1].name == "get_weather");
  assert(non_stream.tool_calls[1].arguments_json == "{\"city\":\"Paris\",\"unit\":\"celsius\"}");

  // Mode B: Streaming 1-byte-at-a-time and 3-byte-at-a-time must match non-streaming identically.
  for (const size_t step : {size_t{1U}, size_t{2U}, size_t{3U}, size_t{7U}}) {
    Mistral5V15StreamParser parser;
    std::string stream_reasoning;
    std::string stream_content;
    std::vector<V15ToolCall> stream_calls;

    for (size_t i = 0U; i < raw.size(); i += step) {
      const size_t n = std::min<size_t>(step, raw.size() - i);
      const V15StreamDelta d = parser.feed(std::string_view(raw.data() + i, n));
      assert(is_valid_utf8(d.reasoning_content));
      assert(is_valid_utf8(d.content));
      stream_reasoning += d.reasoning_content;
      stream_content += d.content;
      for (const auto& tc : d.tool_calls) {
        stream_calls.push_back(tc);
      }
    }
    const V15StreamDelta tail = parser.flush();
    stream_reasoning += tail.reasoning_content;
    stream_content += tail.content;
    for (const auto& tc : tail.tool_calls) {
      stream_calls.push_back(tc);
    }

    assert(parser.eos_seen());
    assert(stream_reasoning == non_stream.reasoning_content);
    assert(stream_content == non_stream.content);
    assert(stream_calls.size() == 2U);
    assert(stream_calls[0].name == non_stream.tool_calls[0].name);
    assert(stream_calls[0].arguments_json == non_stream.tool_calls[0].arguments_json);
    assert(stream_calls[1].name == non_stream.tool_calls[1].name);
    assert(stream_calls[1].arguments_json == non_stream.tool_calls[1].arguments_json);
  }

  // Verify unclosed [THINK] flushes reasoning cleanly on EOF.
  const V15ParsedAssistantOutput unclosed = Mistral5V15StreamParser::parse("[THINK]Truncated thought");
  assert(unclosed.unclosed_think);
  assert(!unclosed.eos_seen);
  assert(unclosed.reasoning_content == "Truncated thought");
  assert(unclosed.content.empty());
}

// Upstream #35028 Test 4: [MODEL_SETTINGS] with low/high/max, strict vs legacy medium, and json_schema ordering.
void test_model_settings_effort_and_json_schema() {
  const std::vector<V15Message> msgs = {V15Message::make_user("Return JSON.")};

  // Valid efforts: low, high, max, and empty -> default high.
  for (const std::pair<std::string, std::string>& tc : std::vector<std::pair<std::string, std::string>>{
           {"low", "low"},
           {"high", "high"},
           {"max", "max"},
           {"", "high"},
       }) {
    V15TemplateOptions opts{};
    opts.reasoning_effort = tc.first;
    const V15RenderResult res = Mistral5V15Template::render(msgs, opts);
    assert(res.ok);
    assert(res.warnings.empty());
    assert(res.effective_reasoning_effort == tc.second);
    const std::string expected_settings =
        "[MODEL_SETTINGS]{\"reasoning_effort\":\"" + tc.second + "\"}[/MODEL_SETTINGS]";
    assert(res.prompt.find(expected_settings) != std::string::npos);
  }

  // Strict mode rejects legacy "medium" and unknown values.
  {
    V15TemplateOptions opts{};
    opts.reasoning_effort = "medium";
    opts.strict_reasoning_effort = true;
    const V15RenderResult res = Mistral5V15Template::render(msgs, opts);
    assert(!res.ok);
    assert(res.error == "reasoning_effort must be low, high or max");
  }
  {
    V15TemplateOptions opts{};
    opts.reasoning_effort = "none";
    opts.strict_reasoning_effort = false;
    const V15RenderResult res = Mistral5V15Template::render(msgs, opts);
    assert(!res.ok);
    assert(res.error == "reasoning_effort must be low, high or max");
  }

  // Non-strict mode maps legacy "medium" -> "high" with a warning.
  {
    V15TemplateOptions opts{};
    opts.reasoning_effort = "medium";
    opts.strict_reasoning_effort = false;
    const V15RenderResult res = Mistral5V15Template::render(msgs, opts);
    assert(res.ok);
    assert(res.effective_reasoning_effort == "high");
    assert(res.warnings.size() == 1U);
    assert(res.prompt.find("[MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS]") != std::string::npos);
  }

  // Optional json_schema key MUST appear BEFORE reasoning_effort inside [MODEL_SETTINGS].
  {
    V15TemplateOptions opts{};
    opts.reasoning_effort = "max";
    opts.json_schema = "{\"type\":\"object\",\"properties\":{\"answer\":{\"type\":\"integer\"}},\"required\":[\"answer\"]}";
    const V15RenderResult res = Mistral5V15Template::render(msgs, opts);
    assert(res.ok);
    const std::string expected =
        "[MODEL_SETTINGS]{\"json_schema\":{\"type\":\"object\",\"properties\":{\"answer\":{\"type\":\"integer\"}},"
        "\"required\":[\"answer\"]},\"reasoning_effort\":\"max\"}[/MODEL_SETTINGS]";
    assert(res.prompt.find(expected) != std::string::npos);
    const size_t pos_schema = res.prompt.find("\"json_schema\":");
    const size_t pos_effort = res.prompt.find("\"reasoning_effort\":");
    assert(pos_schema != std::string::npos && pos_effort != std::string::npos && pos_schema < pos_effort);
  }

  // Error handling: unsupported role and unsupported content part.
  {
    std::vector<V15Message> bad_role;
    V15Message m{};
    m.role = "developer";
    m.content = "hi";
    bad_role.push_back(m);
    const V15RenderResult res = Mistral5V15Template::render(bad_role);
    assert(!res.ok);
    assert(res.error == "Unsupported role: developer");
  }
  {
    std::vector<V15Message> bad_part;
    V15Message m{};
    m.role = "user";
    m.content_parts = {V15ContentPart::make_thinking("not allowed in user")};
    bad_part.push_back(m);
    const V15RenderResult res = Mistral5V15Template::render(bad_part);
    assert(!res.ok);
    assert(res.error == "Unsupported content for user");
  }
}

// Test 5: Full Japanese UTF-8 round-trip (template render + 1-byte streaming parse + re-render).
void test_japanese_utf8_round_trip() {
  const std::string jp_reasoning = "宮崎県と鹿児島県の天気を同時に取得します。";
  const std::string jp_content = "両県の天気を確認しますね！";
  const std::string jp_args_1 = "{\"city\":\"宮崎市\",\"unit\":\"摂氏\"}";
  const std::string jp_args_2 = "{\"city\":\"鹿児島市\",\"unit\":\"摂氏\"}";

  // Step 1: Stream-parse a raw Japanese assistant output 1 byte at a time (splitting every 3-byte UTF-8 char).
  const std::string raw_assistant =
      "[THINK]" + jp_reasoning + "[/THINK]" +
      jp_content +
      "[TOOL_CALLS]get_weather[ARGS]" + jp_args_1 +
      "[TOOL_CALLS]get_weather[ARGS]" + jp_args_2 + "</s>";

  Mistral5V15StreamParser parser;
  std::string out_reasoning;
  std::string out_content;
  std::vector<V15ToolCall> out_calls;
  for (size_t i = 0U; i < raw_assistant.size(); ++i) {
    const V15StreamDelta d = parser.feed(std::string_view(raw_assistant.data() + i, 1U));
    assert(is_valid_utf8(d.reasoning_content));
    assert(is_valid_utf8(d.content));
    out_reasoning += d.reasoning_content;
    out_content += d.content;
    for (const auto& tc : d.tool_calls) {
      out_calls.push_back(tc);
    }
  }
  const V15StreamDelta tail = parser.flush();
  assert(is_valid_utf8(tail.reasoning_content));
  assert(is_valid_utf8(tail.content));
  out_reasoning += tail.reasoning_content;
  out_content += tail.content;
  for (const auto& tc : tail.tool_calls) {
    out_calls.push_back(tc);
  }

  assert(parser.eos_seen());
  assert(out_reasoning == jp_reasoning);
  assert(out_content == jp_content);
  assert(out_calls.size() == 2U);
  assert(out_calls[0].name == "get_weather");
  assert(out_calls[0].arguments_json == jp_args_1);
  assert(out_calls[1].name == "get_weather");
  assert(out_calls[1].arguments_json == jp_args_2);

  // Step 2: Re-render full conversation with parsed Japanese assistant message & reversed Japanese tool results.
  std::vector<V15Message> msgs;
  msgs.push_back(V15Message::make_system("あなたは親切な日本語アシスタントです。"));
  msgs.push_back(V15Message::make_user("宮崎市と鹿児島市の天気を教えてください。"));
  msgs.push_back(V15Message::make_user("傘は必要ですか？"));
  msgs.push_back(V15Message::make_assistant(out_content, out_reasoning, out_calls));
  msgs.push_back(V15Message::make_tool(out_calls[1].id, "{\"city\":\"鹿児島市\",\"weather\":\"小雨\"}"));
  msgs.push_back(V15Message::make_tool(out_calls[0].id, "{\"city\":\"宮崎市\",\"weather\":\"晴れ\"}"));

  V15TemplateOptions opts{};
  opts.reasoning_effort = "high";
  opts.tools.push_back(V15ToolDefinition{
      "get_weather",
      "指定された都市の天気を取得する",
      "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}"});

  const V15RenderResult rendered = Mistral5V15Template::render(msgs, opts);
  assert(rendered.ok);
  assert(is_valid_utf8(rendered.prompt));
  assert(rendered.prompt.find("[INST]宮崎市と鹿児島市の天気を教えてください。\n\n傘は必要ですか？[/INST]") !=
         std::string::npos);
  assert(rendered.prompt.find(raw_assistant) != std::string::npos);
  const std::string expected_reordered_jp_results =
      "[TOOL_RESULTS]{\"city\":\"宮崎市\",\"weather\":\"晴れ\"}[/TOOL_RESULTS]"
      "[TOOL_RESULTS]{\"city\":\"鹿児島市\",\"weather\":\"小雨\"}[/TOOL_RESULTS]";
  assert(rendered.prompt.find(expected_reordered_jp_results) != std::string::npos);
}

}  // namespace

int main() {
  test_consecutive_user_messages();
  test_reversed_parallel_tool_results();
  test_streaming_and_non_streaming_think_and_tool_calls();
  test_model_settings_effort_and_json_schema();
  test_japanese_utf8_round_trip();
  std::cout << "test_mistral5_v15_template: ALL PASS\n";
  return 0;
}
