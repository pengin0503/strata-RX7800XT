#include "nemochonk_tekken_tokenizer.hpp"
#include "nemochonk_test_util.hpp"

#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace strata::nemochonk;

int g_failures = 0;

#undef CHECK
#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " -> " << #cond << "\n"; \
      ++g_failures;                                                                      \
    }                                                                                    \
  } while (0)

void test_malformed_vocab_and_base64() {
  TekkenTokenizer t;
  std::string err, b;
  CHECK(!t.load_from_json(R"({"vocab":[{"rank":0,"token_bytes":"YQ=="},{"rank":0,"token_bytes":"Yg=="}]})",&err));
  CHECK(!t.load_from_json(R"({"special_tokens":[{"rank":70,"token_str":"@x"},{"rank":70,"token_str":"@y"}]})",&err));
  CHECK(!t.load_from_json(R"({"special_tokens":[{"rank":70,"token_str":"@x"},{"rank":71,"token_str":"@x"}]})",&err));
  CHECK(!tekken_detail::base64_decode("YR==",b,&err));
  CHECK(!tekken_detail::base64_decode("YWJj!!!!",b,&err));
  CHECK(b.empty());
  CHECK(tekken_detail::base64_decode("Y WJj\n",b,&err));
  CHECK(b == "abc");
  CHECK(t.load_from_json(R"({"vocab":[{"rank":9,"token_bytes":"YQ=="},{"rank":7,"token_bytes":"YQ=="}]})",&err));
  CHECK(t.encode("a")==std::vector<uint32_t>{1007});
  CHECK(t.decode(t.encode("a"))=="a");
}
void test_long_sparse_merge_and_special_spans_r11() {
  TekkenTokenizer t; std::string err;
  // Only "ab" is an initial pair; the longer rank chain consumes bytes
  // to its left and right. Trimming may not assume that unmergeable
  // adjacent original bytes are permanent BPE boundaries.
  const auto json=R"({"vocab":[{"rank":256,"token_bytes":"YWI="},{"rank":257,"token_bytes":"YWJj"},{"rank":258,"token_bytes":"eGFiYw=="},{"rank":259,"token_bytes":"eHhhYmM="},{"rank":260,"token_bytes":"eHhhYmN4"}],"special_tokens":[{"rank":70,"token_str":"@abc"},{"rank":71,"token_str":"#x"}]})";
  CHECK(t.load_from_json(json,&err));
  const auto byte=t.encode("_",false,false,false)[0];
  std::string long_text(32768,'_');
  long_text.replace(16384,6,"xxabcx");
  auto ids=t.encode(long_text,false,false,false);
  CHECK(ids.size()==long_text.size()-5);
  CHECK(ids[16384]==1260);
  CHECK(std::all_of(ids.begin(),ids.begin()+16384,[&](uint32_t id){return id==byte;}));
  CHECK(std::all_of(ids.begin()+16385,ids.end(),[&](uint32_t id){return id==byte;}));
  CHECK(t.decode(ids)==long_text);
  std::string controls=std::string(2000,'_')+"@abc#x"+std::string(2000,'_');
  ids=t.encode(controls);
  CHECK(ids.size()==4002 && ids[2000]==70 && ids[2001]==71);
  CHECK(t.decode(ids)==controls);
  CHECK(t.decode(t.encode(controls,false,false,false))==controls);
  test_util::ScopedTempDir tmp("r11_tekken_file_cap");
  const auto path=tmp.path()/"tekken.json";
  {std::ofstream f(path,std::ios::binary);f<<json;}
  CHECK(t.load_from_file(path.string(),&err));
  std::error_code ec;
  std::filesystem::resize_file(path,TekkenTokenizer::kMaxTokenizerJsonBytes+1,ec);
  if(!ec) CHECK(!t.load_from_file(path.string(),&err));
  CHECK(t.encode("xxabcx",false,false,false)==std::vector<uint32_t>{1260});
}
void test_fast_bpe_boundary_cases() {
  TekkenTokenizer tok;
  std::string err;
  const auto json=R"({"config":{"default_vocab_size":4096,"default_num_special_tokens":1000},"special_tokens":[{"rank":70,"token_str":"@a"},{"rank":71,"token_str":"@ab"}],"vocab":[{"rank":270,"token_bytes":"YWE="},{"rank":260,"token_bytes":"YWE="},{"rank":258,"token_bytes":"YWI="},{"rank":259,"token_bytes":"YmE="},{"rank":262,"token_bytes":"YWFi"},{"rank":263,"token_bytes":"YWFh"},{"rank":264,"token_bytes":"YWJh"},{"rank":267,"token_bytes":"AAE="}]})";
  CHECK(tok.load_from_json(json,&err));
  const std::vector<uint32_t> a={1260};  // min rank of identical byte spelling
  CHECK(tok.encode("aa")==a);
  const std::vector<uint32_t> special={71};
  CHECK(tok.encode("@ab")==special);
  CHECK(tok.encode("@ab",false,false,false).size()==2); // '@' + merged 'ab'
  const std::vector<uint32_t> aba={1264}; // 'ab'(258) and 'a' -> 'aba'(264)
  CHECK(tok.encode("aba")==aba);
  const std::vector<uint32_t> nul={1267};
  CHECK(tok.encode(std::string_view("\0\1",2))==nul);
  const std::string unmergeable(8192,'x');
  auto ids=tok.encode(unmergeable);
  CHECK(ids.size()==unmergeable.size() && tok.decode(ids)==unmergeable);
  auto copy=tok;
  tok.init_synthetic(); // resets all auxiliary tables and matcher
  CHECK(tok.encode("aa").size()==2);
  CHECK(copy.encode("aa")==a);
  tok=std::move(copy);
  CHECK(tok.encode("aa")==a);
}

void test_dense_and_sparse_vocab_storage() {
  const char alphabet[]="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  for(unsigned slots:{256U,4096U}) {
    std::string json="{\"config\":{\"default_num_special_tokens\":1000,\"default_vocab_size\":"+
        std::to_string(1000+slots)+"},\"vocab\":[";
    // At these densities the same dictionary selects direct indexed and
    // sparse map routes respectively; fallback fills all absent byte ranks.
    for(unsigned i=0;i<192;++i) {
      if(i) json+=",";
      const char b64[]={alphabet[i>>2],alphabet[(i&3)<<4],'=','='};
      json+="{\"rank\":"+std::to_string(i)+",\"token_bytes\":\""+std::string(b64,4)+"\"}";
    }
    json+="]}";
    TekkenTokenizer tok;
    std::string err; CHECK(tok.load_from_json(json,&err));
    CHECK(tok.loaded_vocab_entries()==256);
    std::string all;for(unsigned i=0;i<256;++i)all.push_back(char(i));
    auto ids=tok.encode(all,false,false,false);
    CHECK(ids.size()==256 && tok.decode(ids)==all);
    CHECK(tok.decode({1000+slots,UINT32_MAX}).empty());
    auto copy=tok;
    tok.init_synthetic();
    CHECK(tok.loaded_vocab_entries()==256 && copy.decode(ids)==all);
    tok=std::move(copy);
    CHECK(tok.decode(ids)==all);
    CHECK(!tok.load_from_json("{bad",&err));
    CHECK(tok.decode(ids)==all);
  }
}

void test_synthetic_init_and_special_tokens() {
  TekkenTokenizer tok;
  CHECK(tok.is_initialized());
  CHECK(tok.version() == "v15");
  CHECK(tok.vocab_size() == kVocabSize);
  CHECK(tok.vocab_size() == 262144U);
  CHECK(tok.num_special_tokens() == kDefaultNumSpecialTokens);

  const std::vector<std::string_view> required_specials = {
      kTokBos,
      kTokEos,
      kTokInst,
      kTokInstEnd,
      kTokThink,
      kTokThinkEnd,
      kTokToolCalls,
      kTokToolResults,
      kTokSystemPrompt,
      kTokSystemPromptEnd,
  };

  for (std::string_view s : required_specials) {
    const auto id = tok.special_token_id(s);
    CHECK(id.has_value());
    if (id.has_value()) {
      CHECK(*id < tok.num_special_tokens());
      CHECK(tok.is_special_token(*id));
      const auto encoded = tok.encode(s, /*add_bos=*/false, /*add_eos=*/false, /*parse_special=*/true);
      CHECK(encoded.size() == 1U);
      if (encoded.size() == 1U) {
        CHECK(encoded[0] == *id);
      }
      CHECK(tok.decode(encoded, /*skip_special_tokens=*/false) == s);
      CHECK(tok.decode(encoded, /*skip_special_tokens=*/true).empty());
    }
  }
}

void test_roundtrip_utf8_japanese_emoji_and_binary(const TekkenTokenizer& tok) {
  std::string all_bytes;
  all_bytes.reserve(256);
  for (uint32_t b = 0; b < 256U; ++b) {
    all_bytes.push_back(static_cast<char>(b));
  }

  std::string embedded_nul("abc", 3);
  embedded_nul.push_back('\0');
  embedded_nul.append("xyz", 3);
  embedded_nul.push_back('\0');

  const std::string invalid_utf8("\x80\xFF\xC0\xAF\xED\xA0\x80\xF4\x90\x80\x80\xFE\xFF", 13);

  const std::vector<std::string> samples = {
      "",
      "Hello, NemoChonk-Nano-95B-A7B-Preview!",
      "the quick brown fox jumps over the lazy dog",
      "こんにちは世界！日本語のトークナイザ検証：東京・宮崎県・漢字・カタカナ・ひらがな",
      "Emoji test: 🚀✨🧠👨‍👩‍👧‍👦🇯🇵🔥",
      embedded_nul,
      invalid_utf8,
      all_bytes,
  };

  for (const std::string& sample : samples) {
    const auto ids = tok.encode(sample, /*add_bos=*/false, /*add_eos=*/false, /*parse_special=*/false);
    for (uint32_t id : ids) {
      CHECK(id >= tok.num_special_tokens());
      CHECK(id < tok.vocab_size());
    }
    const std::string decoded = tok.decode(ids, /*skip_special_tokens=*/false);
    CHECK(decoded == sample);
  }

  // Test add_bos / add_eos + skip_special_tokens
  const std::string text = "日本語🚀test";
  const auto with_bos_eos = tok.encode(text, /*add_bos=*/true, /*add_eos=*/true, /*parse_special=*/true);
  CHECK(with_bos_eos.size() >= 3U);
  CHECK(with_bos_eos.front() == tok.bos_id());
  CHECK(with_bos_eos.back() == tok.eos_id());
  CHECK(tok.decode(with_bos_eos, /*skip_special_tokens=*/true) == text);
  CHECK(tok.decode(with_bos_eos, /*skip_special_tokens=*/false) == "<s>" + text + "</s>");
}

void test_load_tekken_json_and_bpe_merges() {
  // Base64 encodings:
  // "th" = "dGg="
  // "the" = "dGhl"
  // "hello" = "aGVsbG8="
  // " world" = "IHdvcmxk"
  // "日本" (\xE6\x97\xA5\xE6\x9C\xAC) = "5pel5pys"
  // "日" (\xE6\x97\xA5) = "5pel"
  // "本" (\xE6\x9C\xAC) = "5pys"
  // "\xE6\x97" = "5pc="
  // "\xE6\x9C" = "5pw="
  const std::string json_str = R"({
    "config": {
      "version": "v15",
      "default_vocab_size": 262144,
      "default_num_special_tokens": 1000
    },
    "special_tokens": [
      { "rank": 0, "token_str": "<unk>", "is_control": true },
      { "rank": 1, "token_str": "<s>", "is_control": true },
      { "rank": 2, "token_str": "</s>", "is_control": true },
      { "rank": 3, "token_str": "[INST]", "is_control": true },
      { "rank": 4, "token_str": "[/INST]", "is_control": true },
      { "rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": true },
      { "rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": true },
      { "rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true },
      { "rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true },
      { "rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true },
      { "rank": 35, "token_str": "[THINK]", "is_control": true },
      { "rank": 36, "token_str": "[/THINK]", "is_control": true }
    ],
    "vocab": [
      { "rank": 256, "token_bytes": "dGg=" },
      { "rank": 257, "token_bytes": "dGhl" },
      { "rank": 258, "token_bytes": "aGVs" },
      { "rank": 259, "token_bytes": "bG8=" },
      { "rank": 260, "token_bytes": "aGVsbG8=" },
      { "rank": 261, "token_bytes": "IHdvcmxk" },
      { "rank": 262, "token_bytes": "5pc=" },
      { "rank": 263, "token_bytes": "5pel" },
      { "rank": 264, "token_bytes": "5pw=" },
      { "rank": 265, "token_bytes": "5pys" },
      { "rank": 266, "token_bytes": "5pel5pys" }
    ]
  })";

  TekkenTokenizer tok;
  std::string err;
  CHECK(tok.load_from_json(json_str, &err));
  CHECK(err.empty());
  CHECK(tok.vocab_size() == 262144U);
  CHECK(tok.num_special_tokens() == 1000U);

  // Verify BPE merges: "the" -> [1000 + 257]
  const auto the_ids = tok.encode("the", false, false, false);
  CHECK(the_ids.size() == 1U);
  if (the_ids.size() == 1U) {
    CHECK(the_ids[0] == 1257U);
  }
  CHECK(tok.decode(the_ids) == "the");

  // Verify multi-step BPE merge: "日本" -> bytes merge into "日" (263) + "本" (265) -> "日本" (266)
  const auto jp_ids = tok.encode("日本", false, false, false);
  CHECK(jp_ids.size() == 1U);
  if (jp_ids.size() == 1U) {
    CHECK(jp_ids[0] == 1266U);
  }
  CHECK(tok.decode(jp_ids) == "日本");

  // Verify full round-trip on the BPE-loaded tokenizer as well.
  test_roundtrip_utf8_japanese_emoji_and_binary(tok);

  // Also test load_from_file using a temporary file.
  const strata::nemochonk::test_util::ScopedTempDir tmp_dir("nemochonk_test_tekken_v15");
  const std::string tmp_path = tmp_dir.file("tekken_v15.json");
  {
    std::ofstream ofs(tmp_path, std::ios::binary);
    ofs << json_str;
  }
  TekkenTokenizer file_tok;
  err.clear();
  CHECK(file_tok.load_from_file(tmp_path, &err));
  CHECK(err.empty());
  CHECK(file_tok.encode("the", false, false, false) == std::vector<uint32_t>{1257U});
}

void test_error_handling_and_bounds_safety() {
  TekkenTokenizer tok;
  std::string err;

  // Invalid JSON should fail and leave existing tokenizer intact.
  CHECK(!tok.load_from_json("{not valid json", &err));
  CHECK(!err.empty());
  CHECK(tok.is_initialized());
  CHECK(tok.vocab_size() == kVocabSize);

  // Out-of-bounds special token rank rejected.
  err.clear();
  CHECK(!tok.load_from_json(R"({
    "config": { "version": "v15", "default_vocab_size": 262144, "default_num_special_tokens": 1000 },
    "special_tokens": [ { "rank": 1000, "token_str": "[BAD]" } ]
  })", &err));
  CHECK(!err.empty());

  // Out-of-bounds vocab rank rejected.
  err.clear();
  CHECK(!tok.load_from_json(R"({
    "config": { "version": "v15", "default_vocab_size": 262144, "default_num_special_tokens": 1000 },
    "vocab": [ { "rank": 261144, "token_bytes": "YQ==" } ]
  })", &err));
  CHECK(!err.empty());

  // Invalid base64 rejected.
  err.clear();
  CHECK(!tok.load_from_json(R"({
    "config": { "version": "v15", "default_vocab_size": 262144, "default_num_special_tokens": 1000 },
    "vocab": [ { "rank": 300, "token_bytes": "%%%NOT_BASE64%%%" } ]
  })", &err));
  CHECK(!err.empty());

  // Empty text is a reserved control-token slot, not an admitted spelling;
  // a later real definition of that rank must remain compatible.
  err.clear();
  CHECK(tok.load_from_json(R"({
    "config": { "version": "v15", "default_vocab_size": 262144, "default_num_special_tokens": 1000 },
    "special_tokens": [ { "rank": 999, "token_str": "" }, { "rank": 999, "token_str": "[R10]" } ]
  })", &err));
  CHECK(tok.decode(std::vector<uint32_t>{999U}, false) == "[R10]");

  // Out-of-bounds decode IDs safely ignored without crash.
  const std::vector<uint32_t> oob_ids = {
      tok.bos_id(),
      kVocabSize,
      kVocabSize + 12345U,
      std::numeric_limits<uint32_t>::max(),
      tok.eos_id(),
  };
  CHECK(tok.decode(oob_ids, /*skip_special_tokens=*/false) == "<s></s>");
  CHECK(tok.decode(oob_ids, /*skip_special_tokens=*/true).empty());
}

void test_v15_chat_template_formatting() {
  TekkenTokenizer tok;

  const std::string tools_json =
      R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}])";

  const std::vector<TekkenChatMessage> conversation = {
      TekkenChatMessage{ChatRole::System, "You are NemoChonk-Nano.", "", "", "", ""},
      TekkenChatMessage{ChatRole::User, "What is the weather in Miyazaki?", "", "", "", ""},
      TekkenChatMessage{
          ChatRole::Assistant,
          "",
          "Need to call get_weather for Miyazaki.",
          R"([{"name":"get_weather","arguments":{"city":"Miyazaki"}}])",
          "",
          "",
      },
      TekkenChatMessage{
          ChatRole::Tool,
          "Sunny, 16C",
          "",
          "",
          "call_1",
          "get_weather",
      },
  };

  for (const auto& [effort, expected_label] : std::vector<std::pair<ReasoningEffort, std::string>>{
           {ReasoningEffort::Low, "reasoning_effort: low"},
           {ReasoningEffort::High, "reasoning_effort: high"},
           {ReasoningEffort::Max, "reasoning_effort: max"},
       }) {
    const std::string prompt =
        TekkenTokenizer::format_v15_chat_prompt(conversation, effort, tools_json, true);

    CHECK(prompt.find("<s>") == 0U);
    CHECK(prompt.find("[SYSTEM_PROMPT]") != std::string::npos);
    CHECK(prompt.find(expected_label) != std::string::npos);
    CHECK(prompt.find("You are NemoChonk-Nano.") != std::string::npos);
    CHECK(prompt.find("[/SYSTEM_PROMPT]") != std::string::npos);
    CHECK(prompt.find("[AVAILABLE_TOOLS]" + tools_json + "[/AVAILABLE_TOOLS]") != std::string::npos);
    CHECK(prompt.find("[INST]What is the weather in Miyazaki?[/INST]") != std::string::npos);
    CHECK(prompt.find("[THINK]Need to call get_weather for Miyazaki.[/THINK]") != std::string::npos);
    CHECK(prompt.find("[TOOL_CALLS]") != std::string::npos);
    CHECK(prompt.find("[TOOL_RESULTS]") != std::string::npos);
    CHECK(prompt.find("[/TOOL_RESULTS]") != std::string::npos);
    CHECK(prompt.size()>=7 && prompt.compare(prompt.size()-7,7,"[THINK]")==0);

    const auto encoded = tok.encode_v15_chat_prompt(conversation, effort, tools_json, true);
    CHECK(!encoded.empty());
    CHECK(encoded.front() == tok.bos_id());
    CHECK(encoded.back() == tok.think_id());
    CHECK(tok.decode(encoded, /*skip_special_tokens=*/false) == prompt);

    // Ensure key control token IDs appear directly as special tokens.
    auto contains_id = [&](uint32_t id) {
      return std::find(encoded.begin(), encoded.end(), id) != encoded.end();
    };
    CHECK(contains_id(tok.system_prompt_id()));
    CHECK(contains_id(tok.system_prompt_end_id()));
    CHECK(contains_id(tok.inst_id()));
    CHECK(contains_id(tok.inst_end_id()));
    CHECK(contains_id(tok.think_id()));
    CHECK(contains_id(tok.think_end_id()));
    CHECK(contains_id(tok.tool_calls_id()));
    CHECK(contains_id(tok.tool_results_id()));
    CHECK(contains_id(tok.eos_id()));
  }
}

} // namespace

int main() {
  test_malformed_vocab_and_base64();
  test_long_sparse_merge_and_special_spans_r11();
  test_fast_bpe_boundary_cases();
  test_dense_and_sparse_vocab_storage();
  test_synthetic_init_and_special_tokens();
  TekkenTokenizer synthetic_tok;
  test_roundtrip_utf8_japanese_emoji_and_binary(synthetic_tok);
  test_load_tekken_json_and_bpe_merges();
  test_error_handling_and_bounds_safety();
  test_v15_chat_template_formatting();

  if (g_failures != 0) {
    std::cerr << "Tekken tokenizer tests FAILED with " << g_failures << " error(s).\n";
    return 1;
  }
  std::cout << "All Tekken v15 tokenizer & chat template tests PASSED.\n";
  return 0;
}
