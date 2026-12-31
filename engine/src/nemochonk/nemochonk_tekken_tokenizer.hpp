#pragma once

#if __has_include("strata/common/owned_string_map.hpp")
#include "strata/common/owned_string_map.hpp"
#else
#include "../../include/strata/common/owned_string_map.hpp"
#endif
#include "nemochonk_config.hpp"
#if __has_include("strata/common/checked_io.hpp")
#include "strata/common/checked_io.hpp"
#else
#include "../../include/strata/common/checked_io.hpp"
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <queue>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::nemochonk {

// Mistral Tekken v15 (n4-v6, vocab=262,144) constants.
inline constexpr std::string_view kTekkenVersion = "v15";
inline constexpr std::string_view kTekkenVariant = "n4-v6";
inline constexpr uint32_t kDefaultNumSpecialTokens = 1000;

// Canonical Tekken v15 special control token strings.
inline constexpr std::string_view kTokUnk = "<unk>";
inline constexpr std::string_view kTokBos = "<s>";
inline constexpr std::string_view kTokEos = "</s>";
inline constexpr std::string_view kTokInst = "[INST]";
inline constexpr std::string_view kTokInstEnd = "[/INST]";
inline constexpr std::string_view kTokAvailableTools = "[AVAILABLE_TOOLS]";
inline constexpr std::string_view kTokAvailableToolsEnd = "[/AVAILABLE_TOOLS]";
inline constexpr std::string_view kTokToolResults = "[TOOL_RESULTS]";
inline constexpr std::string_view kTokToolResultsEnd = "[/TOOL_RESULTS]";
inline constexpr std::string_view kTokToolCalls = "[TOOL_CALLS]";
inline constexpr std::string_view kTokSystemPrompt = "[SYSTEM_PROMPT]";
inline constexpr std::string_view kTokSystemPromptEnd = "[/SYSTEM_PROMPT]";
inline constexpr std::string_view kTokThink = "[THINK]";
inline constexpr std::string_view kTokThinkEnd = "[/THINK]";

// Canonical synthetic/default Tekken v15 special token IDs.
inline constexpr uint32_t kDefaultUnkId = 0;
inline constexpr uint32_t kDefaultBosId = 1;
inline constexpr uint32_t kDefaultEosId = 2;
inline constexpr uint32_t kDefaultInstId = 3;
inline constexpr uint32_t kDefaultInstEndId = 4;
inline constexpr uint32_t kDefaultAvailableToolsId = 5;
inline constexpr uint32_t kDefaultAvailableToolsEndId = 6;
inline constexpr uint32_t kDefaultToolResultsId = 7;
inline constexpr uint32_t kDefaultToolResultsEndId = 8;
inline constexpr uint32_t kDefaultToolCallsId = 9;
inline constexpr uint32_t kDefaultSystemPromptId = 17;
inline constexpr uint32_t kDefaultSystemPromptEndId = 18;
inline constexpr uint32_t kDefaultThinkId = 35;
inline constexpr uint32_t kDefaultThinkEndId = 36;

enum class ChatRole : uint8_t {
  System = 0,
  User = 1,
  Assistant = 2,
  Tool = 3,
};

struct TekkenChatMessage {
  ChatRole role = ChatRole::User;
  std::string content;
  std::string reasoning_content; // Optional assistant reasoning inside [THINK]...[/THINK]
  std::string tool_calls_json;   // Optional assistant tool call payload after [TOOL_CALLS]
  std::string tool_call_id;      // Optional tool call ID for ChatRole::Tool
  std::string name;              // Optional tool name for ChatRole::Tool
};

inline constexpr std::string_view reasoning_effort_to_string(ReasoningEffort effort) noexcept {
  switch (effort) {
    case ReasoningEffort::Low:
      return "low";
    case ReasoningEffort::High:
      return "high";
    case ReasoningEffort::Max:
      return "max";
  }
  return "low";
}

namespace tekken_detail {

inline constexpr std::size_t kMaxJsonDepth = 64;

inline bool parse_u32_strict(std::string_view s, uint32_t& out) noexcept {
  if (s.empty()) {
    return false;
  }
  uint32_t val = 0;
  const char* begin = s.data();
  const char* end = s.data() + s.size();
  const auto res = std::from_chars(begin, end, val, 10);
  if (res.ec != std::errc{} || res.ptr != end) {
    return false;
  }
  out = val;
  return true;
}

inline int hex_nibble(char c) noexcept {
  if (c >= '0' && c <= '9') return static_cast<int>(c - '0');
  if (c >= 'a' && c <= 'f') return static_cast<int>(c - 'a') + 10;
  if (c >= 'A' && c <= 'F') return static_cast<int>(c - 'A') + 10;
  return -1;
}

inline void append_utf8(uint32_t cp, std::string& out) {
  if (cp <= 0x7FU) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFU) {
    out.push_back(static_cast<char>(0xC0U | ((cp >> 6U) & 0x1FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else if (cp <= 0xFFFFU) {
    out.push_back(static_cast<char>(0xE0U | ((cp >> 12U) & 0x0FU)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else if (cp <= 0x10FFFFU) {
    out.push_back(static_cast<char>(0xF0U | ((cp >> 18U) & 0x07U)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else {
    // Replacement character U+FFFD
    out.append("\xEF\xBF\xBD", 3);
  }
}

inline std::string json_escape_string(std::string_view input) {
  std::string out;
  out.reserve(input.size() + 8);
  for (char ch : input) {
    const uint8_t c = static_cast<uint8_t>(ch);
    switch (c) {
      case '"':
        out.append("\\\"");
        break;
      case '\\':
        out.append("\\\\");
        break;
      case '\b':
        out.append("\\b");
        break;
      case '\f':
        out.append("\\f");
        break;
      case '\n':
        out.append("\\n");
        break;
      case '\r':
        out.append("\\r");
        break;
      case '\t':
        out.append("\\t");
        break;
      default:
        if (c < 0x20U) {
          static constexpr char kHex[] = "0123456789abcdef";
          out.append("\\u00");
          out.push_back(kHex[(c >> 4U) & 0x0FU]);
          out.push_back(kHex[c & 0x0FU]);
        } else {
          out.push_back(ch);
        }
        break;
    }
  }
  return out;
}

// Strict RFC 4648 Base64 decoder with bounds checking.
inline bool base64_decode(std::string_view encoded, std::string& out, std::string* err = nullptr) {
  static constexpr auto kDecodeTable = []() {
    std::array<int8_t, 256> tbl{};
    for (auto& entry : tbl) entry = -1;
    for (int i = 0; i < 26; ++i) {
      tbl[static_cast<std::size_t>('A' + i)] = static_cast<int8_t>(i);
      tbl[static_cast<std::size_t>('a' + i)] = static_cast<int8_t>(i + 26);
    }
    for (int i = 0; i < 10; ++i) {
      tbl[static_cast<std::size_t>('0' + i)] = static_cast<int8_t>(i + 52);
    }
    tbl[static_cast<std::size_t>('+')] = 62;
    tbl[static_cast<std::size_t>('/')] = 63;
    return tbl;
  }();

  out.clear();
  if (encoded.empty()) {
    return true;
  }

  // Ordinary token_bytes values contain no whitespace. Decode directly
  // from their owned JSON strings; allocate a cleanup buffer only if needed.
  std::string compact;
  std::string_view clean = encoded;
  if (encoded.find_first_of(" \t\r\n") != std::string_view::npos) {
    compact.reserve(encoded.size());
    for (char c : encoded) {
      if (c != ' ' && c != '\t' && c != '\r' && c != '\n') compact.push_back(c);
    }
    clean = compact;
  }
  bool success = false;
  struct ClearOnFailure {
    std::string& out;
    bool& success;
    ~ClearOnFailure() { if (!success) out.clear(); }
  } clear_on_failure{out,success};

  if ((clean.size() % 4U) != 0U) {
    if (err) *err = "Invalid base64 length (not a multiple of 4)";
    return false;
  }

  out.reserve((clean.size() / 4U) * 3U);
  for (std::size_t i = 0; i < clean.size(); i += 4U) {
    const uint8_t c0 = static_cast<uint8_t>(clean[i]);
    const uint8_t c1 = static_cast<uint8_t>(clean[i + 1U]);
    const uint8_t c2 = static_cast<uint8_t>(clean[i + 2U]);
    const uint8_t c3 = static_cast<uint8_t>(clean[i + 3U]);

    const int8_t v0 = kDecodeTable[c0];
    const int8_t v1 = kDecodeTable[c1];
    if (v0 < 0 || v1 < 0) {
      if (err) *err = "Invalid base64 character";
      return false;
    }

    const bool pad2 = (c2 == '=');
    const bool pad3 = (c3 == '=');
    if (pad2 && !pad3) {
      if (err) *err = "Invalid base64 padding";
      return false;
    }
    if ((pad2 || pad3) && (i + 4U != clean.size())) {
      if (err) *err = "Base64 padding must only appear in final quantum";
      return false;
    }

    const int8_t v2 = pad2 ? int8_t{0} : kDecodeTable[c2];
    const int8_t v3 = pad3 ? int8_t{0} : kDecodeTable[c3];
    if ((!pad2 && v2 < 0) || (!pad3 && v3 < 0)) {
      if (err) *err = "Invalid base64 character";
      return false;
    }

    if ((pad2 && (v1 & 15) != 0) || (!pad2 && pad3 && (v2 & 3) != 0)) {
      if (err) *err = "Nonzero base64 pad bits";
      return false;
    }

    const uint32_t triple = (static_cast<uint32_t>(v0) << 18U) |
                            (static_cast<uint32_t>(v1) << 12U) |
                            (static_cast<uint32_t>(v2) << 6U) |
                            static_cast<uint32_t>(v3);

    out.push_back(static_cast<char>((triple >> 16U) & 0xFFU));
    if (!pad2) {
      out.push_back(static_cast<char>((triple >> 8U) & 0xFFU));
    }
    if (!pad3) {
      out.push_back(static_cast<char>(triple & 0xFFU));
    }
  }
  success = true;
  return true;
}

struct JsonValue {
  enum class Kind : uint8_t {
    Null,
    Bool,
    Number,
    String,
    Array,
    Object,
  };

  Kind kind = Kind::Null;
  bool bool_val = false;
  std::string str_val;
  std::string raw_number;
  std::vector<JsonValue> arr_val;
  strata::common::OwnedStringMap<JsonValue> obj_val;

  const JsonValue* find(std::string_view key) const {
    if (kind != Kind::Object) return nullptr;
    const auto it = strata::common::find_string(obj_val, key);
    return (it == obj_val.end()) ? nullptr : &it->second;
  }

  bool as_u32(uint32_t& out) const noexcept {
    if (kind != Kind::Number) return false;
    return parse_u32_strict(raw_number, out);
  }
};

class MiniJsonParser {
 public:
  explicit MiniJsonParser(std::string_view input) : input_(input) {}

  bool parse(JsonValue& out, std::string* err = nullptr) {
    skip_ws();
    if (!parse_value(out, 0, err)) {
      return false;
    }
    skip_ws();
    if (pos_ != input_.size()) {
      set_err(err, "Trailing characters after JSON root value");
      return false;
    }
    return true;
  }

 private:
  static void set_err(std::string* err, std::string_view msg) {
    if (err && err->empty()) {
      *err = std::string(msg);
    }
  }

  void skip_ws() noexcept {
    while (pos_ < input_.size()) {
      const char c = input_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool parse_value(JsonValue& out, std::size_t depth, std::string* err) {
    if (depth > kMaxJsonDepth) {
      set_err(err, "JSON nesting depth exceeded");
      return false;
    }
    skip_ws();
    if (pos_ >= input_.size()) {
      set_err(err, "Unexpected end of JSON input");
      return false;
    }
    const char c = input_[pos_];
    if (c == '{') return parse_object(out, depth + 1, err);
    if (c == '[') return parse_array(out, depth + 1, err);
    if (c == '"') {
      out = JsonValue{};
      out.kind = JsonValue::Kind::String;
      return parse_string(out.str_val, err);
    }
    if (c == 't') return parse_literal("true", JsonValue::Kind::Bool, true, out, err);
    if (c == 'f') return parse_literal("false", JsonValue::Kind::Bool, false, out, err);
    if (c == 'n') return parse_literal("null", JsonValue::Kind::Null, false, out, err);
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out, err);
    set_err(err, "Unexpected token in JSON");
    return false;
  }

  bool parse_literal(std::string_view lit,
                     JsonValue::Kind kind,
                     bool bval,
                     JsonValue& out,
                     std::string* err) {
    if (pos_ + lit.size() > input_.size() || input_.substr(pos_, lit.size()) != lit) {
      set_err(err, "Invalid JSON literal");
      return false;
    }
    pos_ += lit.size();
    out = JsonValue{};
    out.kind = kind;
    out.bool_val = bval;
    return true;
  }

  bool parse_number(JsonValue& out, std::string* err) {
    const std::size_t start = pos_;
    if (pos_ < input_.size() && input_[pos_] == '-') ++pos_;
    if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') {
      set_err(err, "Invalid JSON number");
      return false;
    }
    if (input_[pos_] == '0') {
      ++pos_;
    } else {
      while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
        ++pos_;
      }
    }
    if (pos_ < input_.size() && input_[pos_] == '.') {
      ++pos_;
      if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') {
        set_err(err, "Invalid JSON fractional number");
        return false;
      }
      while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
        ++pos_;
      }
    }
    if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < input_.size() && (input_[pos_] == '+' || input_[pos_] == '-')) ++pos_;
      if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') {
        set_err(err, "Invalid JSON exponent");
        return false;
      }
      while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
        ++pos_;
      }
    }
    out = JsonValue{};
    out.kind = JsonValue::Kind::Number;
    out.raw_number = std::string(input_.substr(start, pos_ - start));
    return true;
  }

  bool parse_hex4(uint32_t& out, std::string* err) {
    if (pos_ + 4U > input_.size()) {
      set_err(err, "Truncated unicode escape in JSON string");
      return false;
    }
    uint32_t val = 0;
    for (std::size_t i = 0; i < 4U; ++i) {
      const int nib = hex_nibble(input_[pos_ + i]);
      if (nib < 0) {
        set_err(err, "Invalid hex digit in JSON unicode escape");
        return false;
      }
      val = (val << 4U) | static_cast<uint32_t>(nib);
    }
    pos_ += 4U;
    out = val;
    return true;
  }

  bool parse_string(std::string& out, std::string* err) {
    if (pos_ >= input_.size() || input_[pos_] != '"') {
      set_err(err, "Expected opening quote for JSON string");
      return false;
    }
    ++pos_;
    out.clear();
    while (pos_ < input_.size()) {
      const char c = input_[pos_++];
      if (c == '"') {
        return true;
      }
      if (c == '\\') {
        if (pos_ >= input_.size()) {
          set_err(err, "Unterminated escape in JSON string");
          return false;
        }
        const char esc = input_[pos_++];
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            uint32_t cp = 0;
            if (!parse_hex4(cp, err)) return false;
            // Handle UTF-16 surrogate pair (replace any lone surrogate with U+FFFD)
            if (cp >= 0xD800U && cp <= 0xDBFFU) {
              if (pos_ + 2U <= input_.size() && input_[pos_] == '\\' && input_[pos_ + 1U] == 'u') {
                pos_ += 2U;
                uint32_t low = 0;
                if (!parse_hex4(low, err)) return false;
                if (low >= 0xDC00U && low <= 0xDFFFU) {
                  cp = 0x10000U + (((cp - 0xD800U) << 10U) | (low - 0xDC00U));
                } else {
                  append_utf8(0xFFFDU, out);
                  cp = (low >= 0xD800U && low <= 0xDFFFU) ? 0xFFFDU : low;
                }
              } else {
                cp = 0xFFFDU;
              }
            } else if (cp >= 0xDC00U && cp <= 0xDFFFU) {
              cp = 0xFFFDU;
            }
            append_utf8(cp, out);
            break;
          }
          default:
            set_err(err, "Invalid escape sequence in JSON string");
            return false;
        }
      } else {
        if (static_cast<uint8_t>(c) < 0x20U) {
          set_err(err, "Unescaped control character in JSON string");
          return false;
        }
        out.push_back(c);
      }
    }
    set_err(err, "Unterminated JSON string");
    return false;
  }

  bool parse_array(JsonValue& out, std::size_t depth, std::string* err) {
    ++pos_; // skip '['
    out = JsonValue{};
    out.kind = JsonValue::Kind::Array;
    skip_ws();
    if (pos_ < input_.size() && input_[pos_] == ']') {
      ++pos_;
      return true;
    }
    while (pos_ < input_.size()) {
      JsonValue elem;
      if (!parse_value(elem, depth, err)) return false;
      out.arr_val.push_back(std::move(elem));
      skip_ws();
      if (pos_ >= input_.size()) {
        set_err(err, "Unterminated JSON array");
        return false;
      }
      if (input_[pos_] == ']') {
        ++pos_;
        return true;
      }
      if (input_[pos_] != ',') {
        set_err(err, "Expected ',' or ']' in JSON array");
        return false;
      }
      ++pos_;
    }
    set_err(err, "Unterminated JSON array");
    return false;
  }

  bool parse_object(JsonValue& out, std::size_t depth, std::string* err) {
    ++pos_; // skip '{'
    out = JsonValue{};
    out.kind = JsonValue::Kind::Object;
    skip_ws();
    if (pos_ < input_.size() && input_[pos_] == '}') {
      ++pos_;
      return true;
    }
    while (pos_ < input_.size()) {
      skip_ws();
      std::string key;
      if (!parse_string(key, err)) return false;
      skip_ws();
      if (pos_ >= input_.size() || input_[pos_] != ':') {
        set_err(err, "Expected ':' after JSON object key");
        return false;
      }
      ++pos_;
      JsonValue val;
      if (!parse_value(val, depth, err)) return false;
      out.obj_val.insert_or_assign(std::move(key), std::move(val));
      skip_ws();
      if (pos_ >= input_.size()) {
        set_err(err, "Unterminated JSON object");
        return false;
      }
      if (input_[pos_] == '}') {
        ++pos_;
        return true;
      }
      if (input_[pos_] != ',') {
        set_err(err, "Expected ',' or '}' in JSON object");
        return false;
      }
      ++pos_;
    }
    set_err(err, "Unterminated JSON object");
    return false;
  }

  std::string_view input_;
  std::size_t pos_ = 0;
};

} // namespace tekken_detail

// Header-only Mistral Tekken v15 (n4-v6, vocab=262,144) tokenizer & v15 chat formatter.
class TekkenTokenizer {
 public:
  TekkenTokenizer() { init_synthetic(); }

  // Initializes a self-contained synthetic Tekken v15 byte-fallback vocabulary
  // (vocab=262,144, 1,000 special token slots + 256 lossless raw byte tokens)
  // suitable for hardware-free self-tests.
  void init_synthetic(uint32_t vocab_size = kVocabSize,
                      uint32_t num_special_tokens = kDefaultNumSpecialTokens) {
    clear_tables();
    version_ = std::string(kTekkenVersion);
    const uint32_t safe_special =
        std::min<uint32_t>(num_special_tokens, std::numeric_limits<uint32_t>::max() - 256U);
    const uint64_t min_vocab = static_cast<uint64_t>(safe_special) + 256ULL;
    vocab_size_ = (static_cast<uint64_t>(vocab_size) >= min_vocab)
                      ? vocab_size
                      : static_cast<uint32_t>(min_vocab);
    num_special_tokens_ = safe_special;

    register_default_special_tokens();
    (void)ensure_byte_fallback_tokens();
    rebuild_special_matcher();
    initialized_ = true;
  }

  // Loads a minimal or standard Mistral tekken.json from an in-memory JSON string.
  static constexpr size_t kMaxTokenizerJsonBytes=128ULL*1024ULL*1024ULL;

  bool load_from_json(std::string_view json_text, std::string* err = nullptr) {
    if (json_text.size() > kMaxTokenizerJsonBytes) {
      if (err) *err = "tekken.json exceeds bounded tokenizer size";
      return false;
    }
    tekken_detail::JsonValue root;
    tekken_detail::MiniJsonParser parser(json_text);
    if (!parser.parse(root, err) || root.kind != tekken_detail::JsonValue::Kind::Object) {
      if (err && err->empty()) *err = "tekken.json root must be a JSON object";
      return false;
    }

    uint32_t parsed_vocab_size = kVocabSize;
    uint32_t parsed_num_special = kDefaultNumSpecialTokens;
    std::string parsed_version(kTekkenVersion);

    const tekken_detail::JsonValue* cfg = root.find("config");
    const tekken_detail::JsonValue* src =
        (cfg && cfg->kind == tekken_detail::JsonValue::Kind::Object) ? cfg : &root;

    if (const auto* v = src->find("version")) {
      if (v->kind == tekken_detail::JsonValue::Kind::String && !v->str_val.empty()) {
        parsed_version = v->str_val;
      } else if (v->kind == tekken_detail::JsonValue::Kind::Number && !v->raw_number.empty()) {
        parsed_version = "v" + v->raw_number;
      }
    } else if (const auto* v2 = src->find("tekken_version")) {
      if (v2->kind == tekken_detail::JsonValue::Kind::String && !v2->str_val.empty()) {
        parsed_version = v2->str_val;
      } else if (v2->kind == tekken_detail::JsonValue::Kind::Number && !v2->raw_number.empty()) {
        parsed_version = "v" + v2->raw_number;
      }
    }

    if (const auto* v = src->find("default_vocab_size")) {
      if (!v->as_u32(parsed_vocab_size)) {
        if (err) *err = "Invalid default_vocab_size in tekken.json";
        return false;
      }
    } else if (const auto* v2 = src->find("vocab_size")) {
      if (!v2->as_u32(parsed_vocab_size)) {
        if (err) *err = "Invalid vocab_size in tekken.json";
        return false;
      }
    }

    if (const auto* v = src->find("default_num_special_tokens")) {
      if (!v->as_u32(parsed_num_special)) {
        if (err) *err = "Invalid default_num_special_tokens in tekken.json";
        return false;
      }
    } else if (const auto* v2 = src->find("num_special_tokens")) {
      if (!v2->as_u32(parsed_num_special)) {
        if (err) *err = "Invalid num_special_tokens in tekken.json";
        return false;
      }
    }

    if (parsed_num_special == 0U || parsed_vocab_size < 256U || parsed_num_special > parsed_vocab_size - 256U) {
      if (err) {
        *err = "tekken.json vocab_size must be at least num_special_tokens + 256";
      }
      return false;
    }

    // Build into a temporary tokenizer first for strong exception/error safety.
    TekkenTokenizer next(/*empty_init=*/true);
    next.version_ = std::move(parsed_version);
    next.vocab_size_ = parsed_vocab_size;
    next.num_special_tokens_ = parsed_num_special;

    // Parse special_tokens array if present.
    if (const auto* st = root.find("special_tokens")) {
      if (st->kind != tekken_detail::JsonValue::Kind::Array) {
        if (err) *err = "tekken.json special_tokens must be an array";
        return false;
      }
      for (const auto& item : st->arr_val) {
        if (item.kind != tekken_detail::JsonValue::Kind::Object) {
          if (err) *err = "tekken.json special_tokens entry must be an object";
          return false;
        }
        const auto* rank_v = item.find("rank");
        const auto* tok_v = item.find("token_str");
        if (!rank_v || !tok_v || tok_v->kind != tekken_detail::JsonValue::Kind::String) {
          if (err) *err = "tekken.json special_tokens entry requires numeric rank and string token_str";
          return false;
        }
        uint32_t rank = 0;
        if (!rank_v->as_u32(rank) || rank >= next.num_special_tokens_) {
          if (err) *err = "tekken.json special token rank out of bounds";
          return false;
        }
        if (tok_v->str_val.empty()) continue; // reserved but unused special slot
        if (next.special_id_to_str_.find(rank) != next.special_id_to_str_.end() ||
            next.special_str_to_id_.find(tok_v->str_val) != next.special_str_to_id_.end()) {
          if (err) *err = "duplicate Tekken special token rank or spelling";
          return false;
        }
        next.register_special_token(rank, tok_v->str_val);
      }
    }

    // Ensure all canonical Tekken v15 control tokens exist (without overwriting explicit JSON entries).
    next.register_default_special_tokens(/*overwrite=*/false);

    // Parse vocab array if present (base64 token_bytes + rank).
    const uint32_t max_vocab_rank = next.vocab_size_ - next.num_special_tokens_;
    if (const auto* vocab = root.find("vocab")) {
      if (vocab->kind != tekken_detail::JsonValue::Kind::Array) {
        if (err) *err = "tekken.json vocab must be an array";
        return false;
      }
      // Published Tekken vocabularies normally have dense rank IDs. Use
      // direct rank-indexing instead of hundreds of thousands of hash nodes.
      // Keep the sparse path for small fixtures/custom dictionaries and cap
      // the allocation even when a malformed config declares a huge range.
      const size_t n_entries=std::min<size_t>(vocab->arr_val.size(),max_vocab_rank);
      if(max_vocab_rank <= (1u<<20) && n_entries >= (size_t(max_vocab_rank)+1)/2)
        next.dense_vocab_.resize(max_vocab_rank);
      else
        next.vocab_id_to_bytes_.reserve(n_entries);
      next.bytes_to_rank_.reserve(n_entries);
      for (const auto& entry : vocab->arr_val) {
        if (entry.kind != tekken_detail::JsonValue::Kind::Object) {
          if (err) *err = "tekken.json vocab entry must be an object";
          return false;
        }
        const auto* rank_v = entry.find("rank");
        const auto* b64_v = entry.find("token_bytes");
        if (!rank_v || !b64_v || b64_v->kind != tekken_detail::JsonValue::Kind::String) {
          if (err) *err = "tekken.json vocab entry requires numeric rank and base64 token_bytes";
          return false;
        }
        uint32_t rank = 0;
        if (!rank_v->as_u32(rank) || rank >= max_vocab_rank) {
          if (err) *err = "tekken.json vocab rank out of bounds";
          return false;
        }
        std::string decoded_bytes;
        if (!tekken_detail::base64_decode(b64_v->str_val, decoded_bytes, err)) {
          return false;
        }
        if (decoded_bytes.empty()) {
          if (err) *err = "tekken.json vocab entry decoded to empty byte sequence";
          return false;
        }
        if (next.vocab_bytes(next.num_special_tokens_ + rank)) {
          if (err) *err = "duplicate Tekken vocab rank";
          return false;
        }
        next.register_vocab_token(rank, std::move(decoded_bytes));
      }
    }

    // Guarantee lossless 256-byte fallback coverage even for minimal tekken.json files.
    if (!next.ensure_byte_fallback_tokens()) {
      if (err) *err = "tekken.json vocab_size too small to assign all 256 byte-fallback tokens";
      return false;
    }
    next.rebuild_special_matcher();
    next.initialized_ = true;

    *this = std::move(next);
    return true;
  }

  // Loads tekken.json from disk.
  bool load_from_file(const std::string& path, std::string* err = nullptr) {
    if (path.empty() || path.find('\0') != std::string::npos) {
      if (err) *err="Invalid tekken.json path";
      return false;
    }
#if !defined(_WIN32)
    strata::common::RoFileDescriptor file;
    uint64_t size=0;
    if (!file.open(path) || !file.file_size(size) || size > kMaxTokenizerJsonBytes) {
      if (err) *err="Could not open bounded regular tekken.json: "+path;
      return false;
    }
    std::string content(static_cast<size_t>(size),'\0');
    if (!file.pread_exact(content.data(),content.size(),0)) {
      if (err) *err="Short read of tekken.json: "+path;
      return false;
    }
#else
    std::ifstream ifs(path,std::ios::binary|std::ios::ate);
    const auto size=ifs.tellg();
    if (!ifs || size<0 || static_cast<uint64_t>(size)>kMaxTokenizerJsonBytes) {
      if (err) *err="Could not open bounded tekken.json: "+path;
      return false;
    }
    std::string content(static_cast<size_t>(size),'\0');
    ifs.seekg(0);
    if (!ifs.read(content.data(),static_cast<std::streamsize>(content.size()))) {
      if (err) *err="Short read of tekken.json: "+path;
      return false;
    }
#endif
    return load_from_json(content,err);
  }

  // Metadata accessors
  bool is_initialized() const noexcept { return initialized_; }
  const std::string& version() const noexcept { return version_; }
  uint32_t vocab_size() const noexcept { return vocab_size_; }
  uint32_t num_special_tokens() const noexcept { return num_special_tokens_; }
  std::size_t loaded_vocab_entries() const noexcept { return loaded_vocab_count_; }
  std::size_t loaded_special_tokens() const noexcept { return special_id_to_str_.size(); }

  std::optional<uint32_t> special_token_id(std::string_view token_str) const {
    const auto it = strata::common::find_string(special_str_to_id_, token_str);
    if (it == special_str_to_id_.end()) return std::nullopt;
    return it->second;
  }

  bool is_special_token(uint32_t token_id) const noexcept {
    return special_id_to_str_.find(token_id) != special_id_to_str_.end();
  }

  // Convenience accessors for core Tekken v15 control tokens.
  uint32_t bos_id() const { return special_token_id(kTokBos).value_or(kDefaultBosId); }
  uint32_t eos_id() const { return special_token_id(kTokEos).value_or(kDefaultEosId); }
  uint32_t inst_id() const { return special_token_id(kTokInst).value_or(kDefaultInstId); }
  uint32_t inst_end_id() const { return special_token_id(kTokInstEnd).value_or(kDefaultInstEndId); }
  uint32_t think_id() const { return special_token_id(kTokThink).value_or(kDefaultThinkId); }
  uint32_t think_end_id() const { return special_token_id(kTokThinkEnd).value_or(kDefaultThinkEndId); }
  uint32_t tool_calls_id() const { return special_token_id(kTokToolCalls).value_or(kDefaultToolCallsId); }
  uint32_t tool_results_id() const { return special_token_id(kTokToolResults).value_or(kDefaultToolResultsId); }
  uint32_t system_prompt_id() const { return special_token_id(kTokSystemPrompt).value_or(kDefaultSystemPromptId); }
  uint32_t system_prompt_end_id() const { return special_token_id(kTokSystemPromptEnd).value_or(kDefaultSystemPromptEndId); }

  // Encodes arbitrary UTF-8 or raw binary bytes into Tekken token IDs.
  // When parse_special == true, registered special control tokens are matched longest-first.
  // All remaining bytes are BPE-merged against loaded vocab entries with exact 256-byte fallback.
  std::vector<uint32_t> encode(std::string_view text,
                               bool add_bos = false,
                               bool add_eos = false,
                               bool parse_special = true) const {
    std::vector<uint32_t> tokens;
    tokens.reserve(text.size() + (add_bos ? 1U : 0U) + (add_eos ? 1U : 0U));

    if (add_bos) {
      tokens.push_back(bos_id());
    }

    if (!text.empty()) {
      if (!parse_special || special_str_to_id_.empty()) {
        encode_bytes_bpe(text, tokens);
      } else {
        std::size_t cursor = 0;
        std::size_t plain_start = 0;
        // Track the next occurrence of each special-token initial byte.
        // A plain long span visits candidates, not every ordinary byte.
        // Refresh only consumed matches, avoiding repeated scans to the end.
        const bool seek_starts=special_start_count_>0 && special_start_count_<=special_starts_.size() &&
                               text.size()>=128;
        std::array<size_t,4> next{};
        auto find_next=[&](size_t i,size_t from) {
          const auto* found=static_cast<const char*>(std::memchr(text.data()+from,special_starts_[i],text.size()-from));
          return found?static_cast<size_t>(found-text.data()):text.size();
        };
        if(seek_starts) for(size_t i=0;i<special_start_count_;++i) next[i]=find_next(i,0);
        while (cursor < text.size()) {
          if (seek_starts) {
            for(size_t i=0;i<special_start_count_;++i)
              if(next[i]<cursor) next[i]=find_next(i,cursor);
            cursor=*std::min_element(next.begin(),next.begin()+special_start_count_);
            if(cursor==text.size()) break;
          }
          uint32_t matched_id = 0;
          std::size_t matched_len = 0;
          if (match_special_at(text, cursor, matched_id, matched_len)) {
            if (cursor > plain_start) {
              encode_bytes_bpe(text.substr(plain_start, cursor - plain_start), tokens);
            }
            tokens.push_back(matched_id);
            cursor += matched_len;
            plain_start = cursor;
          } else {
            ++cursor;
          }
        }
        if (plain_start < text.size()) {
          encode_bytes_bpe(text.substr(plain_start), tokens);
        }
      }
    }

    if (add_eos) {
      tokens.push_back(eos_id());
    }
    return tokens;
  }

  // Decodes token IDs back into exact bytes/UTF-8 string.
  // Out-of-bounds token IDs are safely ignored.
  std::string decode(const std::vector<uint32_t>& tokens, bool skip_special_tokens = false) const {
    std::string out;
    out.reserve(tokens.size() * 2U);
    for (uint32_t id : tokens) {
      if (id >= vocab_size_) {
        continue;
      }
      if (id < num_special_tokens_) {
        if (skip_special_tokens) continue;
        const auto it = special_id_to_str_.find(id);
        if (it != special_id_to_str_.end()) {
          out.append(it->second);
        }
      } else {
        if(const auto* bytes=vocab_bytes(id)) out.append(*bytes);
      }
    }
    return out;
  }

  // Formats a conversation using the Mistral v15 chat template with explicit
  // reasoning_effort (low/high/max) and tool-call / tool-result tags.
  static std::string format_v15_chat_prompt(const std::vector<TekkenChatMessage>& messages,
                                            ReasoningEffort effort = ReasoningEffort::Low,
                                            std::string_view tools_json = {},
                                            bool add_generation_prompt = true) {
    std::string out;
    out.reserve(512);
    out.append(kTokBos);

    // Collect any leading or embedded system messages into a unified [SYSTEM_PROMPT] block.
    std::string system_body;
    for (const auto& msg : messages) {
      if (msg.role == ChatRole::System && !msg.content.empty()) {
        if (!system_body.empty()) {
          system_body.append("\n\n");
        }
        system_body.append(msg.content);
      }
    }

    out.append(kTokSystemPrompt);
    out.append("reasoning_effort: ");
    out.append(reasoning_effort_to_string(effort));
    if (!system_body.empty()) {
      out.push_back('\n');
      out.append(system_body);
    }
    out.append(kTokSystemPromptEnd);

    if (!tools_json.empty()) {
      out.append(kTokAvailableTools);
      out.append(tools_json);
      out.append(kTokAvailableToolsEnd);
    }

    ChatRole last_non_system_role = ChatRole::System;
    for (const auto& msg : messages) {
      switch (msg.role) {
        case ChatRole::System:
          // Already serialized into [SYSTEM_PROMPT]...[/SYSTEM_PROMPT].
          break;
        case ChatRole::User:
          out.append(kTokInst);
          out.append(msg.content);
          out.append(kTokInstEnd);
          last_non_system_role = ChatRole::User;
          break;
        case ChatRole::Assistant:
          if (!msg.reasoning_content.empty()) {
            out.append(kTokThink);
            out.append(msg.reasoning_content);
            out.append(kTokThinkEnd);
          }
          if (!msg.tool_calls_json.empty()) {
            out.append(kTokToolCalls);
            out.append(msg.tool_calls_json);
          }
          if (!msg.content.empty()) {
            out.append(msg.content);
          }
          out.append(kTokEos);
          last_non_system_role = ChatRole::Assistant;
          break;
        case ChatRole::Tool:
          out.append(kTokToolResults);
          if (!msg.tool_call_id.empty() || !msg.name.empty()) {
            out.append("{\"");
            bool need_comma = false;
            if (!msg.tool_call_id.empty()) {
              out.append("call_id\":\"");
              out.append(tekken_detail::json_escape_string(msg.tool_call_id));
              out.push_back('"');
              need_comma = true;
            }
            if (!msg.name.empty()) {
              if (need_comma) out.append(",\"");
              out.append("name\":\"");
              out.append(tekken_detail::json_escape_string(msg.name));
              out.push_back('"');
              need_comma = true;
            }
            if (need_comma) out.append(",\"");
            out.append("content\":\"");
            out.append(tekken_detail::json_escape_string(msg.content));
            out.append("\"}");
          } else {
            out.append(msg.content);
          }
          out.append(kTokToolResultsEnd);
          last_non_system_role = ChatRole::Tool;
          break;
      }
    }

    if (add_generation_prompt && last_non_system_role != ChatRole::Assistant) {
      out.append(kTokThink);
    }

    return out;
  }

  // Convenience: formats with v15 chat template, emitting control tokens directly and encoding
  // untrusted message/tool payloads with parse_special=false to prevent control-token injection.
  std::vector<uint32_t> encode_v15_chat_prompt(const std::vector<TekkenChatMessage>& messages,
                                               ReasoningEffort effort = ReasoningEffort::Low,
                                               std::string_view tools_json = {},
                                               bool add_generation_prompt = true) const {
    std::vector<uint32_t> out;
    out.reserve(256);

    auto append_special = [&](std::string_view tok) {
      const auto it = strata::common::find_string(special_str_to_id_, tok);
      if (it != special_str_to_id_.end()) {
        out.push_back(it->second);
      } else {
        const auto enc = encode(tok, /*add_bos=*/false, /*add_eos=*/false, /*parse_special=*/false);
        out.insert(out.end(), enc.begin(), enc.end());
      }
    };
    auto append_plain = [&](std::string_view text) {
      if (text.empty()) return;
      const auto enc = encode(text, /*add_bos=*/false, /*add_eos=*/false, /*parse_special=*/false);
      out.insert(out.end(), enc.begin(), enc.end());
    };

    append_special(kTokBos);

    std::string system_body;
    for (const auto& msg : messages) {
      if (msg.role == ChatRole::System && !msg.content.empty()) {
        if (!system_body.empty()) system_body.append("\n\n");
        system_body.append(msg.content);
      }
    }

    append_special(kTokSystemPrompt);
    std::string sys_text = "reasoning_effort: ";
    sys_text.append(reasoning_effort_to_string(effort));
    if (!system_body.empty()) {
      sys_text.push_back('\n');
      sys_text.append(system_body);
    }
    append_plain(sys_text);
    append_special(kTokSystemPromptEnd);

    if (!tools_json.empty()) {
      append_special(kTokAvailableTools);
      append_plain(tools_json);
      append_special(kTokAvailableToolsEnd);
    }

    ChatRole last_non_system_role = ChatRole::System;
    for (const auto& msg : messages) {
      switch (msg.role) {
        case ChatRole::System:
          break;
        case ChatRole::User:
          append_special(kTokInst);
          append_plain(msg.content);
          append_special(kTokInstEnd);
          last_non_system_role = ChatRole::User;
          break;
        case ChatRole::Assistant:
          if (!msg.reasoning_content.empty()) {
            append_special(kTokThink);
            append_plain(msg.reasoning_content);
            append_special(kTokThinkEnd);
          }
          if (!msg.tool_calls_json.empty()) {
            append_special(kTokToolCalls);
            append_plain(msg.tool_calls_json);
          }
          if (!msg.content.empty()) {
            append_plain(msg.content);
          }
          append_special(kTokEos);
          last_non_system_role = ChatRole::Assistant;
          break;
        case ChatRole::Tool: {
          append_special(kTokToolResults);
          if (!msg.tool_call_id.empty() || !msg.name.empty()) {
            std::string tool_json = "{\"";
            bool need_comma = false;
            if (!msg.tool_call_id.empty()) {
              tool_json.append("call_id\":\"");
              tool_json.append(tekken_detail::json_escape_string(msg.tool_call_id));
              tool_json.push_back('"');
              need_comma = true;
            }
            if (!msg.name.empty()) {
              if (need_comma) tool_json.append(",\"");
              tool_json.append("name\":\"");
              tool_json.append(tekken_detail::json_escape_string(msg.name));
              tool_json.push_back('"');
              need_comma = true;
            }
            if (need_comma) tool_json.append(",\"");
            tool_json.append("content\":\"");
            tool_json.append(tekken_detail::json_escape_string(msg.content));
            tool_json.append("\"}");
            append_plain(tool_json);
          } else {
            append_plain(msg.content);
          }
          append_special(kTokToolResultsEnd);
          last_non_system_role = ChatRole::Tool;
          break;
        }
      }
    }

    if (add_generation_prompt && last_non_system_role != ChatRole::Assistant) {
      append_special(kTokThink);
    }

    return out;
  }

 private:
  explicit TekkenTokenizer(bool /*empty_init*/) {
    clear_tables();
  }

  static constexpr uint32_t kInvalidByteId = std::numeric_limits<uint32_t>::max();
  static constexpr std::size_t kInvalidNode = std::numeric_limits<std::size_t>::max();

  using ByteRankMap = strata::common::OwnedStringMap<uint32_t>;

  static size_t pair_index(char a,char b) noexcept {
    return (size_t(static_cast<uint8_t>(a))<<8U) | static_cast<uint8_t>(b);
  }
  // A missing dense string is unambiguous: registration requires a nonempty
  // byte sequence, so no extra occupancy bitmap is needed.
  const std::string* vocab_bytes(uint32_t id) const noexcept {
    if(id<num_special_tokens_ || id>=vocab_size_) return nullptr;
    if(!dense_vocab_.empty()) {
      const auto& bytes=dense_vocab_[id-num_special_tokens_];
      return bytes.empty()?nullptr:&bytes;
    }
    const auto it=vocab_id_to_bytes_.find(id);
    return it==vocab_id_to_bytes_.end()?nullptr:&it->second;
  }
  void put_vocab_bytes(uint32_t id,std::string bytes) {
    if(!dense_vocab_.empty()) {
      auto& slot=dense_vocab_[id-num_special_tokens_];
      if(slot.empty()) ++loaded_vocab_count_;
      slot=std::move(bytes);
    } else {
      auto [it,inserted]=vocab_id_to_bytes_.insert_or_assign(id,std::move(bytes));
      (void)it;
      if(inserted) ++loaded_vocab_count_;
    }
  }

  void clear_tables() {
    initialized_ = false;
    has_merges_ = false;
    version_.clear();
    vocab_size_ = kVocabSize;
    num_special_tokens_ = kDefaultNumSpecialTokens;
    special_id_to_str_.clear();
    special_str_to_id_.clear();
    for(auto& bucket:special_buckets_) bucket.clear();
    special_start_count_=0;
    vocab_id_to_bytes_.clear();
    dense_vocab_.clear();
    loaded_vocab_count_=0;
    bytes_to_rank_.clear();
    byte_pair_ranks_.clear();
    max_bpe_bytes_=0;
    byte_to_id_.fill(kInvalidByteId);
  }

  void register_special_token(uint32_t id, std::string_view tok_str) {
    if (id >= num_special_tokens_ || tok_str.empty()) return;
    std::string s(tok_str);
    if (auto old_str_it = special_id_to_str_.find(id); old_str_it != special_id_to_str_.end()) {
      special_str_to_id_.erase(old_str_it->second);
    }
    if (auto old_id_it = special_str_to_id_.find(s); old_id_it != special_str_to_id_.end()) {
      special_id_to_str_.erase(old_id_it->second);
    }
    special_id_to_str_[id] = s;
    special_str_to_id_[std::move(s)] = id;
  }

  void register_default_special_tokens(bool overwrite = true) {
    static constexpr std::array<std::pair<uint32_t, std::string_view>, 14> kDefaults{{
        {kDefaultUnkId, kTokUnk},
        {kDefaultBosId, kTokBos},
        {kDefaultEosId, kTokEos},
        {kDefaultInstId, kTokInst},
        {kDefaultInstEndId, kTokInstEnd},
        {kDefaultAvailableToolsId, kTokAvailableTools},
        {kDefaultAvailableToolsEndId, kTokAvailableToolsEnd},
        {kDefaultToolResultsId, kTokToolResults},
        {kDefaultToolResultsEndId, kTokToolResultsEnd},
        {kDefaultToolCallsId, kTokToolCalls},
        {kDefaultSystemPromptId, kTokSystemPrompt},
        {kDefaultSystemPromptEndId, kTokSystemPromptEnd},
        {kDefaultThinkId, kTokThink},
        {kDefaultThinkEndId, kTokThinkEnd},
    }};
    for (const auto& [id, tok] : kDefaults) {
      if (id >= num_special_tokens_) continue;
      if (!overwrite) {
        if (strata::common::find_string(special_str_to_id_, tok) != special_str_to_id_.end()) continue;
        if (special_id_to_str_.find(id) != special_id_to_str_.end()) continue;
      }
      register_special_token(id, tok);
    }
  }

  void register_vocab_token(uint32_t rank, std::string bytes) {
    const uint32_t token_id = num_special_tokens_ + rank;
    if (token_id >= vocab_size_ || bytes.empty()) return;

    if (bytes.size() == 1U) {
      const uint8_t b = static_cast<uint8_t>(bytes[0]);
      if (token_id < byte_to_id_[b]) {
        byte_to_id_[b] = token_id;
      }
    } else {
      has_merges_ = true;
    }

    auto [it,inserted]=bytes_to_rank_.try_emplace(bytes,rank);
    if(!inserted && rank<it->second) it->second=rank;
    max_bpe_bytes_=std::max(max_bpe_bytes_,bytes.size());
    if(bytes.size()==2) {
      if(byte_pair_ranks_.empty()) byte_pair_ranks_.assign(65536,kInvalidByteId);
      byte_pair_ranks_[pair_index(bytes[0],bytes[1])]=it->second;
    }
    put_vocab_bytes(token_id,std::move(bytes));
  }

  bool ensure_byte_fallback_tokens() {
    uint32_t next_free_id = num_special_tokens_;
    for (uint32_t b = 0; b < 256U; ++b) {
      if (byte_to_id_[b] != kInvalidByteId) continue;
      std::string single(1U, static_cast<char>(b));
      uint32_t token_id = num_special_tokens_ + b;
      const auto* existing=vocab_bytes(token_id);
      if (token_id >= vocab_size_ || (existing && *existing != single)) {
        // Avoid colliding with an already-occupied multi-byte vocab token; find an unoccupied slot.
        while (next_free_id < vocab_size_ && vocab_bytes(next_free_id)) {
          ++next_free_id;
        }
        if (next_free_id >= vocab_size_) return false;
        token_id = next_free_id++;
      }
      byte_to_id_[b] = token_id;
      put_vocab_bytes(token_id,single);
      bytes_to_rank_.try_emplace(std::move(single),token_id-num_special_tokens_);
    }
    return true;
  }

  void rebuild_special_matcher() {
    for(auto& bucket:special_buckets_) bucket.clear();
    for(const auto& [str,id]:special_str_to_id_)
      if(!str.empty()) special_buckets_[static_cast<uint8_t>(str.front())].emplace_back(str,id);
    special_start_count_=0;
    for(size_t i=0;i<special_buckets_.size();++i) {
      auto& bucket=special_buckets_[i];
      if(!bucket.empty()) {
        if(special_start_count_<special_starts_.size())
          special_starts_[special_start_count_]=static_cast<uint8_t>(i);
        ++special_start_count_;
      }
      std::sort(bucket.begin(),bucket.end(),[](const auto& a,const auto& b){
        return a.first.size()!=b.first.size() ? a.first.size()>b.first.size() : a.second<b.second;
      });
    }
  }

  bool match_special_at(std::string_view text,
                        std::size_t pos,
                        uint32_t& out_id,
                        std::size_t& out_len) const noexcept {
    const std::size_t remaining = text.size() - pos;
    for (const auto& [tok,id] : special_buckets_[static_cast<uint8_t>(text[pos])]) {
      if (tok.size() <= remaining && text.compare(pos, tok.size(), tok) == 0) {
        out_id = id;
        out_len = tok.size();
        return true;
      }
    }
    return false;
  }

  struct BpeNode {
    std::size_t len = 0;  // zero marks a consumed node; start is always its index
    uint32_t token_id = 0;
    std::size_t prev = kInvalidNode;
    std::size_t next = kInvalidNode;
  };

  struct MergeCandidate {
    uint32_t rank = 0;
    std::size_t left = 0;
    std::size_t left_len = 0;
    std::size_t right_len = 0;

    bool operator>(const MergeCandidate& other) const noexcept {
      if (rank != other.rank) return rank > other.rank;
      return left > other.left;
    }
  };

  void encode_bytes_bpe(std::string_view span, std::vector<uint32_t>& out) const {
    if (span.empty()) return;

    // A byte pair must exist before any higher-rank spelling can merge.
    // No need for the per-byte linked list or heap on unmergeable spans.
    const auto direct_bytes=[&](std::string_view run){
      for(unsigned char b:run) out.push_back(byte_to_id_[b]);
    };
    if(!has_merges_ || byte_pair_ranks_.empty() || span.size()==1) {direct_bytes(span);return;}
    size_t n=span.size();
    size_t first=0;
    while(first+1<n && byte_pair_ranks_[pair_index(span[first],span[first+1])]==kInvalidByteId) ++first;
    if(first+1==n){direct_bytes(span);return;}
    if(n==2) {out.push_back(num_special_tokens_+byte_pair_ranks_[pair_index(span[0],span[1])]);return;}

    // Every non-singleton final token includes at least one *initial*
    // two-byte merge, and is no wider than max_bpe_bytes_. Hence no such
    // token can reach past these prefix/suffix boundaries. Emit them
    // directly rather than allocating one BpeNode per immutable byte.
    std::string_view suffix;
    if (n>=256 && max_bpe_bytes_>=2 && max_bpe_bytes_<=n/8) {
      size_t last=n-2;
      while(last>first && byte_pair_ranks_[pair_index(span[last],span[last+1])]==kInvalidByteId) --last;
      const size_t radius=max_bpe_bytes_-2;
      const size_t begin=first>radius?first-radius:0;
      const size_t end=last+std::min(max_bpe_bytes_,n-last);
      direct_bytes(span.substr(0,begin));
      suffix=span.substr(end);
      span=span.substr(begin,end-begin);
      first-=begin;
      n=span.size();
    }

    // Initialize each node once instead of value-initializing then
    // overwriting its fields. Preserve native size_t index range.
    std::vector<BpeNode> nodes;
    nodes.reserve(n);
    for(size_t i=0;i<n;++i)
      nodes.push_back({1,byte_to_id_[static_cast<uint8_t>(span[i])],
                      i==0?kInvalidNode:i-1,i+1<n?i+1:kInvalidNode});

    // Heapify the initial candidates in one pass. Direct two-byte ranks
    // are identical to the original byte-spelling lookup (min rank wins).
    std::vector<MergeCandidate> initial;
    for(size_t i=first;i+1<n;++i) {
      auto rank=byte_pair_ranks_[pair_index(span[i],span[i+1])];
      if(rank!=kInvalidByteId) initial.push_back({rank,i,1,1});
    }
    std::priority_queue<MergeCandidate,std::vector<MergeCandidate>,std::greater<MergeCandidate>>
      pq(std::greater<MergeCandidate>{},std::move(initial));
#if !defined(__cpp_lib_generic_unordered_lookup) || __cpp_lib_generic_unordered_lookup<201811L
    std::string scratch;
#endif
    auto try_push_pair=[&](size_t left_idx) {
      if(left_idx==kInvalidNode || nodes[left_idx].len==0) return;
      const size_t right_idx=nodes[left_idx].next;
      if(right_idx==kInvalidNode || nodes[right_idx].len==0) return;
      const size_t len=nodes[left_idx].len+nodes[right_idx].len;
      if(len>max_bpe_bytes_) return;
      uint32_t rank=kInvalidByteId;
      if(len==2) rank=byte_pair_ranks_[pair_index(span[left_idx],span[left_idx+1])];
      else {
#if defined(__cpp_lib_generic_unordered_lookup) && __cpp_lib_generic_unordered_lookup>=201811L
        const auto it=bytes_to_rank_.find(span.substr(left_idx,len));
#else
        scratch.assign(span.data()+left_idx,len);
        const auto it=bytes_to_rank_.find(scratch);
#endif
        if(it!=bytes_to_rank_.end()) rank=it->second;
      }
      if(rank!=kInvalidByteId) pq.push({rank,left_idx,nodes[left_idx].len,nodes[right_idx].len});
    };

    while (!pq.empty()) {
      const MergeCandidate cand = pq.top();
      pq.pop();

      BpeNode& left = nodes[cand.left];
      if (left.len != cand.left_len) continue;
      const std::size_t right_idx = left.next;
      if (right_idx == kInvalidNode) continue;
      BpeNode& right = nodes[right_idx];
      if (right.len != cand.right_len) continue;

      left.len += right.len;
      left.token_id = num_special_tokens_ + cand.rank;
      right.len = 0;
      left.next = right.next;
      if (left.next != kInvalidNode) {
        nodes[left.next].prev = cand.left;
      }

      if (left.prev != kInvalidNode) {
        try_push_pair(left.prev);
      }
      if (left.next != kInvalidNode) {
        try_push_pair(cand.left);
      }
    }

    for (std::size_t cur = 0; cur != kInvalidNode; cur = nodes[cur].next) {
      out.push_back(nodes[cur].token_id);
    }
    direct_bytes(suffix);
  }

  bool initialized_ = false;
  bool has_merges_ = false;
  std::string version_{kTekkenVersion};
  uint32_t vocab_size_ = kVocabSize;
  uint32_t num_special_tokens_ = kDefaultNumSpecialTokens;

  std::unordered_map<uint32_t, std::string> special_id_to_str_;
  ByteRankMap special_str_to_id_;
  std::array<std::vector<std::pair<std::string,uint32_t>>,256> special_buckets_;
  std::array<uint8_t,4> special_starts_{};
  size_t special_start_count_=0;

  std::unordered_map<uint32_t, std::string> vocab_id_to_bytes_;
  std::vector<std::string> dense_vocab_;
  size_t loaded_vocab_count_=0;
  ByteRankMap bytes_to_rank_;
  std::vector<uint32_t> byte_pair_ranks_;
  size_t max_bpe_bytes_=0;
  std::array<uint32_t, 256> byte_to_id_{};
};

} // namespace strata::nemochonk
