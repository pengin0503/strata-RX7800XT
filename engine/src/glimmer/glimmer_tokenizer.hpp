#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Track 2: GGUF-Embedded Byte-Level BPE Tokenizer
//
// Features:
//   - Parses tokenizer.ggml.tokens, tokenizer.ggml.merges,
//     tokenizer.ggml.token_type, bos_token_id, eos_token_id directly from a
//     GGUF v2/v3 stream or memory buffer via strata::common::GgufCursor
//     (read-only reuse of strata/common/gguf_wire.hpp).
//   - Hard DoS bounds via TokenizerLimits (max vocab, merges, token bytes,
//     input prompt bytes).
//   - GPT-2 byte-to-Unicode bijection + longest-match special-token splitter
//     (protects against forged control tokens when allow_special == false).
//   - O(N log N) doubly-linked-list + min-heap BPE merge loop (no O(N^2) blowup).
//   - RFC 3629 Utf8StreamDecoder buffering incomplete 2/3/4-byte Japanese and
//     emoji UTF-8 sequences across incremental SSE chunks.
//   - SyntheticTokenizer factory for deterministic CPU CI tests.
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_utf8.hpp"
#include "strata/common/gguf_wire.hpp"

#include <algorithm>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef GLIMMER_HAVE_PCRE2
#ifndef PCRE2_CODE_UNIT_WIDTH
#define PCRE2_CODE_UNIT_WIDTH 8
#endif
#include <pcre2.h>
#include "glimmer_llama4_manual_split.hpp"
#endif

namespace strata::glimmer::tokenizer {

#ifdef GLIMMER_HAVE_PCRE2
// Original GPT4O pattern documented in third_party/strata-llama/src/llama-vocab.cpp
// (tokenizer.ggml.pre = llama4). Keep byte spans in the input, not encoded copies.
using Llama4Pattern = std::unique_ptr<pcre2_code_8, decltype(&pcre2_code_free_8)>;
using Llama4Match = std::unique_ptr<pcre2_match_data_8, decltype(&pcre2_match_data_free_8)>;

inline const Llama4Pattern& llama4_pattern() {
  static const Llama4Pattern pattern = [] {
    constexpr char regex[] = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    int error = 0;
    PCRE2_SIZE offset = 0;
    Llama4Pattern code(pcre2_compile_8(reinterpret_cast<PCRE2_SPTR8>(regex), sizeof(regex) - 1,
                                 PCRE2_UTF | PCRE2_UCP | PCRE2_ANCHORED,
                                 &error, &offset, nullptr), pcre2_code_free_8);
    return code;
  }();
  return pattern;
}
inline bool llama4_jit_ready() {
  const auto& pattern=llama4_pattern();
  static const bool ready=pattern&&pcre2_jit_compile_8(pattern.get(),PCRE2_JIT_COMPLETE)==0;
  return ready;
}

struct Llama4MatchCache {Llama4Match match{nullptr,pcre2_match_data_free_8};bool busy{};};
inline Llama4MatchCache& llama4_match_cache() {
  static thread_local Llama4MatchCache cache;
  return cache;
}
template <typename Emit>
[[nodiscard]] inline bool split_llama4(std::string_view text, Emit emit) {
  const auto& pattern=llama4_pattern();
  if (!pattern) return false;
  const bool jit_ready=llama4_jit_ready();
  // Splitters of every callback type share one compiled pattern. A caller
  // can emit recursively: lease scratch instead of aliasing the active
  // match data. The nested call owns its own temporary.
  auto& cache=llama4_match_cache();
  Llama4Match nested{nullptr,pcre2_match_data_free_8};
  const bool lease=!cache.busy;
  auto& match=lease?cache.match:nested;
  if(!match)match.reset(pcre2_match_data_create_from_pattern_8(pattern.get(),nullptr));
  if(!match)return false;
  struct Lease { bool* busy; ~Lease(){if(busy)*busy=false;} } guard{lease?&cache.busy:nullptr};
  if(lease)cache.busy=true;
  for (size_t pos = 0; pos < text.size();) {
    // First call validates the entire UTF-8 subject. Advance only by complete matches.
    const uint32_t flags = pos ? PCRE2_NO_UTF_CHECK : 0;
    int rc = (pos != 0 && jit_ready)
        ? pcre2_jit_match_8(pattern.get(), reinterpret_cast<PCRE2_SPTR8>(text.data()),
                            text.size(), pos, flags, match.get(), nullptr)
        : pcre2_match_8(pattern.get(), reinterpret_cast<PCRE2_SPTR8>(text.data()),
                        text.size(), pos, flags, match.get(), nullptr);
    if (rc == PCRE2_ERROR_JIT_STACKLIMIT) {
      rc = pcre2_match_8(pattern.get(), reinterpret_cast<PCRE2_SPTR8>(text.data()),
                         text.size(), pos, flags | PCRE2_NO_JIT, match.get(), nullptr);
    }
    if (rc < 1) return false;
    const auto* bounds = pcre2_get_ovector_pointer_8(match.get());
    if (bounds[0] != pos || bounds[1] <= pos) return false;
    const size_t end=bounds[1];
    emit(text.substr(pos,end-pos));
    pos=end;
  }
  return true;
}
#endif

struct TokenizerLimits {
  // Intrinsic packed 21-bit ID/rank capacity rather than the training
  // vocabulary size of a previous model. Explicit smaller caller limits
  // and the metadata byte budget still apply.
  uint32_t max_vocab_size = (1U<<21U)-1U;
  uint32_t max_merges = (1U<<21U);
  uint32_t max_token_bytes = 4096U;
  uint32_t max_merge_bytes = 8192U;
  uint64_t max_total_kv_bytes = 64ULL * 1024ULL * 1024ULL;
  size_t max_input_bytes = 1024U * 1024U;  // 1 MiB prompt DoS cap
};

// Default-OFF load-time optimization: build the vocabulary lookup with a flat
// open-addressing table instead of std::unordered_map node allocations.
[[nodiscard]] inline bool flat_vocab_hash_enabled(const char* setting) noexcept {
  return setting != nullptr && std::string_view(setting) == "1";
}

// Default-OFF load-time overlap: parse the tokenizer on a worker thread while
// the KFD runtime loads kernels and weights. The caller joins before any
// tokenizer access.
[[nodiscard]] inline bool overlap_tokenizer_load_enabled(const char* setting) noexcept {
  return setting != nullptr && std::string_view(setting) == "1";
}

// Default-OFF encode-time optimization: use the manual logistic
// llama4/llama4o piece splitter when the running PCRE2 Unicode tables match
// the ones the compact property table was generated from, and use a
// stack-resident BPE merge workspace for short pieces. Falls back to the
// PCRE2 pattern / existing vector workspace on any mismatch or edge.
[[nodiscard]] inline bool fast_encode_enabled(const char* setting) noexcept {
  return setting != nullptr && std::string_view(setting) == "1";
}

#ifdef GLIMMER_HAVE_PCRE2
[[nodiscard]] inline bool manual_split_pcre2_compatible() noexcept {
  static const bool compatible = []() noexcept {
    PCRE2_UCHAR version[64]{};
    if (pcre2_config_8(PCRE2_CONFIG_UNICODE_VERSION, version) <= 0) return false;
    return std::string_view(reinterpret_cast<const char*>(version)) == "14.0.0";
  }();
  return compatible;
}
#endif

// ============================================================================
// GPT-2 Byte <-> Unicode Bijection (for Byte-Level BPE)
// ============================================================================
class ByteUnicodeTable {
 public:
  ByteUnicodeTable() {
    cp_to_byte_.fill(kUnmapped);
    bool is_direct[256] = {};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    uint32_t next_cp = 256U;
    for (uint32_t b = 0U; b < 256U; ++b) {
      const uint32_t cp = is_direct[b] ? b : next_cp++;
      byte_to_utf8_[b] = encode_codepoint(cp);
      if (cp < cp_to_byte_.size()) cp_to_byte_[cp] = static_cast<uint8_t>(b);
    }
  }

  [[nodiscard]] const std::string& byte_to_utf8(uint8_t b) const noexcept {
    return byte_to_utf8_[b];
  }

  [[nodiscard]] bool utf8_to_bytes(std::string_view text, std::string& out) const {
    out.clear();
    out.reserve(text.size());
    size_t i = 0U;
    while (i < text.size()) {
      const uint8_t c0 = static_cast<uint8_t>(text[i]);
      if (c0 < 0x80U) {
        const uint16_t mapped = cp_to_byte_[c0];
        out.push_back(static_cast<char>(mapped != kUnmapped ? mapped : c0));
        ++i;
        continue;
      }
      uint32_t cp = 0U;
      size_t adv = 0U;
      if (!decode_one_utf8(text.substr(i), cp, adv)) {
        out.push_back(text[i]);
        ++i;
        continue;
      }
      if (cp < cp_to_byte_.size() && cp_to_byte_[cp] != kUnmapped) {
        out.push_back(static_cast<char>(static_cast<uint8_t>(cp_to_byte_[cp])));
      } else {
        out.append(text.data() + i, adv);
      }
      i += adv;
    }
    return true;
  }

  // GPT-2 spellings decode to a byte sequence no longer than the source:
  // each mapped Unicode codepoint becomes one byte, while unknown or
  // malformed sequences are left intact. Compact in place and leave an
  // ordinary ASCII-only spelling completely untouched.
  void utf8_to_bytes_inplace(std::string& text) const noexcept {
    size_t read=0;
    const size_t n=text.size();
    while(read<n && static_cast<uint8_t>(text[read])<0x80U) ++read;
    if(read==n) return;
    size_t write=read;
    while(read<n) {
      const auto c0=static_cast<uint8_t>(text[read]);
      if(c0<0x80U) {
        text[write++]=text[read++];
        continue;
      }
      uint32_t cp=0;
      size_t adv=0;
      if(!decode_one_utf8(std::string_view(text).substr(read),cp,adv)) {
        text[write++]=text[read++];
        continue;
      }
      if(cp<cp_to_byte_.size() && cp_to_byte_[cp]!=kUnmapped) {
        text[write++]=static_cast<char>(cp_to_byte_[cp]);
      } else {
        if(write!=read) std::memmove(text.data()+write,text.data()+read,adv);
        write+=adv;
      }
      read+=adv;
    }
    text.resize(write);
  }

 private:
  static constexpr uint16_t kUnmapped = 0x100U;
  static std::string encode_codepoint(uint32_t cp) {
    std::string s;
    if (cp <= 0x7FU) {
      s.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
      s.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
      s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0xFFFFU) {
      s.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
      s.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
      s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
      s.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
      s.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
      s.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
      s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
    return s;
  }

  static bool decode_one_utf8(std::string_view s, uint32_t& cp, size_t& adv) noexcept {
    if (s.empty()) return false;
    const uint8_t c0 = static_cast<uint8_t>(s[0]);
    if (c0 < 0x80U) {
      cp = c0;
      adv = 1U;
      return true;
    }
    if ((c0 & 0xE0U) == 0xC0U && s.size() >= 2U) {
      const uint8_t c1 = static_cast<uint8_t>(s[1]);
      if ((c1 & 0xC0U) != 0x80U) return false;
      cp = ((static_cast<uint32_t>(c0 & 0x1FU) << 6U) | static_cast<uint32_t>(c1 & 0x3FU));
      adv = 2U;
      return cp >= 0x80U;
    }
    if ((c0 & 0xF0U) == 0xE0U && s.size() >= 3U) {
      const uint8_t c1 = static_cast<uint8_t>(s[1]);
      const uint8_t c2 = static_cast<uint8_t>(s[2]);
      if ((c1 & 0xC0U) != 0x80U || (c2 & 0xC0U) != 0x80U) return false;
      cp = (static_cast<uint32_t>(c0 & 0x0FU) << 12U) |
           (static_cast<uint32_t>(c1 & 0x3FU) << 6U) |
           static_cast<uint32_t>(c2 & 0x3FU);
      adv = 3U;
      return cp >= 0x800U && (cp < 0xD800U || cp > 0xDFFFU);
    }
    if ((c0 & 0xF8U) == 0xF0U && s.size() >= 4U) {
      const uint8_t c1 = static_cast<uint8_t>(s[1]);
      const uint8_t c2 = static_cast<uint8_t>(s[2]);
      const uint8_t c3 = static_cast<uint8_t>(s[3]);
      if ((c1 & 0xC0U) != 0x80U || (c2 & 0xC0U) != 0x80U || (c3 & 0xC0U) != 0x80U) {
        return false;
      }
      cp = (static_cast<uint32_t>(c0 & 0x07U) << 18U) |
           (static_cast<uint32_t>(c1 & 0x3FU) << 12U) |
           (static_cast<uint32_t>(c2 & 0x3FU) << 6U) |
           static_cast<uint32_t>(c3 & 0x3FU);
      adv = 4U;
      return cp >= 0x10000U && cp <= 0x10FFFFU;
    }
    return false;
  }

  std::array<std::string, 256> byte_to_utf8_{};
  // GPT-2's bijection uses codepoints 0..323 (bytes outside the visible
  // ranges are placed from 256 upward), so a bounded table replaces an
  // unordered_map lookup for every decoded codepoint.
  std::array<uint16_t, 512> cp_to_byte_{};
};

// ============================================================================
// RFC 3629 Incremental UTF-8 Stream Decoder (Safe for Japanese / Emoji SSE)
// ============================================================================
class Utf8StreamDecoder {
 public:
  void reset() noexcept { pending_.clear(); }

  // Feeds raw token bytes and returns only complete valid UTF-8 codepoints.
  // Invalid byte sequences are replaced with U+FFFD; trailing incomplete
  // multi-byte sequences (1..3 bytes) are buffered for the next token.
  [[nodiscard]] std::string feed(std::string_view bytes) {
    std::string out;
    out.reserve(pending_.size() + bytes.size());
    append_to(out, bytes);
    return out;
  }

  // Append complete codepoints directly to the caller's buffer. Token bytes
  // normally live in the vocabulary, so only a split sequence needs staging.
  void append_to(std::string& out, std::string_view bytes) {
    const bool staged = !pending_.empty();
    if (staged) {
      pending_.append(bytes);
      bytes = pending_;
    }
    size_t i = 0U;
    const size_t n = bytes.size();
    while (i < n) {
      const uint8_t c0 = static_cast<uint8_t>(bytes[i]);
      if (c0 < 0x80U) {
        out.push_back(static_cast<char>(c0));
        ++i;
        continue;
      }
      size_t expected = 0U;
      if (c0 >= 0xC2U && c0 <= 0xDFU) {
        expected = 2U;
      } else if (c0 >= 0xE0U && c0 <= 0xEFU) {
        expected = 3U;
      } else if (c0 >= 0xF0U && c0 <= 0xF4U) {
        expected = 4U;
      } else {
        append_fffd(out);
        ++i;
        continue;
      }

      if (i + expected > n) {
        // Check if existing continuation bytes are already invalid
        bool bad_prefix = false;
        for (size_t k = 1U; i + k < n; ++k) {
          const uint8_t ck = static_cast<uint8_t>(bytes[i + k]);
          if ((ck & 0xC0U) != 0x80U) {
            bad_prefix = true;
            break;
          }
        }
        if (bad_prefix) {
          append_fffd(out);
          ++i;
          continue;
        }
        break;  // Wait for remaining bytes in next chunk
      }

      if (validate_sequence(bytes.data() + i, expected)) {
        out.append(bytes.data() + i, expected);
        i += expected;
      } else {
        append_fffd(out);
        ++i;
      }
    }

    if (staged) pending_.erase(0U, i);
    else if (i != n) pending_.assign(bytes.substr(i));
  }

  // Flushes any incomplete trailing bytes at stream end as U+FFFD.
  [[nodiscard]] std::string flush() {
    std::string out;
    if (!pending_.empty()) {
      append_fffd(out);
      pending_.clear();
    }
    return out;
  }

  [[nodiscard]] bool has_pending() const noexcept { return !pending_.empty(); }

 private:
  static void append_fffd(std::string& out) {
    out.push_back(static_cast<char>(0xEFU));
    out.push_back(static_cast<char>(0xBFU));
    out.push_back(static_cast<char>(0xBDU));
  }

  static bool validate_sequence(const char* p, size_t len) noexcept {
    const uint8_t c0 = static_cast<uint8_t>(p[0]);
    const uint8_t c1 = static_cast<uint8_t>(p[1]);
    if ((c1 & 0xC0U) != 0x80U) return false;
    if (len == 2U) return true;
    const uint8_t c2 = static_cast<uint8_t>(p[2]);
    if ((c2 & 0xC0U) != 0x80U) return false;
    if (len == 3U) {
      if (c0 == 0xE0U && c1 < 0xA0U) return false;  // overlong
      if (c0 == 0xEDU && c1 >= 0xA0U) return false; // surrogate U+D800..U+DFFF
      return true;
    }
    const uint8_t c3 = static_cast<uint8_t>(p[3]);
    if ((c3 & 0xC0U) != 0x80U) return false;
    if (c0 == 0xF0U && c1 < 0x90U) return false;    // overlong
    if (c0 == 0xF4U && c1 > 0x8FU) return false;    // > U+10FFFF
    return true;
  }

  std::string pending_;
};

// ============================================================================
// GlimmerBpeTokenizer
// ============================================================================
class GlimmerBpeTokenizer {
 public:
  // Builds a deterministic byte-level tokenizer directly from vocab + merges.
  [[nodiscard]] bool load_from_vocab(std::vector<std::string> tokens,
                                     std::vector<std::string> merges,
                                     std::vector<int32_t> token_types = {},
                                     int32_t bos_id = GlimmerConfig::kBosTokenId,
                                     int32_t eos_id = GlimmerConfig::kEosTokenId,
                                     const TokenizerLimits& limits = {},
                                     std::string* err = nullptr,
                                     bool flat_hash = false) {
    if (tokens.empty() || tokens.size() > limits.max_vocab_size) {
      if (err) *err = "vocab size empty or exceeds TokenizerLimits::max_vocab_size";
      return false;
    }
    if (!token_types.empty() && token_types.size() != tokens.size()) {
      if (err) *err = "token_type count does not match vocabulary";
      return false;
    }
    if (merges.size() > limits.max_merges) {
      if (err) *err = "merge count exceeds TokenizerLimits::max_merges";
      return false;
    }
    if (tokens.size() >= (size_t{1} << 21U) || merges.size() > (size_t{1} << 21U)) {
      if (err) *err = "vocab or merge count exceeds packed merge table limit";
      return false;
    }
    for (const auto& t : tokens) {
      if (t.size() > limits.max_token_bytes) {
        if (err) *err = "token byte length exceeds TokenizerLimits::max_token_bytes";
        return false;
      }
    }

#ifdef GLIMMER_HAVE_PCRE2
    llama4_split_ = false;
#endif
    vocab_ = std::move(tokens);
    token_types_ = std::move(token_types);
    if (token_types_.size() != vocab_.size()) {
      token_types_.assign(vocab_.size(), 1);  // 1 = NORMAL
    }
    bos_id_ = bos_id;
    eos_id_ = eos_id;
    limits_ = limits;

    for (auto& bucket : special_buckets_) bucket.clear();
    special_start_count_ = 0;
    only_special_start_ = 0;
    ByteUnicodeTable bytes;
    build_merge_tables(merges, bytes, flat_hash);
    rebuild_byte_pair_ranks();

    // Encoding now uses integer IDs only. Keep the raw bytes for decoding in
    // place of the GPT-2 spelling. Special tokens retain their literal spelling.
    for (size_t i = 0; i < vocab_.size(); ++i) {
      if (is_special(i)) {
        if (!vocab_[i].empty()) {
          const auto first = static_cast<uint8_t>(vocab_[i][0]);
          auto& bucket = special_buckets_[first];
          if (bucket.empty()) {
            ++special_start_count_;
            only_special_start_ = first;
          }
          // The literal spelling already lives in vocab_. Keeping only its
          // ID avoids a second string allocation and remains valid on copy,
          // move or reload (no string_view lifetime dependency).
          bucket.push_back(static_cast<int32_t>(i));
        }
      } else {
        bytes.utf8_to_bytes_inplace(vocab_[i]);
      }
    }
    for (auto& bucket : special_buckets_) {
      std::sort(bucket.begin(), bucket.end(), [&](int32_t a, int32_t b) {
        return vocab_[static_cast<size_t>(a)].size() > vocab_[static_cast<size_t>(b)].size();
      }); // longest-match first; same insertion/tie order as before.
    }

    loaded_ = true;
    return true;
  }

  // Loads tokenizer metadata directly from a GGUF v2/v3 file via GgufCursor.
  [[nodiscard]] bool load_from_gguf_file(const std::string& path,
                                         const TokenizerLimits& limits = {},
                                         std::string* err = nullptr) {
    struct FileCloser {
      void operator()(std::FILE* f) const noexcept { if (f) std::fclose(f); }
    };
    if (path.empty() || path.find('\0') != std::string::npos) {
      if (err) *err = "empty or NUL-containing GGUF path";
      return false;
    }
#if defined(__unix__) || defined(__APPLE__)
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    std::FILE* raw = fd >= 0 ? ::fdopen(fd, "rb") : nullptr;
    if (!raw && fd >= 0) ::close(fd);
    std::unique_ptr<std::FILE, FileCloser> fp(raw);
#else
    std::unique_ptr<std::FILE, FileCloser> fp(std::fopen(path.c_str(), "rb"));
#endif
    if (!fp) {
      if (err) *err = "failed to open GGUF file for tokenizer";
      return false;
    }
#if defined(__unix__) || defined(__APPLE__)
    struct stat st{};
    if (::fstat(::fileno(fp.get()), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
      if (err) *err = "GGUF tokenizer path is not a non-empty regular file";
      return false;
    }
    const uint64_t file_bytes = static_cast<uint64_t>(st.st_size);
#else
    if (std::fseek(fp.get(), 0, SEEK_END) != 0) {
      if (err) *err = "fseek failed on GGUF file";
      return false;
    }
    const long sz = std::ftell(fp.get());
    if (sz <= 0 || std::fseek(fp.get(), 0, SEEK_SET) != 0) {
      if (err) *err = "invalid GGUF file size";
      return false;
    }
    const uint64_t file_bytes = static_cast<uint64_t>(sz);
#endif

    strata::common::GgufCursorLimits clim{};
    clim.max_string_bytes = 4ULL * 1024ULL * 1024ULL;
    clim.max_array_elements = std::max(limits.max_vocab_size, limits.max_merges);
    clim.max_total_kv_bytes = limits.max_total_kv_bytes;

    strata::common::GgufCursor cursor(fp.get(), file_bytes, clim);
    cursor.set_buffered_read(true);
    const char* fast_skip = std::getenv("STRATA_KFD_GGUF_FAST_SKIP");
    cursor.set_buffered_skip(fast_skip != nullptr && std::string_view(fast_skip) == "1");
    const bool ok = load_from_gguf_cursor(
        cursor, limits, err,
        flat_vocab_hash_enabled(std::getenv("STRATA_KFD_TOKENIZER_FLAT_HASH")));
    fp.reset();
    return ok;
  }

  // Loads tokenizer metadata from an already mapped/owned GGUF byte range.
  [[nodiscard]] bool load_from_gguf_bytes(std::span<const uint8_t> bytes,
                                          const TokenizerLimits& limits = {},
                                          std::string* err = nullptr) {
    if (bytes.empty() || bytes.data() == nullptr) {
      if (err) *err = "empty GGUF byte buffer for tokenizer";
      return false;
    }
    strata::common::GgufCursorLimits clim{};
    clim.max_string_bytes = 4ULL * 1024ULL * 1024ULL;
    clim.max_array_elements = std::max(limits.max_vocab_size, limits.max_merges);
    clim.max_total_kv_bytes = limits.max_total_kv_bytes;
    strata::common::GgufCursor cursor(bytes.data(), static_cast<uint64_t>(bytes.size()), clim);
    return load_from_gguf_cursor(
        cursor, limits, err,
        flat_vocab_hash_enabled(std::getenv("STRATA_KFD_TOKENIZER_FLAT_HASH")));
  }

#ifdef GLIMMER_HAVE_PCRE2
  void enable_llama4_split(bool enabled) noexcept { llama4_split_ = enabled; }
#endif

  // Reusable scratch for BPE encoding. Callers that encode several pieces on
  // one thread can keep one workspace and avoid per-piece node/heap vectors.
  struct BpeSymbolNode {
    int32_t id, prev, next;
  };
  struct EncodeWorkspace {
    std::vector<BpeSymbolNode> nodes;
    std::vector<uint64_t> heap;
  };

  // Encodes UTF-8 text into BPE token IDs.
  // When allow_special == false, untrusted user text cannot forge control tokens.
  [[nodiscard]] bool encode(std::string_view text,
                            std::vector<int32_t>& out_ids,
                            bool allow_special = false,
                            std::string* err = nullptr) const {
    EncodeWorkspace scratch;
    return encode_with_workspace(text, out_ids, allow_special, err, scratch);
  }

  [[nodiscard]] bool encode_with_workspace(std::string_view text,
                                           std::vector<int32_t>& out_ids,
                                           bool allow_special,
                                           std::string* err,
                                           EncodeWorkspace& scratch) const {
    out_ids.clear();
    if (!loaded_) {
      if (err) *err = "tokenizer not loaded";
      return false;
    }
    if (text.size() > limits_.max_input_bytes) {
      if (err) *err = "input text exceeds TokenizerLimits::max_input_bytes";
      return false;
    }
    if (text.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      if (err) *err = "input text exceeds packed BPE node index capacity";
      return false;
    }

    const bool fast_encode =
        fast_encode_enabled(std::getenv("STRATA_KFD_TOKENIZER_FAST_ENCODE"));
    auto append_segment = [&](std::string_view segment) {
      if (encode_bpe_segment(segment, out_ids, scratch, fast_encode)) return true;
      out_ids.clear();
      if (err) *err = "vocabulary lacks an ordinary token for an input byte";
      return false;
    };
    size_t pos = 0U;
    size_t seg_start = 0U;
    while (allow_special && special_start_count_ != 0 && pos < text.size()) {
      // Common control vocabularies use a single first byte (e.g. '<').
      // Locate it in the remaining text with libc's vectorized byte scan
      // instead of probing an empty bucket at every ordinary UTF-8 byte.
      if (special_start_count_ == 1) {
        const auto* next = static_cast<const char*>(
            std::memchr(text.data() + pos, only_special_start_, text.size() - pos));
        if (!next) break;
        pos = static_cast<size_t>(next - text.data());
      }
      const auto& bucket = special_buckets_[static_cast<uint8_t>(text[pos])];
      int32_t matched_id = -1;
      size_t matched_len = 0U;
      for (const int32_t sp_id : bucket) {
        const auto& sp_str = vocab_[static_cast<size_t>(sp_id)];
        if (text.size() - pos >= sp_str.size() &&
            std::memcmp(text.data() + pos, sp_str.data(), sp_str.size()) == 0) {
          matched_id = sp_id;
          matched_len = sp_str.size();
          break;
        }
      }
      if (matched_id >= 0) {
        if (pos > seg_start && !append_segment(text.substr(seg_start, pos - seg_start))) return false;
        out_ids.push_back(matched_id);
        pos += matched_len;
        seg_start = pos;
        continue;
      }
      ++pos;
    }
    return seg_start == text.size() || append_segment(text.substr(seg_start));
  }

  // Decodes a single token ID into raw UTF-8 bytes (control tokens omitted unless include_special).
  [[nodiscard]] std::string decode_token_bytes(int32_t token_id,
                                               bool include_special = false) const {
    return std::string(token_bytes(token_id, include_special));
  }

  // Valid until the tokenizer is reloaded or destroyed.
  [[nodiscard]] std::string_view token_bytes(int32_t token_id, bool include_special = false) const noexcept {
    const size_t idx = static_cast<size_t>(token_id);
    if (!loaded_ || idx >= vocab_.size() || (!include_special && is_special(idx))) return {};
    return vocab_[idx];
  }

  [[nodiscard]] std::string decode(std::span<const int32_t> ids,
                                   bool include_special = false) const {
    // Token boundaries can split a codepoint. Validate the joined text once,
    // using the streaming replacement policy only for malformed output.
    std::string out;
    out.reserve(ids.size());
    for (int32_t id : ids) out.append(token_bytes(id, include_special));
    if (detail::valid_utf8(out)) return out;
    Utf8StreamDecoder dec;
    auto repaired = dec.feed(out);
    repaired += dec.flush();
    return repaired;
  }

  [[nodiscard]] bool is_loaded() const noexcept { return loaded_; }
  [[nodiscard]] size_t vocab_size() const noexcept { return vocab_.size(); }
  [[nodiscard]] int32_t bos_token_id() const noexcept { return bos_id_; }
  [[nodiscard]] int32_t eos_token_id() const noexcept { return eos_id_; }

  // Deterministic 268-token synthetic byte-level BPE tokenizer for CPU tests.
  [[nodiscard]] static GlimmerBpeTokenizer make_synthetic() {
    GlimmerBpeTokenizer tok;
    ByteUnicodeTable bt;
    std::vector<std::string> vocab;
    std::vector<int32_t> types;
    vocab.reserve(268U);
    types.reserve(268U);
    for (uint32_t b = 0U; b < 256U; ++b) {
      vocab.push_back(bt.byte_to_utf8(static_cast<uint8_t>(b)));
      types.push_back(1);
    }
    // Common ASCII merge tokens
    vocab.push_back("th");   types.push_back(1);  // 256
    vocab.push_back("the");  types.push_back(1);  // 257
    vocab.push_back("he");   types.push_back(1);  // 258
    vocab.push_back("llo");  types.push_back(1);  // 259
    vocab.push_back("hello");types.push_back(1);  // 260
    vocab.push_back("ll");   types.push_back(1);  // 261
    // Special control tokens
    vocab.push_back("<|begin_of_text|>"); types.push_back(3);  // 262
    vocab.push_back("<|end_of_text|>");   types.push_back(3);  // 263
    vocab.push_back("<|eot|>");           types.push_back(3);  // 264
    vocab.push_back("<|eom|>");           types.push_back(3);  // 265
    vocab.push_back("<|image|>");         types.push_back(3);  // 266
    vocab.push_back("<|thought|>");       types.push_back(3);  // 267

    std::vector<std::string> merges = {
        "t h",
        "th e",
        "h e",
        "l l",
        "ll o",
        "he llo",
    };
    (void)tok.load_from_vocab(std::move(vocab), std::move(merges), std::move(types), 262, 263);
    return tok;
  }

 private:
  [[nodiscard]] bool load_from_gguf_cursor(strata::common::GgufCursor& cursor,
                                           const TokenizerLimits& limits,
                                           std::string* err,
                                           bool flat_hash = false) {
    strata::common::GgufHeader hdr{};
    if (!cursor.read_header(hdr, err)) {
      return false;
    }

    std::vector<std::string> tokens;
    std::vector<std::string> merges;
    std::vector<int32_t> token_types;
    int32_t bos_id = GlimmerConfig::kBosTokenId;
    int32_t eos_id = GlimmerConfig::kEosTokenId;

    uint8_t seen = 0;
    auto field = [&](std::string_view key) -> unsigned {
      if (key == "tokenizer.ggml.tokens") return 1;
      if (key == "tokenizer.ggml.merges") return 2;
      if (key == "tokenizer.ggml.token_type") return 4;
      if (key == "tokenizer.ggml.bos_token_id") return 8;
      if (key == "tokenizer.ggml.eos_token_id") return 16;
      return 0;
    };
    std::string key;
    for (uint64_t i = 0; i < hdr.kv_count; ++i) {
      if (!cursor.read_string(key, true, err)) {
        return false;
      }
      uint32_t vtype_raw = 0U;
      if (!cursor.read_u32(vtype_raw, err) ||
          !strata::common::is_valid_gguf_value_type(vtype_raw)) {
        if (err) *err = "invalid GGUF KV value type";
        return false;
      }
      const auto vtype = static_cast<strata::common::GgufValueType>(vtype_raw);

      const unsigned bit = field(key);
      if (bit) {
        const auto required = bit <= 4 ? strata::common::GgufValueType::Array :
                                         strata::common::GgufValueType::Uint32;
        if ((seen & bit) || vtype != required) {
          if (err) *err = "duplicate or mistyped GGUF tokenizer field: " + key;
          return false;
        }
        seen = static_cast<uint8_t>(seen | bit);
      }
      if (bit == 1) {
        if (!read_string_array(cursor, limits.max_vocab_size, limits.max_token_bytes, tokens, err)) {
          return false;
        }
      } else if (bit == 2) {
        if (!read_string_array(cursor, limits.max_merges, limits.max_merge_bytes, merges, err)) {
          return false;
        }
      } else if (bit == 4) {
        if (!read_i32_array(cursor, limits.max_vocab_size, token_types, err)) {
          return false;
        }
      } else if (bit == 8) {
        uint32_t v = 0U;
        if (!cursor.read_u32(v, err) || v > INT32_MAX) {
          if (err) *err = "invalid GGUF BOS/EOS token ID";
          return false;
        }
        bos_id = static_cast<int32_t>(v);
      } else if (bit == 16) {
        uint32_t v = 0U;
        if (!cursor.read_u32(v, err) || v > INT32_MAX) {
          if (err) *err = "invalid GGUF BOS/EOS token ID";
          return false;
        }
        eos_id = static_cast<int32_t>(v);
      } else {
        if (!cursor.skip_value(vtype_raw, 0U, err)) {
          return false;
        }
      }
    }

    if (((seen & 4) && token_types.size() != tokens.size()) ||
        ((seen & 8) && static_cast<size_t>(bos_id) >= tokens.size()) ||
        ((seen & 16) && static_cast<size_t>(eos_id) >= tokens.size())) {
      if (err) *err = "GGUF tokenizer field exceeds vocabulary";
      return false;
    }

    return load_from_vocab(std::move(tokens), std::move(merges), std::move(token_types),
                           bos_id, eos_id, limits, err, flat_hash);
  }
  static constexpr uint64_t pack_pair(uint32_t a, uint32_t b) noexcept {
    return (static_cast<uint64_t>(a) << 32U) | static_cast<uint64_t>(b);
  }

  static bool read_string_array(strata::common::GgufCursor& cursor,
                                uint32_t max_elems,
                                uint32_t max_str_bytes,
                                std::vector<std::string>& out,
                                std::string* err) {
    uint32_t elem_type = 0U;
    uint64_t count = 0ULL;
    if (!cursor.read_u32(elem_type, err) || !cursor.read_u64(count, err)) return false;
    if (elem_type != static_cast<uint32_t>(strata::common::GgufValueType::String)) {
      if (err) *err = "expected string array in GGUF tokenizer";
      return false;
    }
    if (count > max_elems) {
      if (err) *err = "GGUF tokenizer string array exceeds safety limit";
      return false;
    }
    if (count > cursor.remaining()/8) {
      if (err) *err="truncated GGUF tokenizer string array";
      return false;
    }
    out.clear();
    out.reserve(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
      // Write directly into the array's owned string (no SSO move/copy).
      // The per-token/merge cap is checked before allocating payload bytes.
      auto& value = out.emplace_back();
      if (!cursor.read_string_bounded(value, max_str_bytes, true, err)) {
        out.pop_back();
        return false;
      }
    }
    return true;
  }

  static bool read_i32_array(strata::common::GgufCursor& cursor,
                             uint32_t max_elems,
                             std::vector<int32_t>& out,
                             std::string* err) {
    uint32_t elem_type = 0U;
    uint64_t count = 0ULL;
    if (!cursor.read_u32(elem_type, err) || !cursor.read_u64(count, err)) return false;
    if (elem_type != static_cast<uint32_t>(strata::common::GgufValueType::Int32)) {
      if (err) *err = "expected int32 array in GGUF tokenizer.ggml.token_type";
      return false;
    }
    if (count > max_elems) {
      if (err) *err = "GGUF token_type array exceeds safety limit";
      return false;
    }
    if (count > cursor.remaining()/sizeof(int32_t)) {
      if (err) *err="truncated GGUF tokenizer token_type array";
      return false;
    }
    out.resize(static_cast<size_t>(count));
    return cursor.read_le_integral_array(out.data(),out.size(),err);
  }

  bool is_special(size_t id) const noexcept {
    return token_types_[id] == 3 || token_types_[id] == 4;
  }

  struct MergeRule {
    int32_t left, right, result;
  };

  // Flat open-addressing string_view -> token-id map over vocab_. Entries store
  // the token index only while vocab_ is immutable during construction. Each
  // slot packs a 21-bit token id and an 11-bit hash fingerprint in one 32-bit
  // word so the table is half the size of a {hash,id} pair array.
  class FlatVocabIds {
   public:
    static constexpr uint32_t kIdBits = 21U;
    static constexpr uint32_t kIdMask = (1U << kIdBits) - 1U;
    static constexpr uint32_t kEmptyId = kIdMask;

    explicit FlatVocabIds(const std::vector<std::string>& vocab) : vocab_(&vocab) {
      size_t cap = 1024U;
      while (cap < vocab.size() * 2U) cap <<= 1U;
      mask_ = cap - 1U;
      slots_.assign(cap, kEmptyId);
    }

    [[nodiscard]] static uint32_t hash_key(std::string_view key) noexcept {
      const uint64_t h = std::hash<std::string_view>{}(key);
      return static_cast<uint32_t>(h ^ (h >> 32U));
    }

    void prefetch_hash(uint32_t h) const noexcept {
#if defined(__GNUC__) || defined(__clang__)
      __builtin_prefetch(&slots_[h & mask_]);
#else
      (void)h;
#endif
    }

    void emplace_first(std::string_view key, int32_t id) noexcept {
      if (id < 0 || static_cast<uint32_t>(id) >= kEmptyId) return;
      const uint32_t h = hash_key(key);
      const uint32_t fp = h >> kIdBits;
      size_t i = h & mask_;
      for (;;) {
        const uint32_t slot = slots_[i];
        const uint32_t existing = slot & kIdMask;
        if (existing == kEmptyId) {
          slots_[i] = (fp << kIdBits) | static_cast<uint32_t>(id);
          return;
        }
        if ((slot >> kIdBits) == fp &&
            std::string_view((*vocab_)[static_cast<size_t>(existing)]) == key) {
          return; // Keep the first token id, matching unordered_map::emplace.
        }
        i = (i + 1U) & mask_;
      }
    }

    [[nodiscard]] int32_t find(std::string_view key) const noexcept {
      return find_hashed(key, hash_key(key));
    }

    [[nodiscard]] int32_t find_hashed(std::string_view key, uint32_t h) const noexcept {
      const uint32_t fp = h >> kIdBits;
      size_t i = h & mask_;
      for (;;) {
        const uint32_t slot = slots_[i];
        const uint32_t existing = slot & kIdMask;
        if (existing == kEmptyId) return -1;
        if ((slot >> kIdBits) == fp &&
            std::string_view((*vocab_)[static_cast<size_t>(existing)]) == key) {
          return static_cast<int32_t>(existing);
        }
        i = (i + 1U) & mask_;
      }
    }

   private:
    const std::vector<std::string>* vocab_;
    std::vector<uint32_t> slots_;
    size_t mask_{0U};
  };

  // Flat open-addressing (left_id, right_id) -> merge-rank table. The key
  // is two token ids (each < 2^21) and the rank fits 21 bits, so one 64-bit
  // slot holds empty/occupied state, both ids and the rank. Duplicate merge
  // pairs keep the first rank exactly like unordered_map::emplace.
  class FlatMergeRanks {
   public:
    static constexpr uint32_t kNotFound = 0xFFFFFFFFU;
    static constexpr uint64_t kEmptySlot = ~uint64_t{0};
    static constexpr uint64_t kIdMask = (uint64_t{1} << 21U) - 1U;
    static constexpr uint32_t kRankBits = 21U;
    static constexpr uint64_t kRankMask = (uint64_t{1} << kRankBits) - 1U;

    void reserve(size_t expected) {
      size_t cap = 16U;
      const size_t want = expected >= (std::numeric_limits<size_t>::max() / 2U)
                              ? std::numeric_limits<size_t>::max()
                              : (expected * 2U + 1U);
      while (cap < want) cap <<= 1U;
      slots_.assign(cap, kEmptySlot);
      mask_ = cap - 1U;
      count_ = 0;
    }

    void prefetch(uint64_t key) const noexcept {
#if defined(__GNUC__) || defined(__clang__)
      if (mask_ != 0U) __builtin_prefetch(&slots_[static_cast<size_t>(mix(key)) & mask_]);
#else
      (void)key;
#endif
    }

    [[nodiscard]] bool emplace_first(uint64_t key, uint32_t rank) noexcept {
      if (mask_ == 0U || static_cast<uint64_t>(rank) > kRankMask) return false;
      const uint64_t compact = compact_key(key);
      if (compact == ~uint64_t{0}) return false;
      const uint64_t packed = (compact << kRankBits) | static_cast<uint64_t>(rank);
      size_t i = static_cast<size_t>(mix(key)) & mask_;
      for (;;) {
        const uint64_t slot = slots_[i];
        if (slot == kEmptySlot) {
          slots_[i] = packed;
          ++count_;
          return true;
        }
        if ((slot >> kRankBits) == compact) return false;
        i = (i + 1U) & mask_;
      }
    }

    [[nodiscard]] uint32_t find(uint64_t key) const noexcept {
      if (mask_ == 0U) return kNotFound;
      const uint64_t compact = compact_key(key);
      size_t i = static_cast<size_t>(mix(key)) & mask_;
      for (;;) {
        const uint64_t slot = slots_[i];
        if (slot == kEmptySlot) return kNotFound;
        if ((slot >> kRankBits) == compact) {
          return static_cast<uint32_t>(slot & kRankMask);
        }
        i = (i + 1U) & mask_;
      }
    }

    [[nodiscard]] size_t size() const noexcept { return count_; }

   private:
    // Missing high bits of a token id mean the key cannot come from the
    // packed vocab (guarded by load_from_vocab), so mark it unrepresentable.
    [[nodiscard]] static uint64_t compact_key(uint64_t key) noexcept {
      const uint64_t a = key >> 32U;
      const uint64_t b = key & 0xFFFFFFFFULL;
      if (a > kIdMask || b > kIdMask) return ~uint64_t{0};
      return (a << 21U) | b;
    }

    [[nodiscard]] static uint64_t mix(uint64_t x) noexcept {
      x ^= x >> 33U;
      x *= 0xff51afd7ed558ccdULL;
      x ^= x >> 33U;
      x *= 0xc4ceb9fe1a85ec53ULL;
      x ^= x >> 33U;
      return x;
    }

    std::vector<uint64_t> slots_;
    size_t mask_{0U};
    size_t count_{0U};
  };

  void build_merge_tables(const std::vector<std::string>& merges,
                          const ByteUnicodeTable& bytes,
                          bool flat_hash = false) {
    if (flat_hash) {
      FlatVocabIds ids(vocab_);
      for (size_t i = 0; i < vocab_.size(); ++i) {
        if (!is_special(i)) ids.emplace_first(vocab_[i], static_cast<int32_t>(i));
      }
      for (size_t b = 0; b < byte_ids_.size(); ++b) {
        byte_ids_[b] = ids.find(bytes.byte_to_utf8(static_cast<uint8_t>(b)));
      }
      rules_.clear();
      rules_.reserve(merges.size());
      merge_ranks_.reserve(merges.size());
      // Batch the random vocab/merge table probes so their cache misses can
      // overlap via software prefetch. Results are still committed in exact
      // merge order, preserving first-rank semantics.
      struct PendingMerge {
        std::string_view left;
        std::string_view right;
        uint32_t hl{0U};
        uint32_t hr{0U};
        uint32_t hresult{0U};
        int32_t left_id{-1};
        int32_t right_id{-1};
        uint64_t pair_key{0U};
        bool valid{false};
      };
      constexpr size_t kBatch = 64U;
      std::array<PendingMerge, kBatch> batch{};
      std::array<std::string, kBatch> joined_batch{};
      for (size_t base = 0U; base < merges.size(); base += kBatch) {
        const size_t n = std::min(kBatch, merges.size() - base);
        for (size_t k = 0U; k < n; ++k) {
          auto& p = batch[k];
          p = PendingMerge{};
          const std::string_view m = merges[base + k];
          if (m.size() > limits_.max_merge_bytes) continue;
          const size_t sp = m.find(' ');
          if (sp == std::string_view::npos || sp == 0U || sp + 1U >= m.size()) continue;
          p.left = m.substr(0U, sp);
          p.right = m.substr(sp + 1U);
          const uint32_t hl = FlatVocabIds::hash_key(p.left);
          const uint32_t hr = FlatVocabIds::hash_key(p.right);
          p.hl = hl;
          p.hr = hr;
          p.valid = true;
          ids.prefetch_hash(hl);
          ids.prefetch_hash(hr);
        }
        for (size_t k = 0U; k < n; ++k) {
          auto& p = batch[k];
          if (!p.valid) continue;
          p.left_id = ids.find_hashed(p.left, p.hl);
          p.right_id = ids.find_hashed(p.right, p.hr);
          if (p.left_id < 0 || p.right_id < 0) {
            p.valid = false;
            continue;
          }
          auto& joined = joined_batch[k];
          joined.assign(vocab_[static_cast<size_t>(p.left_id)]);
          joined.append(vocab_[static_cast<size_t>(p.right_id)]);
          p.hresult = FlatVocabIds::hash_key(joined);
          p.pair_key = pack_pair(static_cast<uint32_t>(p.left_id),
                                 static_cast<uint32_t>(p.right_id));
          ids.prefetch_hash(p.hresult);
          merge_ranks_.prefetch(p.pair_key);
        }
        for (size_t k = 0U; k < n; ++k) {
          auto& p = batch[k];
          if (!p.valid) continue;
          const int32_t result_id = ids.find_hashed(joined_batch[k], p.hresult);
          if (result_id < 0) continue;
          if (merge_ranks_.emplace_first(p.pair_key, static_cast<uint32_t>(rules_.size()))) {
            rules_.push_back({p.left_id, p.right_id, result_id});
          }
        }
      }
      return;
    }
    // Views live only during construction, before vocab_ is decoded in place.
    std::unordered_map<std::string_view, int32_t> ids;
    ids.reserve(vocab_.size());
    // Only the explicit longest-match splitter may emit a control ID.
    for (size_t i = 0; i < vocab_.size(); ++i) {
      if (!is_special(i)) ids.emplace(vocab_[i], static_cast<int32_t>(i));
    }

    for (size_t b = 0; b < byte_ids_.size(); ++b) {
      const auto it = ids.find(bytes.byte_to_utf8(static_cast<uint8_t>(b)));
      byte_ids_[b] = it == ids.end() ? -1 : it->second;
    }

    rules_.clear();
    rules_.reserve(merges.size());
    merge_ranks_.reserve(merges.size());
    std::string joined;
    for (std::string_view m : merges) {
      if (m.size() > limits_.max_merge_bytes) continue;
      const size_t sp = m.find(' ');
      if (sp == std::string_view::npos || sp == 0U || sp + 1U >= m.size()) continue;
      const auto left = ids.find(m.substr(0U, sp));
      const auto right = ids.find(m.substr(sp + 1U));
      if (left == ids.end() || right == ids.end()) continue;
      joined.assign(left->first);
      joined.append(right->first);
      const auto result = ids.find(joined);
      if (result == ids.end()) continue;
      const uint64_t key = pack_pair(left->second, right->second);
      if (merge_ranks_.emplace_first(key, static_cast<uint32_t>(rules_.size()))) {
        rules_.push_back({left->second, right->second, result->second});
      }
    }
  }

#ifdef GLIMMER_HAVE_PCRE2
  bool llama4_split_ = false;
#endif

  // Direct rank lookup for the initial byte-pair scan (256 KiB table).
  // Initial heap candidates are always adjacent raw byte nodes, so the hash
  // table probe can be replaced by a flat 256x256 index.
  void rebuild_byte_pair_ranks() {
    constexpr size_t kPairCount = 256u * 256u;
    byte_pair_ranks_.assign(kPairCount, FlatMergeRanks::kNotFound);
    if (rules_.empty()) return;
    // Accepted rules are already deduplicated and in exact rank order.
    // Byte spellings are bijective, so each initial byte has its own ID.
    // Walk the compact accepted-rule vector rather than hashing all 65,536
    // possible byte pairs, most of which do not have a merge.
    const int32_t last_byte_id=*std::max_element(byte_ids_.begin(),byte_ids_.end());
    if (last_byte_id<0) return;
    // Do not allocate a large dense reverse table for a sparse/nonstandard
    // token order. Even in that case the old bounded algorithm stays exact.
    if (last_byte_id>=65536) {
      for(size_t a=0;a<256;++a) if(byte_ids_[a]>=0)
        for(size_t b=0;b<256;++b) if(byte_ids_[b]>=0)
          byte_pair_ranks_[(a<<8U)|b]=merge_ranks_.find(pack_pair(byte_ids_[a],byte_ids_[b]));
      return;
    }
    std::vector<int16_t> bytes_by_id(size_t(last_byte_id)+1,int16_t(-1));
    for(size_t byte=0;byte<256;++byte)
      if(byte_ids_[byte]>=0) bytes_by_id[size_t(byte_ids_[byte])]=static_cast<int16_t>(byte);
    for(size_t rank=0;rank<rules_.size();++rank) {
      const auto& r=rules_[rank];
      if(r.left>last_byte_id || r.right>last_byte_id) continue;
      const int16_t a=bytes_by_id[size_t(r.left)], b=bytes_by_id[size_t(r.right)];
      if(a>=0 && b>=0) byte_pair_ranks_[(size_t(a)<<8U)|size_t(b)] = static_cast<uint32_t>(rank);
    }
  }

  bool encode_bpe_segment(std::string_view seg, std::vector<int32_t>& out_ids,
                          EncodeWorkspace& scratch, bool fast_encode) const {
#ifdef GLIMMER_HAVE_PCRE2
    if (llama4_split_) {
      const size_t start = out_ids.size();
      bool ok = true;
      auto emit_piece = [&](std::string_view piece) {
        if (ok) ok = merge_bpe_piece(piece, out_ids, scratch, fast_encode);
      };
      bool split_ok = false;
      if (fast_encode && manual_split_pcre2_compatible()) {
        if (manual_split::is_ascii(seg)) {
          split_ok = manual_split::split_ascii(seg, emit_piece);
        } else {
          split_ok = manual_split::split_unicode(seg, emit_piece);
        }
        if (!split_ok) {
          // Drop any partial pieces before retrying the reference pattern.
          out_ids.erase(out_ids.begin() + static_cast<std::ptrdiff_t>(start), out_ids.end());
          ok = true;
        }
      }
      if (!split_ok) split_ok = split_llama4(seg, emit_piece);
      if (split_ok) return ok;
      // Discard only this segment before retrying the original byte path.
      out_ids.erase(out_ids.begin() + static_cast<std::ptrdiff_t>(start), out_ids.end());
    }
#endif
    return merge_bpe_piece(seg, out_ids, scratch, fast_encode);
  }

  bool merge_bpe_piece(std::string_view seg, std::vector<int32_t>& out_ids,
                       EncodeWorkspace& scratch, bool fast_encode) const {
    if (seg.empty()) return true;
    if (seg.size() == 1) {
      const int32_t id = byte_ids_[static_cast<unsigned char>(seg.front())];
      if (id < 0) return false;
      out_ids.push_back(id);
      return true;
    }
    const bool direct_pairs = byte_pair_ranks_.size() == 256u * 256u;
    const auto append_unmerged = [&]() {
      for (const unsigned char b : seg) {
        const int32_t id = byte_ids_[b];
        if (id < 0) return false;
        out_ids.push_back(id);
      }
      return true;
    };
    const auto scan_initial_pairs = [&](auto&& push) {
      // Roll the previous byte through the direct table; no linked-node
      // construction is required to know the initial candidate set.
      uint32_t prev = static_cast<unsigned char>(seg.front());
      for (size_t i = 1; i < seg.size(); ++i) {
        const uint32_t next = static_cast<unsigned char>(seg[i]);
        const uint32_t rank = byte_pair_ranks_[(prev << 8U) | next];
        if (rank != FlatMergeRanks::kNotFound) push(pack_pair(rank, static_cast<uint32_t>(i-1)));
        prev = next;
      }
    };
    // Exactly two bytes can merge at most once. Use the direct rank even
    // on the default (non-stack) encoder and validate both byte IDs first.
    if (direct_pairs && seg.size() == 2) {
      const uint32_t a = static_cast<unsigned char>(seg[0]);
      const uint32_t b = static_cast<unsigned char>(seg[1]);
      if (byte_ids_[a] < 0 || byte_ids_[b] < 0) return false;
      const uint32_t rank = byte_pair_ranks_[(a << 8U) | b];
      if (rank != FlatMergeRanks::kNotFound) out_ids.push_back(rules_[rank].result);
      else {
        out_ids.push_back(byte_ids_[a]);
        out_ids.push_back(byte_ids_[b]);
      }
      return true;
    }
    constexpr size_t kShortNodes = 64;
    if (fast_encode && seg.size() <= kShortNodes) {
      // Stack-resident fast path for the short pieces produced by llama4
      // splitting: no vector writes/capacity checks and no heap allocation.
      const int32_t n = static_cast<int32_t>(seg.size());
      uint64_t heap[2*kShortNodes - 2];
      size_t heap_n=0U;
      if(direct_pairs) {
        scan_initial_pairs([&](uint64_t key){heap[heap_n++]=key;});
        if(!heap_n)return append_unmerged();
        std::make_heap(heap,heap+heap_n,std::greater<uint64_t>{});
      }
      BpeSymbolNode local_nodes[kShortNodes];
      for (int32_t i = 0; i < n; ++i) {
        const int32_t id = byte_ids_[static_cast<unsigned char>(seg[static_cast<size_t>(i)])];
        if (id < 0) return false;
        local_nodes[i] = {id, i - 1, i + 1};
      }
      local_nodes[n - 1].next = -1;
      // Initially <= n-1 candidates. A successful pop can insert at most
      // two neighbors, for net +1, and there are at most n-1 successful
      // merges. Stale candidates may linger; max live candidates <= 2n-2.
      // A 64-item heap is NOT sufficient for a 64-byte piece.
      const auto push_heap_key = [&](uint64_t key) {
        size_t i = heap_n++;
        while (i > 0U) {
          const size_t parent = (i - 1U) >> 1U;
          if (heap[parent] <= key) break;
          heap[i] = heap[parent];
          i = parent;
        }
        heap[i] = key;
      };
      const auto add_pair = [&](int32_t i) {
        if (i < 0 || local_nodes[i].next < 0) return;
        const uint64_t key = pack_pair(static_cast<uint32_t>(local_nodes[i].id),
                                       static_cast<uint32_t>(local_nodes[local_nodes[i].next].id));
        const uint32_t rank = merge_ranks_.find(key);
        if (rank != FlatMergeRanks::kNotFound) {
          push_heap_key(pack_pair(rank, static_cast<uint32_t>(i)));
        }
      };
      if (!direct_pairs)
        for (int32_t i = 0; i < n - 1; ++i) add_pair(i);
      while (heap_n > 0U) {
        const uint64_t item = heap[0];
        const uint64_t last = heap[--heap_n];
        if (heap_n > 0U) {
          size_t i = 0U;
          for (;;) {
            const size_t left = (i << 1U) + 1U;
            if (left >= heap_n) break;
            const size_t right = left + 1U;
            size_t child = left;
            if (right < heap_n && heap[right] < heap[left]) child = right;
            if (last <= heap[child]) break;
            heap[i] = heap[child];
            i = child;
          }
          heap[i] = last;
        }
        const auto& rule = rules_[item >> 32U];
        const auto i = static_cast<int32_t>(item);
        auto& left = local_nodes[i];
        if (left.id != rule.left || left.next < 0) continue;
        auto& right = local_nodes[left.next];
        if (right.id != rule.right) continue;
        left.id = rule.result;
        left.next = right.next;
        right.id = -1;
        if (left.next >= 0) local_nodes[left.next].prev = i;
        add_pair(left.prev);
        add_pair(i);
      }
      for (int32_t i = 0; i >= 0; i = local_nodes[i].next) out_ids.push_back(local_nodes[i].id);
      return true;
    }
    auto& heap = scratch.heap;
    heap.clear();
    if (direct_pairs) {
      scan_initial_pairs([&](uint64_t key) { heap.push_back(key); });
      // No adjacent merge exists, so no future merge is possible. Avoid
      // the entire 12-byte-per-symbol linked-node allocation and writes.
      if (heap.empty()) return append_unmerged();
    }
    auto& nodes = scratch.nodes;
    nodes.clear();
    nodes.reserve(seg.size());
    for (unsigned char b : seg) {
      const int32_t id = byte_ids_[b];
      if (id < 0) return false;
      const auto i = static_cast<int32_t>(nodes.size());
      nodes.push_back({id, i - 1, i + 1});
    }
    nodes.back().next = -1;

    // Packed (rank, left index) orders equal ranks left-to-right. Heapify
    // the initial candidates in one pass, then update only adjacent pairs.
    const auto add_pair = [&](int32_t i) {
      if (i < 0 || nodes[i].next < 0) return;
      const auto key = pack_pair(nodes[i].id, nodes[nodes[i].next].id);
      const uint32_t rank = merge_ranks_.find(key);
      if (rank != FlatMergeRanks::kNotFound) heap.push_back(pack_pair(rank, i));
    };
    if (!direct_pairs) {
      for (int32_t i = 0; i < static_cast<int32_t>(nodes.size()) - 1; ++i) add_pair(i);
    }
    constexpr std::greater<uint64_t> earlier{};
    std::make_heap(heap.begin(), heap.end(), earlier);
    const auto enqueue = [&](int32_t i) {
      const size_t before = heap.size();
      add_pair(i);
      if (heap.size() > before) std::push_heap(heap.begin(), heap.end(), earlier);
    };
    while (!heap.empty()) {
      std::pop_heap(heap.begin(), heap.end(), earlier);
      const uint64_t item = heap.back();
      heap.pop_back();
      const auto& rule = rules_[item >> 32U];
      const auto i = static_cast<int32_t>(item);
      auto& left = nodes[i];
      // Each merge strictly increases the spelling length. A node cannot
      // regain its old ID, so testing the two operands rejects stale pairs.
      if (left.id != rule.left || left.next < 0) continue;
      auto& right = nodes[left.next];
      if (right.id != rule.right) continue;
      left.id = rule.result;
      left.next = right.next;
      right.id = -1;
      if (left.next >= 0) nodes[left.next].prev = i;
      enqueue(left.prev);
      enqueue(i);
    }

    for (int32_t i = 0; i >= 0; i = nodes[i].next) out_ids.push_back(nodes[i].id);
    return true;
  }

  bool loaded_ = false;
  int32_t bos_id_ = GlimmerConfig::kBosTokenId;
  int32_t eos_id_ = GlimmerConfig::kEosTokenId;
  TokenizerLimits limits_{};
  std::array<int32_t, 256> byte_ids_{};
  std::vector<std::string> vocab_;
  std::vector<int32_t> token_types_;
  std::vector<MergeRule> rules_;
  FlatMergeRanks merge_ranks_;
  std::vector<uint32_t> byte_pair_ranks_;
  std::array<std::vector<int32_t>, 256> special_buckets_{};
  uint16_t special_start_count_ = 0; // 0..256
  uint8_t only_special_start_ = 0;
};

// Starts GlimmerBpeTokenizer::load_from_gguf_file on a worker thread. The
// loaded tokenizer is published only by join(); errors are returned from
// join() instead of escaping the worker.
class AsyncGgufTokenizerLoader {
 public:
  AsyncGgufTokenizerLoader() = default;
  ~AsyncGgufTokenizerLoader() { if (worker_.joinable()) worker_.join(); }

  AsyncGgufTokenizerLoader(const AsyncGgufTokenizerLoader&) = delete;
  AsyncGgufTokenizerLoader& operator=(const AsyncGgufTokenizerLoader&) = delete;

  [[nodiscard]] bool start(const std::string& path, const TokenizerLimits& limits) {
    return start_impl(limits,[path](GlimmerBpeTokenizer& tok,const TokenizerLimits& lim,std::string& err) {
      return tok.load_from_gguf_file(path,lim,&err);
    });
  }
  // The caller owns bytes and must keep the mapping live until join (also
  // on early-exit teardown). Capturing a span does not copy model weights.
  [[nodiscard]] bool start_bytes(std::span<const uint8_t> bytes,const TokenizerLimits& limits) {
    return start_impl(limits,[bytes](GlimmerBpeTokenizer& tok,const TokenizerLimits& lim,std::string& err) {
      return tok.load_from_gguf_bytes(bytes,lim,&err);
    });
  }
  [[nodiscard]] bool join(GlimmerBpeTokenizer& out, std::string* err = nullptr) {
    if (worker_.joinable()) worker_.join();
    if (err && !loaded_) *err = err_;
    if (loaded_) out = std::move(tok_);
    return loaded_;
  }

  [[nodiscard]] bool joinable() const noexcept { return worker_.joinable(); }

 private:
  template<class Load>
  [[nodiscard]] bool start_impl(const TokenizerLimits& limits,Load load) {
    if(worker_.joinable())worker_.join();
    tok_=GlimmerBpeTokenizer{};
    err_.clear();loaded_=false;
    try {
      worker_=std::jthread([this,limits,load=std::move(load)] {
        try {loaded_=load(tok_,limits,err_);}
        catch (...) {loaded_=false;err_="tokenizer load exception";}
      });
    } catch (...) {err_="tokenizer thread start failed";return false;}
    return true;
  }
  GlimmerBpeTokenizer tok_;
  std::string err_;
  bool loaded_{false};
  std::jthread worker_;
};

}  // namespace strata::glimmer::tokenizer
