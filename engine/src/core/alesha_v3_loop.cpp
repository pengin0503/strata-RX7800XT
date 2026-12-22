#include "strata/core/alesha_v3_loop.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include "strata/quant/fp16.hpp"
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string_view>
#include <variant>

namespace strata::loop::alesha_v3 {

namespace {

struct JsonValue;
using JsonObject = std::map<std::string, JsonValue>;
using JsonArray  = std::vector<JsonValue>;

struct JsonValue {
    std::variant<std::nullptr_t, bool, double, std::string, JsonArray, JsonObject> v = nullptr;

    bool is_object() const noexcept { return std::holds_alternative<JsonObject>(v); }
    bool is_array()  const noexcept { return std::holds_alternative<JsonArray>(v); }
    bool is_string() const noexcept { return std::holds_alternative<std::string>(v); }
    bool is_number() const noexcept { return std::holds_alternative<double>(v); }
    bool is_bool()   const noexcept { return std::holds_alternative<bool>(v); }

    const JsonObject& as_object() const { return std::get<JsonObject>(v); }
    const JsonArray&  as_array()  const { return std::get<JsonArray>(v); }
    const std::string& as_string() const { return std::get<std::string>(v); }
    double as_number() const { return std::get<double>(v); }
    bool as_bool() const { return std::get<bool>(v); }
};

class JsonParser {
public:
    explicit JsonParser(std::string s) : s_(std::move(s)) {}

    bool parse(JsonValue& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, err)) return false;
        skip_ws();
        if (pos_ != s_.size()) {
            err = "trailing characters after JSON root";
            return false;
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 64;
    std::string s_;
    size_t pos_ = 0;
    int depth_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    bool parse_value(JsonValue& out, std::string& err) {
        skip_ws();
        if (pos_ >= s_.size()) { err = "unexpected end of JSON"; return false; }
        const char c = s_[pos_];
        if (c == '{' || c == '[') {
            if (depth_ >= kMaxDepth) { err = "JSON nesting depth exceeded"; return false; }
            ++depth_;
            const bool ok = (c == '{') ? parse_object(out, err) : parse_array(out, err);
            --depth_;
            return ok;
        }
        if (c == '"') {
            std::string str;
            if (!parse_string(str, err)) return false;
            out.v = std::move(str);
            return true;
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) { pos_ += 4; out.v = true; return true; }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) { pos_ += 5; out.v = false; return true; }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) { pos_ += 4; out.v = nullptr; return true; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number(out, err);
        err = std::string("unexpected JSON character '") + c + "'";
        return false;
    }

    bool parse_object(JsonValue& out, std::string& err) {
        ++pos_;
        JsonObject obj;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; out.v = std::move(obj); return true; }
        while (true) {
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != '"') { err = "expected string key in JSON object"; return false; }
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') { err = "expected ':' after JSON object key"; return false; }
            ++pos_;
            JsonValue val;
            if (!parse_value(val, err)) return false;
            obj[std::move(key)] = std::move(val);
            skip_ws();
            if (pos_ >= s_.size()) { err = "unterminated JSON object"; return false; }
            if (s_[pos_] == '}') { ++pos_; out.v = std::move(obj); return true; }
            if (s_[pos_] != ',') { err = "expected ',' or '}' in JSON object"; return false; }
            ++pos_;
        }
    }

    bool parse_array(JsonValue& out, std::string& err) {
        ++pos_;
        JsonArray arr;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; out.v = std::move(arr); return true; }
        while (true) {
            JsonValue val;
            if (!parse_value(val, err)) return false;
            arr.push_back(std::move(val));
            skip_ws();
            if (pos_ >= s_.size()) { err = "unterminated JSON array"; return false; }
            if (s_[pos_] == ']') { ++pos_; out.v = std::move(arr); return true; }
            if (s_[pos_] != ',') { err = "expected ',' or ']' in JSON array"; return false; }
            ++pos_;
        }
    }

    bool parse_string(std::string& out, std::string& err) {
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) { err = "unterminated escape sequence"; return false; }
                const char e = s_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) { err = "truncated \\uXXXX"; return false; }
                        unsigned cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
                            else { err = "invalid hex digit in \\uXXXX"; return false; }
                        }
                        out.push_back(cp < 0x80 ? static_cast<char>(cp) : '?');
                        break;
                    }
                    default: err = std::string("unknown escape \\") + e; return false;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated JSON string";
        return false;
    }

    bool parse_number(JsonValue& out, std::string& err) {
        const char* start = s_.c_str() + pos_;
        char* end = nullptr;
        const double val = std::strtod(start, &end);
        if (end == start || !std::isfinite(val)) { err = "invalid JSON number"; return false; }
        pos_ = static_cast<size_t>(end - s_.c_str());
        out.v = val;
        return true;
    }
};

struct TensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0;
    uint64_t end   = 0;
};

// Wave s11p68: delegate to canonical strata::quant::bf16_to_fp32 (strata/quant/fp16.hpp).
float bf16_to_f32(uint16_t b) noexcept {
    return ::strata::quant::bf16_to_fp32(b);
}

bool decode_tensor_f32(const uint8_t* data_base, size_t data_size, const TensorMeta& meta,
                       const std::string& name, const std::vector<int64_t>& expected_shape,
                       std::vector<float>& out, std::string& err) {
    if (meta.shape != expected_shape) {
        std::ostringstream oss;
        oss << "alesha-v3 tensor '" << name << "' shape mismatch: got [";
        for (size_t i = 0; i < meta.shape.size(); ++i) { if (i) oss << ","; oss << meta.shape[i]; }
        oss << "], expected [";
        for (size_t i = 0; i < expected_shape.size(); ++i) { if (i) oss << ","; oss << expected_shape[i]; }
        oss << "]";
        err = oss.str();
        return false;
    }
    size_t numel = 1;
    for (int64_t d : expected_shape) {
        if (d <= 0) { err = "invalid non-positive shape dimension for " + name; return false; }
        const size_t ud = static_cast<size_t>(d);
        if (numel > (std::numeric_limits<size_t>::max)() / ud) {
            err = "alesha-v3 tensor '" + name + "' element count overflow";
            return false;
        }
        numel *= ud;
    }
    size_t elem_bytes = 0;
    if (meta.dtype == "F32") elem_bytes = 4;
    else if (meta.dtype == "BF16") elem_bytes = 2;
    else { err = "alesha-v3 tensor '" + name + "' unsupported dtype: " + meta.dtype; return false; }
    if (numel > (std::numeric_limits<size_t>::max)() / elem_bytes) {
        err = "alesha-v3 tensor '" + name + "' byte size overflow";
        return false;
    }

    if (meta.end < meta.begin || meta.end > data_size) {
        err = "alesha-v3 tensor '" + name + "' data_offsets out of file bounds";
        return false;
    }
    const size_t byte_len = static_cast<size_t>(meta.end - meta.begin);
    if (byte_len != numel * elem_bytes) {
        err = "alesha-v3 tensor '" + name + "' byte length mismatch";
        return false;
    }
    if (byte_len > 0 && data_base == nullptr) {
        err = "alesha-v3 tensor '" + name + "' null data buffer";
        return false;
    }
    out.resize(numel);
    const uint8_t* src = data_base + meta.begin;
    if (meta.dtype == "F32") {
        std::memcpy(out.data(), src, byte_len);
    } else {
        for (size_t i = 0; i < numel; ++i) {
            uint16_t raw = 0;
            std::memcpy(&raw, src + i * 2, 2);
            out[i] = bf16_to_f32(raw);
        }
    }
    for (size_t i = 0; i < numel; ++i) {
        if (!std::isfinite(out[i])) {
            err = "alesha-v3 tensor '" + name + "' contains non-finite value";
            return false;
        }
    }
    return true;
}

bool verify_tensor_all_zero(const uint8_t* data_base, size_t data_size, const TensorMeta& meta,
                            const std::string& name, std::string& err) {
    if (meta.end < meta.begin || meta.end > data_size) {
        err = "alesha-v3 lora_b tensor '" + name + "' data_offsets out of bounds";
        return false;
    }
    const size_t byte_len = static_cast<size_t>(meta.end - meta.begin);
    if (byte_len > 0 && data_base == nullptr) {
        err = "alesha-v3 lora_b tensor '" + name + "' null data buffer";
        return false;
    }
    const uint8_t* src = data_base + meta.begin;
    if (meta.dtype == "F32") {
        if (byte_len % 4 != 0) {
            err = "alesha-v3 lora_b tensor '" + name + "' F32 byte length not a multiple of 4";
            return false;
        }
        for (size_t i = 0; i < byte_len / 4; ++i) {
            float v = 0.0f;
            std::memcpy(&v, src + i * 4, 4);
            if (!(v == 0.0f)) {
                err = "alesha-v3 zero-LoRA check failed: '" + name + "' has non-zero or NaN element";
                return false;
            }
        }
        return true;
    }
    if (meta.dtype == "BF16") {
        if (byte_len % 2 != 0) {
            err = "alesha-v3 lora_b tensor '" + name + "' BF16 byte length not a multiple of 2";
            return false;
        }
        for (size_t i = 0; i < byte_len / 2; ++i) {
            uint16_t raw = 0;
            std::memcpy(&raw, src + i * 2, 2);
            const float v = bf16_to_f32(raw);
            if (!(v == 0.0f)) {
                err = "alesha-v3 zero-LoRA check failed: '" + name + "' has non-zero or NaN BF16 element";
                return false;
            }
        }
        return true;
    }
    err = "alesha-v3 lora_b tensor '" + name + "' unsupported dtype: " + meta.dtype;
    return false;
}

bool parse_sidecar_json(const std::string& path, AdapterSidecarConfig& cfg, std::string& err) {
    constexpr size_t kMaxSidecarBytes = 16ULL << 20;
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) { err = "failed to open alesha-v3 sidecar JSON: " + path; return false; }
    const std::streamsize sz = ifs.tellg();
    if (sz < 0 || static_cast<size_t>(sz) > kMaxSidecarBytes) {
        err = "alesha-v3 sidecar JSON exceeds size limit: " + path;
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::string raw(static_cast<size_t>(sz), '\0');
    if (sz > 0 && !ifs.read(raw.data(), sz)) {
        err = "failed to read alesha-v3 sidecar JSON: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << raw;
    JsonValue root;
    JsonParser parser(ss.str());
    if (!parser.parse(root, err) || !root.is_object()) {
        err = "failed to parse alesha-v3 sidecar JSON '" + path + "': " + err;
        return false;
    }
    const auto& obj = root.as_object();
    if (auto it = obj.find("s_hat_mode"); it != obj.end() && it->second.is_string()) {
        const std::string& m = it->second.as_string();
        if (m == "rms_match") cfg.s_hat_mode = SHatMode::RmsMatch;
        else if (m == "mul_ref_rms") cfg.s_hat_mode = SHatMode::MulRefRms;
        else { err = "unsupported alesha-v3 s_hat_mode: " + m; return false; }
    }
    if (auto it = obj.find("delta_rms_match"); it != obj.end() && it->second.is_bool()) {
        cfg.delta_rms_match = it->second.as_bool();
    }
    if (auto it = obj.find("max_trained_passes"); it != obj.end() && it->second.is_number()) {
        const double raw_passes = it->second.as_number();
        if (!std::isfinite(raw_passes) || raw_passes < 1.0 || raw_passes > 1024.0) {
            err = "alesha-v3 max_trained_passes out of supported range [1, 1024]";
            return false;
        }
        cfg.max_trained_passes = static_cast<int>(raw_passes);
    }
    if (auto it = obj.find("mixer_source"); it != obj.end() && it->second.is_string()) {
        cfg.mixer_source = it->second.as_string();
        if (cfg.mixer_source != "core_exit") {
            err = "unsupported alesha-v3 mixer_source: " + cfg.mixer_source + " (only core_exit supported)";
            return false;
        }
    }
    if (auto it = obj.find("loop_cd_omega"); it != obj.end() && it->second.is_number()) {
        cfg.loop_cd_omega = it->second.as_number();
        if (std::fabs(cfg.loop_cd_omega) > 0.0) {
            err = "unsupported alesha-v3 loop_cd_omega != 0 (contrastive decoding not supported)";
            return false;
        }
    }
    return true;
}

inline void prefetch_l1(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void) p;
#endif
}

inline double dot_f32_acc64(const float* a, const float* b, int n, bool prefetch_b = false) noexcept {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        if (prefetch_b && (i & 15) == 0 && i + 64 < n) prefetch_l1(b + i + 64);
        s0 += static_cast<double>(a[i])     * static_cast<double>(b[i]);
        s1 += static_cast<double>(a[i + 1]) * static_cast<double>(b[i + 1]);
        s2 += static_cast<double>(a[i + 2]) * static_cast<double>(b[i + 2]);
        s3 += static_cast<double>(a[i + 3]) * static_cast<double>(b[i + 3]);
    }
    for (; i < n; ++i) s0 += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return (s0 + s1) + (s2 + s3);
}

float stream_rms_f32(const float* x_stream, float eps) noexcept {
    if (!std::isfinite(eps) || eps <= 0.0f) eps = kRmsEps;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int d = 0;
    for (; d + 3 < kHiddenDim; d += 4) {
        const double v0 = static_cast<double>(x_stream[d]);
        const double v1 = static_cast<double>(x_stream[d + 1]);
        const double v2 = static_cast<double>(x_stream[d + 2]);
        const double v3 = static_cast<double>(x_stream[d + 3]);
        s0 += v0 * v0;
        s1 += v1 * v1;
        s2 += v2 * v2;
        s3 += v3 * v3;
    }
    double sum_sq = (s0 + s1) + (s2 + s3);
    for (; d < kHiddenDim; ++d) {
        const double v = static_cast<double>(x_stream[d]);
        sum_sq += v * v;
    }
    return static_cast<float>(std::sqrt(sum_sq / static_cast<double>(kHiddenDim) + static_cast<double>(eps)));
}

void grouped_rms_norm_f32_with_rms(const float* x, const float* weight, float* out, float eps, float* out_rms) noexcept {
    if (x == nullptr || weight == nullptr || out == nullptr) return;
    for (int h = 0; h < kNumStreams; ++h) {
        const float* xh = x + h * kHiddenDim;
        const float* wh = weight + h * kHiddenDim;
        float* oh       = out + h * kHiddenDim;
        const float rms = stream_rms_f32(xh, eps);
        if (out_rms != nullptr) out_rms[h] = rms;
        const float inv_rms = 1.0f / rms;
        for (int d = 0; d < kHiddenDim; ++d) oh[d] = (xh[d] * inv_rms) * wh[d];
    }
}

bool parse_strict_int(const char* raw, int& out) noexcept {
    if (raw == nullptr) return false;
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
    if (*raw == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const long val = std::strtol(raw, &end, 10);
    if (end == raw || errno == ERANGE || val < INT_MIN || val > INT_MAX) return false;
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (*end != '\0') return false;
    out = static_cast<int>(val);
    return true;
}

bool parse_strict_bool(const char* raw, bool& out) noexcept {
    if (raw == nullptr) return false;
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
    if (*raw == '\0') return false;
    std::string_view sv(raw);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    if (sv.empty()) return false;
    if (sv == "1" || sv == "true" || sv == "TRUE" || sv == "yes" || sv == "YES" || sv == "on" || sv == "ON") {
        out = true;
        return true;
    }
    if (sv == "0" || sv == "false" || sv == "FALSE" || sv == "no" || sv == "NO" || sv == "off" || sv == "OFF") {
        out = false;
        return true;
    }
    int iv = 0;
    if (parse_strict_int(raw, iv)) {
        out = (iv != 0);
        return true;
    }
    return false;
}

}  // namespace

RuntimeSwitches RuntimeSwitches::from_env() {
    RuntimeSwitches sw;
    if (const char* v = std::getenv("STRATA_ALESHA_V3_LOOP")) {
        bool en = false;
        if (parse_strict_bool(v, en)) sw.enabled = en;
    }
    if (const char* v = std::getenv("STRATA_ALESHA_V3_PASSES")) {
        int passes = sw.loop_passes;
        if (parse_strict_int(v, passes)) sw.loop_passes = passes;
    }
    if (const char* v = std::getenv("STRATA_ALESHA_V3_ADAPTER")) sw.adapter_path = v;
    if (const char* v = std::getenv("STRATA_ALESHA_V3_CONFIG")) sw.config_path = v;
    if (const char* v = std::getenv("STRATA_ALESHA_V3_DELTA_RMS_MATCH")) {
        bool drm = false;
        if (parse_strict_bool(v, drm)) sw.delta_rms_override = drm ? 1 : 0;
    }
    if (const char* v = std::getenv("STRATA_ALESHA_V3_S_HAT_MODE")) {
        if (std::strcmp(v, "rms_match") == 0) sw.s_hat_mode_override = 0;
        else if (std::strcmp(v, "mul_ref_rms") == 0) sw.s_hat_mode_override = 1;
    }
    return sw;
}

PassSlot compute_pass_slot(int pass_idx, int total_passes, int max_trained_slot) noexcept {
    const int cap = (std::min)(kMaxExtraPasses - 1, (std::max)(0, max_trained_slot));
    const int64_t p_raw = static_cast<int64_t>(pass_idx) - 1;
    const int64_t r_raw = static_cast<int64_t>(total_passes) - 1 - static_cast<int64_t>(pass_idx);
    const int p_eff = static_cast<int>(std::clamp<int64_t>(p_raw, 0, cap));
    const int r_eff = static_cast<int>(std::clamp<int64_t>(r_raw, 0, cap));
    return PassSlot{p_eff, r_eff};
}

int state_slot_for(int global_layer, int pass_idx) noexcept {
    if (global_layer < 0 || global_layer >= kNumLayers) return -1;
    if (pass_idx <= 0 || global_layer < kCoreStartLayer || global_layer >= kCoreEndLayer) return global_layer;
    if (pass_idx > kMaxExtraPasses) return -1;
    return kNumLayers + (pass_idx - 1) * kCoreNumLayers + (global_layer - kCoreStartLayer);
}

int mixer_index_for_layer(int global_layer) noexcept {
    static_assert(kNumMixers == 4 &&
                  kMixerGlobalLayers[0] == 15 && kMixerGlobalLayers[1] == 19 &&
                  kMixerGlobalLayers[2] == 23 && kMixerGlobalLayers[3] == 27,
                  "kMixerGlobalLayers layout changed");
    if (global_layer < 15 || global_layer > 27) return -1;
    const int diff = global_layer - 15;
    return ((diff & 3) == 0) ? (diff >> 2) : -1;
}

void grouped_rms_norm_f32(const float* x, const float* weight, float* out, float eps) noexcept {
    grouped_rms_norm_f32_with_rms(x, weight, out, eps, nullptr);
}

bool AleshaV3Adapter::load(const std::string& safetensors_path,
                           const std::string& sidecar_json_path,
                           std::string& err,
                           LoadReport* report) {
    AdapterSidecarConfig new_cfg{};
    WorkspaceEntryWeights new_entry{};
    std::array<CrossPassMixerWeights, kNumMixers> new_mixers{};

    std::string json_path = sidecar_json_path;
    if (json_path.empty() && safetensors_path.ends_with(".safetensors")) {
        const std::string candidate =
            safetensors_path.substr(0, safetensors_path.size() - std::strlen(".safetensors")) + ".json";
        std::ifstream test_f(candidate);
        if (test_f.good()) json_path = candidate;
    }
    if (!json_path.empty() && !parse_sidecar_json(json_path, new_cfg, err)) return false;

    std::ifstream ifs(safetensors_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) { err = "failed to open alesha-v3 safetensors file: " + safetensors_path; return false; }
    const std::streamsize file_size_ss = ifs.tellg();
    if (file_size_ss < 10) { err = "alesha-v3 safetensors file too small: " + safetensors_path; return false; }
    const size_t file_size = static_cast<size_t>(file_size_ss);
    ifs.seekg(0, std::ios::beg);

    uint64_t header_len = 0;
    ifs.read(reinterpret_cast<char*>(&header_len), 8);
    if (!ifs || header_len == 0 || header_len > file_size - 8 || header_len > (64ULL << 20)) {
        err = "invalid safetensors header length in " + safetensors_path;
        return false;
    }

    std::string header_str(static_cast<size_t>(header_len), '\0');
    ifs.read(header_str.data(), static_cast<std::streamsize>(header_len));
    if (!ifs) { err = "failed to read safetensors header JSON"; return false; }

    const size_t data_size = file_size - 8 - static_cast<size_t>(header_len);
    constexpr size_t kMaxAdapterPayloadBytes = 2ULL << 30;
    if (data_size > kMaxAdapterPayloadBytes) {
        err = "alesha-v3 safetensors payload exceeds 2 GiB safety limit";
        return false;
    }
    std::vector<uint8_t> data_buf;
    try {
        data_buf.resize(data_size);
    } catch (const std::bad_alloc&) {
        err = "alesha-v3 safetensors payload allocation failed";
        return false;
    }
    if (data_size > 0) {
        ifs.read(reinterpret_cast<char*>(data_buf.data()), static_cast<std::streamsize>(data_size));
        if (!ifs) { err = "failed to read safetensors tensor payload"; return false; }
    }

    JsonValue root;
    JsonParser parser(std::move(header_str));
    if (!parser.parse(root, err) || !root.is_object()) {
        err = "invalid safetensors header JSON: " + err;
        return false;
    }

    std::map<std::string, TensorMeta> index;
    std::string header_format;
    for (const auto& [k, val] : root.as_object()) {
        if (k == "__metadata__") {
            if (val.is_object()) {
                const auto& m = val.as_object();
                if (auto it = m.find("format"); it != m.end() && it->second.is_string()) {
                    header_format = it->second.as_string();
                }
            }
            continue;
        }
        if (!val.is_object()) continue;
        const auto& tobj = val.as_object();
        auto it_dt = tobj.find("dtype");
        auto it_sh = tobj.find("shape");
        auto it_of = tobj.find("data_offsets");
        if (it_dt == tobj.end() || it_sh == tobj.end() || it_of == tobj.end() ||
            !it_dt->second.is_string() || !it_sh->second.is_array() || !it_of->second.is_array() ||
            it_of->second.as_array().size() != 2) {
            err = "malformed safetensors entry for '" + k + "'";
            return false;
        }
        TensorMeta tm;
        tm.dtype = it_dt->second.as_string();
        for (const auto& d : it_sh->second.as_array()) {
            if (!d.is_number()) { err = "non-numeric shape dim for '" + k + "'"; return false; }
            const double dv = d.as_number();
            if (!std::isfinite(dv) || dv < 0.0 || dv > 9.0e15) {
                err = "invalid shape dim for '" + k + "'";
                return false;
            }
            tm.shape.push_back(static_cast<int64_t>(dv));
        }
        const auto& offs = it_of->second.as_array();
        if (!offs[0].is_number() || !offs[1].is_number()) {
            err = "non-numeric data_offsets for '" + k + "'";
            return false;
        }
        const double ob = offs[0].as_number(), oe = offs[1].as_number();
        if (!std::isfinite(ob) || !std::isfinite(oe) || ob < 0.0 || oe < 0.0 || ob > 9.0e15 || oe > 9.0e15) {
            err = "invalid data_offsets range for '" + k + "'";
            return false;
        }
        tm.begin = static_cast<uint64_t>(ob);
        tm.end   = static_cast<uint64_t>(oe);
        index[k] = std::move(tm);
    }

    auto load_req = [&](const std::string& name, const std::vector<int64_t>& shape, std::vector<float>& dst) -> bool {
        auto it = index.find(name);
        if (it == index.end()) { err = "missing required alesha-v3 tensor: " + name; return false; }
        return decode_tensor_f32(data_buf.data(), data_size, it->second, name, shape, dst, err);
    };

    if (!load_req("workspace_entry.entry_a",       {kRank, kEntryInDim},         new_entry.entry_a)) return false;
    if (!load_req("workspace_entry.entry_b",       {kStateDim, kRank},           new_entry.entry_b)) return false;
    if (!load_req("workspace_entry.g_mix_base",    {kStateDim},                  new_entry.g_mix_base)) return false;
    if (!load_req("workspace_entry.g_mix_pass",    {kMaxExtraPasses, kStateDim}, new_entry.g_mix_pass)) return false;
    if (!load_req("workspace_entry.g_mix_rem",     {kMaxExtraPasses, kStateDim}, new_entry.g_mix_rem)) return false;
    if (!load_req("workspace_entry.g_state_base",  {kStateDim},                  new_entry.g_state_base)) return false;
    if (!load_req("workspace_entry.g_state_pass",  {kMaxExtraPasses, kStateDim}, new_entry.g_state_pass)) return false;
    if (!load_req("workspace_entry.g_state_rem",   {kMaxExtraPasses, kStateDim}, new_entry.g_state_rem)) return false;
    if (!load_req("workspace_entry.norm_a.weight", {kStateDim},                  new_entry.norm_a_weight)) return false;
    if (!load_req("workspace_entry.norm_s.weight", {kStateDim},                  new_entry.norm_s_weight)) return false;

    for (int m = 0; m < kNumMixers; ++m) {
        auto& mw = new_mixers[m];
        mw.local_step   = kMixerLocalSteps[m];
        mw.global_layer = kMixerGlobalLayers[m];
        const std::string pfx = "core_steps." + std::to_string(mw.local_step) + ".mixer.";
        if (!load_req(pfx + "delta_kappa", {kStateDim},                  mw.delta_kappa)) return false;
        if (!load_req(pfx + "dkappa_pass", {kMaxExtraPasses, kStateDim}, mw.dkappa_pass)) return false;
        if (!load_req(pfx + "dkappa_rem",  {kMaxExtraPasses, kStateDim}, mw.dkappa_rem)) return false;
        if (!load_req(pfx + "gamma",       {kStateDim},                  mw.gamma)) return false;
        if (!load_req(pfx + "gamma_pass",  {kMaxExtraPasses, kStateDim}, mw.gamma_pass)) return false;
        if (!load_req(pfx + "gamma_rem",   {kMaxExtraPasses, kStateDim}, mw.gamma_rem)) return false;
        if (!load_req(pfx + "mix_a",       {kRank, kStateDim},           mw.mix_a)) return false;
        if (!load_req(pfx + "mix_b",       {kStateDim, kRank},           mw.mix_b)) return false;
        if (!load_req(pfx + "norm.weight", {kStateDim},                  mw.norm_weight)) return false;
    }

    size_t zero_lora_b = 0;
    for (const auto& [name, tm] : index) {
        if (name.ends_with(".lora_b")) {
            if (!verify_tensor_all_zero(data_buf.data(), data_size, tm, name, err)) return false;
            ++zero_lora_b;
        }
    }

    if (!header_format.empty()) new_cfg.format = header_format;
    cfg_ = std::move(new_cfg);
    entry_ = std::move(new_entry);
    mixers_ = std::move(new_mixers);
    loaded_ = true;
    if (report != nullptr) {
        report->total_tensors_in_file = index.size();
        report->active_tensors_loaded = 10 + kNumMixers * 9;
        report->zero_lora_b_verified  = zero_lora_b;
        report->header_format         = header_format;
    }
    return true;
}

void AleshaV3Adapter::apply_workspace_entry(const float* s_prev, const float* a,
                                            int pass_idx, int total_passes, float* out) const {
    if (!loaded_ || s_prev == nullptr || a == nullptr || out == nullptr) return;
    const PassSlot slot = compute_pass_slot(pass_idx, total_passes, cfg_.max_trained_slot());
    alignas(64) std::array<float, kStateDim> n_s;
    alignas(64) std::array<float, kStateDim> n_a;
    std::array<float, kNumStreams> rms_a_arr{};
    grouped_rms_norm_f32(s_prev, entry_.norm_s_weight.data(), n_s.data(), kRmsEps);
    grouped_rms_norm_f32_with_rms(a, entry_.norm_a_weight.data(), n_a.data(), kRmsEps, rms_a_arr.data());

    alignas(64) std::array<float, kRank> h_mid;
    for (int r = 0; r < kRank; ++r) {
        const float* row = entry_.entry_a.data() + static_cast<size_t>(r) * kEntryInDim;
        if (r + 1 < kRank) prefetch_l1(row + kEntryInDim);
        const double acc = dot_f32_acc64(n_s.data(), row, kStateDim, true) +
                           dot_f32_acc64(n_a.data(), row + kStateDim, kStateDim, true);
        h_mid[r] = static_cast<float>(acc);
    }

    alignas(64) std::array<float, kStateDim> delta;
    for (int i = 0; i < kStateDim; ++i) {
        const float* row = entry_.entry_b.data() + static_cast<size_t>(i) * kRank;
        if (i + 4 < kStateDim) prefetch_l1(row + static_cast<size_t>(4) * kRank);
        delta[i] = static_cast<float>(dot_f32_acc64(h_mid.data(), row, kRank));
    }

    const float* gs_base = entry_.g_state_base.data();
    const float* gm_base = entry_.g_mix_base.data();
    const float* gs_pass = entry_.g_state_pass.data() + static_cast<size_t>(slot.p_eff) * kStateDim;
    const float* gs_rem  = entry_.g_state_rem.data()  + static_cast<size_t>(slot.r_eff) * kStateDim;
    const float* gm_pass = entry_.g_mix_pass.data()   + static_cast<size_t>(slot.p_eff) * kStateDim;
    const float* gm_rem  = entry_.g_mix_rem.data()    + static_cast<size_t>(slot.r_eff) * kStateDim;

    for (int h = 0; h < kNumStreams; ++h) {
        const int base = h * kHiddenDim;
        const float rms_a     = rms_a_arr[h];
        const float s_scale   = (cfg_.s_hat_mode == SHatMode::RmsMatch)
                                    ? (rms_a / stream_rms_f32(n_s.data() + base, kRmsEps))
                                    : rms_a;

        if (cfg_.delta_rms_match) {
            const float d_scale = rms_a / stream_rms_f32(delta.data() + base, kRmsEps);
            for (int d = 0; d < kHiddenDim; ++d) {
                const int i = base + d;
                const float s_hat = n_s[i] * s_scale;
                const float g_s   = gs_base[i] + gs_pass[i] + gs_rem[i];
                const float g_m   = gm_base[i] + gm_pass[i] + gm_rem[i];
                const float mixed = a[i] + std::tanh(g_s) * (s_hat - a[i]);
                out[i] = mixed + std::tanh(g_m) * (delta[i] * d_scale);
            }
        } else {
            for (int d = 0; d < kHiddenDim; ++d) {
                const int i = base + d;
                const float s_hat = n_s[i] * s_scale;
                const float g_s   = gs_base[i] + gs_pass[i] + gs_rem[i];
                const float g_m   = gm_base[i] + gm_pass[i] + gm_rem[i];
                const float mixed = a[i] + std::tanh(g_s) * (s_hat - a[i]);
                out[i] = mixed + g_m * delta[i];
            }
        }
    }
}

void AleshaV3Adapter::apply_cross_pass_mixer(int mixer_idx, const float* x, const float* m_prev,
                                             int pass_idx, int total_passes, float* out) const {
    if (!loaded_ || mixer_idx < 0 || mixer_idx >= kNumMixers || x == nullptr || m_prev == nullptr || out == nullptr) return;
    const auto& mw = mixers_[mixer_idx];
    const PassSlot slot = compute_pass_slot(pass_idx, total_passes, cfg_.max_trained_slot());

    alignas(64) std::array<float, kStateDim> u;
    grouped_rms_norm_f32(m_prev, mw.norm_weight.data(), u.data(), kRmsEps);

    alignas(64) std::array<float, kRank> h_mid;
    for (int r = 0; r < kRank; ++r) {
        const float* row = mw.mix_a.data() + static_cast<size_t>(r) * kStateDim;
        if (r + 1 < kRank) prefetch_l1(row + kStateDim);
        h_mid[r] = static_cast<float>(dot_f32_acc64(u.data(), row, kStateDim, true));
    }

    alignas(64) std::array<float, kStateDim> delta;
    for (int i = 0; i < kStateDim; ++i) {
        const float* row = mw.mix_b.data() + static_cast<size_t>(i) * kRank;
        if (i + 4 < kStateDim) prefetch_l1(row + static_cast<size_t>(4) * kRank);
        delta[i] = static_cast<float>(dot_f32_acc64(h_mid.data(), row, kRank));
    }

    const float* dk_base = mw.delta_kappa.data();
    const float* gm_base = mw.gamma.data();
    const float* dk_pass = mw.dkappa_pass.data() + static_cast<size_t>(slot.p_eff) * kStateDim;
    const float* dk_rem  = mw.dkappa_rem.data()  + static_cast<size_t>(slot.r_eff) * kStateDim;
    const float* gm_pass = mw.gamma_pass.data()  + static_cast<size_t>(slot.p_eff) * kStateDim;
    const float* gm_rem  = mw.gamma_rem.data()   + static_cast<size_t>(slot.r_eff) * kStateDim;

    for (int h = 0; h < kNumStreams; ++h) {
        const int base = h * kHiddenDim;
        if (cfg_.delta_rms_match) {
            const float d_scale = stream_rms_f32(x + base, kRmsEps) / stream_rms_f32(delta.data() + base, kRmsEps);
            for (int d = 0; d < kHiddenDim; ++d) {
                const int i = base + d;
                const float dk = dk_base[i] + dk_pass[i] + dk_rem[i];
                const float gm = gm_base[i] + gm_pass[i] + gm_rem[i];
                out[i] = (1.0f + std::tanh(dk)) * x[i] + std::tanh(gm) * (delta[i] * d_scale);
            }
        } else {
            for (int d = 0; d < kHiddenDim; ++d) {
                const int i = base + d;
                const float dk = dk_base[i] + dk_pass[i] + dk_rem[i];
                const float gm = gm_base[i] + gm_pass[i] + gm_rem[i];
                out[i] = (1.0f + dk) * x[i] + gm * delta[i];
            }
        }
    }
}

bool AleshaV3LoopRuntime::check_mtp_exclusivity(bool loop_enabled, int total_passes, bool mtp_enabled, std::string& err) {
    if (loop_enabled && total_passes > 1 && mtp_enabled) {
        const char* allow = std::getenv("STRATA_ALESHA_V3_ALLOW_MTP");
        if (allow != nullptr && std::strcmp(allow, "1") == 0) {
            return true;
        }
        err = "alesha-v3 loop (T=" + std::to_string(total_passes) +
              ") is mutually exclusive with MTP draft (matching upstream Strata 0.2.27)";
        return false;
    }
    return true;
}

bool AleshaV3LoopRuntime::init(const RuntimeSwitches& sw, bool mtp_enabled, std::string& err, LoadReport* report) {
    if (sw.loop_passes < 1 || sw.loop_passes > 3) {
        err = "STRATA_ALESHA_V3_PASSES must be 1, 2, or 3 (got " + std::to_string(sw.loop_passes) + ")";
        return false;
    }
    if (!check_mtp_exclusivity(sw.enabled, sw.loop_passes, mtp_enabled, err)) return false;
    if (!sw.enabled) {
        switches_ = sw;
        return true;
    }
    if (sw.adapter_path.empty()) {
        err = "STRATA_ALESHA_V3_LOOP=1 requires STRATA_ALESHA_V3_ADAPTER path";
        return false;
    }
    AleshaV3Adapter staged;
    if (!staged.load(sw.adapter_path, sw.config_path, err, report)) return false;
    if (sw.delta_rms_override == 0) staged.mutable_config().delta_rms_match = false;
    else if (sw.delta_rms_override == 1) staged.mutable_config().delta_rms_match = true;
    if (sw.s_hat_mode_override == 0) staged.mutable_config().s_hat_mode = SHatMode::RmsMatch;
    else if (sw.s_hat_mode_override == 1) staged.mutable_config().s_hat_mode = SHatMode::MulRefRms;
    switches_ = sw;
    adapter_ = std::move(staged);
    return true;
}

bool AleshaV3LoopRuntime::set_passes(int total_passes, bool mtp_enabled, std::string& err) {
    if (total_passes < 1 || total_passes > 3) {
        err = "alesha-v3 runtime T must be 1, 2, or 3 (got " + std::to_string(total_passes) + ")";
        return false;
    }
    if (!check_mtp_exclusivity(switches_.enabled, total_passes, mtp_enabled, err)) return false;
    switches_.loop_passes = total_passes;
    return true;
}

bool AleshaV3LoopRuntime::execute_40_layers(float* R_8192, const LayerStepFn& step_fn, std::string& err) const {
    if (R_8192 == nullptr) { err = "alesha-v3 execute_40_layers: null residual buffer R"; return false; }
    if (!step_fn) { err = "alesha-v3 execute_40_layers: null step_fn"; return false; }
    if (!is_active()) {
        for (int l = 0; l < kNumLayers; ++l) {
            if (!step_fn(l, 0, l, R_8192, err)) return false;
        }
        return true;
    }

    const int T = switches_.loop_passes;
    for (int l = 0; l < kCoreStartLayer; ++l) {
        if (!step_fn(l, 0, l, R_8192, err)) return false;
    }
    alignas(64) std::array<float, kStateDim> a_prelude;
    std::memcpy(a_prelude.data(), R_8192, kStateDim * sizeof(float));
    alignas(64) std::array<float, kStateDim> s_prev;

    for (int pass = 0; pass < T; ++pass) {
        if (pass >= 1) {
            adapter_.apply_workspace_entry(s_prev.data(), a_prelude.data(), pass, T, R_8192);
        }
        for (int l = kCoreStartLayer; l < kCoreEndLayer; ++l) {
            const int slot = state_slot_for(l, pass);
            if (!step_fn(l, pass, slot, R_8192, err)) return false;
            if (pass >= 1) {
                const int m_idx = mixer_index_for_layer(l);
                if (m_idx >= 0) {
                    adapter_.apply_cross_pass_mixer(m_idx, R_8192, s_prev.data(), pass, T, R_8192);
                }
            }
        }
        if (pass + 1 < T) {
            std::memcpy(s_prev.data(), R_8192, kStateDim * sizeof(float));
        }
    }

    for (int l = kCoreEndLayer; l < kNumLayers; ++l) {
        if (!step_fn(l, 0, l, R_8192, err)) return false;
    }
    return true;
}

AleshaV3StateLayout AleshaV3StateLayout::for_max_passes(int max_passes) noexcept {
    const int mp = std::clamp(max_passes, 1, 3);
    AleshaV3StateLayout out;
    out.max_passes      = mp;
    out.total_gdn_slots = 30 + (mp - 1) * 12;
    out.total_qsa_pools = 10 + (mp - 1) * 4;
    return out;
}

bool AleshaV3StateLayout::is_qsa_layer(int global_layer) noexcept {
    return global_layer >= 0 && global_layer < kNumLayers && (global_layer % 4 == 3);
}

int AleshaV3StateLayout::gdn_slot(int global_layer, int pass_idx) const noexcept {
    if (global_layer < 0 || global_layer >= kNumLayers || is_qsa_layer(global_layer)) return -1;
    const int base_ord = global_layer - (global_layer / 4);
    if (pass_idx <= 0 || global_layer < kCoreStartLayer || global_layer >= kCoreEndLayer) return base_ord;
    if (pass_idx >= max_passes) return -1;
    const int core_gdn_idx = (global_layer - kCoreStartLayer) - ((global_layer - kCoreStartLayer) / 4);
    return 30 + (pass_idx - 1) * 12 + core_gdn_idx;
}

int AleshaV3StateLayout::qsa_pool(int global_layer, int pass_idx) const noexcept {
    if (!is_qsa_layer(global_layer)) return -1;
    const int base_ord = global_layer / 4;
    if (pass_idx <= 0 || global_layer < kCoreStartLayer || global_layer >= kCoreEndLayer) return base_ord;
    if (pass_idx >= max_passes) return -1;
    const int core_qsa_idx = (global_layer - kCoreStartLayer) / 4;
    return 10 + (pass_idx - 1) * 4 + core_qsa_idx;
}

bool parse_cli_args(int argc, const char* const* argv, RuntimeSwitches& sw, bool& mtp_requested, std::string& err) {
    if (argc > 1 && argv == nullptr) { err = "alesha-v3 parse_cli_args: null argv"; return false; }
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i] ? argv[i] : "";
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc || argv[i + 1] == nullptr) {
                err = std::string("missing value for ") + flag;
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "--mtp") {
            mtp_requested = true;
            if (i + 1 < argc && argv[i + 1] != nullptr && std::strncmp(argv[i + 1], "--", 2) != 0) ++i;
        } else if (a == "--alesha-v3-adapter") {
            const char* v = need_val("--alesha-v3-adapter");
            if (!v) return false;
            sw.adapter_path = v;
            sw.enabled = true;
        } else if (a == "--alesha-v3-config") {
            const char* v = need_val("--alesha-v3-config");
            if (!v) return false;
            sw.config_path = v;
        } else if (a == "--alesha-v3-passes") {
            const char* v = need_val("--alesha-v3-passes");
            if (!v) return false;
            int passes = 0;
            if (!parse_strict_int(v, passes) || passes < 1 || passes > 3) {
                err = "--alesha-v3-passes must be 1, 2, or 3";
                return false;
            }
            sw.loop_passes = passes;
        } else if (a == "--alesha-v3-delta-rms-match") {
            const char* v = need_val("--alesha-v3-delta-rms-match");
            if (!v) return false;
            bool drm = false;
            if (!parse_strict_bool(v, drm)) {
                err = "--alesha-v3-delta-rms-match must be a boolean (0/1)";
                return false;
            }
            sw.delta_rms_override = drm ? 1 : 0;
        } else if (a == "--alesha-v3-s-hat-mode") {
            const char* v = need_val("--alesha-v3-s-hat-mode");
            if (!v) return false;
            if (std::strcmp(v, "rms_match") == 0) sw.s_hat_mode_override = 0;
            else if (std::strcmp(v, "mul_ref_rms") == 0) sw.s_hat_mode_override = 1;
            else { err = "invalid --alesha-v3-s-hat-mode (expected rms_match or mul_ref_rms)"; return false; }
        }
    }
    return AleshaV3LoopRuntime::check_mtp_exclusivity(sw.enabled, sw.loop_passes, mtp_requested, err);
}

bool AleshaV3LoopRuntime::execute_40_layers_batched(int n_tokens, float* R_batch_Tx8192,
                                                    const BatchedLayerStepFn& step_fn, std::string& err) const {
    if (n_tokens <= 0 || R_batch_Tx8192 == nullptr) {
        err = "alesha-v3 execute_40_layers_batched: invalid token count or null buffer";
        return false;
    }
    if (!step_fn) { err = "alesha-v3 execute_40_layers_batched: null step_fn"; return false; }
    if (!is_active()) {
        for (int l = 0; l < kNumLayers; ++l) {
            if (!step_fn(l, 0, l, n_tokens, R_batch_Tx8192, err)) return false;
        }
        return true;
    }

    const int T = switches_.loop_passes;
    if (static_cast<size_t>(n_tokens) > (std::numeric_limits<size_t>::max)() / (static_cast<size_t>(kStateDim) * sizeof(float))) {
        err = "alesha-v3 execute_40_layers_batched: batch size overflow";
        return false;
    }
    const size_t total_floats = static_cast<size_t>(n_tokens) * kStateDim;
    for (int l = 0; l < kCoreStartLayer; ++l) {
        if (!step_fn(l, 0, l, n_tokens, R_batch_Tx8192, err)) return false;
    }

    // Wave s11p36: grow-only thread_local scratch eliminates 64 KiB/token heap churn
    thread_local std::vector<float> a_prelude;
    thread_local std::vector<float> s_prev;
    try {
        if (a_prelude.size() < total_floats) a_prelude.resize(total_floats);
        if (s_prev.size() < total_floats) s_prev.resize(total_floats);
    } catch (const std::bad_alloc&) {
        err = "alesha-v3 execute_40_layers_batched: scratch allocation failed";
        return false;
    }
    std::memcpy(a_prelude.data(), R_batch_Tx8192, total_floats * sizeof(float));

    for (int pass = 0; pass < T; ++pass) {
        if (pass >= 1) {
            for (int tok = 0; tok < n_tokens; ++tok) {
                const size_t off = static_cast<size_t>(tok) * kStateDim;
                adapter_.apply_workspace_entry(s_prev.data() + off, a_prelude.data() + off, pass, T, R_batch_Tx8192 + off);
            }
        }
        for (int l = kCoreStartLayer; l < kCoreEndLayer; ++l) {
            const int slot = state_slot_for(l, pass);
            if (!step_fn(l, pass, slot, n_tokens, R_batch_Tx8192, err)) return false;
            if (pass >= 1) {
                const int m_idx = mixer_index_for_layer(l);
                if (m_idx >= 0) {
                    for (int tok = 0; tok < n_tokens; ++tok) {
                        const size_t off = static_cast<size_t>(tok) * kStateDim;
                        adapter_.apply_cross_pass_mixer(m_idx, R_batch_Tx8192 + off, s_prev.data() + off, pass, T, R_batch_Tx8192 + off);
                    }
                }
            }
        }
        if (pass + 1 < T) {
            std::memcpy(s_prev.data(), R_batch_Tx8192, total_floats * sizeof(float));
        }
    }

    for (int l = kCoreEndLayer; l < kNumLayers; ++l) {
        if (!step_fn(l, 0, l, n_tokens, R_batch_Tx8192, err)) return false;
    }
    return true;
}

}  // namespace strata::loop::alesha_v3
