#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
//
// Lightweight 0-HIP / 0-ROCr POSIX HTTP/1.1 + OpenAI SSE Server for `strata-glimmer-kfd --serve`.
// Exposes:
//   - GET  /health, /status, /v1/status  (AMD RX 7800 XT + RTX 3060 2-GPU + DFlash-2 + Prefix KV telemetry)
//   - GET  /models, /v1/models           (OpenAI model list)
//   - GET  /v1/lora, POST /v1/lora       (Status / graceful unsupported notice)
//   - POST /v1/chat/completions, /chat/completions  (streaming SSE + non-streaming JSON + stop matcher)
//   - POST /v1/completions               (raw completion streaming SSE + non-streaming JSON)
//   - OPTIONS *                          (CORS preflight)

#include "kfd_bench_trace.hpp"
#include "../glimmer/glimmer_openai_request.hpp"
#include "../glimmer/glimmer_serve_prefix_reuse.hpp"
#include "../glimmer/glimmer_serve_sse_utils.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iomanip>
#include <iostream>
#include <locale>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace strata::kfd::http_serve {

namespace serve_sse = strata::glimmer::serve_sse;
namespace serve_prefix = strata::glimmer::serve_prefix;

struct KfdServeStatus {
    std::string model_id{"muse-glimmer-1.5-30b"};
    std::string model_path;
    std::string dflash2_mode{"off"}; // off | on | tree | tree32
    bool        dflash2{false};
    bool        repacked16{true};
    bool        kv_global_q8{false};
    bool        kv_global_fp16{true};
    int32_t     prefill_rows{1};
    bool        llama4_split{false};
    int32_t     max_ctx{4096};
    int32_t     glob_kv_cap{4096};
    double      vram_free_mib{0.0};
    double      vram_total_mib{15872.0};
    // Secondary GPU (RTX 3060 sm_86) telemetry
    bool        gpu2_enabled{false};
    std::string gpu2_name;
    double      gpu2_vram_used_mib{0.0};
    double      gpu2_vram_total_mib{0.0};
    uint32_t    gpu2_split_blocks{0u};
    int32_t     gpu2_i_amd{0};
    int32_t     gpu2_i_nv{0};
    std::string gpu2_verify_d2h{"fp16"};
    uint64_t gpu2_completed_steps{},gpu2_completed_nv_h2d_bytes{},gpu2_completed_nv_d2h_bytes{};
    uint64_t gpu2_omitted_tail_layers{},gpu2_omitted_relay_bytes{};
    // Live throughput & speculative / prefix telemetry
    double      tok_s{0.0};
    double      dflash2_accept_rate{0.0};
    double      prefix_hit_rate{0.0};
    uint64_t    prefix_reused_tokens{0ull};
    uint64_t    total_requests{0ull};
    uint64_t    gpu_clears{0ull};
    uint64_t    chat_cache_budget_bytes{}, chat_cache_reserved_bytes{};
    uint64_t    chat_cache_saves{}, chat_cache_hits{}, chat_cache_evictions{};
    uint64_t    async_snapshots{0ull};
    uint64_t    snapshot_fg_fallbacks{0ull};
    uint64_t    tool_namespace_remaps{0ull};

    [[nodiscard]] std::string to_json() const {
        std::ostringstream oss;
        oss.imbue(std::locale::classic());
        oss << std::fixed << std::setprecision(2);
        oss << "{"
            << "\"status\":\"ok\","
            << "\"backend\":\"kfd-native\","
            << "\"model\":\"" << serve_sse::json_escape(model_id) << "\","
            << "\"model_path\":\"" << serve_sse::json_escape(model_path) << "\","
            << "\"dflash2\":" << (dflash2 ? "true" : "false") << ","
            << "\"dflash2_mode\":\"" << serve_sse::json_escape(dflash2_mode) << "\","
            << "\"repacked16\":" << (repacked16 ? "true" : "false") << ","
            << "\"kv_global_q8\":" << (kv_global_q8 ? "true" : "false") << ","
            << "\"kv_global_fp16\":" << (kv_global_fp16 ? "true" : "false") << ","
            << "\"prefill_rows\":" << prefill_rows << ","
            << "\"llama4_split\":" << (llama4_split ? "true" : "false") << ","
            << "\"max_ctx\":" << max_ctx << ","
            << "\"glob_kv_cap\":" << glob_kv_cap << ","
            << "\"vram_free_mib\":" << serve_sse::finite_or_zero(vram_free_mib) << ","
            << "\"vram_total_mib\":" << serve_sse::finite_or_zero(vram_total_mib) << ","
            << "\"gpu2\":{"
            <<   "\"enabled\":" << (gpu2_enabled ? "true" : "false") << ","
            <<   "\"name\":\"" << serve_sse::json_escape(gpu2_name) << "\","
            <<   "\"vram_used_mib\":" << serve_sse::finite_or_zero(gpu2_vram_used_mib) << ","
            <<   "\"vram_total_mib\":" << serve_sse::finite_or_zero(gpu2_vram_total_mib) << ","
            <<   "\"ffn_split_blocks\":" << gpu2_split_blocks << ","
            <<   "\"i_amd\":" << gpu2_i_amd << ","
            <<   "\"i_nv\":" << gpu2_i_nv << ","
            <<   "\"verify_d2h\":\"" << serve_sse::json_escape(gpu2_verify_d2h) << "\""
            <<   ",\"completed_steps\":" << gpu2_completed_steps
            <<   ",\"completed_nv_h2d_bytes\":" << gpu2_completed_nv_h2d_bytes
            <<   ",\"completed_nv_d2h_bytes\":" << gpu2_completed_nv_d2h_bytes
            <<   ",\"omitted_tail_layers\":" << gpu2_omitted_tail_layers
            <<   ",\"omitted_relay_bytes\":" << gpu2_omitted_relay_bytes
            << "},"
            << "\"prefix_hit_rate\":" << std::setprecision(4) << serve_sse::finite_or_zero(prefix_hit_rate) << ","
            << "\"prefix_reused_tokens\":" << prefix_reused_tokens << ","
            << "\"total_requests\":" << total_requests << ","
            << "\"gpu_clears\":" << gpu_clears << ","
            << "\"chat_cache\":{\"budget_bytes\":" << chat_cache_budget_bytes
            << ",\"reserved_gtt_bytes\":" << chat_cache_reserved_bytes
            << ",\"saves\":" << chat_cache_saves << ",\"hits\":" << chat_cache_hits
            << ",\"evictions\":" << chat_cache_evictions << "},"
            << "\"async_snapshots\":" << async_snapshots << ","
            << "\"snapshot_fg_fallbacks\":" << snapshot_fg_fallbacks << ","
            << "\"tool_namespace_remaps\":" << tool_namespace_remaps << ","
            << "\"tok_s\":" << std::setprecision(2) << serve_sse::finite_or_zero(tok_s) << ","
            << "\"dflash2_accept_rate\":" << serve_sse::finite_or_zero(dflash2_accept_rate) << ","
            << "\"accept_rate\":" << serve_sse::finite_or_zero(dflash2_accept_rate) << ","
            << "\"loras\":[]"
            << "}";
        return oss.str();
    }
};

namespace openai = strata::glimmer::openai;
using openai::ParsedChatReq;
using openai::ParsedCompletionReq;
using openai::parse_openai_chat_request;
using openai::parse_openai_completion_request;

inline bool send_all(int fd, std::string_view data) noexcept {
    return serve_sse::send_all(fd, data);
}

// Glimmer port 45 (default OFF via STRATA_KFD_SSE_ASYNC=1): move confirmed SSE
// bytes off the generation thread onto one bounded single-writer queue.
// Ordering of body, keepalive and finish frames is preserved; the producer
// waits only when un-sent bytes reach the cap. A single frame larger than the
// cap drains the queue first and blocks until that frame has been sent or the
// connection failed, so no byte is dropped or truncated.
[[nodiscard]] inline bool sse_async_enabled(const char* value) noexcept {
    return value != nullptr && std::string_view(value) == "1";
}

// KFD HTTP serve socket/read tuning opt-in (default OFF): parity with the HIP
// Glimmer HTTP server's TCP_NODELAY and a 64 KiB recv buffer instead of the
// default 4 KiB recv chunks. The one-shot request-body reserve happens for
// every request once Content-Length is known.
[[nodiscard]] inline bool http_tune_enabled(const char* value) noexcept {
    return value != nullptr && std::string_view(value) == "1";
}

[[nodiscard]] inline bool apply_tcp_nodelay(int fd) noexcept {
    const int one = 1;
    return ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) == 0;
}

[[nodiscard]] constexpr size_t http_read_buffer_bytes(bool tuned) noexcept {
    return tuned ? (64u * 1024u) : 4096u;
}

[[nodiscard]] inline bool ascii_header_iequals(std::string_view a,
                                               std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0u; i < a.size(); ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return true;
}

// Parse Content-Length / reject Transfer-Encoding without allocating a lower
// case key string for every header line. Same semantics as the original loop.
inline bool parse_http_content_length(std::string_view headers, size_t& out_len,
                                      bool& bad_te) noexcept {
    out_len = 0;
    bad_te = false;
    size_t cur = headers.find("\r\n");
    if (cur == std::string_view::npos) return true;
    cur += 2u;
    while (cur < headers.size()) {
        const size_t next = headers.find("\r\n", cur);
        const std::string_view line = (next == std::string_view::npos)
            ? headers.substr(cur) : headers.substr(cur, next - cur);
        const size_t colon = line.find(':');
        if (colon != std::string_view::npos) {
            const std::string_view key = line.substr(0u, colon);
            std::string_view val = line.substr(colon + 1u);
            while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.remove_prefix(1u);
            while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) val.remove_suffix(1u);
            if (ascii_header_iequals(key, "transfer-encoding")) {
                bad_te = true;
                return false;
            }
            if (ascii_header_iequals(key, "content-length")) {
                if (val.empty()) return false;
                size_t parsed = 0;
                for (char c : val) {
                    if (c < '0' || c > '9') return false;
                    if (parsed > (static_cast<size_t>(4u * 1024u * 1024u)) / 10u) return false;
                    parsed = parsed * 10u + static_cast<size_t>(c - '0');
                }
                out_len = parsed;
            }
        }
        if (next == std::string_view::npos) break;
        cur = next + 2u;
    }
    return true;
}

// KFD SSE fast-path opt-in (default OFF): single-pass JSON escaping directly
// into the reused frame buffer and direct no-stop emit without holdback copies.
// Output bytes and framing are identical to the default path.
[[nodiscard]] inline bool fast_sse_enabled(const char* value) noexcept {
    return value != nullptr && std::string_view(value) == "1";
}

class SseAsyncWriter {
public:
    using SendFn = std::function<bool(std::string_view)>;
    static constexpr size_t kDefaultMaxQueuedBytes = 64u * 1024u;

    explicit SseAsyncWriter(SendFn send, size_t max_queued_bytes = kDefaultMaxQueuedBytes)
        : send_(std::move(send)),
          max_queued_bytes_(max_queued_bytes ? max_queued_bytes : 1u) {
        worker_ = std::thread([this] { writer_loop(); });
    }

    ~SseAsyncWriter() { close(); }

    SseAsyncWriter(const SseAsyncWriter&) = delete;
    SseAsyncWriter& operator=(const SseAsyncWriter&) = delete;

    [[nodiscard]] bool enqueue(std::string_view bytes) {
        if (bytes.empty()) return true;
        std::unique_lock<std::mutex> lk(mu_);
        if (closed_ || closing_ || failed_) return false;
        if (bytes.size() > max_queued_bytes_) {
            // Oversized event: wait for earlier frames, then wait for this one
            // to finish sending (synchronous fallback without truncation).
            cv_.wait(lk, [&] {
                return failed_ || closing_ || closed_ || (queue_.empty() && !in_flight_);
            });
            if (failed_ || closing_ || closed_) return false;
            push_locked(bytes);
            cv_.wait(lk, [&] {
                return failed_ || (queue_.empty() && !in_flight_);
            });
            return !failed_;
        }
        cv_.wait(lk, [&] {
            return failed_ || closing_ || closed_ ||
                   (in_flight_bytes_ + queued_bytes_ + bytes.size() <= max_queued_bytes_);
        });
        if (failed_ || closing_ || closed_) return false;
        push_locked(bytes);
        return true;
    }

    [[nodiscard]] bool ok() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return !failed_;
    }

    [[nodiscard]] size_t pending_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return queued_bytes_ + in_flight_bytes_;
    }

    [[nodiscard]] size_t max_queued_bytes() const noexcept { return max_queued_bytes_; }

    // Drain queued frames (unless the connection failed), then join the writer.
    void close() noexcept {
        std::lock_guard<std::mutex> jl(join_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (closed_) return;
            closing_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        {
            std::lock_guard<std::mutex> lk(mu_);
            closed_ = true;
        }
        cv_.notify_all();
    }

private:
    void push_locked(std::string_view bytes) {
        queue_.emplace_back(bytes.data(), bytes.size());
        queued_bytes_ += bytes.size();
        cv_.notify_all();
    }

    void writer_loop() noexcept {
        for (;;) {
            std::string batch;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] {
                    return failed_ || closing_ || closed_ || !queue_.empty();
                });
                if (failed_ || closed_ || (queue_.empty() && closing_)) break;
                if (queue_.empty()) continue;
                batch = std::move(queue_.front());
                queue_.pop_front();
                queued_bytes_ -= batch.size();
                // Coalesce frames that are already queued into one send. The
                // producer-visible byte cap is unchanged: draining moves bytes
                // from queued_bytes_ to in_flight_bytes_ without reducing the
                // total unsent count. An oversized frame is sent alone so its
                // producer wakes as soon as that frame completes.
                if (batch.size() <= max_queued_bytes_ && !queue_.empty()) {
                    const size_t reserve_target =
                        std::min(max_queued_bytes_, batch.size() + queued_bytes_);
                    if (reserve_target > batch.capacity()) batch.reserve(reserve_target);
                    while (!queue_.empty()) {
                        const std::string& next = queue_.front();
                        if (next.size() > max_queued_bytes_ ||
                            batch.size() + next.size() > max_queued_bytes_) {
                            break;
                        }
                        const size_t next_size = next.size();
                        batch.append(next);
                        queued_bytes_ -= next_size;
                        queue_.pop_front();
                    }
                }
                in_flight_ = true;
                in_flight_bytes_ = batch.size();
            }
            bool sent = false;
            try {
                sent = send_ && send_(batch);
            } catch (...) {
                sent = false;
            }
            bool quit = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                in_flight_ = false;
                in_flight_bytes_ = 0;
                if (!sent) {
                    failed_ = true;
                    queue_.clear();
                    queued_bytes_ = 0;
                }
                quit = !sent || (closing_ && queue_.empty());
                cv_.notify_all();
            }
            if (quit) break;
        }
        std::lock_guard<std::mutex> lk(mu_);
        in_flight_ = false;
        in_flight_bytes_ = 0;
        if (failed_) {
            queue_.clear();
            queued_bytes_ = 0;
        }
        cv_.notify_all();
    }

    SendFn send_;
    size_t max_queued_bytes_{kDefaultMaxQueuedBytes};
    mutable std::mutex mu_;
    std::mutex join_mu_;
    std::condition_variable cv_;
    std::deque<std::string> queue_;
    std::thread worker_;
    size_t queued_bytes_{0};
    size_t in_flight_bytes_{0};
    bool in_flight_{false};
    bool closing_{false};
    bool closed_{false};
    bool failed_{false};
};

// Stream one OpenAI SSE response (chat or text). Shared between the chat and
// completion endpoints; with async_sse=false it keeps the original synchronous
// send path byte-for-byte.
using serve_sse::generation_error_json;

template <typename GenerateFn>
std::string stream_sse_response(
        int cfd, std::string_view cid, std::string_view model,
        serve_sse::CompletionKind kind, const serve_sse::StopSequenceConfig& stop,
        bool include_usage, uint32_t keepalive_interval_ms, bool async_sse,
        serve_sse::StreamMetrics& metrics, GenerateFn&& generate,
        std::function<bool(std::string_view)> send_override = {},
        bool fast_sse = false) {
    static constexpr std::string_view kSseHeader =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    serve_sse::SseChunkFormatter chunks(cid, model, kind, fast_sse);
    serve_sse::StreamingStopMatcher stop_matcher(stop, fast_sse);
    auto raw_send = [&](std::string_view bytes) -> bool {
        return send_override ? send_override(bytes) : send_all(cfd, bytes);
    };
    bool client_ok = raw_send(kSseHeader);
    std::unique_ptr<SseAsyncWriter> writer;
    if (client_ok && async_sse) {
        writer = std::make_unique<SseAsyncWriter>(
            [&](std::string_view bytes) { return raw_send(bytes); });
    }
    auto send_sse = [&](std::string_view bytes) -> bool {
        if (!client_ok) return false;
        if (writer) client_ok = writer->enqueue(bytes);
        else client_ok = raw_send(bytes);
        return client_ok;
    };
    if (client_ok && kind == serve_sse::CompletionKind::Chat) {
        std::string role;
        if (fast_sse) {
            role.reserve(cid.size() + model.size() + 192U);
            role += "data: {\"id\":\"";
            serve_sse::append_json_escaped_fast(role, cid);
            role += "\",\"object\":\"chat.completion.chunk\",\"model\":\"";
            serve_sse::append_json_escaped_fast(role, model);
            role += "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
        } else {
            role = "data: {\"id\":\"" + serve_sse::json_escape(cid) +
                "\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                serve_sse::json_escape(model) +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
        }
        client_ok = send_sse(role);
    }
    const uint64_t ka_ms = keepalive_interval_ms > 0u
        ? serve_sse::clamp_keepalive_interval_ms(keepalive_interval_ms) : 0u;
    auto last_keepalive = std::chrono::steady_clock::now();
    std::string finish = "error";
    serve_sse::StreamingStopMatcher::StepResult step;
    if (client_ok) {
        finish = generate([&](std::string_view fresh) -> bool {
            if (fresh.empty()) {
                if (ka_ms > 0u) {
                    const auto now = std::chrono::steady_clock::now();
                    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        now - last_keepalive).count();
                    if (elapsed_ms >= static_cast<int64_t>(ka_ms)) {
                        last_keepalive = now;
                        client_ok = send_sse(serve_sse::format_sse_keepalive());
                        return client_ok;
                    }
                }
                return true;
            }
            stop_matcher.push_into(fresh, step);
            if (!step.emit.empty()) {
                client_ok = send_sse(chunks.delta(step.emit));
                last_keepalive = std::chrono::steady_clock::now();
                if (!client_ok) return false;
            }
            return !step.stopped;
        }, metrics);
        if (writer && !writer->ok()) client_ok = false;
        if (auto error = generation_error_json(finish); !error.empty()) {
            if (client_ok) (void)send_sse(std::string("data: ") + std::string(error) + "\n\n");
            if (writer) writer->close();
            return finish;
        }
        if (stop_matcher.stopped()) {
            finish = "stop";
        } else if (client_ok) {
            const std::string tail = stop_matcher.flush();
            if (!tail.empty()) client_ok = send_sse(chunks.delta(tail));
        }
        if (client_ok) {
            (void)send_sse(chunks.finish(finish, metrics, include_usage));
        }
    }
    if (writer) writer->close();
    return finish;
}

inline std::string format_http_json_response(int code, const char* status_text,
                                              std::string_view body) {
    std::string out;
    out.reserve(body.size() + 224U);
    out += "HTTP/1.1 ";
    out += std::to_string(code);
    out += ' ';
    out += status_text;
    out += "\r\nContent-Type: application/json; charset=utf-8\r\n"
           "Access-Control-Allow-Origin: *\r\n"
           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
           "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
           "Content-Length: ";
    out += std::to_string(body.size());
    out += "\r\nConnection: close\r\n\r\n";
    out += body;
    return out;
}

inline void send_json(int fd, int code, const char* status_text, std::string_view body) {
    (void)send_all(fd, format_http_json_response(code, status_text, body));
}

inline std::string format_chat_completion_json(
    std::string_view id, std::string_view model, std::string_view content,
    std::string_view finish_reason, const serve_sse::StreamMetrics& m,
    bool fast_sse = false) {
    return serve_sse::format_non_stream_completion(id, model, content, finish_reason, m, fast_sse);
}

inline std::string format_text_completion_json(
    std::string_view id, std::string_view model, std::string_view text,
    std::string_view finish_reason, const serve_sse::StreamMetrics& m,
    bool fast_sse = false) {
    if (fast_sse) {
        std::string out;
        out.reserve(id.size() + model.size() + text.size() + finish_reason.size() + 320U);
        out += "{\"id\":\"";
        serve_sse::append_json_escaped_fast(out, id);
        out += "\",\"object\":\"text_completion\",\"created\":1766188800,\"model\":\"";
        serve_sse::append_json_escaped_fast(out, model);
        out += "\",\"choices\":[{\"index\":0,\"text\":\"";
        serve_sse::append_json_escaped_fast(out, text);
        out += "\",\"finish_reason\":\"";
        serve_sse::append_json_escaped_fast(out, finish_reason);
        out += "\"}],\"usage\":";
        out += serve_sse::format_usage_json(m);
        out += ",\"timings\":";
        out += serve_sse::format_timings_json(m);
        out += "}";
        return out;
    }
    std::string out;
    out.reserve(id.size() + model.size() + text.size() + finish_reason.size() + 320U);
    out += "{\"id\":\"";
    out += serve_sse::json_escape(id);
    out += "\",\"object\":\"text_completion\",\"created\":1766188800,\"model\":\"";
    out += serve_sse::json_escape(model);
    out += "\",\"choices\":[{\"index\":0,\"text\":\"";
    out += serve_sse::json_escape(text);
    out += "\",\"finish_reason\":\"";
    out += serve_sse::json_escape(finish_reason);
    out += "\"}],\"usage\":";
    out += serve_sse::format_usage_json(m);
    out += ",\"timings\":";
    out += serve_sse::format_timings_json(m);
    out += "}";
    return out;
}

struct ServerCallbacks {
    // Return live status snapshot (AMD + RTX 3060 VRAM, DFlash-2, prefix cache hit rate).
    std::function<KfdServeStatus()> get_status;
    // Optional lifecycle hooks for telemetry / idle-snapshot coordination.
    std::function<void()> on_request_begin;
    std::function<void()> on_response_sent;
    // Optional Citri PR #17 tool-name canonicalization hook.
    std::function<std::string(std::string_view)> resolve_tool_name;
    // SSE keepalive interval during long prefill (ms); 0 disables keepalives.
    uint32_t keepalive_interval_ms{5000u};
    // Generate for chat messages (is_chat=true) or raw prompt (is_chat=false).
    // Calls on_text_delta(text) as tokens arrive; returning false cancels generation early.
    // Returns finish_reason ("stop" | "length" | "error") and populates metrics.
    std::function<std::string(
        bool is_chat,
        const std::vector<std::pair<std::string, std::string>>& messages,
        const std::string& raw_prompt,
        int32_t max_tokens,
        const std::function<bool(std::string_view)>& on_text_delta,
        serve_sse::StreamMetrics& metrics,
        const ParsedChatReq* chat_request)> generate;
};

class KfdHttpServer {
public:
    KfdHttpServer() = default;
    KfdHttpServer(const KfdHttpServer&) = delete;
    KfdHttpServer& operator=(const KfdHttpServer&) = delete;
    ~KfdHttpServer() { close_listener(); }

    bool bind_and_listen(const std::string& host, uint16_t port, std::string* err = nullptr) {
        close_listener();
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (listen_fd_ < 0) {
            if (err) *err = "socket() failed";
            return false;
        }
        int opt = 1;
        (void)::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            if (err) *err = "invalid bind host: " + host;
            close_listener();
            return false;
        }
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            if (err) *err = "bind() failed on " + host + ":" + std::to_string(port);
            close_listener();
            return false;
        }
        if (::listen(listen_fd_, 16) != 0) {
            if (err) *err = "listen() failed";
            close_listener();
            return false;
        }
        sockaddr_in bound{};
        socklen_t blen = sizeof(bound);
        if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
            bound_port_ = ntohs(bound.sin_port);
        } else {
            bound_port_ = port;
        }
        return true;
    }

    [[nodiscard]] uint16_t bound_port() const noexcept { return bound_port_; }
    [[nodiscard]] int listen_fd() const noexcept { return listen_fd_; }

    void close_listener() noexcept {
        if (listen_fd_ >= 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        bound_port_ = 0;
    }

    // Serve at most one incoming connection if ready within poll_timeout_ms.
    // Returns true if a connection was accepted and handled.
    bool serve_one(const ServerCallbacks& cb, int poll_timeout_ms = 200) {
        if (listen_fd_ < 0) return false;
        pollfd pfd{};
        pfd.fd = listen_fd_;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, poll_timeout_ms);
        if (pr <= 0 || (pfd.revents & POLLIN) == 0) return false;

        sockaddr_in peer{};
        socklen_t plen = sizeof(peer);
        const int cfd = ::accept4(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &plen, SOCK_CLOEXEC);
        if (cfd < 0) return false;
        struct FdCloser {
            int fd;
            ~FdCloser() { if (fd >= 0) ::close(fd); }
        } closer{cfd};

        handle_client(cfd, cb);
        return true;
    }

    void serve_loop(const ServerCallbacks& cb, const std::atomic<bool>& stop_flag) {
        while (!stop_flag.load(std::memory_order_relaxed)) {
            (void)serve_one(cb, 200);
        }
    }

private:
    void handle_client(int cfd, const ServerCallbacks& cb) {
        const bool http_tune = http_tune_enabled(std::getenv("STRATA_KFD_HTTP_TUNE"));
        const bool fast_sse = fast_sse_enabled(std::getenv("STRATA_KFD_FAST_SSE"));
        timeval rcv_tv{5, 0};
        timeval snd_tv{30, 0};
        (void)::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));
        (void)::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, sizeof(snd_tv));
        if (http_tune) (void)apply_tcp_nodelay(cfd);

        constexpr size_t kMaxHeaderBytes = 16u * 1024u;
        constexpr size_t kMaxBodyBytes   = 4u * 1024u * 1024u;

        std::string raw;
        raw.reserve(4096);
        char default_buf[4096];
        char* buf = default_buf;
        size_t buf_bytes = sizeof(default_buf);
        std::unique_ptr<char[]> tuned_buf;
        if (http_tune) {
            buf_bytes = http_read_buffer_bytes(true);
            tuned_buf = std::make_unique<char[]>(buf_bytes);
            buf = tuned_buf.get();
        }
        size_t header_end = std::string::npos;
        size_t content_len = 0;
        bool bad_te = false;
        bool bad_hdr = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);

        while (raw.size() < kMaxHeaderBytes + 4u + kMaxBodyBytes) {
            if (std::chrono::steady_clock::now() >= deadline) {
                send_json(cfd, 408, "Request Timeout", "{\"error\":{\"message\":\"Request read timeout\"}}");
                return;
            }
            const ssize_t n = ::recv(cfd, buf, buf_bytes, 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            raw.append(buf, static_cast<size_t>(n));

            if (header_end == std::string::npos) {
                header_end = raw.find("\r\n\r\n");
                if (header_end == std::string::npos && raw.size() > kMaxHeaderBytes) {
                    send_json(cfd, 431, "Request Header Fields Too Large",
                              "{\"error\":{\"message\":\"HTTP headers exceed 16 KiB limit\"}}");
                    return;
                }
                if (header_end != std::string::npos) {
                    if (!parse_http_content_length(std::string_view(raw).substr(0, header_end),
                                                   content_len, bad_te)) {
                        bad_hdr = true;
                        break;
                    }
                    if (content_len > kMaxBodyBytes) {
                        send_json(cfd, 413, "Payload Too Large",
                                  "{\"error\":{\"message\":\"Request body exceeds 4 MiB limit\"}}");
                        return;
                    }
                    // Reserve the exact body size once instead of growing and
                    // copying the request buffer through several powers of two.
                    raw.reserve(header_end + 4u + content_len);
                }
            }
            if (header_end != std::string::npos && raw.size() >= header_end + 4u + content_len) {
                break;
            }
        }

        if (bad_te) {
            send_json(cfd, 501, "Not Implemented",
                      "{\"error\":{\"message\":\"Transfer-Encoding is not supported\"}}");
            return;
        }
        if (bad_hdr || header_end == std::string::npos || raw.size() < header_end + 4u + content_len) {
            send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Malformed HTTP request\"}}");
            return;
        }

        const size_t line_end = raw.find("\r\n");
        const std::string_view req_line = std::string_view(raw).substr(0, line_end);
        const size_t sp1 = req_line.find(' ');
        const size_t sp2 = (sp1 != std::string_view::npos) ? req_line.find(' ', sp1 + 1u) : std::string_view::npos;
        const std::string_view method = (sp1 != std::string_view::npos) ? req_line.substr(0, sp1) : "";
        std::string_view path = (sp1 != std::string_view::npos && sp2 != std::string_view::npos)
            ? req_line.substr(sp1 + 1u, sp2 - sp1 - 1u) : "/";
        if (const size_t q = path.find('?'); q != std::string_view::npos) path = path.substr(0, q);
        const std::string_view body = std::string_view(raw).substr(header_end + 4u, content_len);

        if (method == "OPTIONS") {
            send_json(cfd, 200, "OK", "{}");
            return;
        }
        if (method == "GET" && (path == "/health" || path == "/status" || path == "/v1/status")) {
            const auto st = cb.get_status ? cb.get_status() : KfdServeStatus{};
            send_json(cfd, 200, "OK", st.to_json());
            return;
        }
        if (method == "GET" && (path == "/models" || path == "/v1/models")) {
            const auto st = cb.get_status ? cb.get_status() : KfdServeStatus{};
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << serve_sse::json_escape(st.model_id)
                << "\",\"object\":\"model\",\"created\":1766188800,\"owned_by\":\"strata-kfd-rx7800xt\","
                << "\"context_window\":" << st.max_ctx << "}]}";
            send_json(cfd, 200, "OK", oss.str());
            return;
        }
        if (path == "/v1/lora") {
            if (method == "GET") {
                const auto st = cb.get_status ? cb.get_status() : KfdServeStatus{};
                send_json(cfd, 200, "OK", st.to_json());
            } else {
                send_json(cfd, 501, "Not Implemented",
                          "{\"error\":{\"message\":\"Hot LoRA scale updates are not yet enabled on kfd-native\"}}");
            }
            return;
        }
        if (path == "/v1/chat/completions" || path == "/chat/completions") {
            if (method != "POST") {
                send_json(cfd, 405, "Method Not Allowed", "{\"error\":{\"message\":\"Use POST\"}}");
                return;
            }
            ParsedChatReq req;
            if (!parse_openai_chat_request(body, req)) {
                send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid messages payload\"}}");
                return;
            }
            req.sampling.diagnose_greedy();
            const auto model_id = cb.get_status ? cb.get_status().model_id : KfdServeStatus{}.model_id;
            const std::string cid = "chatcmpl-kfd-" + std::to_string(++req_seq_);
            serve_sse::StreamMetrics metrics{};

            if (cb.on_request_begin) cb.on_request_begin();
            struct ResponseSentGuard {
                const std::function<void()>& fn;
                ~ResponseSentGuard() { if (fn) fn(); }
            } response_guard{cb.on_response_sent};

            if (req.stream) {
                (void)stream_sse_response(
                    cfd, cid, model_id, serve_sse::CompletionKind::Chat, req.stop,
                    req.include_usage, cb.keepalive_interval_ms,
                    sse_async_enabled(std::getenv("STRATA_KFD_SSE_ASYNC")), metrics,
                    [&](const std::function<bool(std::string_view)>& on_delta,
                        serve_sse::StreamMetrics& m) -> std::string {
                        if (!cb.generate) return "error";
                        return cb.generate(/*is_chat=*/true, req.messages, std::string{},
                                           req.max_tokens, on_delta, m, &req);
                    }, {}, fast_sse);
            } else {
                serve_sse::StreamingStopMatcher stop_matcher(req.stop, fast_sse);
                serve_sse::StreamingStopMatcher::StepResult step;
                std::string full_text;
                std::string finish = cb.generate
                    ? cb.generate(
                          /*is_chat=*/true, req.messages, std::string{}, req.max_tokens,
                          [&](std::string_view fresh) -> bool {
                              if (fresh.empty()) return true;
                              stop_matcher.push_into(fresh, step);
                              full_text += step.emit;
                              return !step.stopped;
                          },
                          metrics, &req)
                    : "error";
                if (auto error = generation_error_json(finish); !error.empty()) {
                    if (finish == "context_length_exceeded") send_json(cfd, 400, "Bad Request", error);
                    else send_json(cfd, 500, "Internal Server Error", error);
                    return;
                }
                if (stop_matcher.stopped()) {
                    finish = "stop";
                } else {
                    full_text += stop_matcher.flush();
                }
                send_json(cfd, 200, "OK", format_chat_completion_json(
                    cid, model_id, full_text, finish, metrics, fast_sse));
            }
            return;
        }
        if (path == "/v1/completions" || path == "/completions") {
            if (method != "POST") {
                send_json(cfd, 405, "Method Not Allowed", "{\"error\":{\"message\":\"Use POST\"}}");
                return;
            }
            ParsedCompletionReq req;
            if (!parse_openai_completion_request(body, req)) {
                send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid prompt payload\"}}");
                return;
            }
            req.sampling.diagnose_greedy();
            const auto model_id = cb.get_status ? cb.get_status().model_id : KfdServeStatus{}.model_id;
            const std::string cid = "cmpl-kfd-" + std::to_string(++req_seq_);
            serve_sse::StreamMetrics metrics{};
            const std::vector<std::pair<std::string, std::string>> no_msgs;

            if (cb.on_request_begin) cb.on_request_begin();
            struct ResponseSentGuard {
                const std::function<void()>& fn;
                ~ResponseSentGuard() { if (fn) fn(); }
            } response_guard{cb.on_response_sent};

            if (req.stream) {
                (void)stream_sse_response(
                    cfd, cid, model_id, serve_sse::CompletionKind::Text, req.stop,
                    req.include_usage, cb.keepalive_interval_ms,
                    sse_async_enabled(std::getenv("STRATA_KFD_SSE_ASYNC")), metrics,
                    [&](const std::function<bool(std::string_view)>& on_delta,
                        serve_sse::StreamMetrics& m) -> std::string {
                        if (!cb.generate) return "error";
                        return cb.generate(/*is_chat=*/false, no_msgs, req.prompt,
                                           req.max_tokens, on_delta, m, nullptr);
                    }, {}, fast_sse);
            } else {
                serve_sse::StreamingStopMatcher stop_matcher(req.stop, fast_sse);
                serve_sse::StreamingStopMatcher::StepResult step;
                std::string full_text;
                std::string finish = cb.generate
                    ? cb.generate(
                          /*is_chat=*/false, no_msgs, req.prompt, req.max_tokens,
                          [&](std::string_view fresh) -> bool {
                              if (fresh.empty()) return true;
                              stop_matcher.push_into(fresh, step);
                              full_text += step.emit;
                              return !step.stopped;
                          },
                          metrics, nullptr)
                    : "error";
                if (auto error = generation_error_json(finish); !error.empty()) {
                    if (finish == "context_length_exceeded") send_json(cfd, 400, "Bad Request", error);
                    else send_json(cfd, 500, "Internal Server Error", error);
                    return;
                }
                if (stop_matcher.stopped()) finish = "stop";
                else full_text += stop_matcher.flush();
                send_json(cfd, 200, "OK", format_text_completion_json(
                    cid, model_id, full_text, finish, metrics, fast_sse));
            }
            return;
        }
        send_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Endpoint not found\"}}");
    }

    int listen_fd_{-1};
    uint16_t bound_port_{0};
    uint64_t req_seq_{0};
};

// Single-load multi-prompt JSONL benchmark contract (`strata-glimmer-kfd --batch-jsonl`).
struct BatchPromptItem {
    std::string id;
    std::string prompt;
    bool        chat{false};
    int32_t     max_tokens{128};
};

struct BatchResultRecord {
    std::string id;
    int32_t     prefill_tok{0};
    double      prefill_ms{0.0};
    int32_t     decode_tok{0};
    double      decode_ms{0.0};
    double      avg_accept{0.0};
    int32_t     rounds{0};
    double      amd_vram_mib{0.0};
    double      nv_vram_mib{0.0};
    std::string finish_reason{"length"};
    std::string output_text;
    std::span<const int32_t> generated_ids{};
    std::span<const bench::Bin> round_bins{};
};

inline bool parse_batch_prompt_jsonl_line(std::string_view line, BatchPromptItem& out) {
    out = BatchPromptItem{};
    std::string_view prompt, id, chat, limit;
    if (!openai::read_request(line, {{"prompt", prompt}, {"id", id}, {"chat", chat}, {"max_tokens", limit}})) return false;
    if (!id.empty() && !openai::read_string(id, out.id)) return false;
    if (!chat.empty() && chat != "true" && chat != "false") return false;
    out.chat = chat == "true";
    return openai::read_string(prompt, out.prompt) && openai::read_limit(limit, out.max_tokens);
}

inline std::string format_batch_result_jsonl(const BatchResultRecord& r) {
    const double pf_tps = (r.prefill_ms > 0.0) ? (static_cast<double>(r.prefill_tok) * 1000.0 / r.prefill_ms) : 0.0;
    const double dc_tps = (r.decode_ms > 0.0) ? (static_cast<double>(r.decode_tok) * 1000.0 / r.decode_ms) : 0.0;
    const double r_ms   = (r.rounds > 0 && r.decode_ms > 0.0) ? (r.decode_ms / static_cast<double>(r.rounds)) : 0.0;
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::fixed << std::setprecision(3);
    oss << "{"
        << "\"id\":\"" << serve_sse::json_escape(r.id) << "\","
        << "\"prefill_tok\":" << r.prefill_tok << ","
        << "\"prefill_ms\":" << serve_sse::finite_or_zero(r.prefill_ms) << ","
        << "\"prefill_tok_s\":" << serve_sse::finite_or_zero(pf_tps) << ","
        << "\"decode_tok\":" << r.decode_tok << ","
        << "\"decode_ms\":" << serve_sse::finite_or_zero(r.decode_ms) << ","
        << "\"decode_tok_s\":" << serve_sse::finite_or_zero(dc_tps) << ","
        << "\"avg_accept\":" << serve_sse::finite_or_zero(r.avg_accept) << ","
        << "\"rounds\":" << r.rounds << ","
        << "\"round_ms\":" << serve_sse::finite_or_zero(r_ms) << ","
        << "\"hetero_amd_vram_mib\":" << std::setprecision(2) << serve_sse::finite_or_zero(r.amd_vram_mib) << ","
        << "\"hetero_nv_vram_mib\":" << serve_sse::finite_or_zero(r.nv_vram_mib) << ","
        << "\"finish_reason\":\"" << serve_sse::json_escape(r.finish_reason) << "\","
        << "\"output_text\":\"" << serve_sse::json_escape(r.output_text) << "\"";
    if (!r.generated_ids.empty()) {
        oss << ",\"generated_ids\":";
        bench::write_ids(oss,r.generated_ids);
    }
    if (!r.round_bins.empty()) {
        oss << ",\"round_bins\":";
        bench::write_bins(oss,r.round_bins);
    }
    oss << '}';
    return oss.str();
}

} // namespace strata::kfd::http_serve
