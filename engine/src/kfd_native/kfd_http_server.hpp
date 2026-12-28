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

#include "../glimmer/glimmer_openai_request.hpp"
#include "../glimmer/glimmer_serve_prefix_reuse.hpp"
#include "../glimmer/glimmer_serve_sse_utils.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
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
    // Live throughput & speculative / prefix telemetry
    double      tok_s{0.0};
    double      dflash2_accept_rate{0.0};
    double      prefix_hit_rate{0.0};
    uint64_t    prefix_reused_tokens{0ull};
    uint64_t    total_requests{0ull};
    uint64_t    gpu_clears{0ull};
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
            << "},"
            << "\"prefix_hit_rate\":" << std::setprecision(4) << serve_sse::finite_or_zero(prefix_hit_rate) << ","
            << "\"prefix_reused_tokens\":" << prefix_reused_tokens << ","
            << "\"total_requests\":" << total_requests << ","
            << "\"gpu_clears\":" << gpu_clears << ","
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

inline void send_json(int fd, int code, const char* status_text, std::string_view body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    (void)send_all(fd, oss.str());
}

inline std::string format_chat_completion_json(
    std::string_view id, std::string_view model, std::string_view content,
    std::string_view finish_reason, const serve_sse::StreamMetrics& m) {
    return serve_sse::format_non_stream_completion(id, model, content, finish_reason, m);
}

inline std::string format_text_completion_json(
    std::string_view id, std::string_view model, std::string_view text,
    std::string_view finish_reason, const serve_sse::StreamMetrics& m) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "{\"id\":\"" << serve_sse::json_escape(id) << "\","
        << "\"object\":\"text_completion\","
        << "\"created\":1766188800,"
        << "\"model\":\"" << serve_sse::json_escape(model) << "\","
        << "\"choices\":[{\"index\":0,\"text\":\"" << serve_sse::json_escape(text)
        << "\",\"finish_reason\":\"" << serve_sse::json_escape(finish_reason) << "\"}],"
        << "\"usage\":" << serve_sse::format_usage_json(m) << ","
        << "\"timings\":" << serve_sse::format_timings_json(m) << "}";
    return oss.str();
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
        serve_sse::StreamMetrics& metrics)> generate;
};

class KfdHttpServer {
public:
    ~KfdHttpServer() { close_listener(); }

    bool bind_and_listen(const std::string& host, uint16_t port, std::string* err = nullptr) {
        close_listener();
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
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
        const int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &plen);
        if (cfd < 0) return false;

        handle_client(cfd, cb);
        ::close(cfd);
        return true;
    }

    void serve_loop(const ServerCallbacks& cb, const std::atomic<bool>& stop_flag) {
        while (!stop_flag.load(std::memory_order_relaxed)) {
            (void)serve_one(cb, 200);
        }
    }

private:
    static bool parse_content_length(std::string_view headers, size_t& out_len, bool& bad_te) noexcept {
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
                std::string key;
                key.reserve(colon);
                for (size_t i = 0; i < colon; ++i) {
                    const char ch = line[i];
                    key.push_back((ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch);
                }
                std::string_view val = line.substr(colon + 1u);
                while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.remove_prefix(1u);
                while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) val.remove_suffix(1u);
                if (key == "transfer-encoding") {
                    bad_te = true;
                    return false;
                }
                if (key == "content-length") {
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

    void handle_client(int cfd, const ServerCallbacks& cb) {
        timeval rcv_tv{5, 0};
        timeval snd_tv{30, 0};
        (void)::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));
        (void)::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, sizeof(snd_tv));

        constexpr size_t kMaxHeaderBytes = 16u * 1024u;
        constexpr size_t kMaxBodyBytes   = 4u * 1024u * 1024u;

        std::string raw;
        raw.reserve(4096);
        char buf[4096];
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
            const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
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
                    if (!parse_content_length(std::string_view(raw).substr(0, header_end), content_len, bad_te)) {
                        bad_hdr = true;
                        break;
                    }
                    if (content_len > kMaxBodyBytes) {
                        send_json(cfd, 413, "Payload Too Large",
                                  "{\"error\":{\"message\":\"Request body exceeds 4 MiB limit\"}}");
                        return;
                    }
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
            const std::string cid = "chatcmpl-kfd-" + std::to_string(++req_seq_);
            serve_sse::StreamMetrics metrics{};
            serve_sse::StreamingStopMatcher stop_matcher(req.stop);

            if (cb.on_request_begin) cb.on_request_begin();
            struct ResponseSentGuard {
                const std::function<void()>& fn;
                ~ResponseSentGuard() { if (fn) fn(); }
            } response_guard{cb.on_response_sent};

            if (req.stream) {
                serve_sse::SseChunkFormatter chunks(cid, req.model, serve_sse::CompletionKind::Chat);
                const std::string sse_hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream; charset=utf-8\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n";
                bool client_ok = send_all(cfd, sse_hdr);
                if (client_ok) {
                    client_ok = send_all(cfd, "data: {\"id\":\"" + serve_sse::json_escape(cid) +
                        "\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                        serve_sse::json_escape(req.model) +
                        "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n");
                }
                const uint64_t ka_ms = cb.keepalive_interval_ms > 0u
                    ? serve_sse::clamp_keepalive_interval_ms(cb.keepalive_interval_ms) : 0u;
                auto last_keepalive = std::chrono::steady_clock::now();
                std::string finish = "error";
                if (client_ok && cb.generate) {
                    finish = cb.generate(
                        /*is_chat=*/true, req.messages, std::string{}, req.max_tokens,
                        [&](std::string_view fresh) -> bool {
                            if (fresh.empty()) {
                                if (ka_ms > 0u) {
                                    const auto now = std::chrono::steady_clock::now();
                                    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                        now - last_keepalive).count();
                                    if (elapsed_ms >= static_cast<int64_t>(ka_ms)) {
                                        last_keepalive = now;
                                        client_ok = send_all(cfd, serve_sse::format_sse_keepalive());
                                        return client_ok;
                                    }
                                }
                                return true;
                            }
                            auto sr = stop_matcher.push(fresh);
                            if (!sr.emit.empty()) {
                                client_ok = send_all(cfd, chunks.delta(sr.emit));
                                last_keepalive = std::chrono::steady_clock::now();
                                if (!client_ok) return false;
                            }
                            return !sr.stopped;
                        },
                        metrics);
                }
                if (stop_matcher.stopped()) {
                    finish = "stop";
                } else if (client_ok) {
                    const std::string tail = stop_matcher.flush();
                    if (!tail.empty()) {
                        client_ok = send_all(cfd, chunks.delta(tail));
                    }
                }
                if (client_ok) {
                    (void)send_all(cfd, chunks.finish(finish, metrics, req.include_usage));
                }
            } else {
                std::string full_text;
                std::string finish = cb.generate
                    ? cb.generate(
                          /*is_chat=*/true, req.messages, std::string{}, req.max_tokens,
                          [&](std::string_view fresh) -> bool {
                              if (fresh.empty()) return true;
                              auto sr = stop_matcher.push(fresh);
                              full_text += sr.emit;
                              return !sr.stopped;
                          },
                          metrics)
                    : "error";
                if (stop_matcher.stopped()) {
                    finish = "stop";
                } else {
                    full_text += stop_matcher.flush();
                }
                send_json(cfd, 200, "OK", format_chat_completion_json(cid, req.model, full_text, finish, metrics));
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
            const std::string cid = "cmpl-kfd-" + std::to_string(++req_seq_);
            serve_sse::StreamMetrics metrics{};
            serve_sse::StreamingStopMatcher stop_matcher(req.stop);
            const std::vector<std::pair<std::string, std::string>> no_msgs;

            if (cb.on_request_begin) cb.on_request_begin();
            struct ResponseSentGuard {
                const std::function<void()>& fn;
                ~ResponseSentGuard() { if (fn) fn(); }
            } response_guard{cb.on_response_sent};

            if (req.stream) {
                serve_sse::SseChunkFormatter chunks(cid, req.model, serve_sse::CompletionKind::Text);
                const std::string sse_hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream; charset=utf-8\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n";
                bool client_ok = send_all(cfd, sse_hdr);
                const uint64_t ka_ms = cb.keepalive_interval_ms > 0u
                    ? serve_sse::clamp_keepalive_interval_ms(cb.keepalive_interval_ms) : 0u;
                auto last_keepalive = std::chrono::steady_clock::now();
                std::string finish = "error";
                if (client_ok && cb.generate) {
                    finish = cb.generate(
                        /*is_chat=*/false, no_msgs, req.prompt, req.max_tokens,
                        [&](std::string_view fresh) -> bool {
                            if (fresh.empty()) {
                                if (ka_ms > 0u) {
                                    const auto now = std::chrono::steady_clock::now();
                                    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                        now - last_keepalive).count();
                                    if (elapsed_ms >= static_cast<int64_t>(ka_ms)) {
                                        last_keepalive = now;
                                        client_ok = send_all(cfd, serve_sse::format_sse_keepalive());
                                        return client_ok;
                                    }
                                }
                                return true;
                            }
                            auto sr = stop_matcher.push(fresh);
                            if (!sr.emit.empty()) {
                                client_ok = send_all(cfd, chunks.delta(sr.emit));
                                last_keepalive = std::chrono::steady_clock::now();
                                if (!client_ok) return false;
                            }
                            return !sr.stopped;
                        },
                        metrics);
                }
                if (stop_matcher.stopped()) finish = "stop";
                else if (client_ok) {
                    const std::string tail = stop_matcher.flush();
                    if (!tail.empty()) client_ok = send_all(cfd, chunks.delta(tail));
                }
                if (client_ok) {
                    (void)send_all(cfd, chunks.finish(finish, metrics, req.include_usage));
                }
            } else {
                std::string full_text;
                std::string finish = cb.generate
                    ? cb.generate(
                          /*is_chat=*/false, no_msgs, req.prompt, req.max_tokens,
                          [&](std::string_view fresh) -> bool {
                              if (fresh.empty()) return true;
                              auto sr = stop_matcher.push(fresh);
                              full_text += sr.emit;
                              return !sr.stopped;
                          },
                          metrics)
                    : "error";
                if (stop_matcher.stopped()) finish = "stop";
                else full_text += stop_matcher.flush();
                send_json(cfd, 200, "OK", format_text_completion_json(cid, req.model, full_text, finish, metrics));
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
};

inline bool parse_batch_prompt_jsonl_line(std::string_view line, BatchPromptItem& out) {
    out = BatchPromptItem{};
    std::string_view prompt, id, chat, limit;
    if (!openai::read_request(line, {{"prompt", prompt}, {"id", id}, {"chat", chat}, {"max_tokens", limit}})) return false;
    if (id.starts_with('"') && !openai::read_string(id, out.id)) return false;
    if (!chat.empty()) out.chat = chat == "true";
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
        << "\"output_text\":\"" << serve_sse::json_escape(r.output_text) << "\""
        << "}";
    return oss.str();
}

} // namespace strata::kfd::http_serve
