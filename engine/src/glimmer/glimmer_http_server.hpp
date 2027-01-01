#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Zero-Dependency POSIX HTTP/1.1 + SSE Chunked Server
//
// Security-hardened local server wired to GlimmerHttpRouter:
//   - Loopback default (127.0.0.1), SO_REUSEADDR, ephemeral port = 0 support
//   - kMaxHeaderBytes = 16 KiB (HTTP 431), kMaxBodyBytes = 4 MiB (HTTP 413)
//   - Strict Content-Length parsing + anti-smuggling (TE + CL -> HTTP 400)
//   - SO_RCVTIMEO / SO_SNDTIMEO (HTTP 408), MSG_NOSIGNAL (no SIGPIPE crash)
//   - Real HTTP/1.1 Transfer-Encoding: chunked for text/event-stream (SSE)
//   - Graceful shutdown via poll() + std::atomic<bool> / sig_atomic_t
// ============================================================================

#include "glimmer_serve.hpp"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <chrono>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace strata::glimmer::http {

inline constexpr size_t kMaxHeaderBytes = 16ULL * 1024ULL;       // 16 KiB -> 431
inline constexpr size_t kMaxBodyBytes = 4ULL * 1024ULL * 1024ULL; // 4 MiB -> 413
inline constexpr int kDefaultSocketTimeoutSec = 10;

struct PosixServerConfig {
  std::string host = "127.0.0.1";
  uint16_t port = 8080U;
  int backlog = 32;
  int io_timeout_sec = kDefaultSocketTimeoutSec;
  uint64_t sse_keepalive_interval_ms = 1000ULL;
  int poll_interval_ms = 50;
  // Transport admission policy, not a context limit. Operators serving long
  // tool histories can raise it without recompiling the router.
  size_t max_body_bytes = kMaxBodyBytes;
};

namespace detail {

[[nodiscard]] inline std::string to_lower_ascii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

[[nodiscard]] inline bool ascii_iequal(std::string_view key, std::string_view lower) noexcept {
  if (key.size() != lower.size()) return false;
  for (size_t i = 0; i < key.size(); ++i) {
    char c = key[i];
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a'-'A'));
    if (c != lower[i]) return false;
  }
  return true;
}

[[nodiscard]] inline std::string_view trim_ows(std::string_view s) noexcept {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
  return s;
}

[[nodiscard]] inline bool parse_strict_u64(std::string_view s, uint64_t& out) noexcept {
  if (s.empty()) return false;
  uint64_t val = 0ULL;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
    const uint64_t digit = static_cast<uint64_t>(c - '0');
    if (val > (std::numeric_limits<uint64_t>::max() - digit) / 10ULL) return false;
    val = val * 10ULL + digit;
  }
  out = val;
  return true;
}

[[nodiscard]] inline std::string_view http_reason_phrase(int status) noexcept {
  switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 413: return "Payload Too Large";
    case 431: return "Request Header Fields Too Large";
    default:  return "Internal Server Error";
  }
}

[[nodiscard]] inline std::string format_chunked_sse(std::string_view sse_body) {
  // Emit each SSE event frame ("...\n\n") as its own HTTP/1.1 chunk for live streaming.
  std::string out;
  size_t pos = 0U;
  auto append_chunk = [&](std::string_view chunk) {
    if (chunk.empty()) return;
    char hex[32];
    const int n = std::snprintf(hex, sizeof(hex), "%zx\r\n", chunk.size());
    if (n > 0) {
      out.append(hex, static_cast<size_t>(n));
      out.append(chunk.data(), chunk.size());
      out.append("\r\n");
    }
  };
  while (pos < sse_body.size()) {
    const size_t sep = sse_body.find("\n\n", pos);
    if (sep == std::string_view::npos) {
      append_chunk(sse_body.substr(pos));
      break;
    }
    append_chunk(sse_body.substr(pos, (sep + 2U) - pos));
    pos = sep + 2U;
  }
  out.append("0\r\n\r\n");
  return out;
}

[[nodiscard]] inline std::string response_header(const HttpResponse& resp) {
  const bool is_sse = (resp.content_type == "text/event-stream");
  std::string wire;
  wire.reserve(256U);
  wire += "HTTP/1.1 " + std::to_string(resp.status_code) + " " +
          std::string(http_reason_phrase(resp.status_code)) + "\r\n";
  wire += "Content-Type: " + resp.content_type + "\r\n";
  wire += "X-Content-Type-Options: nosniff\r\n";
  wire += "Connection: close\r\n";
  if (is_sse) {
    wire += "Cache-Control: no-cache\r\n";
    wire += "X-Accel-Buffering: no\r\n";
    wire += "Transfer-Encoding: chunked\r\n\r\n";
  } else {
    wire += "Content-Length: " + std::to_string(resp.body.size()) + "\r\n\r\n";
  }
  return wire;
}
[[nodiscard]] inline std::string serialize_http_response(const HttpResponse& resp) {
  auto wire = response_header(resp);
  if (resp.content_type == "text/event-stream") wire += format_chunked_sse(resp.body);
  else wire += resp.body;
  return wire;
}

}  // namespace detail

class GlimmerPosixHttpServer {
 public:
  GlimmerPosixHttpServer(GlimmerHttpRouter& router, PosixServerConfig cfg = {})
      : router_(router), cfg_(std::move(cfg)) {}

  ~GlimmerPosixHttpServer() { stop_and_close(); }

  GlimmerPosixHttpServer(const GlimmerPosixHttpServer&) = delete;
  GlimmerPosixHttpServer& operator=(const GlimmerPosixHttpServer&) = delete;

  [[nodiscard]] bool bind_and_listen(std::string& err) {
#if defined(__unix__) || defined(__APPLE__)
    stop_and_close();
    const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
      err = "socket() failed";
      return false;
    }
    listen_fd_.store(lfd, std::memory_order_release);
    int opt = 1;
    (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg_.port);
    if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
      err = "invalid IPv4 bind host: " + cfg_.host;
      stop_and_close();
      return false;
    }
    if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      err = "bind() failed on " + cfg_.host + ":" + std::to_string(cfg_.port);
      stop_and_close();
      return false;
    }
    if (::listen(lfd, cfg_.backlog) != 0) {
      err = "listen() failed";
      stop_and_close();
      return false;
    }

    sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    if (::getsockname(lfd, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
      bound_port_ = ntohs(bound.sin_port);
    } else {
      bound_port_ = cfg_.port;
    }
    stop_requested_.store(false, std::memory_order_release);
    return true;
#else
    err = "POSIX HTTP server is only supported on Unix/Linux/macOS hosts";
    return false;
#endif
  }

  void request_stop() noexcept {
    stop_requested_.store(true, std::memory_order_release);
#if defined(__unix__) || defined(__APPLE__)
    const int fd = listen_fd_.load(std::memory_order_acquire);
    if (fd >= 0) {
      (void)::shutdown(fd, SHUT_RDWR);
    }
#endif
  }

  [[nodiscard]] uint16_t bound_port() const noexcept { return bound_port_; }
  [[nodiscard]] bool is_listening() const noexcept {
    return listen_fd_.load(std::memory_order_acquire) >= 0;
  }

  void serve_loop(volatile std::sig_atomic_t* external_stop_flag = nullptr) {
#if defined(__unix__) || defined(__APPLE__)
    struct ScopedFd {
      int fd = -1;
      ~ScopedFd() {
        if (fd >= 0) ::close(fd);
      }
    };
    while (listen_fd_.load(std::memory_order_acquire) >= 0 &&
           !stop_requested_.load(std::memory_order_acquire) &&
           (external_stop_flag == nullptr || *external_stop_flag == 0)) {
      const int lfd = listen_fd_.load(std::memory_order_acquire);
      if (lfd < 0) break;
      pollfd pfd{};
      pfd.fd = lfd;
      pfd.events = POLLIN;
      const int pr = ::poll(&pfd, 1, cfg_.poll_interval_ms);
      if (pr <= 0) continue;
      if ((pfd.revents & POLLIN) == 0) continue;

      sockaddr_in peer{};
      socklen_t plen = sizeof(peer);
      const int client_fd = ::accept(lfd, reinterpret_cast<sockaddr*>(&peer), &plen);
      if (client_fd < 0) continue;
      ScopedFd guard{client_fd};
      try {
        handle_client_fd(client_fd);
      } catch (const std::bad_alloc&) {
        static constexpr std::string_view kOomResp =
            "HTTP/1.1 503 Service Unavailable\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 25\r\n"
            "Connection: close\r\n\r\n"
            "{\"error\":\"out_of_memory\"}";
        (void)send_all(client_fd, kOomResp);
      }
    }
#else
    (void)external_stop_flag;
#endif
  }

  void stop_and_close() noexcept {
    stop_requested_.store(true, std::memory_order_release);
#if defined(__unix__) || defined(__APPLE__)
    const int fd = listen_fd_.exchange(-1, std::memory_order_acq_rel);
    if (fd >= 0) {
      ::close(fd);
    }
#endif
    bound_port_ = 0U;
  }

 private:
#if defined(__unix__) || defined(__APPLE__)
  static bool send_iov_all(int fd, struct iovec* iov, int iovcnt) noexcept {
    const int flags =
#ifdef MSG_NOSIGNAL
        MSG_NOSIGNAL
#else
        0
#endif
        ;
    int idx = 0;
    while (idx < iovcnt) {
      if (iov[idx].iov_len == 0U) { ++idx; continue; }
      msghdr msg{};
      msg.msg_iov = iov + idx;
      msg.msg_iovlen = static_cast<size_t>(iovcnt - idx);
      const ssize_t n = ::sendmsg(fd, &msg, flags);
      if (n <= 0) {
        if (n < 0 && errno == EINTR) continue;
        return false;
      }
      size_t rem = static_cast<size_t>(n);
      while (idx < iovcnt && rem > 0U) {
        if (rem >= iov[idx].iov_len) {
          rem -= iov[idx].iov_len;
          ++idx;
        } else {
          iov[idx].iov_base = static_cast<char*>(iov[idx].iov_base) + rem;
          iov[idx].iov_len -= rem;
          rem = 0U;
        }
      }
    }
    return true;
  }

  static bool send_all(int fd, std::string_view data) noexcept {
    size_t sent = 0U;
    while (sent < data.size()) {
      const int flags =
#ifdef MSG_NOSIGNAL
          MSG_NOSIGNAL
#else
          0
#endif
          ;
      const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, flags);
      if (n <= 0) {
        if (n < 0 && errno == EINTR) continue;
        return false;
      }
      sent += static_cast<size_t>(n);
    }
    return true;
  }

  void handle_client_fd(int fd) {
    const int timeout_sec = std::max(1, cfg_.io_timeout_sec);
    timeval tv{};
    tv.tv_sec = timeout_sec;
    tv.tv_usec = 0;
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int nodelay = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    const auto req_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);

    std::string raw;
    raw.reserve(2048U);
    char buf[4096];
    size_t header_end = std::string::npos;

    // 1. Read HTTP request headers up to kMaxHeaderBytes
    while (header_end == std::string::npos) {
      if (std::chrono::steady_clock::now() > req_deadline) {
        (void)send_all(fd, detail::serialize_http_response(
                               {408, "application/json", "{\"error\":\"request_deadline_exceeded\"}"}));
        return;
      }
      const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
      if (n < 0) {
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
          (void)send_all(fd, detail::serialize_http_response(
                                 {408, "application/json", "{\"error\":\"request_timeout\"}"}));
        }
        return;
      }
      if (n == 0) return;
      const size_t prior = raw.size();
      raw.append(buf, static_cast<size_t>(n));
      header_end = raw.find("\r\n\r\n", prior > 3U ? prior - 3U : 0U);
      // The separator can straddle receives. Only the fields, not a partial
      // delimiter, count toward the same cap used after finding it.
      if (header_end == std::string::npos && raw.size() > kMaxHeaderBytes + 3U) {
        (void)send_all(fd, detail::serialize_http_response(
                               {431, "application/json", "{\"error\":\"headers_too_large\"}"}));
        return;
      }
    }
    if (header_end > kMaxHeaderBytes) {
      (void)send_all(fd, detail::serialize_http_response(
                             {431, "application/json", "{\"error\":\"headers_too_large\"}"}));
      return;
    }

    // 2. Parse request line: METHOD SP TARGET SP HTTP/1.x
    const std::string_view hdr_block(raw.data(), header_end);
    const size_t first_crlf = hdr_block.find("\r\n");
    const std::string_view req_line =
        (first_crlf == std::string_view::npos) ? hdr_block : hdr_block.substr(0, first_crlf);
    const size_t sp1 = req_line.find(' ');
    const size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos
                                                       : req_line.find(' ', sp1 + 1U);
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) {
      (void)send_all(fd, detail::serialize_http_response(
                             {400, "application/json", "{\"error\":\"malformed_request_line\"}"}));
      return;
    }
    const std::string_view method = req_line.substr(0, sp1);
    std::string_view target = req_line.substr(sp1 + 1U, sp2 - (sp1 + 1U));
    const std::string_view http_ver = req_line.substr(sp2 + 1U);
    if (http_ver != "HTTP/1.1" && http_ver != "HTTP/1.0") {
      (void)send_all(fd, detail::serialize_http_response(
                             {400, "application/json", "{\"error\":\"invalid_http_version\"}"}));
      return;
    }
    if (target.empty()) {
      (void)send_all(fd, detail::serialize_http_response(
                             {400, "application/json", "{\"error\":\"malformed_request_target\"}"}));
      return;
    }
    for (unsigned char ch : target) {
      if (ch < 0x21U || ch == 0x7FU) {
        (void)send_all(fd, detail::serialize_http_response(
                               {400, "application/json", "{\"error\":\"malformed_request_target\"}"}));
        return;
      }
    }
    const size_t qpos = target.find('?');
    if (qpos != std::string_view::npos) target = target.substr(0, qpos);

    if (method != "GET" && method != "POST") {
      (void)send_all(fd, detail::serialize_http_response(
                             {405, "application/json", "{\"error\":\"method_not_allowed\"}"}));
      return;
    }

    // 3. Parse headers with strict anti-smuggling checks
    bool has_cl = false;
    bool has_te = false;
    uint64_t content_length = 0ULL;
    size_t pos = (first_crlf == std::string_view::npos) ? hdr_block.size() : (first_crlf + 2U);
    while (pos < hdr_block.size()) {
      const size_t next = hdr_block.find("\r\n", pos);
      const std::string_view line =
          (next == std::string_view::npos) ? hdr_block.substr(pos) : hdr_block.substr(pos, next - pos);
      pos = (next == std::string_view::npos) ? hdr_block.size() : (next + 2U);
      const size_t colon = line.find(':');
      if (colon == std::string_view::npos) {
        (void)send_all(fd, detail::serialize_http_response(
                               {400, "application/json", "{\"error\":\"malformed_header\"}"}));
        return;
      }
      const std::string_view raw_key = line.substr(0, colon);
      bool bad_key = raw_key.empty();
      for (unsigned char ch : raw_key) {
        if (ch <= 0x20U || ch == 0x7FU) {
          bad_key = true;
          break;
        }
      }
      if (bad_key) {
        (void)send_all(fd, detail::serialize_http_response(
                               {400, "application/json", "{\"error\":\"invalid_header_name\"}"}));
        return;
      }

      const std::string_view val = detail::trim_ows(line.substr(colon + 1U));
      if (detail::ascii_iequal(raw_key, "content-length")) {
        uint64_t parsed = 0ULL;
        if (!detail::parse_strict_u64(val, parsed)) {
          (void)send_all(fd, detail::serialize_http_response(
                                 {400, "application/json", "{\"error\":\"invalid_content_length\"}"}));
          return;
        }
        if (has_cl && parsed != content_length) {
          (void)send_all(fd, detail::serialize_http_response(
                                 {400, "application/json", "{\"error\":\"conflicting_content_length\"}"}));
          return;
        }
        has_cl = true;
        content_length = parsed;
      } else if (detail::ascii_iequal(raw_key, "transfer-encoding")) {
        has_te = true;
      }
    }

    // Reject TE+CL request smuggling and unsupported Transfer-Encoding request bodies
    if (has_te) {
      (void)send_all(fd, detail::serialize_http_response(
                             {400, "application/json",
                              "{\"error\":\"transfer_encoding_not_supported\"}"}));
      return;
    }
    if (content_length > cfg_.max_body_bytes) {
      (void)send_all(fd, detail::serialize_http_response(
                             {413, "application/json", "{\"error\":\"payload_too_large\"}"}));
      return;
    }

    // 4. Read exact Content-Length body bytes
    const size_t body_start = header_end + 4U;
    const size_t expected = static_cast<size_t>(content_length);
    std::string_view body = std::string_view(raw).substr(body_start, expected);
    std::string assembled;
    if (body.size() < expected) {
      assembled.reserve(expected);
      assembled.assign(body);
    }
    while (body.size() < expected) {
      if (std::chrono::steady_clock::now() > req_deadline) {
        (void)send_all(fd, detail::serialize_http_response(
                               {408, "application/json", "{\"error\":\"request_deadline_exceeded\"}"}));
        return;
      }
      const size_t remain = static_cast<size_t>(content_length) - body.size();
      const ssize_t n = ::recv(fd, buf, std::min(sizeof(buf), remain), 0);
      if (n < 0) {
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
          (void)send_all(fd, detail::serialize_http_response(
                                 {408, "application/json", "{\"error\":\"body_timeout\"}"}));
        }
        return;
      }
      if (n == 0) {
        (void)send_all(fd, detail::serialize_http_response(
                               {400, "application/json", "{\"error\":\"truncated_body\"}"}));
        return;
      }
      assembled.append(buf, static_cast<size_t>(n));
      body = assembled;
    }

    // 5. Dispatch through GlimmerHttpRouter and serialize HTTP/1.1 response
    // Wave s11p39: Use strict JSON boolean lookup instead of naive substring match.
    if (method == "POST" && target == "/v1/chat/completions" &&
        router_.has_inference_engine() &&
        strata::glimmer::detail::json_extract_bool(body, "stream").value_or(false)) {
      const std::string hdr =
          "HTTP/1.1 200 OK\r\n"
          "Content-Type: text/event-stream\r\n"
          "X-Content-Type-Options: nosniff\r\n"
          "Cache-Control: no-cache\r\n"
          "X-Accel-Buffering: no\r\n"
          "Connection: close\r\n"
          "Transfer-Encoding: chunked\r\n\r\n";
      if (!send_all(fd, hdr)) return;
      std::mutex send_mu;
      std::atomic<bool> stream_done{false};
      std::atomic<bool> saw_frame{false};
      std::atomic<bool> client_alive{true};
      std::condition_variable ka_cv;
      auto send_chunk_locked = [&](std::string_view frame) -> bool {
        if (frame.empty()) return true;
        char hex[32];
        const int hlen = std::snprintf(hex, sizeof(hex), "%zx\r\n", frame.size());
        if (hlen <= 0) return false;
        // Wave s11p39/s11p60: Single scatter-gather sendmsg per SSE chunk (3 syscalls -> 1).
        static constexpr char kCrlf[2] = {'\r', '\n'};
        struct iovec iov[3];
        iov[0].iov_base = hex;
        iov[0].iov_len = static_cast<size_t>(hlen);
        iov[1].iov_base = const_cast<char*>(frame.data());
        iov[1].iov_len = frame.size();
        iov[2].iov_base = const_cast<char*>(kCrlf);
        iov[2].iov_len = 2U;
        const bool ok = send_iov_all(fd, iov, 3);
        if (!ok) client_alive.store(false, std::memory_order_relaxed);
        return ok;
      };
      auto send_chunk = [&](std::string_view frame) -> bool {
        std::lock_guard<std::mutex> lk(send_mu);
        saw_frame.store(true, std::memory_order_relaxed);
        return send_chunk_locked(frame);
      };
      // Wave s11p51 (RedStrata 21ce403b): emit ": keepalive\n\n" during long prefills.
      const uint64_t ka_ms = std::max<uint64_t>(1ULL, cfg_.sse_keepalive_interval_ms);
      std::thread ka_thread([&]() {
        std::unique_lock<std::mutex> lk(send_mu);
        while (!stream_done.load(std::memory_order_acquire) &&
               client_alive.load(std::memory_order_relaxed)) {
          saw_frame.store(false, std::memory_order_relaxed);
          if (ka_cv.wait_for(lk, std::chrono::milliseconds(ka_ms), [&]() {
                return stream_done.load(std::memory_order_acquire) ||
                       !client_alive.load(std::memory_order_relaxed);
              })) {
            break;
          }
          if (!saw_frame.load(std::memory_order_relaxed)) {
            if (!send_chunk_locked(std::string_view(": keepalive\n\n"))) {
              break;
            }
          }
        }
      });
      struct KeepaliveJoinGuard {
        std::mutex& mu;
        std::atomic<bool>& done;
        std::condition_variable& cv;
        std::thread& th;
        void stop_and_join() {
          {
            std::lock_guard<std::mutex> lk(mu);
            done.store(true, std::memory_order_release);
          }
          cv.notify_all();
          if (th.joinable()) th.join();
        }
        ~KeepaliveJoinGuard() { stop_and_join(); }
      } ka_guard{send_mu, stream_done, ka_cv, ka_thread};
      (void)router_.handle_chat_completions_stream(body, send_chunk);
      // Join keepalive thread BEFORE emitting final HTTP/1.1 chunk terminator to prevent framing race.
      ka_guard.stop_and_join();
      if (client_alive.load(std::memory_order_relaxed)) {
        (void)send_all(fd, "0\r\n\r\n");
      }
      return;
    }
    const HttpResponse resp = router_.handle(method, target, body);
    if (resp.content_type == "text/event-stream") {
      (void)send_all(fd, detail::serialize_http_response(resp));
    } else {
      const std::string hdr = detail::response_header(resp);
      struct iovec vec[2] = {{const_cast<char*>(hdr.data()),hdr.size()},
                             {const_cast<char*>(resp.body.data()),resp.body.size()}};
      (void)send_iov_all(fd, vec, 2);
    }
  }
#endif

  GlimmerHttpRouter& router_;
  PosixServerConfig cfg_;
  std::atomic<int> listen_fd_{-1};
  uint16_t bound_port_ = 0U;
  std::atomic<bool> stop_requested_{false};
};

}  // namespace strata::glimmer::http
