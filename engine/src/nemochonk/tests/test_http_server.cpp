#include "nemochonk_http_server.hpp"
#include "nemochonk_tekken_tokenizer.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace strata::nemochonk;

struct RawHttpReply {
  int status_code = 0;
  std::string headers;
  std::string body;
  std::string raw;
};

int connect_loopback(uint16_t port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  assert(fd >= 0);

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  const int pton = ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  assert(pton == 1);

  if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

bool send_all_ignore_epipe(int fd, std::string_view data) {
  size_t sent = 0U;
  while (sent < data.size()) {
#if defined(MSG_NOSIGNAL)
    const int flags = MSG_NOSIGNAL;
#else
    const int flags = 0;
#endif
    const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, flags);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

RawHttpReply send_raw_request(uint16_t port, std::string_view raw_req) {
  const int fd = connect_loopback(port);
  assert(fd >= 0);

  (void)send_all_ignore_epipe(fd, raw_req);

  std::string response;
  char buf[4096];
  while (true) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (n == 0) break;
    response.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);

  RawHttpReply out{};
  out.raw = response;
  const size_t sep = response.find("\r\n\r\n");
  assert(sep != std::string::npos);
  out.headers = response.substr(0U, sep);
  out.body = response.substr(sep + 4U);

  // Parse HTTP/1.1 <code> ...
  const size_t sp1 = out.headers.find(' ');
  assert(sp1 != std::string::npos);
  const size_t sp2 = out.headers.find(' ', sp1 + 1U);
  assert(sp2 != std::string::npos);
  uint64_t code = 0ULL;
  const bool ok = http_detail::parse_u64_strict(
      std::string_view(out.headers.data() + sp1 + 1U, sp2 - sp1 - 1U), 100ULL, 599ULL, code);
  assert(ok);
  out.status_code = static_cast<int>(code);
  return out;
}

RawHttpReply http_get(uint16_t port, std::string_view path) {
  std::string req = "GET " + std::string(path) +
                    " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
  return send_raw_request(port, req);
}

RawHttpReply http_post_json(uint16_t port, std::string_view path, std::string_view json_body) {
  std::string req = "POST " + std::string(path) +
                    " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                    std::to_string(json_body.size()) + "\r\nConnection: close\r\n\r\n";
  req.append(json_body.data(), json_body.size());
  return send_raw_request(port, req);
}

http_detail::JsonValue parse_json_or_fail(std::string_view body) {
  http_detail::JsonValue v;
  std::string err;
  http_detail::MiniJsonParser p(body);
  const bool ok = p.parse(v, &err);
  if (!ok) {
    std::cerr << "JSON parse failed: " << err << " | body=" << body << "\n";
  }
  assert(ok);
  return v;
}

} // namespace

int main() {
  TekkenTokenizer tokenizer;
  tokenizer.init_synthetic();

  HttpServerConfig cfg{};
  cfg.host = "127.0.0.1";
  cfg.port = 0; // Ephemeral port for loopback integration test
  cfg.model = std::string(kModelName);
  cfg.arch = "nemochonk_95b";
  cfg.ready = true;
  cfg.zero_ssd_feasible = true;
  cfg.vram_mib = 14800ULL;
  cfg.ram_mib = 28672ULL;
  cfg.max_context = 131072U;
  cfg.mtp_max = 2U;

  HttpServerCallbacks cbs{};
  cbs.count_tokens = [&tokenizer](const HttpCountTokensRequest& req) -> uint64_t {
    std::string combined = req.system;
    for (const auto& m : req.messages) {
      combined += m.role;
      combined += ":";
      combined += m.content;
      combined += "\n";
    }
    return static_cast<uint64_t>(tokenizer.encode(combined, /*add_bos=*/true, /*add_eos=*/false).size());
  };

  cbs.chat_completion = [](const HttpChatRequest& req) -> HttpChatResult {
    HttpChatResult res{};
    res.prompt_tokens = 21U;
    res.completion_tokens = 14U;
    if (req.has_tools) {
      res.reasoning_content = "Calling weather lookup tool.";
      res.content = "";
      res.tool_calls.push_back(HttpToolCall{
          0U, "call_weather_1", "function", "get_weather", "{\"city\":\"Miyazaki\"}"});
      res.finish_reason = "tool_calls";
    } else {
      res.reasoning_content = "Step 1: verify arithmetic.";
      res.content = "The answer is 42.";
      res.finish_reason = "stop";
    }
    return res;
  };

  cbs.chat_stream = [](const HttpChatRequest& req, const HttpChatStreamEmitFn& emit) {
    HttpStreamDelta d1{};
    d1.reasoning_content = "Thinking...";
    if (!emit(d1)) return;
    if (req.messages.back().content == "throw") throw std::runtime_error("internal details");
    if (req.messages.back().content == "eof") return;

    if (req.has_tools) {
      HttpStreamDelta d2{};
      d2.tool_calls.push_back(HttpToolCall{
          0U, "call_stream_1", "function", "search_docs", "{\"q\":\"strata\"}"});
      if (!emit(d2)) return;

      HttpStreamDelta fin{};
      fin.finish_reason = "tool_calls";
      (void)emit(fin);
    } else {
      HttpStreamDelta d2{};
      d2.content = "Hello ";
      if (!emit(d2)) return;

      HttpStreamDelta d3{};
      d3.content = "Strata!";
      if (!emit(d3)) return;

      HttpStreamDelta fin{};
      fin.finish_reason = "stop";
      (void)emit(fin);
    }
  };

  NemoChonkHttpServer server(cfg, cbs);
  std::string bind_err;
  assert(server.bind_and_listen(&bind_err));
  const uint16_t port = server.bound_port();
  assert(port != 0U);
  assert(server.is_listening());

  std::thread server_thread([&server]() {
    std::string serve_err;
    const bool ok = server.serve(&serve_err);
    assert(ok);
  });

  // Wait until accept loop is running.
  for (int i = 0; i < 100 && !server.is_running(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  assert(server.is_running());

  // 1. GET /health
  {
    const auto rep = http_get(port, "/health");
    assert(rep.status_code == 200);
    assert(rep.body == "{\"status\":\"ok\",\"synthetic\":true}");
  }

  // 2. GET /v1/status
  {
    const auto rep = http_get(port, "/v1/status");
    assert(rep.status_code == 200);
    const auto j = parse_json_or_fail(rep.body);
    assert(j.find("service") != nullptr && j.find("service")->str_val == "strata");
    assert(j.find("ready") != nullptr && j.find("ready")->bool_val == true);
    assert(j.find("synthetic")->bool_val);
    assert(!j.find("loaded")->bool_val);
    assert(j.find("model") != nullptr && j.find("model")->str_val == "NemoChonk-Nano-95B-A7B-Preview");
    assert(j.find("arch") != nullptr && j.find("arch")->str_val == "nemochonk_95b");
    assert(j.find("zero_ssd_feasible") != nullptr && j.find("zero_ssd_feasible")->bool_val == true);
    assert(j.find("vram_mib") != nullptr && j.find("vram_mib")->raw_number == "14800");
    assert(j.find("ram_mib") != nullptr && j.find("ram_mib")->raw_number == "28672");
    assert(j.find("max_context") != nullptr && j.find("max_context")->raw_number == "131072");
    assert(j.find("mtp_max") != nullptr && j.find("mtp_max")->raw_number == "2");
    assert(j.find("active_requests") != nullptr && j.find("active_requests")->raw_number == "0");
  }

  // 3. GET /v1/models
  {
    const auto rep = http_get(port, "/v1/models");
    assert(rep.status_code == 200);
    const auto j = parse_json_or_fail(rep.body);
    assert(j.find("object") != nullptr && j.find("object")->str_val == "list");
    const auto* data = j.find("data");
    assert(data != nullptr && data->kind == http_detail::JsonValue::Kind::Array && data->arr_val.size() == 1U);
    assert(data->arr_val[0].find("synthetic")->bool_val);
    assert(data->arr_val[0].find("id")->str_val == "NemoChonk-Nano-95B-A7B-Preview");
  }

  // 4. POST /v1/messages/count_tokens (Strata Desktop context-fit.mjs contract)
  {
    const std::string payload =
        "{\"model\":\"NemoChonk-Nano-95B-A7B-Preview\","
        "\"messages\":[{\"role\":\"user\",\"content\":\"Hello Strata Desktop!\"}]}";
    const auto rep = http_post_json(port, "/v1/messages/count_tokens", payload);
    assert(rep.status_code == 200);
    const auto j = parse_json_or_fail(rep.body);
    const auto* itok = j.find("input_tokens");
    assert(itok != nullptr && itok->kind == http_detail::JsonValue::Kind::Number);
    uint64_t parsed_count = 0ULL;
    assert(http_detail::parse_u64_strict(itok->raw_number, 1ULL, 100000ULL, parsed_count));
    const uint64_t expected = static_cast<uint64_t>(
        tokenizer.encode("user:Hello Strata Desktop!\n", /*add_bos=*/true, /*add_eos=*/false).size());
    assert(parsed_count == expected);
  }

  // 5. POST /v1/chat/completions (non-streaming JSON with reasoning_content)
  {
    const std::string payload =
        "{\"model\":\"NemoChonk-Nano-95B-A7B-Preview\","
        "\"messages\":[{\"role\":\"user\",\"content\":\"What is 6*7?\"}],\"stream\":false}";
    const auto rep = http_post_json(port, "/v1/chat/completions", payload);
    assert(rep.status_code == 200);
    const auto j = parse_json_or_fail(rep.body);
    assert(j.find("object")->str_val == "chat.completion");
    const auto& choice0 = j.find("choices")->arr_val[0];
    assert(choice0.find("finish_reason")->str_val == "stop");
    const auto* msg = choice0.find("message");
    assert(msg->find("role")->str_val == "assistant");
    assert(msg->find("reasoning_content")->str_val == "Step 1: verify arithmetic.");
    assert(msg->find("content")->str_val == "The answer is 42.");
  }

  // 6. POST /v1/chat/completions (non-streaming JSON with tool_calls)
  {
    const std::string payload =
        "{\"model\":\"NemoChonk-Nano-95B-A7B-Preview\","
        "\"messages\":[{\"role\":\"user\",\"content\":\"Weather in Miyazaki?\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}],"
        "\"stream\":false}";
    const auto rep = http_post_json(port, "/v1/chat/completions", payload);
    assert(rep.status_code == 200);
    const auto j = parse_json_or_fail(rep.body);
    const auto& choice0 = j.find("choices")->arr_val[0];
    assert(choice0.find("finish_reason")->str_val == "tool_calls");
    const auto* msg = choice0.find("message");
    assert(msg->find("reasoning_content")->str_val == "Calling weather lookup tool.");
    const auto* tcs = msg->find("tool_calls");
    assert(tcs != nullptr && tcs->kind == http_detail::JsonValue::Kind::Array && tcs->arr_val.size() == 1U);
    assert(tcs->arr_val[0].find("id")->str_val == "call_weather_1");
    assert(tcs->arr_val[0].find("function")->find("name")->str_val == "get_weather");
  }

  for (const auto* stream: {"false","true"}) {
    const auto p=std::string(R"({"messages":[{"role":"user","content":"hi"}],"tools":[{}],"tool_choice":"none","stream":)") + stream + "}";
    const auto rep=http_post_json(port,"/v1/chat/completions",p);
    assert(rep.status_code==200 && rep.body.find("\"tool_calls\"")==std::string::npos);
  }

  // 7. POST /v1/chat/completions (SSE streaming with reasoning_content + content)
  {
    const std::string payload =
        "{\"model\":\"NemoChonk-Nano-95B-A7B-Preview\","
        "\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}],\"stream\":true}";
    const auto rep = http_post_json(port, "/v1/chat/completions", payload);
    assert(rep.status_code == 200);
    assert(rep.headers.find("Content-Type: text/event-stream") != std::string::npos);
    assert(rep.body.find("\"role\":\"assistant\"") != std::string::npos);
    assert(rep.body.find("\"reasoning_content\":\"Thinking...\"") != std::string::npos);
    assert(rep.body.find("\"content\":\"Hello \"") != std::string::npos);
    assert(rep.body.find("\"content\":\"Strata!\"") != std::string::npos);
    assert(rep.body.find("\"finish_reason\":\"stop\"") != std::string::npos);
    assert(rep.body.find("data: [DONE]\n\n") != std::string::npos);
  }

  // 8. POST /v1/chat/completions (SSE streaming with tool_calls)
  {
    const std::string payload =
        "{\"model\":\"NemoChonk-Nano-95B-A7B-Preview\","
        "\"messages\":[{\"role\":\"user\",\"content\":\"Search docs\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"search_docs\"}}],"
        "\"stream\":true}";
    const auto rep = http_post_json(port, "/v1/chat/completions", payload);
    assert(rep.status_code == 200);
    assert(rep.headers.find("Content-Type: text/event-stream") != std::string::npos);
    assert(rep.body.find("\"tool_calls\":[") != std::string::npos);
    assert(rep.body.find("\"name\":\"search_docs\"") != std::string::npos);
    assert(rep.body.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
    assert(rep.body.find("data: [DONE]\n\n") != std::string::npos);
  }

  // Truncated and exception-terminated streams must never imply a valid completion.
  for (std::string_view msg : {"throw", "eof"}) {
    const auto rep = http_post_json(port, "/v1/chat/completions",
        std::string(R"({"stream":true,"messages":[{"role":"user","content":")") + std::string(msg) + R"("}]})");
    assert(rep.status_code == 200);
    assert(rep.headers.find("X-Strata-Synthetic: true") != std::string::npos);
    assert(rep.body.find("\"error\"") != std::string::npos);
    assert(rep.body.find("data: [DONE]") == std::string::npos);
    assert(rep.body.find("\"finish_reason\":\"stop\"") == std::string::npos);
    assert(rep.body.find("internal details") == std::string::npos);
  }
  assert(http_detail::parse_headers("GET /health HTTP/1.0", 0).ok);

  // 9. 4 MiB body rejection -> 413 Payload Too Large
  {
    const size_t over_cap = kHttpMaxRequestBodyBytes + 1U;
    const std::string req =
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: " + std::to_string(over_cap) + "\r\n"
        "Connection: close\r\n\r\n";
    const auto rep = send_raw_request(port, req);
    assert(rep.status_code == 413);
    assert(rep.headers.find("413 Payload Too Large") != std::string::npos);
  }

  // 10. NUL-byte rejection -> 400 Bad Request (in headers and in body)
  {
    std::string bad_hdr = "GET /health";
    bad_hdr.push_back('\0');
    bad_hdr += " HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    const auto rep1 = send_raw_request(port, bad_hdr);
    assert(rep1.status_code == 400);

    std::string bad_body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi";
    bad_body.push_back('\0');
    bad_body += "\"}]}";
    const auto rep2 = http_post_json(port, "/v1/chat/completions", bad_body);
    assert(rep2.status_code == 400);
  }

  // 11. 404 Not Found & 405 Method Not Allowed
  {
    const auto rep404 = http_get(port, "/v1/does_not_exist");
    assert(rep404.status_code == 404);
    const auto j404 = parse_json_or_fail(rep404.body);
    assert(j404.find("error") != nullptr);

    const auto rep405 = http_post_json(port, "/health", "{}");
    assert(rep405.status_code == 405);
  }

  // 12. Clean atomic graceful shutdown
  server.stop();
  server_thread.join();
  assert(!server.is_running());
  assert(!server.is_listening());
  assert(server.active_requests() == 0ULL);

  // Confirm port is no longer accepting connections.
  const int post_fd = connect_loopback(port);
  assert(post_fd < 0);

  std::cout << "test_http_server: ALL TESTS PASSED (bound ephemeral port " << port << ")\n";
  return 0;
}
