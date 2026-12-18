#include "nemochonk_test_util.hpp"
// engine/src/nemochonk/tests/test_nemochonk_serve.cpp
// Standalone unit tests for nemochonk_serve.hpp (HTTP/1.1 parser hardening,
// 4 MiB payload cap, OpenAI-compatible JSON/SSE endpoints, dual TTFT,
// sampling audit warnings, and strict custom-quant/numeric parsing).

#include "nemochonk_serve.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

using namespace strata::nemochonk;

namespace {

std::string make_post_http(std::string_view path, std::string_view body) {
  return "POST " + std::string(path) +
         " HTTP/1.1\r\n"
         "Host: 127.0.0.1:8080\r\n"
         "Content-Type: application/json\r\n"
         "Content-Length: " +
         std::to_string(body.size()) + "\r\n\r\n" + std::string(body);
}

void test_defaults_and_strict_parsers() {
  ServerConfig cfg{};
  CHECK(cfg.host == "127.0.0.1");
  CHECK(cfg.port == 8080);
  CHECK(cfg.max_payload_bytes == 4ULL * 1024ULL * 1024ULL);

  int64_t iv = 0;
  CHECK(parse_i64_strict_range("42", 0, 100, iv) && iv == 42);
  CHECK(parse_i64_strict_range("-5", -10, 10, iv) && iv == -5);
  CHECK(!parse_i64_strict_range("42abc", 0, 100, iv));
  CHECK(!parse_i64_strict_range("+42", 0, 100, iv));
  CHECK(!parse_i64_strict_range(" 42", 0, 100, iv));
  CHECK(!parse_i64_strict_range("101", 0, 100, iv));
  CHECK(!parse_i64_strict_range("999999999999999999999999", 0, 100, iv));

  uint64_t uv = 0;
  CHECK(parse_u64_strict_range("8080", 1, 65535, uv) && uv == 8080);
  CHECK(!parse_u64_strict_range("-1", 0, 65535, uv));
  CHECK(!parse_u64_strict_range("0", 1, 65535, uv));
  CHECK(!parse_u64_strict_range("65536", 1, 65535, uv));

  double dv = 0.0;
  CHECK(parse_f64_strict_range("2.95", 0.1, 32.0, dv) && std::fabs(dv - 2.95) < 1e-9);
  CHECK(!parse_f64_strict_range("nan", 0.0, 10.0, dv));
  CHECK(!parse_f64_strict_range("inf", 0.0, 10.0, dv));
  CHECK(!parse_f64_strict_range("0x1.0p0", 0.0, 10.0, dv));
  CHECK(!parse_f64_strict_range("1.5x", 0.0, 10.0, dv));
  CHECK(!parse_f64_strict_range(" 1.5", 0.0, 10.0, dv));
}

void test_custom_quant_parser() {
  QuantFormatSpec spec{};
  std::string err;
  CHECK(parse_custom_quant_spec("FutureQ3:2.95:64:1", spec, &err));
  CHECK(spec.name == "FutureQ3");
  CHECK(spec.bits_per_weight_x1000 == 2950U);
  CHECK(spec.block_size == 64U);
  CHECK(spec.scale_bytes_per_block == 1U);
  CHECK(spec.reasoning_quality_safe);

  QuantCodecRegistry reg;
  CHECK(reg.register_codec(spec));
  auto found = reg.find("FutureQ3");
  CHECK(found.has_value());
  CHECK(found->bits_per_weight_x1000 == 2950U);

  // Invalid specs
  CHECK(!parse_custom_quant_spec("FutureQ3:2.95:64", spec, &err));
  CHECK(!parse_custom_quant_spec(":2.95:64:1", spec, &err));
  CHECK(!parse_custom_quant_spec("Bad Name:2.95:64:1", spec, &err));
  CHECK(!parse_custom_quant_spec("FutureQ3:0.0:64:1", spec, &err));
  CHECK(!parse_custom_quant_spec("FutureQ3:2.95:0:1", spec, &err));
  CHECK(!parse_custom_quant_spec("FutureQ3:2.95:64:-1", spec, &err));
  CHECK(!parse_custom_quant_spec("FutureQ3:2.95x:64:1", spec, &err));
}

void test_http_parser_security() {
  // 1. Payload cap: 4 MiB exact accepted by header parser; 4 MiB + 1 -> 413 Payload Too Large
  {
    const std::string hdr_ok =
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: 127.0.0.1:8080\r\n"
        "Content-Length: " +
        std::to_string(kMaxRequestPayloadBytes) + "\r\n";
    const HttpParseResult r_ok = parse_http_headers(hdr_ok);
    CHECK(r_ok.ok && r_ok.status_code == 200);
    CHECK(r_ok.request.content_length == kMaxRequestPayloadBytes);

    const std::string hdr_big =
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: 127.0.0.1:8080\r\n"
        "Content-Length: " +
        std::to_string(kMaxRequestPayloadBytes + 1ULL) + "\r\n";
    const HttpParseResult r_big = parse_http_headers(hdr_big);
    CHECK(!r_big.ok && r_big.status_code == 413);
  }

  // 2. NUL byte injection in headers and body rejected with 400
  {
    std::string req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    req[5] = '\0';
    const HttpParseResult r = parse_http_request(req);
    CHECK(!r.ok && r.status_code == 400);

    std::string body = "{\"a\":\"b\"}";
    body[4] = '\0';
    const std::string req_body_nul = make_post_http("/v1/chat/completions", body);
    const HttpParseResult r2 = parse_http_request(req_body_nul);
    CHECK(!r2.ok && r2.status_code == 400);
  }

  // 3. Malformed Content-Length rejected with 400
  {
    const char* bad_cls[] = {"-1", "+5", "12abc", "99999999999999999999999999", ""};
    for (const char* cl : bad_cls) {
      const std::string raw =
          "POST /v1/chat/completions HTTP/1.1\r\n"
          "Host: 127.0.0.1:8080\r\n"
          "Content-Length: " +
          std::string(cl) + "\r\n\r\n";
      const HttpParseResult r = parse_http_request(raw);
      CHECK(!r.ok && r.status_code == 400);
    }
    // Conflicting duplicate Content-Length
    const std::string dup =
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Content-Length: 2\r\n"
        "Content-Length: 4\r\n\r\n{}";
    const HttpParseResult r_dup = parse_http_request(dup);
    CHECK(!r_dup.ok && r_dup.status_code == 400);

    // Body length mismatch
    const std::string mismatch =
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Content-Length: 10\r\n\r\n{}";
    const HttpParseResult r_mis = parse_http_request(mismatch);
    CHECK(!r_mis.ok && r_mis.status_code == 400);
  }

  // 4. Header overflow (>64 KiB and >128 headers) -> 431
  {
    std::string huge_hdr = "GET /health HTTP/1.1\r\nX-Pad: ";
    huge_hdr.append(kMaxHeaderBytes + 128U, 'A');
    huge_hdr += "\r\n\r\n";
    const HttpParseResult r_huge = parse_http_request(huge_hdr);
    CHECK(!r_huge.ok && r_huge.status_code == 431);

    std::string many_hdrs = "GET /health HTTP/1.1\r\n";
    for (size_t i = 0; i <= kMaxHeaderCount + 5U; ++i) {
      many_hdrs += "X-H-" + std::to_string(i) + ": 1\r\n";
    }
    many_hdrs += "\r\n";
    const HttpParseResult r_many = parse_http_request(many_hdrs);
    CHECK(!r_many.ok && r_many.status_code == 431);
  }
}

void test_health_models_and_routing() {
  ServerConfig cfg{};
  NemoChonkServer server(cfg);

  // GET /health
  const HttpResponse h = server.handle_raw_http("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
  CHECK(h.status_code == 200);
  detail::JsonValue hjson;
  std::string err;
  CHECK(detail::MiniJsonParser(h.body).parse(hjson, &err));
  CHECK(hjson.find("status") && hjson.find("status")->str_val == "ok");
  CHECK(hjson.find("host") && hjson.find("host")->str_val == "127.0.0.1");
  CHECK(hjson.find("zero_ssd_feasible") && hjson.find("zero_ssd_feasible")->bool_val);

  // GET /v1/models
  const HttpResponse m = server.handle_raw_http("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
  CHECK(m.status_code == 200);
  detail::JsonValue mjson;
  CHECK(detail::MiniJsonParser(m.body).parse(mjson, &err));
  CHECK(mjson.find("object") && mjson.find("object")->str_val == "list");
  CHECK(mjson.find("data") && mjson.find("data")->arr_val.size() == 1);
  CHECK(mjson.find("data")->arr_val[0].find("id")->str_val == kModelName);

  // 404 & 405
  const HttpResponse r404 = server.handle_raw_http("GET /v1/unknown HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
  CHECK(r404.status_code == 404);
  const HttpResponse r405 = server.handle_raw_http("GET /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
  CHECK(r405.status_code == 405);
}

void test_chat_completions_non_streaming_and_audit() {
  ServerConfig cfg{};
  NemoChonkServer server(cfg);

  // Clean sampling config: 0 audit warnings
  {
    const std::string body =
        "{\"model\":\"NemoChonk-Nano-95B-A7B-Preview\","
        "\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],"
        "\"reasoning_effort\":\"low\",\"temperature\":1.0,\"top_p\":1.0,\"min_p\":0.005,"
        "\"max_tokens\":4096,\"stream\":false}";
    const HttpResponse resp = server.handle_raw_http(make_post_http("/v1/chat/completions", body));
    CHECK(resp.status_code == 200);
    CHECK(!resp.is_sse);
    detail::JsonValue j;
    std::string err;
    CHECK(detail::MiniJsonParser(resp.body).parse(j, &err));
    CHECK(j.find("object")->str_val == "chat.completion");
    const auto& choice = j.find("choices")->arr_val[0];
    CHECK(choice.find("finish_reason")->str_val == "stop");
    const auto* msg = choice.find("message");
    CHECK(!msg->find("reasoning_content")->str_val.empty());
    CHECK(!msg->find("content")->str_val.empty());
    const auto* timings = j.find("timings");
    double ttft1 = 0.0, ttft2 = 0.0;
    CHECK(timings->find("ttft_first_token_ms")->as_f64(ttft1) && ttft1 > 0.0);
    CHECK(timings->find("ttft_first_visible_answer_ms")->as_f64(ttft2) && ttft2 >= ttft1);
    const auto* meta = j.find("metadata");
    CHECK(meta->find("warnings")->arr_val.empty());
  }

  // Trigger both audit warnings: top_p < 1.0 AND high/max with max_tokens < 4096
  {
    const std::string body =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Solve\"}],"
        "\"reasoning_effort\":\"max\",\"top_p\":0.95,\"min_p\":0.005,\"max_tokens\":2048,\"stream\":false}";
    const HttpResponse resp = server.handle_raw_http(make_post_http("/v1/chat/completions", body));
    CHECK(resp.status_code == 200);
    detail::JsonValue j;
    std::string err;
    CHECK(detail::MiniJsonParser(resp.body).parse(j, &err));
    const auto& warns = j.find("metadata")->find("warnings")->arr_val;
    CHECK(warns.size() == 2);
    CHECK(warns[0].str_val.find("top_p < 1.0") != std::string::npos);
    CHECK(warns[1].str_val.find("max_tokens < 4096") != std::string::npos);
  }

  // Invalid reasoning_effort -> 400
  {
    const std::string body =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"reasoning_effort\":\"ultra\"}";
    const HttpResponse resp = server.handle_raw_http(make_post_http("/v1/chat/completions", body));
    CHECK(resp.status_code == 400);
  }
}

void test_chat_completions_sse_streaming_and_split_tags() {
  ServerConfig cfg{};
  auto custom_gen = [](const ChatCompletionRequest&) -> std::vector<GenerationChunk> {
    return {
        GenerationChunk{"[TH", 5.0, 2, 2},
        GenerationChunk{"INK]step 1 \"quoted\"\\n", 10.0, 2, 1},
        GenerationChunk{"[/TH", 15.0, 2, 1},
        GenerationChunk{"INK]   \n", 20.0, 2, 1},
        GenerationChunk{"Final answer: 42", 30.0, 2, 2},
    };
  };
  NemoChonkServer server(cfg, QuantCodecRegistry{}, custom_gen);

  const std::string body =
      "{\"messages\":[{\"role\":\"user\",\"content\":\"Answer?\"}],"
      "\"reasoning_effort\":\"high\",\"top_p\":0.9,\"min_p\":0.005,\"max_tokens\":1024,\"stream\":true}";
  const HttpResponse resp = server.handle_raw_http(make_post_http("/v1/chat/completions", body));
  CHECK(resp.status_code == 200);
  CHECK(resp.is_sse);
  CHECK(resp.content_type == "text/event-stream");

  // Parse every SSE frame and verify JSON validity and accumulated content.
  std::string accumulated_reasoning;
  std::string accumulated_content;
  bool saw_done = false;
  bool saw_final_timings = false;
  double ttft_tok = -1.0;
  double ttft_vis = -1.0;
  size_t warning_count = 0;

  size_t pos = 0;
  while (pos < resp.body.size()) {
    const size_t next = resp.body.find("\n\n", pos);
    CHECK(next != std::string::npos);
    const std::string_view frame(resp.body.data() + pos, next - pos);
    pos = next + 2;
    CHECK(frame.substr(0, 6) == "data: ");
    const std::string_view payload = frame.substr(6);
    if (payload == "[DONE]") {
      saw_done = true;
      break;
    }
    detail::JsonValue chunk;
    std::string err;
    CHECK(detail::MiniJsonParser(payload).parse(chunk, &err));
    const auto& choice = chunk.find("choices")->arr_val[0];
    const auto* delta = choice.find("delta");
    if (const auto* rc = delta->find("reasoning_content")) {
      accumulated_reasoning += rc->str_val;
    }
    if (const auto* c = delta->find("content")) {
      accumulated_content += c->str_val;
    }
    if (const auto* t = chunk.find("timings")) {
      saw_final_timings = true;
      CHECK(t->find("ttft_first_token_ms")->as_f64(ttft_tok));
      CHECK(t->find("ttft_first_visible_answer_ms")->as_f64(ttft_vis));
    }
    if (const auto* meta = chunk.find("metadata")) {
      warning_count = meta->find("warnings")->arr_val.size();
    }
  }

  CHECK(saw_done);
  CHECK(saw_final_timings);
  CHECK(std::fabs(ttft_tok - 5.0) < 1e-6);
  CHECK(std::fabs(ttft_vis - 30.0) < 1e-6);
  CHECK(accumulated_reasoning == "step 1 \"quoted\"\\n");
  CHECK(accumulated_content == "   \nFinal answer: 42");
  CHECK(warning_count == 2);
}


void verify_phase67_telemetry_json(const detail::JsonValue& root,
                                   uint64_t expected_pinned,
                                   uint64_t expected_budget,
                                   bool expected_within_budget,
                                   uint64_t expected_active_pages,
                                   uint64_t expected_dsa_layers,
                                   bool expected_zero_ssd,
                                   uint64_t expected_hits,
                                   uint64_t expected_misses,
                                   uint64_t expected_entries,
                                   bool expected_draft_active,
                                   double expected_delta_kld,
                                   bool expected_o_direct,
                                   bool expected_page_cache_bypass,
                                   bool expected_warmed_up) {
  uint64_t uval = 0ULL;
  double dval = 0.0;

  const auto* mall = root.find("mall_64mib_residency");
  CHECK(mall && mall->kind == detail::JsonValue::Kind::Object);
  CHECK(mall->find("pinned_bytes") && mall->find("pinned_bytes")->as_u64(uval) && uval == expected_pinned);
  CHECK(mall->find("budget_bytes") && mall->find("budget_bytes")->as_u64(uval) && uval == expected_budget);
  CHECK(mall->find("within_budget") && mall->find("within_budget")->kind == detail::JsonValue::Kind::Bool &&
         mall->find("within_budget")->bool_val == expected_within_budget);

  const auto* hs = root.find("hisparse_host_kv");
  CHECK(hs && hs->kind == detail::JsonValue::Kind::Object);
  CHECK(hs->find("active_pages") && hs->find("active_pages")->as_u64(uval) && uval == expected_active_pages);
  CHECK(hs->find("dsa_layers") && hs->find("dsa_layers")->as_u64(uval) && uval == expected_dsa_layers);
  CHECK(hs->find("zero_ssd_compliant") && hs->find("zero_ssd_compliant")->kind == detail::JsonValue::Kind::Bool &&
         hs->find("zero_ssd_compliant")->bool_val == expected_zero_ssd);

  const auto* spc = root.find("snapshot_prefix_cache");
  CHECK(spc && spc->kind == detail::JsonValue::Kind::Object);
  CHECK(spc->find("hits") && spc->find("hits")->as_u64(uval) && uval == expected_hits);
  CHECK(spc->find("misses") && spc->find("misses")->as_u64(uval) && uval == expected_misses);
  CHECK(spc->find("entries") && spc->find("entries")->as_u64(uval) && uval == expected_entries);

  const auto* qd = root.find("quant_draft_lm_head");
  CHECK(qd && qd->kind == detail::JsonValue::Kind::Object);
  CHECK(qd->find("active") && qd->find("active")->kind == detail::JsonValue::Kind::Bool &&
         qd->find("active")->bool_val == expected_draft_active);
  CHECK(qd->find("delta_kld") && qd->find("delta_kld")->as_f64(dval) &&
         std::fabs(dval - expected_delta_kld) < 1e-9);

  const auto* dfb = root.find("direct_file_bridge");
  CHECK(dfb && dfb->kind == detail::JsonValue::Kind::Object);
  CHECK(dfb->find("o_direct_enabled") && dfb->find("o_direct_enabled")->kind == detail::JsonValue::Kind::Bool &&
         dfb->find("o_direct_enabled")->bool_val == expected_o_direct);
  CHECK(dfb->find("page_cache_bypass") && dfb->find("page_cache_bypass")->kind == detail::JsonValue::Kind::Bool &&
         dfb->find("page_cache_bypass")->bool_val == expected_page_cache_bypass);

  const auto* wmma = root.find("rdna3_wmma_warmup");
  CHECK(wmma && wmma->kind == detail::JsonValue::Kind::Object);
  CHECK(wmma->find("warmed_up") && wmma->find("warmed_up")->kind == detail::JsonValue::Kind::Bool &&
         wmma->find("warmed_up")->bool_val == expected_warmed_up);
  CHECK(wmma->find("moe_crossover_skinny_max_m") &&
         wmma->find("moe_crossover_skinny_max_m")->as_u64(uval) && uval == 5ULL);
  CHECK(wmma->find("moe_crossover_wmma_min_m") &&
         wmma->find("moe_crossover_wmma_min_m")->as_u64(uval) && uval == 16ULL);

  const auto* mqa = root.find("rocm_mqa_cache_layout");
  CHECK(mqa && mqa->kind == detail::JsonValue::Kind::Object);
  CHECK(mqa->find("cache_layout") && mqa->find("cache_layout")->kind == detail::JsonValue::Kind::String &&
         mqa->find("cache_layout")->str_val == "NORMAL");
  CHECK(mqa->find("sparse_indexer_max_logits_mb") &&
         mqa->find("sparse_indexer_max_logits_mb")->as_u64(uval) && uval == 256ULL);
}

void test_phase67_status_and_health_telemetry() {
  ServerConfig cfg{};
  NemoChonkServer server(cfg);

  // 1. Default /v1/status and /health expose all 7 Phase 6+7 telemetry blocks
  {
    const HttpResponse st = server.handle_raw_http("GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    CHECK(st.status_code == 200);
    detail::JsonValue sjson;
    std::string err;
    CHECK(detail::MiniJsonParser(st.body).parse(sjson, &err));
    CHECK(sjson.find("status") && sjson.find("status")->str_val == "ok");
    CHECK(sjson.find("model") && sjson.find("model")->str_val == kModelName);
    verify_phase67_telemetry_json(
        sjson, kGdpTotalStateBytes, kServeMallBudgetBytes, true, 0ULL, 8ULL, true, 0ULL, 0ULL, 0ULL, false, 0.0, false, true, true);

    const HttpResponse hl = server.handle_raw_http("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    CHECK(hl.status_code == 200);
    detail::JsonValue hjson;
    CHECK(detail::MiniJsonParser(hl.body).parse(hjson, &err));
    verify_phase67_telemetry_json(
        hjson, kGdpTotalStateBytes, kServeMallBudgetBytes, true, 0ULL, 8ULL, true, 0ULL, 0ULL, 0ULL, false, 0.0, false, true, true);

    // POST /v1/status must return 405
    const HttpResponse post_st = server.handle_raw_http(make_post_http("/v1/status", "{}"));
    CHECK(post_st.status_code == 405);
  }

  // 2. Live telemetry update via set_telemetry()
  {
    Phase67Telemetry live{};
    live.mall_64mib_residency.pinned_bytes = 25952256ULL;
    live.mall_64mib_residency.budget_bytes = kServeMallBudgetBytes;
    live.mall_64mib_residency.within_budget = true;
    live.hisparse_host_kv.active_pages = 32U;
    live.hisparse_host_kv.dsa_layers = 8U;
    live.hisparse_host_kv.zero_ssd_compliant = true;
    live.snapshot_prefix_cache.hits = 12ULL;
    live.snapshot_prefix_cache.misses = 3ULL;
    live.snapshot_prefix_cache.entries = 4ULL;
    live.quant_draft_lm_head.active = true;
    live.quant_draft_lm_head.delta_kld = 0.0;
    live.direct_file_bridge.o_direct_enabled = true;
    live.direct_file_bridge.page_cache_bypass = true;
    live.rdna3_wmma_warmup.warmed_up = true;
    server.set_telemetry(live);

    const HttpResponse st = server.handle_raw_http("GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    const HttpResponse hl = server.handle_raw_http("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    CHECK(st.status_code == 200 && hl.status_code == 200);

    detail::JsonValue sjson, hjson;
    std::string err;
    CHECK(detail::MiniJsonParser(st.body).parse(sjson, &err));
    CHECK(detail::MiniJsonParser(hl.body).parse(hjson, &err));
    verify_phase67_telemetry_json(
        sjson, 25952256ULL, kServeMallBudgetBytes, true, 32ULL, 8ULL, true, 12ULL, 3ULL, 4ULL, true, 0.0, true, true, true);
    verify_phase67_telemetry_json(
        hjson, 25952256ULL, kServeMallBudgetBytes, true, 32ULL, 8ULL, true, 12ULL, 3ULL, 4ULL, true, 0.0, true, true, true);
  }

  // 3. Dynamic telemetry provider + MALL over-budget clamp (within_budget -> false)
  {
    uint64_t dynamic_hits = 0ULL;
    server.set_telemetry_provider([&dynamic_hits]() -> Phase67Telemetry {
      ++dynamic_hits;
      Phase67Telemetry t{};
      t.mall_64mib_residency.pinned_bytes = kServeMallBudgetBytes + 4096ULL;
      t.mall_64mib_residency.budget_bytes = kServeMallBudgetBytes;
      t.mall_64mib_residency.within_budget = true; // must be clamped to false
      t.hisparse_host_kv.active_pages = 16U;
      t.hisparse_host_kv.dsa_layers = 8U;
      t.hisparse_host_kv.zero_ssd_compliant = true;
      t.snapshot_prefix_cache.hits = dynamic_hits;
      t.snapshot_prefix_cache.misses = 1ULL;
      t.snapshot_prefix_cache.entries = 2ULL;
      t.quant_draft_lm_head.active = true;
      t.quant_draft_lm_head.delta_kld = 0.0;
      t.direct_file_bridge.o_direct_enabled = true;
      t.direct_file_bridge.page_cache_bypass = true;
      t.rdna3_wmma_warmup.warmed_up = true;
      return t;
    });

    const HttpResponse st = server.handle_raw_http("GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    const HttpResponse hl = server.handle_raw_http("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    detail::JsonValue sjson, hjson;
    std::string err;
    CHECK(detail::MiniJsonParser(st.body).parse(sjson, &err));
    CHECK(detail::MiniJsonParser(hl.body).parse(hjson, &err));
    verify_phase67_telemetry_json(
        sjson, kServeMallBudgetBytes + 4096ULL, kServeMallBudgetBytes, false, 16ULL, 8ULL, true, 1ULL, 1ULL, 2ULL, true, 0.0, true, true, true);
    verify_phase67_telemetry_json(
        hjson, kServeMallBudgetBytes + 4096ULL, kServeMallBudgetBytes, false, 16ULL, 8ULL, true, 2ULL, 1ULL, 2ULL, true, 0.0, true, true, true);
  }
}

} // namespace

int main() {
  test_defaults_and_strict_parsers();
  test_custom_quant_parser();
  test_http_parser_security();
  test_health_models_and_routing();
  test_chat_completions_non_streaming_and_audit();
  test_chat_completions_sse_streaming_and_split_tags();
  test_phase67_status_and_health_telemetry();
  std::printf("[test_nemochonk_serve] ALL 7 TEST SUITES PASSED\n");
  return (strata::nemochonk::test_util::g_failures == 0) ? 0 : 1;
}
