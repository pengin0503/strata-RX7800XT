// engine/src/nemochonk/tests/test_strata_desktop_bridge.cpp
// Standalone unit tests for nemochonk_strata_desktop_bridge.hpp:
// - Strata Desktop worker contract identity predicates
// - Valid launch-argument parsing (--flag value, --flag=value, argc/argv)
// - Invalid / overflow / negative / malformed / NUL-byte argument rejection
// - RX 7800 XT 0-SSD VRAM (<= 14.45 GiB) and RAM (<= 28.0 GiB) cap enforcement & clamping
// - Strata Desktop `/v1/status` JSON schema validation and HTTP handler
// - Sidecar registration manifest JSON (`component:strata-nemochonk`) validation

#include "nemochonk_strata_desktop_bridge.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

using namespace strata::nemochonk;

namespace {

detail::JsonValue parse_json_object_checked(std::string_view json_text) {
  detail::JsonValue root{};
  std::string err;
  detail::MiniJsonParser parser(json_text);
  const bool ok = parser.parse(root, &err);
  assert(ok && "generated JSON must parse cleanly");
  assert(root.kind == detail::JsonValue::Kind::Object);
  return root;
}

void test_worker_identity_contract() {
  assert(kDesktopServiceName == "strata");
  assert(kDesktopArch == "nemochonk_95b");
  assert(kDesktopFamily == "nemochonk-nano-95b");
  assert(kDesktopComponent == "strata-nemochonk");
  assert(kDesktopComponentExe == "component:strata-nemochonk");

  assert(is_nemochonk_arch("nemochonk_95b"));
  assert(!is_nemochonk_arch("inkling2_loop"));

  assert(is_nemochonk_family("nemochonk-nano-95b"));
  assert(!is_nemochonk_family("inkling-2-mini"));

  assert(is_nemochonk_exe("component:strata-nemochonk"));
  assert(is_nemochonk_exe("strata-nemochonk"));
  assert(is_nemochonk_exe("/opt/strata/strata-nemochonk"));
  assert(is_nemochonk_exe("C:\\Strata\\STRATA-NEMOCHONK.EXE"));
  assert(!is_nemochonk_exe("component:strata-inkling"));
  assert(!is_nemochonk_exe("/usr/bin/strata-engine"));
}

void test_valid_arg_parsing() {
  // 1. Default empty args
  {
    const DesktopLaunchParseResult r = parse_strata_desktop_args(std::vector<std::string_view>{});
    assert(r.ok);
    assert(r.config.host == "127.0.0.1");
    assert(r.config.port == 8080);
    assert(r.config.model == kModelName);
    assert(r.config.max_context == 131072U);
    assert(r.config.parallel == 1U);
    assert(r.config.draft == DesktopDraftMode::Mtp);
    assert(r.config.effort == DesktopEffort::Low);
    assert(r.config.threads == 8U);
    assert(r.config.safety.safe);
    assert(r.warnings.empty());
  }

  // 2. Full valid Strata Desktop args (--flag value)
  {
    const std::vector<std::string_view> args = {
        "--host", "127.0.0.1",
        "--port", "18080",
        "--model", "/models/NemoChonk-Nano-95B.strata",
        "--max-context", "65536",
        "--vram-experts-gb", "3.25",
        "--ram-experts-gb", "24.5",
        "--parallel", "4",
        "--draft", "mtp",
        "--effort", "medium",
        "--threads", "16",
    };
    const DesktopLaunchParseResult r = parse_strata_desktop_args(args);
    assert(r.ok);
    assert(r.warnings.empty());
    assert(r.config.host == "127.0.0.1");
    assert(r.config.port == 18080);
    assert(r.config.model == "/models/NemoChonk-Nano-95B.strata");
    assert(r.config.max_context == 65536U);
    assert(std::fabs(r.config.vram_experts_gb - 3.25) < 1e-6);
    assert(std::fabs(r.config.ram_experts_gb - 24.5) < 1e-6);
    assert(r.config.parallel == 4U);
    assert(r.config.draft == DesktopDraftMode::Mtp);
    assert(r.config.effort == DesktopEffort::Medium);
    assert(r.config.threads == 16U);
    assert(r.config.safety.safe);
    assert(!r.config.safety.vram_experts_clamped);
    assert(!r.config.safety.ram_experts_clamped);

    // ServerConfig adaptation
    const ServerConfig srv = to_server_config(r.config);
    assert(srv.host == "127.0.0.1");
    assert(srv.port == 18080);
    assert(srv.model_id == "/models/NemoChonk-Nano-95B.strata");
    assert(srv.quant_plan.context_tokens == 65536U);
    assert(srv.default_sampling.effort == ReasoningEffort::High);
    assert(srv.mtp_max == 2U);
    assert(srv.quant_plan.hot_experts_per_layer > 0U);
  }

  // 3. Inline `--flag=value` syntax, case-insensitive enums, and argc/argv overload
  {
    const char* argv[] = {
        "strata-nemochonk",
        "--host=localhost",
        "--port=9090",
        "--model=NemoChonk-Custom",
        "--max-context=32768",
        "--vram-experts-gb=0",
        "--ram-experts-gb=28.0",
        "--parallel=64",
        "--draft=OFF",
        "--effort=MAX",
        "--threads=32",
    };
    const int argc = static_cast<int>(sizeof(argv) / sizeof(argv[0]));
    const DesktopLaunchParseResult r = parse_strata_desktop_args(argc, argv);
    assert(r.ok);
    assert(r.warnings.empty());
    assert(r.config.host == "localhost");
    assert(r.config.port == 9090);
    assert(r.config.model == "NemoChonk-Custom");
    assert(r.config.max_context == 32768U);
    assert(std::fabs(r.config.vram_experts_gb - 0.0) < 1e-9);
    assert(std::fabs(r.config.ram_experts_gb - 28.0) < 1e-9);
    assert(r.config.parallel == 64U);
    assert(r.config.draft == DesktopDraftMode::Off);
    assert(r.config.effort == DesktopEffort::Max);
    assert(r.config.threads == 32U);

    const ServerConfig srv = to_server_config(r.config);
    assert(srv.mtp_max == 0U);
    assert(srv.default_sampling.effort == ReasoningEffort::Max);
  }
}

void test_invalid_overflow_and_negative_args_rejected() {
  const std::vector<std::vector<std::string_view>> bad_cases = {
      // Negative values
      {"--port", "-1"},
      {"--max-context", "-1024"},
      {"--vram-experts-gb", "-0.5"},
      {"--ram-experts-gb", "-4.0"},
      {"--parallel", "-2"},
      {"--threads", "-8"},
      // Zero / below-min values
      {"--port", "0"},
      {"--max-context", "0"},
      {"--parallel", "0"},
      {"--threads", "0"},
      // Out-of-range & integer/float overflow
      {"--port", "65536"},
      {"--port", "99999999999999999999999999"},
      {"--max-context", "1048577"},
      {"--max-context", "99999999999999999999"},
      {"--parallel", "65"},
      {"--threads", "257"},
      {"--vram-experts-gb", "1024.1"},
      {"--vram-experts-gb", "1e309"},
      {"--ram-experts-gb", "4096.1"},
      // Non-numeric / trailing garbage / NaN / Inf / hex float / leading whitespace or '+'
      {"--port", "8080abc"},
      {"--port", "+8080"},
      {"--port", " 8080"},
      {"--vram-experts-gb", "nan"},
      {"--vram-experts-gb", "inf"},
      {"--vram-experts-gb", "-inf"},
      {"--vram-experts-gb", "0x1.0p2"},
      {"--vram-experts-gb", "2.5gb"},
      {"--ram-experts-gb", " 20.0"},
      {"--threads", "8x"},
      // Invalid enum values
      {"--draft", "dflash2"},
      {"--effort", "ultra"},
      // Missing / empty values and unknown flags
      {"--port"},
      {"--port="},
      {"--model", ""},
      {"--host", "bad host"},
      {"--unknown-flag", "123"},
  };

  for (const auto& args : bad_cases) {
    const DesktopLaunchParseResult r = parse_strata_desktop_args(args);
    assert(!r.ok && "invalid launch arguments must be rejected");
    assert(!r.error.empty());
  }

  // NUL byte injection must be rejected
  {
    std::string nul_model = "model";
    nul_model.push_back('\0');
    nul_model += "bad";
    const std::vector<std::string_view> args = {"--model", nul_model};
    const DesktopLaunchParseResult r = parse_strata_desktop_args(args);
    assert(!r.ok);
    assert(r.error.find("NUL") != std::string::npos);
  }
}

void test_zero_ssd_vram_and_ram_cap_enforcement() {
  // 1. Excessive VRAM experts + excessive RAM experts -> clamped cleanly with warnings
  {
    const std::vector<std::string_view> args = {
        "--max-context", "131072",
        "--vram-experts-gb", "12.0",
        "--ram-experts-gb", "48.0",
    };
    const DesktopLaunchParseResult r = parse_strata_desktop_args(args);
    assert(r.ok);
    assert(r.config.safety.safe);
    assert(r.config.safety.vram_experts_clamped);
    assert(r.config.safety.ram_experts_clamped);
    assert(!r.config.safety.context_clamped);
    assert(r.config.safety.total_vram_gib <= kRx7800XtSafeVramCapGib + 1e-6);
    assert(r.config.vram_experts_gb < 12.0);
    assert(r.config.vram_experts_gb > 0.0);
    assert(std::fabs(r.config.ram_experts_gb - kRx7800XtSafeRamCapGib) < 1e-9);
    assert(r.warnings.size() == 2U);
  }

  // 2. 1M context exceeds 14.45 GiB even with 0 VRAM experts (trunk ~9.735 GiB + 5.0 GiB KV > 14.45 GiB)
  //    -> context automatically clamped and vram-experts-gb clamped to 0.0 GiB so 0-SSD invariant holds.
  {
    const std::vector<std::string_view> args = {
        "--max-context", "1048576",
        "--vram-experts-gb", "2.0",
        "--ram-experts-gb", "26.0",
    };
    const DesktopLaunchParseResult r = parse_strata_desktop_args(args);
    assert(r.ok);
    assert(r.config.safety.safe);
    assert(r.config.safety.context_clamped);
    assert(r.config.safety.vram_experts_clamped);
    assert(!r.config.safety.ram_experts_clamped);
    assert(r.config.max_context < 1048576U);
    assert(r.config.max_context > 900000U); // ~943K tokens fit in (14.45 - 9.735) GiB at 5 KiB/tok
    assert(std::fabs(r.config.vram_experts_gb - 0.0) < 1e-6);
    assert(r.config.safety.total_vram_gib <= kRx7800XtSafeVramCapGib + 1e-6);
    assert(r.warnings.size() >= 2U);
  }
}

void test_status_json_schema_and_http_handler() {
  const std::vector<std::string_view> args = {
      "--host", "127.0.0.1",
      "--port", "8080",
      "--model", "NemoChonk-Nano-95B-A7B-Preview",
      "--max-context", "131072",
      "--vram-experts-gb", "6.0", // will clamp under 14.45 GiB
      "--ram-experts-gb", "26.0",
      "--parallel", "2",
      "--draft", "mtp",
      "--effort", "high",
      "--threads", "12",
  };
  const DesktopLaunchParseResult parsed = parse_strata_desktop_args(args);
  assert(parsed.ok);

  StrataDesktopStatusSnapshot snap{};
  snap.config = parsed.config;
  snap.loaded = true;
  snap.active_context_tokens = 4096;
  snap.backend = "rocm";
  snap.backends = {"rocm", "cpu"};

  const std::string status_json = generate_strata_desktop_status_json(snap);
  const detail::JsonValue root = parse_json_object_checked(status_json);

  // Required Strata Desktop probeStrata() fields (`app/host/server/inference.mjs`)
  const auto* service = root.find("service");
  assert(service && service->kind == detail::JsonValue::Kind::String && service->str_val == "strata");

  const auto* loaded = root.find("loaded");
  assert(loaded && loaded->kind == detail::JsonValue::Kind::Bool && loaded->bool_val);

  const auto* model = root.find("model");
  assert(model && model->kind == detail::JsonValue::Kind::String &&
         model->str_val == "NemoChonk-Nano-95B-A7B-Preview");

  const auto* arch = root.find("arch");
  assert(arch && arch->kind == detail::JsonValue::Kind::String && arch->str_val == "nemochonk_95b");

  const auto* family = root.find("family");
  assert(family && family->kind == detail::JsonValue::Kind::String &&
         family->str_val == "nemochonk-nano-95b");

  const auto* component = root.find("component");
  assert(component && component->kind == detail::JsonValue::Kind::String &&
         component->str_val == "strata-nemochonk");

  const auto* context = root.find("context");
  assert(context && context->kind == detail::JsonValue::Kind::Object);
  const auto* ctx_native = context->find("native");
  assert(ctx_native && ctx_native->kind == detail::JsonValue::Kind::Number &&
         ctx_native->raw_number == "131072");

  const auto* dialects = root.find("dialects");
  assert(dialects && dialects->kind == detail::JsonValue::Kind::Array &&
         dialects->arr_val.size() == 1U && dialects->arr_val[0].str_val == "openai");

  const auto* backend = root.find("backend");
  assert(backend && backend->kind == detail::JsonValue::Kind::String && backend->str_val == "rocm");

  const auto* backends = root.find("backends");
  assert(backends && backends->kind == detail::JsonValue::Kind::Array &&
         backends->arr_val.size() == 2U);

  const auto* gpus = root.find("gpus");
  assert(gpus && gpus->kind == detail::JsonValue::Kind::Array && gpus->arr_val.empty());

  const auto* zero_ssd = root.find("zero_ssd");
  assert(zero_ssd && zero_ssd->kind == detail::JsonValue::Kind::Object);
  const auto* z_safe = zero_ssd->find("safe");
  const auto* z_clamped = zero_ssd->find("clamped");
  assert(z_safe && z_safe->kind == detail::JsonValue::Kind::Bool && z_safe->bool_val);
  assert(z_clamped && z_clamped->kind == detail::JsonValue::Kind::Bool && z_clamped->bool_val);

  const auto* warnings = root.find("warnings");
  assert(warnings && warnings->kind == detail::JsonValue::Kind::Array &&
         warnings->arr_val.size() == 1U);

  // HTTP handler checks
  HttpRequest get_req{};
  get_req.method = "GET";
  get_req.path = "/v1/status";
  const HttpResponse ok_resp = handle_desktop_status_request(get_req, snap);
  assert(ok_resp.status_code == 200);
  assert(ok_resp.content_type == "application/json");
  assert(ok_resp.body == status_json);

  HttpRequest post_req{};
  post_req.method = "POST";
  post_req.path = "/v1/status";
  const HttpResponse err_405 = handle_desktop_status_request(post_req, snap);
  assert(err_405.status_code == 405);

  HttpRequest bad_path{};
  bad_path.method = "GET";
  bad_path.path = "/v1/other";
  const HttpResponse err_404 = handle_desktop_status_request(bad_path, snap);
  assert(err_404.status_code == 404);
}

void test_sidecar_registration_manifest_generation() {
  const std::vector<std::string_view> args = {
      "--host", "127.0.0.1",
      "--port", "8081",
      "--model", "/models/NemoChonk-Nano-95B.strata",
      "--max-context", "131072",
      "--vram-experts-gb", "3.0",
      "--ram-experts-gb", "26.0",
      "--parallel", "4",
      "--draft", "mtp",
      "--effort", "low",
      "--threads", "12",
  };
  const DesktopLaunchParseResult parsed = parse_strata_desktop_args(args);
  assert(parsed.ok);
  assert(parsed.warnings.empty());

  const std::string manifest_json = generate_sidecar_registration_manifest_json(parsed.config);
  const detail::JsonValue root = parse_json_object_checked(manifest_json);

  const auto* schema_ver = root.find("schema_version");
  assert(schema_ver && schema_ver->kind == detail::JsonValue::Kind::Number &&
         schema_ver->raw_number == "1");

  const auto* service = root.find("service");
  assert(service && service->str_val == "strata");

  const auto* component = root.find("component");
  assert(component && component->str_val == "strata-nemochonk");

  const auto* exe = root.find("exe");
  assert(exe && exe->str_val == "component:strata-nemochonk");
  assert(is_nemochonk_exe(exe->str_val));

  const auto* arch = root.find("arch");
  assert(arch && arch->str_val == "nemochonk_95b");

  const auto* family = root.find("family");
  assert(family && family->str_val == "nemochonk-nano-95b");

  const auto* usable = root.find("usable");
  assert(usable && usable->kind == detail::JsonValue::Kind::Bool && !usable->bool_val);
  assert(root.find("synthetic") && root.find("synthetic")->bool_val);

  const auto* endpoints = root.find("endpoints");
  assert(endpoints && endpoints->kind == detail::JsonValue::Kind::Object);
  assert(endpoints->find("base_url")->str_val == "http://127.0.0.1:8081/v1");
  assert(endpoints->find("status")->str_val == "/v1/status");
  assert(endpoints->find("models")->str_val == "/v1/models");
  assert(endpoints->find("chat_completions")->str_val == "/v1/chat/completions");

  const auto* caps = root.find("capabilities");
  assert(caps && caps->kind == detail::JsonValue::Kind::Object);
  assert(caps->find("zero_ssd")->bool_val);
  assert(caps->find("reasoning_effort")->arr_val.size() == 4U);
  assert(caps->find("draft_modes")->arr_val.size() == 2U);

  const auto* manifest_args = root.find("args");
  assert(manifest_args && manifest_args->kind == detail::JsonValue::Kind::Array &&
         manifest_args->arr_val.size() == 20U);

  // Round-trip: re-parsing manifest `args` must succeed cleanly with zero warnings
  std::vector<std::string_view> roundtrip_views;
  roundtrip_views.reserve(manifest_args->arr_val.size());
  for (const auto& item : manifest_args->arr_val) {
    assert(item.kind == detail::JsonValue::Kind::String);
    roundtrip_views.emplace_back(item.str_val);
  }
  const DesktopLaunchParseResult rt = parse_strata_desktop_args(roundtrip_views);
  assert(rt.ok);
  assert(rt.warnings.empty());
  assert(rt.config.port == 8081);
  assert(rt.config.parallel == 4U);
  assert(rt.config.threads == 12U);
  assert(rt.config.draft == DesktopDraftMode::Mtp);
  assert(rt.config.effort == DesktopEffort::Low);
}

} // namespace

int main() {
  test_worker_identity_contract();
  test_valid_arg_parsing();
  test_invalid_overflow_and_negative_args_rejected();
  test_zero_ssd_vram_and_ram_cap_enforcement();
  test_status_json_schema_and_http_handler();
  test_sidecar_registration_manifest_generation();
  std::printf("test_strata_desktop_bridge: ALL TESTS PASSED\n");
  return 0;
}
