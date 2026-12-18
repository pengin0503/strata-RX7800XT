// engine/src/nemochonk/tests/test_nemochonk_cli_e2e.cpp
// End-to-end CLI & live POSIX HTTP/1.1 server contract tests for `strata-nemochonk`.

#include "nemochonk_checkpoint_loader.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_gguf_95b_mapper.hpp"
#include "nemochonk_http_server.hpp"
#include "nemochonk_mistral5_chat.hpp"
#include "nemochonk_quant_codec.hpp"
#include "nemochonk_serve.hpp"
#include "nemochonk_strata_desktop_bridge.hpp"

#include "nemochonk_tekken_tokenizer.hpp"
#include "nemochonk_test_util.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

std::string resolve_cli_binary() {
  const char* env_bin = std::getenv("NEMOCHONK_CLI_BIN");
  if (env_bin != nullptr && env_bin[0] != '\0' && ::access(env_bin, X_OK) == 0) {
    return std::string(env_bin);
  }
  if (::access("./strata-nemochonk", X_OK) == 0) {
    return "./strata-nemochonk";
  }
  if (::access("/tmp/strata-nemochonk", X_OK) == 0) {
    return "/tmp/strata-nemochonk";
  }
  return {};
}


using namespace strata::nemochonk;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
  if (!cond) {
    std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
    ++g_failures;
  }
}

#undef CHECK
#define CHECK(expr) check_impl((expr), #expr, __LINE__)

// ============================================================================
// Scoped Temp Directory & Synthetic 95B GGUF Writer
// ============================================================================

class ScopedTempDir {
 public:
  explicit ScopedTempDir(const std::string& name) {
    path_ = std::filesystem::temp_directory_path() / name;
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
    std::filesystem::create_directories(path_, ec);
  }
  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }
  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;

  std::string file(const std::string& filename) const {
    return (path_ / filename).string();
  }

 private:
  std::filesystem::path path_;
};

void push_u32(std::vector<uint8_t>& b, uint32_t v) {
  for (unsigned i = 0; i < 4U; ++i) {
    b.push_back(static_cast<uint8_t>((v >> (8U * i)) & 0xFFU));
  }
}

void push_u64(std::vector<uint8_t>& b, uint64_t v) {
  for (unsigned i = 0; i < 8U; ++i) {
    b.push_back(static_cast<uint8_t>((v >> (8U * i)) & 0xFFU));
  }
}

void push_gguf_string(std::vector<uint8_t>& b, std::string_view s) {
  push_u64(b, static_cast<uint64_t>(s.size()));
  for (char c : s) {
    b.push_back(static_cast<uint8_t>(c));
  }
}

void pad_to_alignment(std::vector<uint8_t>& b, uint64_t alignment) {
  const uint64_t rem = static_cast<uint64_t>(b.size()) % alignment;
  if (rem != 0ULL) {
    b.insert(b.end(), static_cast<size_t>(alignment - rem), uint8_t{0});
  }
}

uint64_t align_up(uint64_t v, uint64_t a) {
  const uint64_t rem = v % a;
  return (rem == 0ULL) ? v : (v + (a - rem));
}

struct SyntheticKv {
  std::string key;
  GgufValueType type = GgufValueType::String;
  std::string str_val;
  uint32_t u32_val = 0;
};

struct SyntheticTensor {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t ggml_type_id = 0;
  std::vector<uint8_t> payload;
};

uint64_t expected_gguf_tensor_bytes(const GgufReader& reader,
                                    uint64_t num_elems,
                                    uint32_t tid) {
  auto cname = reader.resolve_ggml_type_name(tid);
  CHECK(cname.has_value());
  if (!cname) return 0ULL;
  if (auto prim = primitive_dtype_bytes(*cname)) {
    return num_elems * (*prim);
  }
  auto spec = reader.codec_registry().find(*cname);
  CHECK(spec.has_value());
  if (!spec) return 0ULL;
  return packed_weight_bytes(num_elems, *spec);
}

void write_synthetic_gguf(const std::string& path,
                          const std::vector<SyntheticKv>& kvs,
                          const std::vector<SyntheticTensor>& tensors,
                          uint64_t alignment = 32ULL) {
  std::vector<uint8_t> buf;
  buf.reserve(128ULL * 1024ULL);

  push_u32(buf, kGgufMagic);
  push_u32(buf, 3U);
  push_u64(buf, static_cast<uint64_t>(tensors.size()));
  push_u64(buf, static_cast<uint64_t>(kvs.size()));

  for (const auto& kv : kvs) {
    push_gguf_string(buf, kv.key);
    push_u32(buf, static_cast<uint32_t>(kv.type));
    if (kv.type == GgufValueType::String) {
      push_gguf_string(buf, kv.str_val);
    } else if (kv.type == GgufValueType::Uint32) {
      push_u32(buf, kv.u32_val);
    }
  }

  uint64_t rel_offset = 0ULL;
  for (const auto& t : tensors) {
    push_gguf_string(buf, t.name);
    push_u32(buf, static_cast<uint32_t>(t.dims.size()));
    for (uint64_t d : t.dims) {
      push_u64(buf, d);
    }
    push_u32(buf, t.ggml_type_id);
    push_u64(buf, rel_offset);
    rel_offset = align_up(rel_offset + static_cast<uint64_t>(t.payload.size()), alignment);
  }

  pad_to_alignment(buf, alignment);

  for (const auto& t : tensors) {
    buf.insert(buf.end(), t.payload.begin(), t.payload.end());
    pad_to_alignment(buf, alignment);
  }

  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  ofs.write(reinterpret_cast<const char*>(buf.data()),
            static_cast<std::streamsize>(buf.size()));
  ofs.flush();
}

std::vector<SyntheticTensor> build_synthetic_95b_tensors(const GgufReader& reader,
                                                         uint32_t trunk_tid,
                                                         uint32_t routed_tid) {
  std::vector<SyntheticTensor> ts;
  ts.reserve(420);

  auto add = [&](std::string name, std::vector<uint64_t> dims, uint32_t tid) {
    uint64_t elems = 1ULL;
    for (uint64_t d : dims) elems *= d;
    const uint64_t nbytes = expected_gguf_tensor_bytes(reader, elems, tid);
    SyntheticTensor t{};
    t.name = std::move(name);
    t.dims = std::move(dims);
    t.ggml_type_id = tid;
    t.payload.assign(static_cast<size_t>(nbytes), uint8_t{0});
    ts.push_back(std::move(t));
  };

  auto add_f32 = [&](std::string name, std::vector<uint64_t> dims, float fill_val) {
    uint64_t elems = 1ULL;
    for (uint64_t d : dims) elems *= d;
    SyntheticTensor t{};
    t.name = std::move(name);
    t.dims = std::move(dims);
    t.ggml_type_id = 0U;
    t.payload.resize(static_cast<size_t>(elems * sizeof(float)));
    for (uint64_t k = 0; k < elems; ++k) {
      std::memcpy(t.payload.data() + static_cast<size_t>(k * sizeof(float)), &fill_val, sizeof(float));
    }
    ts.push_back(std::move(t));
  };

  add("token_embd.weight", {256ULL}, trunk_tid);
  add("output_norm.weight", {64ULL}, 0U);
  add("output.weight", {256ULL}, trunk_tid);
  add("mtp.proj.weight", {256ULL}, trunk_tid);

  std::vector<SublayerKind> kinds;
  const PatternSummary ps = parse_hybrid_pattern(kHybridPattern, &kinds);
  CHECK(ps.valid && kinds.size() == kNumSublayers);

  for (uint32_t i = 0; i < kNumSublayers; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    add(p + "attn_norm.weight", {64ULL}, 0U);
    if (kinds[i] == SublayerKind::GdpLinear) {
      if (i == 0U) {
        constexpr float kQscale = 0.00025f;
        add_f32(p + "ssm_in.weight", {16ULL}, kFp8E4M3Max * kQscale);
        add_f32(p + "ssm_in.qscale_weight", {1ULL}, kQscale);
      } else {
        add(p + "ssm_in.weight", {256ULL}, trunk_tid);
      }
      add(p + "ssm_conv1d.weight", {16ULL}, 0U);
      add(p + "ssm_a", {16ULL}, 0U);
      add(p + "ssm_out.weight", {256ULL}, trunk_tid);
    } else if (kinds[i] == SublayerKind::DsaSparse) {
      add(p + "attn_q.weight", {256ULL}, trunk_tid);
      add(p + "attn_k.weight", {256ULL}, trunk_tid);
      add(p + "attn_v.weight", {256ULL}, trunk_tid);
      add(p + "attn_output.weight", {256ULL}, trunk_tid);
      add(p + "attn_indexer.weight", {256ULL}, trunk_tid);
    } else if (kinds[i] == SublayerKind::MoeFfn) {
      add(p + "ffn_gate_inp.weight", {64ULL}, 0U);
      add(p + "ffn_gate_shexp.weight", {256ULL}, trunk_tid);
      add(p + "ffn_up_shexp.weight", {256ULL}, trunk_tid);
      add(p + "ffn_down_shexp.weight", {256ULL}, trunk_tid);
      add(p + "ffn_gate_exps.weight", {256ULL}, routed_tid);
      add(p + "ffn_up_exps.weight", {256ULL}, routed_tid);
      add(p + "ffn_down_exps.weight", {256ULL}, routed_tid);
    } else if (kinds[i] == SublayerKind::DenseFfn) {
      add(p + "ffn_gate.weight", {256ULL}, trunk_tid);
      add(p + "ffn_up.weight", {256ULL}, trunk_tid);
      add(p + "ffn_down.weight", {256ULL}, trunk_tid);
    }
  }
  return ts;
}

std::vector<SyntheticKv> build_synthetic_95b_kvs(std::string_view quantized_by) {
  return {
      {"general.architecture", GgufValueType::String, "nemochonk", 0U},
      {"general.name", GgufValueType::String, "NemoChonk-Nano-95B-A7B-Preview", 0U},
      {"general.quantized_by", GgufValueType::String, std::string(quantized_by), 0U},
      {"nemochonk.hybrid_pattern", GgufValueType::String, std::string(kHybridPattern), 0U},
      {"nemochonk.block_count", GgufValueType::Uint32, "", kNumSublayers},
      {"nemochonk.expert_count", GgufValueType::Uint32, "", kMoeNumRoutedExperts},
  };
}

// ============================================================================
// POSIX Loopback HTTP Client & Subprocess Helpers
// ============================================================================

struct RawHttpReply {
  int status_code = 0;
  std::string headers;
  std::string body;
};

int connect_loopback(uint16_t port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) != 1) {
    ::close(fd);
    return -1;
  }
  if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

bool send_all_bytes(int fd, std::string_view data) {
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

bool send_http_request(uint16_t port, std::string_view raw_req, RawHttpReply& out) {
  out = RawHttpReply{};
  const int fd = connect_loopback(port);
  if (fd < 0) return false;
  if (!send_all_bytes(fd, raw_req)) {
    ::close(fd);
    return false;
  }
  std::string resp;
  char buf[4096];
  while (true) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (n == 0) break;
    resp.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);

  const size_t sep = resp.find("\r\n\r\n");
  if (sep == std::string::npos) return false;
  out.headers = resp.substr(0U, sep);
  out.body = resp.substr(sep + 4U);

  const size_t sp1 = out.headers.find(' ');
  if (sp1 == std::string::npos) return false;
  const size_t sp2 = out.headers.find(' ', sp1 + 1U);
  if (sp2 == std::string::npos) return false;
  uint64_t code = 0ULL;
  if (!http_detail::parse_u64_strict(
          std::string_view(out.headers.data() + sp1 + 1U, sp2 - sp1 - 1U), 100ULL, 599ULL, code)) {
    return false;
  }
  out.status_code = static_cast<int>(code);
  return true;
}

bool http_get(uint16_t port, std::string_view path, RawHttpReply& out) {
  const std::string req =
      "GET " + std::string(path) + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
  return send_http_request(port, req, out);
}

bool http_post_json(uint16_t port, std::string_view path, std::string_view body, RawHttpReply& out) {
  std::string req =
      "POST " + std::string(path) +
      " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
      std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n";
  req.append(body.data(), body.size());
  return send_http_request(port, req, out);
}

uint16_t pick_free_loopback_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return 0U;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(0);
  (void)::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(fd);
    return 0U;
  }
  sockaddr_in actual{};
  socklen_t len = sizeof(actual);
  if (::getsockname(fd, reinterpret_cast<sockaddr*>(&actual), &len) < 0) {
    ::close(fd);
    return 0U;
  }
  const uint16_t port = ntohs(actual.sin_port);
  ::close(fd);
  return port;
}

struct SubprocessResult {
  int exit_code = -1;
  std::string output;
};

SubprocessResult run_cli_subprocess(const std::string& bin, const std::vector<std::string>& args) {
  SubprocessResult res{};
  int pipefd[2] = {-1, -1};
  if (::pipe(pipefd) != 0) return res;

  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(pipefd[0]);
    ::close(pipefd[1]);
    return res;
  }
  if (pid == 0) {
    ::close(pipefd[0]);
    (void)::dup2(pipefd[1], STDOUT_FILENO);
    (void)::dup2(pipefd[1], STDERR_FILENO);
    ::close(pipefd[1]);
    std::vector<char*> argv;
    argv.push_back(const_cast<char*>(bin.c_str()));
    for (const auto& a : args) {
      argv.push_back(const_cast<char*>(a.c_str()));
    }
    argv.push_back(nullptr);
    ::execv(bin.c_str(), argv.data());
    ::_exit(127);
  }

  ::close(pipefd[1]);
  char buf[4096];
  while (true) {
    const ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
    if (n < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (n == 0) break;
    res.output.append(buf, static_cast<size_t>(n));
  }
  ::close(pipefd[0]);

  int status = 0;
  (void)::waitpid(pid, &status, 0);
  if (WIFEXITED(status)) {
    res.exit_code = WEXITSTATUS(status);
  }
  return res;
}

// ============================================================================
// Test 1: --self-test Parity (0-SSD, qscale_weight, FutureQuant, SSE, Phase 5/6)
// ============================================================================

void test_self_test_parity() {
  QuantCodecRegistry reg;
  HeterogeneousQuantPlan plan{};
  plan.trunk_codec = "IQ3_M";
  ResidencyBudget budget{};
  const ZeroSsdPlanResult base = evaluate_zero_ssd_plan(reg, plan, budget);
  CHECK(base.valid && base.fits_vram && base.fits_ram && base.zero_ssd_feasible);
  CHECK(base.ssd_spill_bytes == 0ULL);

  std::string guard_err;
  CHECK(!validate_trunk_scale_mode(TrunkScaleMode::InvalidMultiplyScale, &guard_err));
  const float qscale = 0.00025f;
  const TrunkQscaleInspection insp = inspect_trunk_qscale_weight(kFp8E4M3Max * qscale, qscale);
  CHECK(insp.valid_e4m3_grid_marker);
  CHECK(insp.recommended_mode == TrunkScaleMode::E4M3GridRoundOnly);

  QuantFormatSpec future_spec{};
  std::string qerr;
  CHECK(parse_custom_quant_spec("FutureQ3:2.95:64:1", future_spec, &qerr));
  CHECK(reg.register_codec(future_spec));
  plan.cold_expert_codec = "FutureQ3";
  const ZeroSsdPlanResult future_res = evaluate_zero_ssd_plan(reg, plan, budget);
  CHECK(future_res.valid && future_res.zero_ssd_feasible);

  ServerConfig scfg{};
  scfg.quant_plan = plan;
  NemoChonkServer legacy_server(scfg, reg);
  const HttpResponse health = legacy_server.handle_raw_http(
      "GET /health HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n");
  CHECK(health.status_code == 200);
  CHECK(health.body.find("\"status\":\"ok\"") != std::string::npos);
  CHECK(health.body.find("\"mall_64mib_residency\"") != std::string::npos);
  CHECK(health.body.find("\"hisparse_host_kv\"") != std::string::npos);
  CHECK(health.body.find("\"snapshot_prefix_cache\"") != std::string::npos);
  CHECK(health.body.find("\"quant_draft_lm_head\"") != std::string::npos);
  CHECK(health.body.find("\"direct_file_bridge\"") != std::string::npos);
  CHECK(health.body.find("\"rdna3_wmma_warmup\"") != std::string::npos);
  CHECK(health.body.find("\"rocm_mqa_cache_layout\"") != std::string::npos);

  const HttpResponse status = legacy_server.handle_raw_http(
      "GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n");
  CHECK(status.status_code == 200);
  CHECK(status.body.find("\"mall_64mib_residency\"") != std::string::npos);
  CHECK(status.body.find("\"hisparse_host_kv\"") != std::string::npos);
  CHECK(status.body.find("\"snapshot_prefix_cache\"") != std::string::npos);
  CHECK(status.body.find("\"quant_draft_lm_head\"") != std::string::npos);
  CHECK(status.body.find("\"direct_file_bridge\"") != std::string::npos);
  CHECK(status.body.find("\"rdna3_wmma_warmup\"") != std::string::npos);
  CHECK(status.body.find("\"rocm_mqa_cache_layout\"") != std::string::npos);

  const std::string bin = resolve_cli_binary();
  CHECK(!bin.empty());
  if (!bin.empty()) {
    const SubprocessResult st = run_cli_subprocess(bin, {"--self-test"});
    CHECK(st.exit_code == 0);
    CHECK(st.output.find("PASS 1/12:") != std::string::npos);
    CHECK(st.output.find("PASS 2/12:") != std::string::npos);
    CHECK(st.output.find("PASS 3/12:") != std::string::npos);
    CHECK(st.output.find("PASS 4/12:") != std::string::npos);
    CHECK(st.output.find("PASS 5/12: SpecSamCascadeBridge") != std::string::npos);
    CHECK(st.output.find("PASS 6/12: PinnedStagingRing") != std::string::npos);
    CHECK(st.output.find("PASS 7/12: MistralParamsLoader") != std::string::npos);
    CHECK(st.output.find("PASS 8/12: QuantEngineBridge") != std::string::npos);
    CHECK(st.output.find("PASS 9/12: HiSparseHostKvPool") != std::string::npos);
    CHECK(st.output.find("PASS 10/12: SnapshotPrefixCache") != std::string::npos);
    CHECK(st.output.find("PASS 11/12: QuantDraftLmHead + Mall64MiBResidencyManager") != std::string::npos);
    CHECK(st.output.find("PASS 12/12: DirectFileZeroCopyBridge + RDNA3 tile warmup") != std::string::npos);
    CHECK(st.output.find("warmed_up=true, cache_layout=NORMAL, max_logits_mb=256") != std::string::npos);
    CHECK(st.output.find("ALL CHECKS PASSED") != std::string::npos);

    const SubprocessResult po = run_cli_subprocess(bin, {"--plan-only"});
    CHECK(po.exit_code == 0);
    CHECK(po.output.find("zero_ssd_feasible=true") != std::string::npos);
    CHECK(po.output.find("warmup_tiles=true") != std::string::npos);
  }
  std::printf("[PASS] test_self_test_parity\n");
}

// ============================================================================
// Test 1b: Phase 6 CLI Flags & Mistral Params Validation
// ============================================================================

void test_phase6_cli_flags(const ScopedTempDir& tmp) {
  const std::string bin = resolve_cli_binary();
  CHECK(!bin.empty());
  if (bin.empty()) {
    return;
  }

  const std::string params_path = tmp.file("params.json");
  {
    const std::string valid_params_json =
        "{"
        "\"model_name\":\"NemoChonk-Nano-95B-A7B-Preview\","
        "\"dim\":3072,\"hidden_dim\":12288,\"n_layers\":72,\"head_dim\":256,\"vocab_size\":262144,"
        "\"tied_embeddings\":false,"
        "\"hybrid_pattern\":\"" + std::string(kHybridPattern) + "\","
        "\"moe\":{\"num_experts\":512,\"num_experts_per_tok\":10,\"shared_expert\":true,\"latent_size\":768},"
        "\"wide_residual\":{\"hyper_connection_count\":3},"
        "\"gdp\":{\"householder_rank\":3,\"conv_kernel\":4},"
        "\"dsa\":{\"indexer_top_k\":2048}"
        "}";
    std::ofstream ofs(params_path, std::ios::binary | std::ios::trunc);
    ofs.write(valid_params_json.data(), static_cast<std::streamsize>(valid_params_json.size()));
    ofs.flush();
  }

  // Verify all new Phase 6+7 CLI flags + --mistral-params + --no-vision + --warmup-tiles in --plan-only
  const SubprocessResult plan_res = run_cli_subprocess(
      bin,
      {"--plan-only",
       "--prefix-caching-mode", "snapshot",
       "--draft-lm-head-quant", "mxfp4",
       "--hisparse-host-kv",
       "--mall-64mib",
       "--direct-file-io",
       "--sam-cascade",
       "--no-vision",
       "--warmup-tiles",
       "--mistral-params", params_path});
  CHECK(plan_res.exit_code == 0);
  CHECK(plan_res.output.find("[mistral-params] validated") != std::string::npos);
  CHECK(plan_res.output.find("prefix_caching_mode=snapshot") != std::string::npos);
  CHECK(plan_res.output.find("draft_lm_head_quant=mxfp4") != std::string::npos);
  CHECK(plan_res.output.find("hisparse_host_kv=true") != std::string::npos);
  CHECK(plan_res.output.find("mall_64mib=true") != std::string::npos);
  CHECK(plan_res.output.find("direct_file_io=true") != std::string::npos);
  CHECK(plan_res.output.find("sam_cascade=true") != std::string::npos);
  CHECK(plan_res.output.find("no_vision=true") != std::string::npos);
  CHECK(plan_res.output.find("warmup_tiles=true") != std::string::npos);

  // Verify --no-warmup-tiles disables tile pre-warming cleanly
  const SubprocessResult plan_nowarm = run_cli_subprocess(
      bin, {"--plan-only", "--no-warmup-tiles"});
  CHECK(plan_nowarm.exit_code == 0);
  CHECK(plan_nowarm.output.find("warmup_tiles=false") != std::string::npos);

  // Verify Phase 6+7 CLI flags propagate into --self-test 12/12 validation
  const SubprocessResult st_res = run_cli_subprocess(
      bin,
      {"--self-test",
       "--prefix-caching-mode=snapshot",
       "--draft-lm-head-quant=q4_0",
       "--hisparse-host-kv",
       "--mall-64mib",
       "--direct-file-io",
       "--sam-cascade",
       "--no-vision",
       "--warmup-tiles"});
  CHECK(st_res.exit_code == 0);
  CHECK(st_res.output.find("PASS 8/12: QuantEngineBridge") != std::string::npos);
  CHECK(st_res.output.find("PASS 12/12: DirectFileZeroCopyBridge + RDNA3 tile warmup") != std::string::npos);
  CHECK(st_res.output.find("warmed_up=true, cache_layout=NORMAL, max_logits_mb=256") != std::string::npos);
  CHECK(st_res.output.find("ALL CHECKS PASSED") != std::string::npos);

  // Verify --self-test with --no-warmup-tiles reports warmed_up=false in Check 12/12
  const SubprocessResult st_nowarm = run_cli_subprocess(
      bin, {"--self-test", "--no-warmup-tiles"});
  CHECK(st_nowarm.exit_code == 0);
  CHECK(st_nowarm.output.find("PASS 12/12: DirectFileZeroCopyBridge + RDNA3 tile warmup") != std::string::npos);
  CHECK(st_nowarm.output.find("warmed_up=false, cache_layout=NORMAL, max_logits_mb=256") != std::string::npos);
  CHECK(st_nowarm.output.find("ALL CHECKS PASSED") != std::string::npos);

  // Verify invalid enum values and malformed boolean flags are rejected cleanly with exit code 2
  const SubprocessResult bad_pm = run_cli_subprocess(
      bin, {"--plan-only", "--prefix-caching-mode", "bogus"});
  CHECK(bad_pm.exit_code == 2);

  const SubprocessResult bad_dq = run_cli_subprocess(
      bin, {"--plan-only", "--draft-lm-head-quant", "int2"});
  CHECK(bad_dq.exit_code == 2);

  const SubprocessResult bad_wt = run_cli_subprocess(
      bin, {"--plan-only", "--warmup-tiles=true"});
  CHECK(bad_wt.exit_code == 2);

  std::printf("[PASS] test_phase6_cli_flags\n");
}

// ============================================================================
// Test 2: Strata Desktop Sidecar Manifest JSON Validity
// ============================================================================

void verify_manifest_json(std::string_view manifest_json) {
  http_detail::JsonValue root;
  std::string err;
  http_detail::MiniJsonParser parser(manifest_json);
  CHECK(parser.parse(root, &err));
  CHECK(root.kind == http_detail::JsonValue::Kind::Object);

  const auto* service = root.find("service");
  const auto* component = root.find("component");
  const auto* exe = root.find("exe");
  const auto* arch = root.find("arch");
  const auto* family = root.find("family");
  const auto* usable = root.find("usable");
  const auto* endpoints = root.find("endpoints");
  const auto* caps = root.find("capabilities");

  CHECK(service && service->kind == http_detail::JsonValue::Kind::String && service->str_val == "strata");
  CHECK(component && component->kind == http_detail::JsonValue::Kind::String && component->str_val == "strata-nemochonk");
  CHECK(exe && exe->kind == http_detail::JsonValue::Kind::String && exe->str_val == "component:strata-nemochonk");
  CHECK(arch && arch->kind == http_detail::JsonValue::Kind::String && arch->str_val == "nemochonk_95b");
  CHECK(family && family->kind == http_detail::JsonValue::Kind::String && family->str_val == "nemochonk-nano-95b");
  CHECK(usable && usable->kind == http_detail::JsonValue::Kind::Bool && usable->bool_val);
  CHECK(endpoints && endpoints->kind == http_detail::JsonValue::Kind::Object);
  if (endpoints) {
    const auto* st = endpoints->find("status");
    const auto* chat = endpoints->find("chat_completions");
    CHECK(st && st->str_val == "/v1/status");
    CHECK(chat && chat->str_val == "/v1/chat/completions");
  }
  CHECK(caps && caps->kind == http_detail::JsonValue::Kind::Object);
  if (caps) {
    const auto* zssd = caps->find("zero_ssd");
    CHECK(zssd && zssd->kind == http_detail::JsonValue::Kind::Bool && zssd->bool_val);
  }
}

void test_strata_manifest_json() {
  const std::vector<std::string_view> args = {
      "--host", "127.0.0.1", "--port", "8080",
      "--vram-experts-gb", "12.0", "--ram-experts-gb", "64.0",
      "--effort", "high", "--draft", "mtp"};
  const DesktopLaunchParseResult parsed = parse_strata_desktop_args(args);
  CHECK(parsed.ok);
  CHECK(parsed.config.safety.safe);
  CHECK(parsed.config.safety.vram_experts_clamped);
  CHECK(parsed.config.safety.ram_experts_clamped);
  CHECK(!parsed.warnings.empty());

  const std::string manifest = generate_sidecar_registration_manifest_json(parsed.config);
  verify_manifest_json(manifest);

  const std::string bin = resolve_cli_binary();
  CHECK(!bin.empty());
  if (!bin.empty()) {
    const SubprocessResult sub = run_cli_subprocess(bin, {"--strata-manifest"});
    CHECK(sub.exit_code == 0);
    verify_manifest_json(sub.output);
  }
  std::printf("[PASS] test_strata_manifest_json\n");
}

// ============================================================================
// Test 3: Synthetic 95B GGUF Inspection in /tmp (Good IQ3 + Loop-Risk IQ2_XXS)
// ============================================================================

void test_gguf_inspection(const std::string& good_gguf_path,
                          const std::string& low_2bit_gguf_path) {
  Gguf95bMapper mapper;
  const auto good_tensors = build_synthetic_95b_tensors(mapper.reader(), /*IQ3_M=*/24U, /*IQ3_XXS=*/19U);
  write_synthetic_gguf(good_gguf_path, build_synthetic_95b_kvs("unsloth"), good_tensors);

  const Gguf95bMapResult good_res = mapper.map_and_plan_from_file(good_gguf_path);
  CHECK(good_res.valid);
  CHECK(good_res.flavor == CommunityGgufFlavor::Unsloth);
  CHECK(good_res.pattern_summary.total == 72U);
  CHECK(good_res.gdp_sublayers_mapped == 32U);
  CHECK(good_res.dsa_sublayers_mapped == 8U);
  CHECK(good_res.moe_sublayers_mapped == 28U);
  CHECK(good_res.dense_sublayers_mapped == 4U);
  CHECK(good_res.moe_sublayers_past_block_27 == 18U);
  CHECK(good_res.all_28_moe_sublayers_mapped);
  CHECK(good_res.has_token_embd && good_res.has_output_norm &&
        good_res.has_output_lm_head && good_res.has_mtp_drafter);
  CHECK(good_res.qscale_guard.passed);
  CHECK(good_res.qscale_guard.qscale_tensor_count == 1U);
  CHECK(!good_res.reasoning_loop_risk);
  CHECK(!good_res.uniform_2bit_routed_experts);
  CHECK(good_res.placement.zero_ssd_feasible);
  CHECK(good_res.placement.ssd_spill_bytes == 0ULL);

  const auto low_tensors = build_synthetic_95b_tensors(mapper.reader(), /*IQ3_M=*/24U, /*IQ2_XXS=*/17U);
  write_synthetic_gguf(low_2bit_gguf_path, build_synthetic_95b_kvs("bartowski"), low_tensors);

  Gguf95bMapper mapper2;
  const Gguf95bMapResult low_res = mapper2.map_and_plan_from_file(low_2bit_gguf_path);
  CHECK(low_res.valid);
  CHECK(low_res.flavor == CommunityGgufFlavor::Bartowski);
  CHECK(low_res.all_28_moe_sublayers_mapped);
  CHECK(low_res.uniform_2bit_routed_experts);
  CHECK(low_res.reasoning_loop_risk);

  const std::string bin = resolve_cli_binary();
  CHECK(!bin.empty());
  if (!bin.empty()) {
    const SubprocessResult r1 = run_cli_subprocess(bin, {"--inspect-gguf", good_gguf_path});
    CHECK(r1.exit_code == 0);
    CHECK(r1.output.find("sublayers=72/72") != std::string::npos);
    CHECK(r1.output.find("MoE=28/28") != std::string::npos);
    CHECK(r1.output.find("all_28_moe_mapped=true") != std::string::npos);
    CHECK(r1.output.find("qscale_weight: guard_enforced=true passed=true") != std::string::npos);
    CHECK(r1.output.find("zero_ssd_feasible=true") != std::string::npos);

    const SubprocessResult r2 = run_cli_subprocess(bin, {"--inspect-gguf", low_2bit_gguf_path});
    CHECK(r2.exit_code == 0);
    CHECK(r2.output.find("uniform_2bit=true") != std::string::npos);
    CHECK(r2.output.find("reasoning_loop_risk=true") != std::string::npos);
  }
  std::printf("[PASS] test_gguf_inspection\n");
}

// ============================================================================
// Test 4: Live Loopback HTTP Round-Trip (/health, /v1/status, /v1/models,
//         /v1/messages/count_tokens, /v1/chat/completions non-stream & SSE)
// ============================================================================

void verify_live_http_endpoints(uint16_t port, const TekkenTokenizer& expected_tok) {
  RawHttpReply rep;
  CHECK(http_get(port, "/health", rep));
  CHECK(rep.status_code == 200);
  CHECK(rep.body.find("\"status\":\"ok\"") != std::string::npos);

  CHECK(http_get(port, "/v1/status", rep));
  CHECK(rep.status_code == 200);
  {
    http_detail::JsonValue st;
    std::string err;
    CHECK(http_detail::MiniJsonParser(rep.body).parse(st, &err));
    const auto* svc = st.find("service");
    const auto* loaded = st.find("loaded");
    const auto* arch = st.find("arch");
    const auto* zssd = st.find("zero_ssd_feasible");
    CHECK(svc && svc->str_val == "strata");
    CHECK(loaded && loaded->kind == http_detail::JsonValue::Kind::Bool && loaded->bool_val);
    CHECK(arch && arch->str_val == "nemochonk_95b");
    CHECK(zssd && zssd->kind == http_detail::JsonValue::Kind::Bool && zssd->bool_val);
  }

  CHECK(http_get(port, "/v1/models", rep));
  CHECK(rep.status_code == 200);
  CHECK(rep.body.find("\"object\":\"list\"") != std::string::npos);

  const std::string count_body =
      "{\"model\":\"NemoChonk-Nano-95B-A7B-Preview\","
      "\"system\":\"Be concise.\","
      "\"messages\":[{\"role\":\"user\",\"content\":\"Hello NemoChonk 95B!\"}]}";
  CHECK(http_post_json(port, "/v1/messages/count_tokens", count_body, rep));
  CHECK(rep.status_code == 200);
  {
    http_detail::JsonValue ct;
    std::string err;
    CHECK(http_detail::MiniJsonParser(rep.body).parse(ct, &err));
    const auto* in_toks = ct.find("input_tokens");
    CHECK(in_toks && in_toks->kind == http_detail::JsonValue::Kind::Number);

    std::vector<Mistral5ChatMessage> m5_msgs;
    m5_msgs.push_back({"system", "Be concise.", "", {}, "", ""});
    m5_msgs.push_back({"user", "Hello NemoChonk 95B!", "", {}, "", ""});
    Mistral5FormatOptions fopts{};
    fopts.include_bos = true;
    const std::string formatted = Mistral5ChatFormatter::format_prompt(m5_msgs, fopts);
    const size_t expected_count =
        expected_tok.encode(formatted, /*add_bos=*/false, /*add_eos=*/false, /*parse_special=*/true).size();

    uint64_t got_count = 0ULL;
    CHECK(in_toks && http_detail::parse_u64_strict(in_toks->raw_number, 1ULL, 1000000ULL, got_count));
    CHECK(got_count == static_cast<uint64_t>(expected_count));
  }

  const std::string chat_non_stream =
      "{\"model\":\"NemoChonk-Nano-95B-A7B-Preview\","
      "\"messages\":[{\"role\":\"user\",\"content\":\"Ping non-stream\"}],"
      "\"reasoning_effort\":\"low\",\"stream\":false}";
  CHECK(http_post_json(port, "/v1/chat/completions", chat_non_stream, rep));
  CHECK(rep.status_code == 200);
  CHECK(rep.body.find("\"object\":\"chat.completion\"") != std::string::npos);
  CHECK(rep.body.find("\"reasoning_content\"") != std::string::npos);
  CHECK(rep.body.find("Ping non-stream") != std::string::npos);

  const std::string chat_sse =
      "{\"model\":\"NemoChonk-Nano-95B-A7B-Preview\","
      "\"messages\":[{\"role\":\"user\",\"content\":\"Ping SSE stream\"}],"
      "\"reasoning_effort\":\"high\",\"max_tokens\":4096,\"stream\":true}";
  CHECK(http_post_json(port, "/v1/chat/completions", chat_sse, rep));
  CHECK(rep.status_code == 200);
  CHECK(rep.headers.find("text/event-stream") != std::string::npos);
  CHECK(rep.body.find("data: [DONE]\n\n") != std::string::npos);

  std::string acc_reasoning;
  std::string acc_content;
  bool saw_role = false;
  bool saw_stop = false;
  size_t pos = 0U;
  while (pos < rep.body.size()) {
    const size_t nl = rep.body.find("\n\n", pos);
    const std::string_view frame = (nl == std::string::npos)
                                       ? std::string_view(rep.body).substr(pos)
                                       : std::string_view(rep.body).substr(pos, nl - pos);
    pos = (nl == std::string::npos) ? rep.body.size() : (nl + 2U);
    if (frame.rfind("data: ", 0U) != 0U) continue;
    const std::string_view payload = frame.substr(6U);
    if (payload == "[DONE]") break;

    http_detail::JsonValue chunk;
    std::string err;
    CHECK(http_detail::MiniJsonParser(payload).parse(chunk, &err));
    const auto* choices = chunk.find("choices");
    CHECK(choices && choices->kind == http_detail::JsonValue::Kind::Array && !choices->arr_val.empty());
    if (!choices || choices->arr_val.empty()) continue;
    const auto& ch0 = choices->arr_val[0];
    if (const auto* fr = ch0.find("finish_reason");
        fr && fr->kind == http_detail::JsonValue::Kind::String && fr->str_val == "stop") {
      saw_stop = true;
    }
    if (const auto* delta = ch0.find("delta"); delta && delta->kind == http_detail::JsonValue::Kind::Object) {
      if (const auto* role = delta->find("role"); role && role->str_val == "assistant") {
        saw_role = true;
      }
      if (const auto* rc = delta->find("reasoning_content"); rc && rc->kind == http_detail::JsonValue::Kind::String) {
        acc_reasoning += rc->str_val;
      }
      if (const auto* c = delta->find("content"); c && c->kind == http_detail::JsonValue::Kind::String) {
        acc_content += c->str_val;
      }
    }
  }
  CHECK(saw_role);
  CHECK(saw_stop);
  CHECK(!acc_reasoning.empty());
  CHECK(acc_content.find("Ping SSE stream") != std::string::npos);
}

void test_live_http_in_process() {
  TekkenTokenizer tokenizer;

  HttpServerConfig hcfg{};
  hcfg.host = "127.0.0.1";
  hcfg.port = 0U;
  hcfg.model = std::string(kModelName);
  hcfg.arch = std::string(kDesktopArch);
  hcfg.ready = true;
  hcfg.zero_ssd_feasible = true;
  hcfg.max_context = 131072U;

  HttpServerCallbacks cbs{};
  cbs.count_tokens = [&tokenizer](const HttpCountTokensRequest& req) -> uint64_t {
    std::vector<Mistral5ChatMessage> msgs;
    if (!req.system.empty()) {
      msgs.push_back({"system", req.system, "", {}, "", ""});
    }
    for (const auto& m : req.messages) {
      msgs.push_back({m.role, m.content, m.reasoning_content, {}, m.tool_call_id, m.name});
    }
    Mistral5FormatOptions fopts{};
    fopts.include_bos = true;
    const std::string prompt = Mistral5ChatFormatter::format_prompt(msgs, fopts);
    return static_cast<uint64_t>(
        tokenizer.encode(prompt, /*add_bos=*/false, /*add_eos=*/false, /*parse_special=*/true).size());
  };

  cbs.chat_completion = [&tokenizer](const HttpChatRequest& req) -> HttpChatResult {
    const std::string raw =
        std::string(kTagThinkOpen) + "Checking prompt." + std::string(kTagThinkClose) +
        "Echo: " + req.messages.back().content + std::string(kTekkenEos);
    Mistral5StreamParser parser;
    (void)parser.feed(raw);
    (void)parser.flush();
    HttpChatResult res{};
    res.reasoning_content = parser.accumulated_reasoning();
    res.content = parser.accumulated_content();
    res.finish_reason = "stop";
    res.prompt_tokens = 16U;
    res.completion_tokens = static_cast<uint32_t>(
        tokenizer.encode(raw, /*add_bos=*/false, /*add_eos=*/false, /*parse_special=*/true).size());
    return res;
  };

  cbs.chat_stream = [](const HttpChatRequest& req, const HttpChatStreamEmitFn& emit) {
    const std::string raw =
        std::string(kTagThinkOpen) + "Streaming thought." + std::string(kTagThinkClose) +
        "Streamed: " + req.messages.back().content + std::string(kTekkenEos);
    Mistral5StreamParser parser;
    for (size_t off = 0U; off < raw.size(); off += 13U) {
      const auto d = parser.feed(std::string_view(raw.data() + off, std::min<size_t>(13U, raw.size() - off)));
      if (!d.reasoning_content.empty() || !d.content.empty()) {
        HttpStreamDelta hd{};
        hd.reasoning_content = d.reasoning_content;
        hd.content = d.content;
        if (!emit(hd)) return;
      }
    }
    const auto tail = parser.flush();
    if (!tail.reasoning_content.empty() || !tail.content.empty()) {
      HttpStreamDelta hd{};
      hd.reasoning_content = tail.reasoning_content;
      hd.content = tail.content;
      if (!emit(hd)) return;
    }
    HttpStreamDelta fin{};
    fin.finish_reason = std::string("stop");
    (void)emit(fin);
  };

  NemoChonkHttpServer server(hcfg, std::move(cbs));
  std::string bind_err;
  CHECK(server.bind_and_listen(&bind_err));
  const uint16_t port = server.bound_port();
  CHECK(port != 0U);

  std::thread srv_thread([&]() {
    std::string serve_err;
    (void)server.serve(&serve_err);
  });

  verify_live_http_endpoints(port, tokenizer);

  server.stop();
  srv_thread.join();
  std::printf("[PASS] test_live_http_in_process\n");
}

void test_live_cli_serve_subprocess(const std::string& good_gguf_path) {
  const std::string bin = resolve_cli_binary();
  CHECK(!bin.empty());
  if (bin.empty()) {
    return;
  }

  // A real model request must never be routed to the synthetic HTTP demo.
  // An invalid bind address also prevents old code from blocking this test.
  const SubprocessResult refused = run_cli_subprocess(
      bin, {"--serve", "--model", good_gguf_path, "--host", "invalid.invalid"});
  CHECK(refused.exit_code == 2);
  CHECK(refused.output.find("synthetic demo, not model inference") != std::string::npos);

  const uint16_t port = pick_free_loopback_port();
  CHECK(port != 0U);
  if (port == 0U) return;

  const pid_t pid = ::fork();
  CHECK(pid >= 0);
  if (pid < 0) return;

  if (pid == 0) {
    const std::string port_str = std::to_string(port);
    const char* argv[] = {
        bin.c_str(), "--serve", "--host", "127.0.0.1", "--port", port_str.c_str(),
        "--prefix-caching-mode", "snapshot",
        "--draft-lm-head-quant", "fp8",
        "--sam-cascade",
        nullptr};
    ::execv(bin.c_str(), const_cast<char* const*>(argv));
    ::_exit(127);
  }

  bool ready = false;
  for (int attempt = 0; attempt < 50; ++attempt) {
    RawHttpReply rep;
    if (http_get(port, "/health", rep) && rep.status_code == 200) {
      ready = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
  }
  CHECK(ready);
  if (ready) {
    TekkenTokenizer tokenizer;
    verify_live_http_endpoints(port, tokenizer);
  }

  (void)::kill(pid, SIGTERM);
  int status = 0;
  (void)::waitpid(pid, &status, 0);
  CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  std::printf("[PASS] test_live_cli_serve_subprocess\n");
}

} // namespace

int main() {
  const ScopedTempDir tmp("nemochonk_cli_e2e_" + std::to_string(static_cast<unsigned long>(::getpid())));
  const std::string good_gguf = tmp.file("nemochonk_95b_unsloth_iq3.gguf");
  const std::string low_2bit_gguf = tmp.file("nemochonk_95b_bartowski_iq2_xxs.gguf");

  test_self_test_parity();
  test_phase6_cli_flags(tmp);
  test_strata_manifest_json();
  test_gguf_inspection(good_gguf, low_2bit_gguf);
  test_live_http_in_process();
  test_live_cli_serve_subprocess(good_gguf);

  if (g_failures > 0) {
    std::cerr << "[FAIL] test_nemochonk_cli_e2e failed with " << g_failures << " error(s)\n";
    return 1;
  }
  std::printf("[PASS] test_nemochonk_cli_e2e: ALL CHECKS PASSED\n");
  return 0;
}
