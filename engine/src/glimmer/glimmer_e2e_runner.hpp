#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Lightweight E2E GPU Runner Interface
// Implementation lives in glimmer_e2e_runner.cpp so edits never recompile
// glimmer_main.cpp (~2s incremental builds).
// ============================================================================

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::glimmer::e2e {

struct E2ERunRequest {
  std::string model_path;
  std::string dflash_model_path;
  std::string prompt_text;
  uint32_t max_ctx = 4096U;
  uint32_t max_tokens = 32U;
  uint32_t repeat = 1U;
  bool verify_gpu_cpu = false;
  bool direct_answer = false;
  std::vector<std::pair<std::string, float>> loras;  // (path, user_scale)
};

struct E2EServeRequest {
  std::string model_path;
  std::string dflash_model_path;
  std::string host = "127.0.0.1";
  uint16_t port = 8088U;
  uint32_t max_ctx = 262144U;
  std::vector<std::pair<std::string, float>> loras;  // (path, user_scale)
};

int run_e2e_gpu_cli(const E2ERunRequest& req);
int run_e2e_gpu_serve(const E2EServeRequest& req);

}  // namespace strata::glimmer::e2e
