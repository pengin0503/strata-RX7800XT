#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unistd.h>

namespace strata::nemochonk::test_util {

inline int g_failures = 0;

inline bool check_impl(bool cond, const char* expr, const char* file, int line) noexcept {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s\n", file, line, expr);
    ++g_failures;
    return false;
  }
  return true;
}

inline bool approx_eq(float a, float b, float abs_tol = 1e-5f, float rel_tol = 1e-5f) noexcept {
  if (std::isnan(a) || std::isnan(b)) {
    return false;
  }
  if (a == b) {
    return true;
  }
  const float diff = std::fabs(a - b);
  const float scale = std::fmax(std::fabs(a), std::fabs(b));
  return diff <= std::fmax(abs_tol, rel_tol * scale);
}

inline bool approx_eq(double a, double b, double abs_tol = 1e-9, double rel_tol = 1e-9) noexcept {
  if (std::isnan(a) || std::isnan(b)) {
    return false;
  }
  if (a == b) {
    return true;
  }
  const double diff = std::fabs(a - b);
  const double scale = std::fmax(std::fabs(a), std::fabs(b));
  return diff <= std::fmax(abs_tol, rel_tol * scale);
}

class ScopedTempDir {
 public:
  explicit ScopedTempDir(const std::string& prefix) {
    static std::atomic<uint64_t> counter{0U};
    const uint64_t seq = counter.fetch_add(1U, std::memory_order_relaxed);
    const unsigned long pid = static_cast<unsigned long>(::getpid());
    const std::string unique_name =
        prefix + "_" + std::to_string(pid) + "_" + std::to_string(seq);
    path_ = std::filesystem::temp_directory_path() / unique_name;
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
    std::filesystem::create_directories(path_, ec);
  }

  ~ScopedTempDir() {
    if (!path_.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(path_, ec);
    }
  }

  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;

  [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
  [[nodiscard]] std::string path_str() const { return path_.string(); }
  [[nodiscard]] std::string dir_path() const { return path_.string(); }
  [[nodiscard]] std::string file(const std::string& name) const {
    return (path_ / name).string();
  }

 private:
  std::filesystem::path path_;
};

} // namespace strata::nemochonk::test_util

#ifndef CHECK
#define CHECK(expr)                                                               \
  ::strata::nemochonk::test_util::check_impl(static_cast<bool>(expr), #expr,      \
                                             __FILE__, __LINE__)
#endif

#ifndef CHECK_NEAR
#define CHECK_NEAR(a, b, tol)                                                     \
  ::strata::nemochonk::test_util::check_impl(                                     \
      ::strata::nemochonk::test_util::approx_eq((a), (b), (tol), (tol)),          \
      #a " ~= " #b, __FILE__, __LINE__)
#endif
