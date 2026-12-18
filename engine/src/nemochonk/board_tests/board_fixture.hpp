#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nano_board {

inline void require(bool good, const std::string& what) {
  if (!good) throw std::runtime_error(what);
}

inline void hip_check(hipError_t rc, const char* what) {
  if (rc != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(rc));
}

template <typename T> class Device {
 public:
  explicit Device(size_t n) : n_(n) {
    hip_check(hipMalloc(reinterpret_cast<void**>(&p_), n * sizeof(T)), "hipMalloc");
  }
  explicit Device(const std::vector<T>& values) : Device(values.size()) { put(values); }
  ~Device() { if (p_) (void)hipFree(p_); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  T* data() const { return p_; }
  void put(const std::vector<T>& values) {
    require(values.size() == n_, "invalid upload extent");
    hip_check(hipMemcpy(p_, values.data(), n_ * sizeof(T), hipMemcpyHostToDevice), "upload");
  }
  std::vector<T> get() const {
    std::vector<T> values(n_);
    hip_check(hipMemcpy(values.data(), p_, n_ * sizeof(T), hipMemcpyDeviceToHost), "download");
    return values;
  }

 private:
  size_t n_;
  T* p_ = nullptr;
};

inline void near(double got, double wanted, double abs_tol, double rel_tol, const char* stage, size_t i) {
  if (!std::isfinite(got) || !std::isfinite(wanted) ||
      std::fabs(got - wanted) > abs_tol + rel_tol * std::fabs(wanted)) {
    throw std::runtime_error(std::string(stage) + "[" + std::to_string(i) + "]: got " +
                             std::to_string(got) + ", expected " + std::to_string(wanted));
  }
}

template <class Test> int run(const char* name, Test test) {
  try {
    require(!std::getenv("HSA_OVERRIDE_GFX_VERSION"), "unset HSA_OVERRIDE_GFX_VERSION");
    const char* setting = std::getenv("STRATA_REQUIRE_RX7800XT");
    const bool strict = setting && std::strcmp(setting, "1") == 0;
    const auto no_board = [strict] {
      std::cerr << (strict ? "FAIL" : "SKIP") << ": no visible gfx1101 Wave32 device\n";
      return strict ? 1 : 77;
    };
    int count = 0;
    const auto status = hipGetDeviceCount(&count);
    if (status == hipErrorNoDevice || (status == hipSuccess && count == 0)) return no_board();
    if (!strict && status == hipErrorNotInitialized) return no_board();
    hip_check(status, "hipGetDeviceCount");
    int found = -1;
    hipDeviceProp_t props{};
    std::string board;
    for (int d = 0; d < count; ++d) {
      hip_check(hipGetDeviceProperties(&props, d), "hipGetDeviceProperties");
      const char* arch = props.gcnArchName;
      if (std::strncmp(arch, "gfx1101", 7) == 0 && (arch[7] == '\0' || arch[7] == ':') &&
          props.warpSize == 32) {
        require(found < 0, "multiple gfx1101 devices: select one with ROCR_VISIBLE_DEVICES");
        found = d;
        board = props.name;
      }
    }
    if (found < 0) return no_board();

    std::ifstream swaps("/proc/swaps");
    std::string header, entry;
    require(static_cast<bool>(std::getline(swaps, header)) && header.starts_with("Filename"),
            "cannot verify Linux swap status");
    require(!std::getline(swaps, entry) && swaps.eof(), "disable Linux swap before running this fixture");
    hip_check(hipSetDevice(found), "hipSetDevice");
    char bus[32]{};
    hip_check(hipDeviceGetPCIBusId(bus, static_cast<int>(sizeof(bus)), found), "hipDeviceGetPCIBusId");
    int runtime = 0;
    hip_check(hipRuntimeGetVersion(&runtime), "hipRuntimeGetVersion");
    std::cout << name << " on " << board << ", gfx1101 Wave32, PCI " << bus
              << ", HIP runtime " << runtime << " (synthetic, no model)\n";
    test();
    std::cout << "PASS " << name << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL " << name << ": " << e.what() << '\n';
    return 1;
  }
}

}  // namespace nano_board
