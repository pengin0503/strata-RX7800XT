#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <version>

#if defined(__cpp_lib_expected) && __cpp_lib_expected >= 202202L
#include <expected>
#endif

namespace strata::kfd {

enum class KfdErrc : int32_t {
    Ok = 0,
    SysfsParseError = 1,
    NoGfx1101Found,
    OpenFailed,
    IoctlFailed,
    MmapFailed,
    UnsupportedKfdVersion,
    UnsupportedGfxTarget,
    VramCapExceeded,
    VaArenaExhausted,
    ElfInvalid,
    RelocationUnsupported,
    ScratchNonZero,
    LdsExceeded,
    MemoryException,
    HwException,
    WaitTimeout,
    WaitFailed,
    RingOverflow,
    ParityMismatch,
    ArenaBusy,
};

struct KfdError {
    KfdErrc code{KfdErrc::Ok};
    int sys_errno{0};
    std::string message{};
};

#if defined(__cpp_lib_expected) && __cpp_lib_expected >= 202202L
template <typename T>
using Result = std::expected<T, KfdError>;
using Unexpected = std::unexpected<KfdError>;
#else
// Lightweight fallback only for pre-GCC13 libstdc++ CI hosts; Ubuntu 24.04.5 LTS uses std::expected directly.
struct Unexpected {
    KfdError err;
    explicit Unexpected(KfdError e) : err(std::move(e)) {}
};

template <typename T>
class Result {
public:
    Result(T v) : has_val_(true), val_(std::move(v)) {}
    Result(Unexpected u) : has_val_(false), err_(std::move(u.err)) {}
    [[nodiscard]] bool has_value() const noexcept { return has_val_; }
    explicit operator bool() const noexcept { return has_val_; }
    T& value() & { return val_; }
    const T& value() const& { return val_; }
    T& operator*() & { return val_; }
    const T& operator*() const& { return val_; }
    T* operator->() { return &val_; }
    const T* operator->() const { return &val_; }
    const KfdError& error() const& { return err_; }
private:
    bool has_val_{false};
    T val_{};
    KfdError err_{};
};

template <>
class Result<void> {
public:
    Result() : has_val_(true) {}
    Result(Unexpected u) : has_val_(false), err_(std::move(u.err)) {}
    [[nodiscard]] bool has_value() const noexcept { return has_val_; }
    explicit operator bool() const noexcept { return has_val_; }
    const KfdError& error() const& { return err_; }
private:
    bool has_val_{true};
    KfdError err_{};
};
#endif

inline Unexpected make_error(KfdErrc code, int err_no, std::string msg) {
    return Unexpected(KfdError{code, err_no, std::move(msg)});
}

} // namespace strata::kfd
