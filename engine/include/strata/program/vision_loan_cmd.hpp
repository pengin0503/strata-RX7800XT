// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/program/vision_loan_cmd.hpp - opt-in (default OFF) ENC/ENCM/ENCB/ENCMB in-engine
// Dynamic Vision Loan command handler (header-only, C++17, zero external vision/image header dependencies).
#pragma once

#include "strata/program/media_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::program {

struct VisionLoanSize {
    int64_t w = 0;
    int64_t h = 0;
};

struct VisionLoanOut {
    int64_t rows = 0;
    int64_t grid_w = 0;
    int64_t grid_h = 0;
    int64_t dim = 0;
    std::vector<float> main;
};

namespace vision_loan_cmd_detail {
inline bool checked_mul_i64(int64_t a, int64_t b, int64_t& out) noexcept {
    if (a < 0 || b < 0) return false;
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > (std::numeric_limits<int64_t>::max)() / b) return false;
    out = a * b;
    return true;
}
}  // namespace vision_loan_cmd_detail

/// Dynamic aspect-preserving grid size aligned to `align = patch * merge`, clamped to `[min_tokens, max_tokens]`.
inline VisionLoanSize vision_reader_size(int64_t width, int64_t height, int64_t align,
                                         int64_t min_tokens, int64_t max_tokens) {
    if (width <= 0 || height <= 0 || align <= 0) return {0, 0};
    int64_t patch_area = 0;
    if (!vision_loan_cmd_detail::checked_mul_i64(align, align, patch_area)) return {0, 0};
    int64_t min_pixels = 0;
    int64_t max_pixels = 0;
    if (!vision_loan_cmd_detail::checked_mul_i64((std::max<int64_t>)(0, min_tokens), patch_area, min_pixels) ||
        !vision_loan_cmd_detail::checked_mul_i64((std::max<int64_t>)(0, max_tokens), patch_area, max_pixels)) {
        return {0, 0};
    }
    const double max_q_d = static_cast<double>((std::numeric_limits<int64_t>::max)() / align);
    constexpr double kI64LimitD = 9223372036854775808.0;  // 2^63
    auto checked_scale = [align, max_q_d](double q_d, int64_t& out) -> bool {
        if (!std::isfinite(q_d) || q_d < 0.0 || q_d >= kI64LimitD || q_d > max_q_d) return false;
        return vision_loan_cmd_detail::checked_mul_i64(static_cast<int64_t>(q_d), align, out);
    };
    auto round_by = [align, &checked_scale](double x, int64_t& out) -> bool {
        return checked_scale(std::round(x / static_cast<double>(align)), out);
    };
    auto ceil_by = [align, &checked_scale](double x, int64_t& out) -> bool {
        return checked_scale(std::ceil(x / static_cast<double>(align)), out);
    };
    auto floor_by = [align, &checked_scale](double x, int64_t& out) -> bool {
        return checked_scale(std::floor(x / static_cast<double>(align)), out);
    };
    int64_t rw = 0;
    int64_t rh = 0;
    if (!round_by(static_cast<double>(width), rw) || !round_by(static_cast<double>(height), rh)) {
        return {0, 0};
    }
    int64_t w = (std::max<int64_t>)(align, rw);
    int64_t h = (std::max<int64_t>)(align, rh);
    int64_t area = 0;
    const bool area_ok = vision_loan_cmd_detail::checked_mul_i64(h, w, area);
    if (max_pixels > 0 && (!area_ok || area > max_pixels)) {
        const double beta =
            std::sqrt(static_cast<double>(height) * static_cast<double>(width) / static_cast<double>(max_pixels));
        if (!std::isfinite(beta) || !(beta > 0.0)) return {0, 0};
        int64_t fh = 0;
        int64_t fw = 0;
        if (!floor_by(static_cast<double>(height) / beta, fh) ||
            !floor_by(static_cast<double>(width) / beta, fw)) {
            return {0, 0};
        }
        h = (std::max<int64_t>)(align, fh);
        w = (std::max<int64_t>)(align, fw);
    } else if (min_pixels > 0 && area_ok && area < min_pixels) {
        const double beta =
            std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * static_cast<double>(width)));
        if (!std::isfinite(beta) || !(beta > 0.0)) return {0, 0};
        int64_t ch = 0;
        int64_t cw = 0;
        if (!ceil_by(static_cast<double>(height) * beta, ch) ||
            !ceil_by(static_cast<double>(width) * beta, cw)) {
            return {0, 0};
        }
        h = (std::max<int64_t>)(align, ch);
        w = (std::max<int64_t>)(align, cw);
    }
    return {w, h};
}

/// Writes one SVE1 record (`{kSve1Magic, n, nx, ny, dim}` + `n * dim` float32) to `out_path`.
template <class OutLike>
inline bool write_sve1_record(const std::string& out_path, const OutLike& out, std::string& err) {
    const int64_t rows = out.rows;
    const int64_t grid_w = out.grid_w;
    const int64_t grid_h = out.grid_h;
    const int64_t dim = out.dim;
    constexpr int64_t kMaxI32 = (std::numeric_limits<int32_t>::max)();
    if (rows < 1 || grid_w < 1 || grid_h < 1 || dim < 1 ||
        rows > kMaxI32 || grid_w > kMaxI32 || grid_h > kMaxI32 || dim > kMaxI32 ||
        grid_w > (std::numeric_limits<int64_t>::max)() / grid_h ||
        grid_w * grid_h != rows ||
        rows > (std::numeric_limits<int64_t>::max)() / dim ||
        out.main.size() != static_cast<size_t>(rows * dim)) {
        err = "invalid SVE1 payload dimensions";
        return false;
    }
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    std::FILE* f = std::fopen(out_path.c_str(), "wb");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    if (f == nullptr) {
        err = "cannot write " + out_path;
        return false;
    }
    const int32_t hdr[5] = {
        kSve1Magic,
        static_cast<int32_t>(rows),
        static_cast<int32_t>(grid_w),
        static_cast<int32_t>(grid_h),
        static_cast<int32_t>(dim),
    };
    const bool ok =
        std::fwrite(hdr, sizeof(hdr), 1, f) == 1 &&
        std::fwrite(out.main.data(), sizeof(float) * static_cast<size_t>(dim),
                    static_cast<size_t>(rows), f) == static_cast<size_t>(rows);
    const bool close_ok = (std::fclose(f) == 0);
    if (!ok || !close_ok) {
        err = "short write to " + out_path;
        return false;
    }
    return true;
}

/// Opt-in configuration for Dynamic Vision Loan command execution (default OFF).
struct VisionLoanCmdConfig {
    bool enabled = false;  ///< Opt-in flag; MUST default to OFF.
    int64_t default_max_tokens = 0;
    int64_t default_min_tokens = 0;
    int64_t expected_embd = 0;
};

struct VisionLoanCmdResult {
    bool ok = false;
    std::string error;
    std::vector<std::string> replies;
};

/// Executes `ENC` / `ENCM` / `ENCB` / `ENCMB` stdin commands using a host-staged vision encoder.
///
/// Safety invariants:
/// 1. Opt-in default OFF (`config.enabled == false` rejects commands without borrowing GPU memory).
/// 2. Preprocesses every image on the CPU first so bad files or token-limit overflows never borrow GPU memory.
/// 3. Borrows ExpertCache spans ONCE for the entire batch via `borrow_fn`, then unconditionally detaches and
///    restores experts via RAII `LoanGuard` before returning—even on attach failure or encode exception.
class VisionLoanCmd {
public:
    explicit VisionLoanCmd(VisionLoanCmdConfig config = {}) : config_(config) {}

    bool enabled() const noexcept { return config_.enabled; }
    void set_enabled(bool enabled) noexcept { config_.enabled = enabled; }
    const VisionLoanCmdConfig& config() const noexcept { return config_; }

    /// Runs one ENC/ENCM/ENCB/ENCMB command.
    ///
    /// `prepare_fn` signature:
    ///   bool(const std::string& img_path, int64_t align, int64_t eff_min, int64_t eff_max,
    ///        VisionLoanSize& out_sz, std::vector<float>& out_rgb, std::string& err)
    /// `borrow_fn` signature:
    ///   bool(const std::vector<uint64_t>& block_sizes, std::vector<std::pair<uint8_t*, uint64_t>>& spans,
    ///        void*& stream, std::string& err)
    /// `return_fn` signature:
    ///   bool(std::string& err)
    template <class VisionEncoder, class PrepareFn, class BorrowFn, class ReturnFn>
    VisionLoanCmdResult execute(const std::string& line, VisionEncoder& vision_dyn, bool vision_dyn_ready,
                                MediaCache& media_cache, PrepareFn&& prepare_fn,
                                BorrowFn&& borrow_fn, ReturnFn&& return_fn) const {
        using Clock = std::chrono::steady_clock;
        VisionLoanCmdResult res;

        EncCommand cmd;
        if (!parse_enc_command(line, cmd, res.error)) return res;

        if (!config_.enabled) {
            res.error = "disabled: dynamic vision loan is opt-in (default OFF)";
            return res;
        }
        if (!vision_dyn_ready || !vision_dyn.staged()) {
            res.error = "no_room: in-engine dynamic vision encoder is not loaded";
            return res;
        }

        const int64_t eff_max = cmd.has_budget ? cmd.max_tokens : config_.default_max_tokens;
        const int64_t eff_min = cmd.has_budget ? cmd.min_tokens : config_.default_min_tokens;
        if (cmd.has_budget && config_.default_max_tokens > 0 && eff_max > config_.default_max_tokens) {
            res.error = "ENCB max_tokens (" + std::to_string(static_cast<long long>(eff_max)) +
                        ") exceeds startup --vision-max-tokens (" +
                        std::to_string(static_cast<long long>(config_.default_max_tokens)) + ")";
            return res;
        }

        const int64_t patch = vision_dyn.patch();
        const int64_t merge = vision_dyn.merge();
        int64_t align = 0;
        if (patch <= 0 || merge <= 0 || !vision_loan_cmd_detail::checked_mul_i64(patch, merge, align)) {
            res.error = "invalid vision patch/merge geometry";
            return res;
        }

        struct PrepImg {
            std::string out_path;
            VisionLoanSize sz;
            std::vector<float> rgb;
            Clock::time_point t0;
        };

        std::vector<PrepImg> prepped;
        prepped.reserve(cmd.jobs.size());
        int64_t max_patches = 0;

        for (const auto& job : cmd.jobs) {
            const auto t0 = Clock::now();
            VisionLoanSize sz{};
            std::vector<float> rgb;
            std::string perr;
            if (!prepare_fn(job.first, align, eff_min, eff_max, sz, rgb, perr) || sz.w <= 0 || sz.h <= 0) {
                res.error = perr.empty() ? ("cannot prepare the image " + job.first) : perr;
                return res;
            }
            int64_t n_tok = 0;
            if (!vision_loan_cmd_detail::checked_mul_i64(sz.w / align, sz.h / align, n_tok)) {
                res.error = "image token count overflow";
                return res;
            }
            if (eff_max > 0 && n_tok > eff_max && (n_tok - eff_max) > eff_max / 8) {
                res.error = "the picture became " + std::to_string(static_cast<long long>(n_tok)) +
                            " image tokens, over the limit of " +
                            std::to_string(static_cast<long long>(eff_max)) + " (vision.max_tokens)";
                return res;
            }
            int64_t patches = 0;
            if (!vision_loan_cmd_detail::checked_mul_i64(sz.w / patch, sz.h / patch, patches) || patches <= 0) {
                res.error = "image produced zero patches";
                return res;
            }
            max_patches = (std::max)(max_patches, patches);
            prepped.push_back({job.second, sz, std::move(rgb), t0});
        }

        if (max_patches <= 0) {
            res.error = "no images to encode";
            return res;
        }

        const std::vector<uint64_t> block_sizes = vision_dyn.staged_block_sizes(max_patches);
        std::vector<std::pair<uint8_t*, uint64_t>> spans;
        void* stream = nullptr;
        if (!borrow_fn(block_sizes, spans, stream, res.error)) {
            if (res.error.empty()) res.error = "no_room: borrowing expert-cache spans failed";
            return res;
        }

        std::vector<std::string> replies;
        replies.reserve(prepped.size());
        std::string fail;
        std::string ret_err;
        {
            struct LoanGuard {
                VisionEncoder& vis;
                ReturnFn& ret;
                std::string& rerr;
                ~LoanGuard() noexcept {
                    try {
                        vis.detach();
                        if (!ret(rerr) && rerr.empty()) rerr = "restoring borrowed expert-cache slots failed";
                    } catch (const std::exception& ex) {
                        if (rerr.empty()) rerr = (ex.what() && ex.what()[0] != '\0') ? ex.what() : "restoring borrowed expert-cache slots failed";
                    } catch (...) {
                        if (rerr.empty()) rerr = "restoring borrowed expert-cache slots failed";
                    }
                }
            } guard{vision_dyn, return_fn, ret_err};

            if (!vision_dyn.attach(stream, spans, max_patches, fail)) {
                if (fail.empty()) fail = "the dynamic vision encoder could not attach";
            } else {
                for (const PrepImg& item : prepped) {
                    decltype(vision_dyn.encode(item.rgb.data(), item.sz.w, item.sz.h)) out;
                    try {
                        out = vision_dyn.encode(item.rgb.data(), item.sz.w, item.sz.h);
                    } catch (const std::exception& ex) {
                        fail = (ex.what() && ex.what()[0] != '\0') ? ex.what() : "vision encode failed";
                        break;
                    }
                    const int64_t out_rows = out.rows;
                    const int64_t out_gw = out.grid_w;
                    const int64_t out_gh = out.grid_h;
                    const int64_t out_dim = out.dim;
                    int64_t out_grid = 0;
                    if (out_rows < 1 || out_gw < 1 || out_gh < 1 ||
                        !vision_loan_cmd_detail::checked_mul_i64(out_gw, out_gh, out_grid) ||
                        out_grid != out_rows ||
                        (config_.expected_embd > 0 && out_dim != config_.expected_embd)) {
                        fail = "the image grid or embedding width does not match the model";
                        break;
                    }
                    if (!write_sve1_record(item.out_path, out, fail)) break;

                    std::string handle;
                    if (cmd.retain) {
                        MediaBlock block;
                        block.n_rows = out_rows;
                        block.nx = out_gw;
                        block.ny = out_gh;
                        block.dim = out_dim;
                        block.rows = std::make_shared<const std::vector<float>>(std::move(out.main));
                        handle = media_cache.put(std::move(block));
                    }
                    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - item.t0).count();
                    replies.push_back("ENC OK " + std::to_string(static_cast<long long>(out_rows)) + " " +
                                      std::to_string(static_cast<long long>(out_gw)) + " " +
                                      std::to_string(static_cast<long long>(out_gh)) + " " +
                                      std::to_string(std::llround(ms)) +
                                      (handle.empty() ? "" : " media=" + handle));
                }
            }
        }

        if (!ret_err.empty() && fail.empty()) fail = ret_err;
        if (!fail.empty()) {
            res.ok = false;
            res.error = std::move(fail);
            return res;
        }
        res.ok = true;
        res.replies = std::move(replies);
        return res;
    }

    static void write_result(const VisionLoanCmdResult& res, std::FILE* out = stdout) {
        if (out == nullptr) return;
        if (!res.ok) {
            std::fprintf(out, "ENC ERR %s\n", res.error.c_str());
        } else {
            for (const std::string& r : res.replies) std::fprintf(out, "%s\n", r.c_str());
        }
        std::fflush(out);
    }

private:
    VisionLoanCmdConfig config_;
};

/// Convenience wrapper matching XeStrata's `handle_enc_command` protocol with explicit opt-in config (default OFF).
template <class VisionEncoder, class PrepareFn, class BorrowFn, class ReturnFn>
inline VisionLoanCmdResult handle_enc_command(const std::string& line, VisionEncoder& vision_dyn,
                                              bool vision_dyn_ready, const VisionLoanCmdConfig& config,
                                              MediaCache& media_cache, PrepareFn&& prepare_fn,
                                              BorrowFn&& borrow_fn, ReturnFn&& return_fn,
                                              std::FILE* out = stdout) {
    VisionLoanCmd cmd(config);
    VisionLoanCmdResult res = cmd.execute(line, vision_dyn, vision_dyn_ready, media_cache,
                                          std::forward<PrepareFn>(prepare_fn),
                                          std::forward<BorrowFn>(borrow_fn),
                                          std::forward<ReturnFn>(return_fn));
    VisionLoanCmd::write_result(res, out);
    return res;
}

}  // namespace strata::program
