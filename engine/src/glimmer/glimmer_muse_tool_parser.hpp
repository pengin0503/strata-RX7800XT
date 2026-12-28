#pragma once
// Citri PR #17 port: Muse Glimmer recipient-namespace tool-call resolution.
// Pure C++23, zero external JSON dependency.
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace strata::glimmer::muse_tool {

struct ResolvedToolCall {
    std::string name;
    bool remapped{false};
};

[[nodiscard]] constexpr std::string_view last_segment(std::string_view name, char sep = '.') noexcept {
    const std::size_t pos = name.rfind(sep);
    if (pos == std::string_view::npos) return name;
    return (pos + 1U < name.size()) ? name.substr(pos + 1U) : std::string_view{};
}

[[nodiscard]] inline bool contains_tool(
    std::span<const std::string_view> known_tools, std::string_view name) noexcept {
    for (std::string_view t : known_tools) {
        if (t == name) return true;
    }
    return false;
}

// Exact Citri PR #17 rule:
// - If written_name is in known_tools -> keep written_name.
// - Else if recipient is non-empty, in known_tools, and
//   last_segment(written_name) == last_segment(recipient) -> remap to recipient.
// - Otherwise return std::nullopt (treat as plain assistant text).
[[nodiscard]] inline std::optional<ResolvedToolCall> resolve_tool_name(
    std::string_view written_name,
    std::string_view recipient,
    std::span<const std::string_view> known_tools) {
    if (!written_name.empty() && contains_tool(known_tools, written_name)) {
        return ResolvedToolCall{std::string(written_name), false};
    }
    const std::string_view w_seg = last_segment(written_name);
    const std::string_view r_seg = last_segment(recipient);
    if (!recipient.empty() && !w_seg.empty() && w_seg == r_seg &&
        contains_tool(known_tools, recipient)) {
        return ResolvedToolCall{std::string(recipient), true};
    }
    return std::nullopt;
}

} // namespace strata::glimmer::muse_tool
