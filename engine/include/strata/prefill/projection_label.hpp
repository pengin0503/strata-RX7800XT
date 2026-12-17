#pragma once

#include <string>

namespace strata::prefill {

// Non-owning for a synchronous projection submission. Format the weight
// name only when a failure or explicitly enabled cold trace needs it.
template<class View>
class ProjectionLabel {
    const View* view_ = nullptr;
    const char* suffix_ = nullptr;
    const std::string* ready_ = nullptr;
public:
    ProjectionLabel(const std::string& ready) : ready_(&ready) {}
    ProjectionLabel(std::string&&) = delete;
    ProjectionLabel(const View& view, const char* suffix) : view_(&view), suffix_(suffix) {}

    std::string diagnostic() const { return view_ ? view_->name(suffix_) : *ready_; }
};

} // namespace strata::prefill
