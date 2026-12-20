#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::program {

// Only the one-shot generator may abandon its ending state. The caller
// proves no successor/observer exists; GEN can reuse even an EOS session.
enum class TerminalVerifyStop { None, Budget, Eos };
struct TerminalVerifyCommit {
    TerminalVerifyStop reason = TerminalVerifyStop::None;
    int emitted = 0;
};

template<class Token, class IsEos>
TerminalVerifyCommit terminal_verify_commit(bool deferred, int width, int kept, int64_t remaining,
                                             const Token* out, IsEos is_eos) {
    if (!deferred || width < 2 || kept < 1 || kept > width || remaining <= 0 || !out) return {};
    const int exposed = static_cast<int>((std::min<int64_t>)(kept, remaining));
    for (int i = 0; i < exposed; ++i)
        if (is_eos(out[i])) return {TerminalVerifyStop::Eos, i + 1};
    if (kept >= remaining) return {TerminalVerifyStop::Budget, exposed};
    return {};
}

}  // namespace strata::program
