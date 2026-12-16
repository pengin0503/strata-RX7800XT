#pragma once

#include <atomic>
#include <deque>
#include <string>
#include <utility>

namespace strata::program {

// push/pop and the batch scans of lines run under the same stdin mutex.
// Prompt and decode workers read only stop_req, never the queue.
struct ServeCommands {
    std::atomic<bool> stop_req{false};
    std::deque<std::string> lines;

    static bool generation(const std::string& s) {
        return s.rfind("GEN ", 0) == 0 || s.rfind("GENI ", 0) == 0 ||
               s.rfind("BGEN ", 0) == 0 || s.rfind("BGENI ", 0) == 0;
    }

    // A STOP after a still-queued generation (including one read() with both
    // lines) belongs to that command. Otherwise interrupt the live request.
    // A repeated STOP never becomes an independent command.
    bool push(std::string&& line) {
        if (line == "STOP") {
            // A coalesced read can have a slot control between GEN and its
            // STOP. Leave those controls in order and tag the queued GEN,
            // rather than cancelling an unrelated, currently live request.
            auto at = lines.end();
            while (at != lines.begin()) {
                const auto& prev = *(at - 1);
                if (prev == "STOP") return false;
                if (generation(prev)) {
                    lines.insert(at, std::move(line));
                    return true;
                }
                if (prev.rfind("BSTOP ", 0) != 0 && prev.rfind("BYIELD ", 0) != 0 &&
                    prev.rfind("BCO ", 0) != 0) break;
                --at;
            }
            stop_req.store(true);
            return false;
        }
        lines.push_back(std::move(line));
        return true;
    }

    bool pop(std::string& line) {
        if (lines.empty()) return false;
        line = std::move(lines.front());
        lines.pop_front();
        if (generation(line)) {
            const bool cancelled = !lines.empty() && lines.front() == "STOP";
            if (cancelled) lines.pop_front();
            // Reset stale STOP at dequeue, not after a profile save/pipe drain:
            // a STOP received during startup must survive until the first chunk.
            stop_req.store(cancelled);
        }
        return true;
    }
};

}  // namespace strata::program
