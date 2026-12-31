// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
namespace strata::core {
// Recovery for a *confirmed* graph instantiate OOM. Only cold-safe prefill
// slots may be supplied: the caller may still need all prepared draft graphs.
template<class Error, class Graph, class Slots, class Sync, class Drop, class Retry>
Error reclaim_prefill_graphs(Error oom, Error success, Graph& current, Slots& host_inputs, Slots& dev_inputs,
                             Sync sync, Drop drop, Retry retry) {
    auto candidate = [&](Graph& g) { return &g != &current && bool(g); };
    bool any = false;
    for (auto& g : host_inputs) any |= candidate(g);
    for (auto& g : dev_inputs) any |= candidate(g);
    if (!any) return oom;
    Error code = sync();
    auto retire = [&](auto& slots) {
        for (auto& g : slots) if (code == success && candidate(g)) {
            code = drop(g);
            if (code == success) g = {};
        }
    };
    retire(host_inputs);
    retire(dev_inputs);
    return code == success ? retry() : code;
}
}
