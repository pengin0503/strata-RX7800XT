#pragma once
// A source buffer is recyclable only after a positive completion receipt.
// Runtime error codes, including query/synchronization errors, are not proof
// that a DMA read stopped. Keep the lifetime state unchanged on failure.
namespace strata::core {
template<class Status, class Query, class Wait>
Status complete_stage_read(char& live, bool has_event, Status success, Status not_ready, Status invalid,
                           Query&& query, Wait&& wait) {
    if (!live) return success;
    if (!has_event) return invalid;
    auto result = query();
    if (result == not_ready) result = wait();
    if (result == success) live = 0;
    return result;
}
} // namespace strata::core
