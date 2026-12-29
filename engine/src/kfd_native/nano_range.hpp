// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "../nemochonk/nemochonk_gguf_reader.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace strata::kfd::nano {

struct Range {
    uint64_t offset, bytes;
    uint32_t type;
};

// Validate the entire projection before selecting one expert. The two
// projections can have different GGML types and therefore different strides.
inline Range expert_range(const strata::nemochonk::GgufParsedTensor& t, uint32_t id, bool up) {
    const auto& d = t.dims;
    if (id >= 512 || !(d.size() == 3 || (d.size() == 4 && d[3] == 1)) ||
        d[0] != (up ? 768u : 4096u) || d[1] != (up ? 4096u : 768u) || d[2] != 512)
        throw std::runtime_error("Invalid Nano expert index or dimensions for " + t.name);

    const auto bytes = strata::nemochonk::ggml_tensor_bytes(t.ggml_type_id, d[0], d[0] * d[1] * d[2]);
    if (!bytes || *bytes != t.byte_size || t.absolute_offset > UINT64_MAX - t.byte_size)
        throw std::runtime_error("Invalid Nano expert payload for " + t.name);

    const uint64_t stride = t.byte_size / 512;
    return {t.absolute_offset + id * stride, stride, t.ggml_type_id};
}

} // namespace strata::kfd::nano
