// src/quant/types.cpp - the quant type table.
#include "strata/quant/types.hpp"
#include "strata/quant/gguf_wire_layout.hpp"

#include <array>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "internal.hpp"

namespace strata::quant {
namespace {

constexpr Type kQ80 = Type::Q8_0, kQ81 = Type::Q8_1, kQ8K = Type::Q8_K;

// Strictly ascending by id (sparse ids: 0..43 with holes, 144..149 trellis).
constexpr TypeInfo kTable[] = {
    {Type::F32,     "f32",     1,        4,                     Type::F32,  false, false},
    {Type::F16,     "f16",     1,        2,                     Type::F16,  false, false},
    {Type::Q4_0,    "q4_0",    QK4_0,    sizeof(block_q4_0),    kQ80,       true,  false},
    {Type::Q4_1,    "q4_1",    QK4_1,    sizeof(block_q4_1),    kQ81,       true,  false},
    {Type::Q5_0,    "q5_0",    QK5_0,    sizeof(block_q5_0),    kQ80,       true,  false},
    {Type::Q5_1,    "q5_1",    QK5_1,    sizeof(block_q5_1),    kQ81,       true,  false},
    {Type::Q8_0,    "q8_0",    QK8_0,    sizeof(block_q8_0),    kQ80,       true,  true},
    {Type::Q8_1,    "q8_1",    QK8_1,    sizeof(block_q8_1),    kQ81,       false, true},
    {Type::Q2_K,    "q2_K",    QK_K,     sizeof(block_q2_K),    kQ8K,       true,  false},
    {Type::Q3_K,    "q3_K",    QK_K,     sizeof(block_q3_K),    kQ8K,       true,  false},
    {Type::Q4_K,    "q4_K",    QK_K,     sizeof(block_q4_K),    kQ8K,       true,  false},
    {Type::Q5_K,    "q5_K",    QK_K,     sizeof(block_q5_K),    kQ8K,       true,  false},
    {Type::Q6_K,    "q6_K",    QK_K,     sizeof(block_q6_K),    kQ8K,       true,  false},
    {Type::Q8_K,    "q8_K",    QK_K,     sizeof(block_q8_K),    kQ8K,       false, true},
    {Type::IQ2_XXS, "iq2_xxs", QK_K,     sizeof(block_iq2_xxs), kQ8K,       true,  false},
    {Type::IQ2_XS,  "iq2_xs",  QK_K,     sizeof(block_iq2_xs),  kQ8K,       true,  false},
    {Type::IQ3_XXS, "iq3_xxs", QK_K,     sizeof(block_iq3_xxs), kQ8K,       true,  false},
    {Type::IQ1_S,   "iq1_s",   QK_K,     sizeof(block_iq1_s),   kQ8K,       true,  false},
    {Type::IQ4_NL,  "iq4_nl",  QK4_NL,   sizeof(block_iq4_nl),  kQ80,       true,  false},
    {Type::IQ3_S,   "iq3_s",   QK_K,     sizeof(block_iq3_s),   kQ8K,       true,  false},
    {Type::IQ2_S,   "iq2_s",   QK_K,     sizeof(block_iq2_s),   kQ8K,       true,  false},
    {Type::IQ4_XS,  "iq4_xs",  QK_K,     sizeof(block_iq4_xs),  kQ8K,       true,  false},
    {Type::I8,      "i8",      1,        1,                     Type::I8,  false, false},
    {Type::I16,     "i16",     1,        2,                     Type::I16, false, false},
    {Type::IQ1_M,   "iq1_m",   QK_K,     sizeof(block_iq1_m),   kQ8K,       true,  false},
    {Type::BF16,    "bf16",    1,        2,                     Type::BF16, false, false},
    // Decodable wire formats; this does not imply a native packed dot or GPU kernel.
    {Type::TQ1_0,   "tq1_0",   QK_K,     sizeof(block_tq1_0),   kQ8K,       false, false},
    {Type::TQ2_0,   "tq2_0",   QK_K,     sizeof(block_tq2_0),   kQ8K,       false, false},
    {Type::MXFP4,   "mxfp4",   QK_MXFP4, sizeof(block_mxfp4),   kQ80,       true,  false},
    {Type::NVFP4,   "nvfp4",   QK_NVFP4, sizeof(block_nvfp4),   kQ80,       true,  false},
    {Type::Q1_0,    "q1_0",    QK1_0,    sizeof(block_q1_0),    kQ80,       false, false},
    {Type::Q2_0,    "q2_0",    QK2_0,    sizeof(block_q2_0),    kQ80,       true,  false},
    {Type::F8_E4M3, "f8_e4m3", 1, 1, Type::F8_E4M3, false, false},
    // Trellis types: 128 values a block, 2 + 4K bytes (2 + 8K for the pair layout); rows are tq_cpu.hpp's.
    {Type::TQ2_T,   "tq2_t",   128,      34,                    kQ80,       false, false},
    {Type::TQK6,    "tqk6",    128,      26,                    kQ80,       false, false},
    {Type::TQK7,    "tqk7",    128,      30,                    kQ80,       false, false},
    {Type::TQP5,    "tqp5",    128,      42,                    kQ80,       false, false},
    {Type::TQP6,    "tqp6",    128,      50,                    kQ80,       false, false},
    {Type::TQP7,    "tqp7",    128,      58,                    kQ80,       false, false},
};

constexpr size_t kTableCount = sizeof(kTable) / sizeof(kTable[0]);

constexpr bool table_invariants_ok() noexcept {
    for (size_t i = 0; i < kTableCount; ++i) {
        if (kTable[i].name == nullptr || kTable[i].name[0] == '\0') return false;
        if (kTable[i].blck <= 0 || kTable[i].bytes == 0) return false;
        // Implementation structs remain authoritative for CPU code; a
        // mismatching generated on-disk layout is a compile error.
        // Value iteration keeps this compile-time assertion valid even
        // with GCC ASan instrumentation of the global lookup array.
        bool matched = false;
        for (const auto& wire : kGgufWireLayouts) {
            if (wire.id != static_cast<uint32_t>(kTable[i].type)) continue;
            matched = wire.elements == static_cast<uint32_t>(kTable[i].blck) &&
                      wire.bytes == kTable[i].bytes;
            break;
        }
        if (!matched) return false;
        if (i > 0 && static_cast<int32_t>(kTable[i - 1].type) >= static_cast<int32_t>(kTable[i].type)) {
            return false;
        }
    }
    return true;
}

static_assert(table_invariants_ok(), "CPU quant descriptors must be sorted and match generated wire geometry");

// Compact wire-ID -> table-index mapping derived exclusively from kTable.
constexpr size_t kLastWireId=static_cast<size_t>(kTable[kTableCount-1].type);
constexpr size_t kWireIdCount=std::min<size_t>(kLastWireId+1,256);
static_assert(static_cast<int>(kTable[0].type)>=0,"negative wire ID");
static_assert(kTableCount < 255,"compact type index sentinel must stay distinct");
constexpr auto kByWireId=[](){
    std::array<uint8_t,kWireIdCount> result{};
    for(auto& x:result) x=255;
    for(size_t i=0;i<kTableCount;++i) {
        const auto id=static_cast<size_t>(kTable[i].type);
        if (id < result.size()) result[id]=static_cast<uint8_t>(i);
    }
    return result;
}();

}  // namespace

const TypeInfo* type_info(int type) noexcept {
    if(static_cast<unsigned>(type)>=kWireIdCount) {
        // Unregistered IDs fail closed. A future sparse extension above 255
        // need not allocate a giant dense table.
        if constexpr(kLastWireId>=kWireIdCount) {
            if(static_cast<unsigned>(type)>kLastWireId) return nullptr;
            const TypeInfo* end=kTable+kTableCount;
            auto it=std::lower_bound(kTable,end,type,[](const TypeInfo& x,int key){
                return static_cast<int>(x.type)<key;
            });
            return it!=end && static_cast<int>(it->type)==type?it:nullptr;
        }
        return nullptr;
    }
    const auto idx=kByWireId[static_cast<size_t>(type)];
    return idx==255?nullptr:&kTable[idx];
}

size_t row_bytes(int type, int64_t n) noexcept {
    const TypeInfo* t = type_info(type);
    if (t == nullptr || n < 0 || (n % t->blck) != 0) return 0;
    const uint64_t blocks = static_cast<uint64_t>(n / t->blck);
    if (blocks > (std::numeric_limits<size_t>::max() / t->bytes)) return 0;
    return static_cast<size_t>(blocks) * t->bytes;
}

}  // namespace strata::quant
