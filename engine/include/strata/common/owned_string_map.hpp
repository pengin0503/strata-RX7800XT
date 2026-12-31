#pragma once
#include <cstddef>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace strata::common {
// Owning keys, borrowed allocation-free probes on standard libraries with
// C++20 heterogeneous unordered lookup. No lifetime coupling to parser
// buffers, and ordinary copy/move/rehash semantics remain intact.
struct StringViewHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view view) const noexcept {
        return std::hash<std::string_view>{}(view);
    }
};
template<class Value>
using OwnedStringMap = std::unordered_map<std::string, Value, StringViewHash, std::equal_to<>>;
template<class Value>
inline auto find_string(const OwnedStringMap<Value>& map, std::string_view key) {
#if defined(__cpp_lib_generic_unordered_lookup) && __cpp_lib_generic_unordered_lookup >= 201811L
    return map.find(key);
#else
    return map.find(std::string(key));
#endif
}
template<class Value>
inline auto find_string(OwnedStringMap<Value>& map, std::string_view key) {
#if defined(__cpp_lib_generic_unordered_lookup) && __cpp_lib_generic_unordered_lookup >= 201811L
    return map.find(key);
#else
    return map.find(std::string(key));
#endif
}
} // namespace strata::common
