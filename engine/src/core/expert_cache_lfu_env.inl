// Included inside the cache implementation namespace (also by the host fixture).
// Opt-in frequency-aware hot-expert pin/decay guard (default OFF, dynamic std::getenv).
// Prevents one-off cold experts from evicting hot experts on 16 GiB RX 7800 XT VRAM,
// cutting redundant PCIe H2D transfers under Zipfian MoE expert routing.
bool expert_cache_lfu_guard_enabled() noexcept {
    const char* raw = std::getenv("STRATA_EXPERT_CACHE_LFU_GUARD");
    if (raw == nullptr || raw[0] == '\0') return false;
    if (std::strcmp(raw, "1") == 0) return true;
    if (std::strcmp(raw, "0") == 0) return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) return false;
            ++a; ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(raw, "true") || eq_ci(raw, "on") || eq_ci(raw, "yes");
}

uint32_t expert_cache_lfu_pin_threshold() noexcept {
    const char* raw = std::getenv("STRATA_EXPERT_CACHE_LFU_PIN_MIN");
    if (raw == nullptr || raw[0] == '\0' || raw[0] == '-') return 4u;
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(raw, &end, 10);
    if (errno == 0 && end != raw && *end == '\0' && v >= 2ULL && v <= 255ULL) {
        return static_cast<uint32_t>(v);
    }
    return 4u;
}
