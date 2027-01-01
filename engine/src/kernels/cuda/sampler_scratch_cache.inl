template<class Mutex = std::mutex>
int2* split_scratch(void* stream, size_t entries, bool may_allocate = true) {
    struct Slot {
        int device;
        void* stream;
        int2* ptr;
        size_t entries;
        size_t failed;
        uint32_t fail_cooldown;
    };
    static Mutex mu;
    static std::vector<Slot> slots;
    static std::vector<int2*> retired;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    // A single global last-stream entry thrashes when slots alternate.
    // Keep four non-owning entries per host thread. Only the locked pool
    // allocates; a cached old pointer remains valid after another worker
    // grows its slot because retired buffers stay alive for queued kernels.
    struct Recent { int device; void* stream; int2* ptr; size_t entries; };
    static thread_local Recent recent[4]{};
    static thread_local unsigned next = 0;
    Recent* match = nullptr;
    for (Recent& r : recent) {
        if (r.ptr && r.device == device && r.stream == stream) {
            if (r.entries >= entries) return r.ptr;
            match = &r;
            break;
        }
    }
    // A queued verify cannot cross an implicit allocation fence here.
    // Cold/growth cases retain the original synchronous-call sequence.
    if (!may_allocate) return nullptr;
    auto publish_fast = [&](int2* p, size_t e) {
        if (!match) match = &recent[next++ % 4];
        *match = {device, stream, p, e};
    };
    std::lock_guard<Mutex> lock(mu);
    Slot* slot = nullptr;
    for (Slot& s : slots) if (s.device == device && s.stream == stream) { slot = &s; break; }
    if (slot == nullptr) {
        slots.push_back({device, stream, nullptr, 0, 0, 0});
        slot = &slots.back();
    }
    if (slot->entries >= entries) {
        publish_fast(slot->ptr, slot->entries);
        return slot->ptr;
    }
    if (slot->failed != 0 && entries >= slot->failed && slot->fail_cooldown > 0) {
        --slot->fail_cooldown;
        return nullptr;
    }
    constexpr size_t kCap = (size_t) kSplitMaxRows * kSplitMaxBlocks * kSelMax;
    size_t want = 2 * slot->entries < kCap ? 2 * slot->entries : kCap;
    if (want < entries) want = entries;
    int2* ptr = nullptr;
    if (cudaMalloc(&ptr, want * sizeof(int2)) != cudaSuccess) {
        (void) cudaGetLastError();
        if (want == entries || cudaMalloc(&ptr, entries * sizeof(int2)) != cudaSuccess) {
            (void) cudaGetLastError();
            slot->failed = entries;
            slot->fail_cooldown = 64u;
            return nullptr;
        }
        want = entries;
    }
    if (slot->ptr != nullptr) retired.push_back(slot->ptr);
    slot->ptr = ptr;
    slot->entries = want;
    slot->failed = 0;
    slot->fail_cooldown = 0;
    publish_fast(ptr, want);
    return ptr;
}
