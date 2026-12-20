// engine/src/core/conversation_file_io.inl - platform file I/O, publisher, and aligned sink/source
// Included inside `namespace strata::core { namespace { ... } }` by conversation_file.cpp.

// ---- file I/O in aligned blocks up to 16 MiB.  Linux: O_DIRECT when the filesystem takes it (no page cache, so a
// 1.2 GB session neither evicts other files nor is charged to the engine's memory cgroup), buffered I/O otherwise
// (tmpfs, a filesystem that refuses an aligned direct transfer, or STRATA_SESSION_BUFFERED=1).  Windows and other
// systems: ordinary buffered I/O, same blocks.
constexpr size_t kAlign = 4096, kBlock = 16u << 20;

inline size_t aligned_buf_size(uint64_t expected_bytes) {
    if (expected_bytes == 0) return kAlign;
    if (expected_bytes >= kBlock) return kBlock;
    return (size_t) ((expected_bytes + kAlign - 1) / kAlign * kAlign);
}

#ifdef _WIN32
struct AlignedFree { void operator()(uint8_t* p) const { _aligned_free(p); } };
using Aligned = std::unique_ptr<uint8_t, AlignedFree>;
Aligned aligned_block(size_t bytes = kBlock) {
    const size_t n = aligned_buf_size(bytes);
    return Aligned(static_cast<uint8_t*>(_aligned_malloc(n, kAlign)));
}
#else
struct AlignedFree { void operator()(uint8_t* p) const { std::free(p); } };
using Aligned = std::unique_ptr<uint8_t, AlignedFree>;
Aligned aligned_block(size_t bytes = kBlock) {
    const size_t n = aligned_buf_size(bytes);
    return Aligned(static_cast<uint8_t*>(std::aligned_alloc(kAlign, n)));
}
#endif

uint64_t random64() {
    std::random_device rd;
    uint64_t r = (uint64_t(rd()) << 32) ^ rd();
    r ^= (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() * P1;
#ifdef _WIN32
    r ^= (uint64_t) _getpid() * P2;
#else
    r ^= (uint64_t) ::getpid() * P2;
#endif
    return r;
}

// The temporary name beside the destination: hidden (a leading dot, which the server never accepts as a session
// name), unique, and short enough for any filesystem whatever the destination's length.
std::string temp_name(const std::string& leaf) {
    size_t keep = std::min<size_t>(leaf.size(), 64);
    while (keep > 0 && keep < leaf.size() && (uint8_t(leaf[keep]) & 0xC0) == 0x80) --keep;   // whole UTF-8 chars
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long) random64());
    return "." + leaf.substr(0, keep) + "." + hex + ".tmp";
}

// a test's injected failure at `step`: its errno value (0 = none)
int injected(const std::function<int(const char*)>* fault, const char* step) {
    return fault && *fault ? (*fault)(step) : 0;
}

bool split_path(const std::string& path, std::string& dir, std::string& leaf, std::string& error) {
    const size_t cut = path.find_last_of(
#ifdef _WIN32
        "/\\"
#else
        "/"
#endif
    );
    if (cut == std::string::npos) {
#ifdef _WIN32
        if (path.size() >= 2 &&
            ((path[0] >= 'A' && path[0] <= 'Z') || (path[0] >= 'a' && path[0] <= 'z')) &&
            path[1] == ':') {
            dir = path.substr(0, 2);
            leaf = path.substr(2);
        } else {
            dir.clear();
            leaf = path;
        }
#else
        dir.clear();
        leaf = path;
#endif
    } else {
        dir = path.substr(0, cut == 0 ? 1 : cut);
        leaf = path.substr(cut + 1);
    }
    if (leaf.empty() || leaf == "." || leaf == "..") { error = "session file: " + path + " names no file"; return false; }
    return true;
}

#ifdef _WIN32
// paths reach the engine as UTF-8 (the server writes its commands as UTF-8); invalid UTF-8 is refused, not replaced
bool wide(const std::string& s, std::wstring& w) {
    w.clear();
    if (s.empty()) return true;
    if (s.size() > (size_t) INT_MAX) return false;
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) return false;
    w.assign((size_t) n, L'\0');
    return MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), w.data(), n) == n;
}

SessionError win_kind(DWORD code) {
    switch (code) {
        case ERROR_DISK_FULL: case ERROR_HANDLE_DISK_FULL: case ERROR_FILE_TOO_LARGE: return SessionError::storage;
        case ERROR_NOT_ENOUGH_MEMORY: case ERROR_OUTOFMEMORY: return SessionError::memory;
        default: return SessionError::io;
    }
}

std::string last_error(DWORD code = GetLastError()) {
    char msg[256] = {};
    const DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, msg,
                                   sizeof msg, nullptr);
    std::string s(msg, n);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '.')) s.pop_back();
    return s.empty() ? "error " + std::to_string(code) : s;
}

class RawFile {
public:
    ~RawFile() { close(); }
    // a new file that did not exist (CREATE_NEW: never an existing file or link)
    bool create_new(const std::wstring& path) {
        close_quietly();
        refused_ = false; missing_ = false; last_error_ = 0;
        h_ = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) { { const DWORD c_ = GetLastError(); last_error_ = c_; kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        return true;
    }
    // a session to restore: the name itself is opened, never what a link or reparse point there points to; it must be
    // an ordinary disk file with one name
    bool open_session(const std::string& path, uint64_t& size) {
        close_quietly();
        refused_ = false; missing_ = false;
        std::wstring w;
        if (!wide(path, w)) { refused_ = true; error_ = "the path is not valid UTF-8"; return false; }
        h_ = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(h_, &info)) {
            const DWORD c_ = GetLastError();
            kind_ = win_kind(c_); error_ = last_error(c_);
            close_quietly();
            return false;
        }
        if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) {
            refused_ = true; error_ = "a link or reparse point, not a file";
            close_quietly();
            return false;
        }
        if ((info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || GetFileType(h_) != FILE_TYPE_DISK) {
            refused_ = true;
            error_ = "not a regular file";
            close_quietly();
            return false;
        }
        if (info.nNumberOfLinks != 1) {
            refused_ = true; error_ = "the file has more than one name (hard link)";
            close_quietly();
            return false;
        }
        size = (uint64_t(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
        return true;
    }
    // a model input: links followed (model folders are often linked)
    bool open_model(const std::string& path, uint64_t& size) {
        close_quietly();
        refused_ = false; missing_ = false;
        std::wstring w;
        if (!wide(path, w)) { refused_ = true; error_ = "the path is not valid UTF-8"; return false; }
        h_ = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                         nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            const DWORD code = GetLastError();
            missing_ = code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND;
            kind_ = win_kind(code); error_ = last_error(code);
            return false;
        }
        LARGE_INTEGER s{};
        if (!GetFileSizeEx(h_, &s) || s.QuadPart < 0) {
            const DWORD c_ = GetLastError();
            kind_ = win_kind(c_); error_ = s.QuadPart < 0 ? std::string("invalid file size") : last_error(c_);
            close_quietly();
            return false;
        }
        size = (uint64_t) s.QuadPart;
        return true;
    }
    bool is_open() const { return h_ != INVALID_HANDLE_VALUE; }
    bool direct() const { return false; }
    void advise_dontneed() const {}
    bool write_all(const uint8_t* p, size_t n) {
        if (n == 0) return true;
        while (n) {
            DWORD w = 0;
            const DWORD want = (DWORD) std::min<size_t>(n, size_t(1) << 30);
            if (!WriteFile(h_, p, want, &w, nullptr) || w == 0) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
            p += w; n -= w;
        }
        return true;
    }
    // bytes read, 0 at the end of the file, -1 on error
    long long read_some(uint8_t* p, size_t n) {
        if (n == 0) return 0;
        DWORD r = 0;
        if (!ReadFile(h_, p, (DWORD) std::min<size_t>(n, size_t(1) << 30), &r, nullptr)) {
            { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
            return -1;
        }
        return (long long) r;
    }
    bool read_at(uint64_t offset, uint8_t* p, size_t n) {
        if (n == 0) return true;
        LARGE_INTEGER at{};
        at.QuadPart = (LONGLONG) offset;
        if (!SetFilePointerEx(h_, at, nullptr, FILE_BEGIN)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        while (n) {
            const long long r = read_some(p, n);
            if (r <= 0) { if (r == 0) error_ = "file ends early"; return false; }
            p += r; n -= (size_t) r;
        }
        return true;
    }
    bool truncate(uint64_t n) {
        LARGE_INTEGER at{};
        at.QuadPart = (LONGLONG) n;
        if (SetFilePointerEx(h_, at, nullptr, FILE_BEGIN) && SetEndOfFile(h_)) return true;
        { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        return false;
    }
    bool sync() {
        if (FlushFileBuffers(h_)) return true;
        { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        return false;
    }
    bool close() {
        if (h_ == INVALID_HANDLE_VALUE) return true;
        const bool ok = CloseHandle(h_) != 0;
        if (!ok) { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        h_ = INVALID_HANDLE_VALUE;
        return ok;
    }
    const std::string& error() const { return error_; }
    bool missing() const { return missing_; }
    SessionError kind() const { return kind_; }
    // a validation refusal (a link, not a regular file, ...): bad input, not an I/O failure
    bool refused() const { return refused_; }
    DWORD last_error_code() const { return last_error_; }
private:
    void close_quietly() {
        if (h_ != INVALID_HANDLE_VALUE) {
            CloseHandle(h_);
            h_ = INVALID_HANDLE_VALUE;
        }
    }
    HANDLE h_ = INVALID_HANDLE_VALUE;
    DWORD last_error_ = 0;
    SessionError kind_ = SessionError::io;
    bool refused_ = false;
    bool missing_ = false;
    std::string error_;
};

// Where the file is published.  MoveFileExW replaces an existing destination (std::rename does not on Windows); the
// replacement is a rename on one volume, but Windows promises no transaction on every filesystem.  A directory cannot
// be flushed on Windows: the file's data was flushed (FlushFileBuffers) before the move, and the move is write-through.
class Publisher {
public:
    bool open(const std::string& path, std::string& error) {
        std::string dir, leaf;
        if (!split_path(path, dir, leaf, error)) return false;
        std::wstring wdir, wleaf;
        if (!wide(dir, wdir) || !wide(leaf, wleaf)) { error = "session file: the path is not valid UTF-8"; return false; }
        prefix_ = wdir.empty() ? std::wstring() : (wdir.back() == L'\\' || wdir.back() == L'/' ? wdir : wdir + L"\\");
        final_ = prefix_ + wleaf;
        leaf_ = leaf;
        return true;
    }
    bool create_temp(RawFile& f, std::string& error) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            std::wstring name;
            if (!wide(temp_name(leaf_), name)) { error = "session file: temporary name conversion failed"; return false; }
            temp_ = prefix_ + name;
            if (f.create_new(temp_)) { own_ = true; return true; }
            const DWORD code = f.last_error_code();
            if (code != ERROR_FILE_EXISTS && code != ERROR_ALREADY_EXISTS) break;
        }
        error = f.error();
        return false;
    }
    bool publish(std::string& error, bool, SessionStatus& st, const std::function<int(const char*)>* fault) {
        if (const int e = injected(fault, "rename")) { error = std::strerror(e); st.error = errno_kind(e); return false; }
        if (MoveFileExW(temp_.c_str(), final_.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            own_ = false;
            st.published = true;
            // Windows has no folder flush; a test can still make this step fail after the move
            if (const int e = injected(fault, "dir_flush")) {
                error = std::string("flushing the directory: ") + std::strerror(e);
                st.error = errno_kind(e);
                return false;
            }
            return true;
        }
        const DWORD c = GetLastError();
        st.error = win_kind(c);
        error = last_error(c);
        return false;
    }
    SessionError kind() const { return SessionError::io; }
    ~Publisher() { if (own_) DeleteFileW(temp_.c_str()); }   // only the temporary file this call created
private:
    std::wstring prefix_, final_, temp_;
    std::string leaf_;
    bool own_ = false;
};

bool free_space(const std::string& path, uint64_t& out) {
    std::wstring w;
    if (!wide(session_free_space_dir(path, true), w)) return false;
    ULARGE_INTEGER avail{};
    if (!GetDiskFreeSpaceExW(w.empty() ? nullptr : w.c_str(), &avail, nullptr, nullptr)) return false;
    out = avail.QuadPart;
    return true;
}
#else
#ifndef O_DIRECT
#define O_DIRECT 0            // not offered by this system: buffered I/O
#endif

// NEVER cache STRATA_SESSION_BUFFERED: callers and tests toggle it dynamically per operation.
bool buffered_forced() {
    const char* e = std::getenv("STRATA_SESSION_BUFFERED");
    return e != nullptr && e[0] == '1';
}

static_assert(sizeof(off_t) >= 8, "session files need 64-bit file offsets (large-file support)");

class RawFile {
public:
    ~RawFile() { close(); }
    // a new file that did not exist (O_CREAT|O_EXCL: never an existing file or link), readable by its owner only
    bool create_new(int dirfd, const std::string& name) {
        close_quietly();
        direct_ = false; missing_ = false; refused_ = false; last_errno_ = 0;
        for (;;) {
            fd_ = ::openat(dirfd, name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
            if (fd_ < 0 && errno == EINTR) continue;
            break;
        }
        if (fd_ < 0) {
            last_errno_ = errno;
            kind_ = errno_kind(last_errno_);
            error_ = std::strerror(last_errno_);
            return false;
        }
        try_direct();
        return true;
    }
    // a session to restore: the name itself is opened, never what a symbolic link there points to; it must be a
    // regular file with one name (no hard link to a file elsewhere).  Checked on the opened descriptor.
    bool open_session(const std::string& path, uint64_t& size) {
        close_quietly();
        direct_ = false; missing_ = false; refused_ = false; last_errno_ = 0;
        for (;;) {
            fd_ = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);   // NONBLOCK: a FIFO cannot hang
            if (fd_ < 0 && errno == EINTR) continue;
            break;
        }
        if (fd_ < 0) {
            last_errno_ = errno;
            refused_ = last_errno_ == ELOOP;
            kind_ = errno_kind(last_errno_);
            error_ = last_errno_ == ELOOP ? std::string("a symbolic link, not a file") : std::string(std::strerror(last_errno_));
            return false;
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) {
            last_errno_ = errno;
            kind_ = errno_kind(last_errno_);
            error_ = std::strerror(last_errno_);
            close_quietly();
            return false;
        }
        if (!S_ISREG(st.st_mode)) {
            refused_ = true; error_ = "not a regular file";
            close_quietly();
            return false;
        }
        if (st.st_nlink != 1) {
            refused_ = true; error_ = "the file has more than one name (hard link)";
            close_quietly();
            return false;
        }
        if (st.st_size < 0) {
            refused_ = true; error_ = "invalid file size";
            close_quietly();
            return false;
        }
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl >= 0) ::fcntl(fd_, F_SETFL, fl & ~O_NONBLOCK);
        size = (uint64_t) st.st_size;
        try_direct();
        if (!direct_) advise_sequential();
        return true;
    }
    // a model input: links followed (model folders are often linked)
    bool open_model(const std::string& path, uint64_t& size) {
        close_quietly();
        direct_ = false; missing_ = false; refused_ = false; last_errno_ = 0;
        for (;;) {
            fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd_ < 0 && errno == EINTR) continue;
            break;
        }
        if (fd_ < 0) {
            last_errno_ = errno;
            missing_ = last_errno_ == ENOENT;
            kind_ = errno_kind(last_errno_);
            error_ = std::strerror(last_errno_);
            return false;
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) {
            last_errno_ = errno;
            kind_ = errno_kind(last_errno_);
            error_ = std::strerror(last_errno_);
            close_quietly();
            return false;
        }
        if (!S_ISREG(st.st_mode) || st.st_size < 0) {
            error_ = st.st_size < 0 ? "invalid file size" : "not a regular file";
            close_quietly();
            return false;
        }
        size = (uint64_t) st.st_size;
        return true;
    }
    bool is_open() const { return fd_ >= 0; }
    bool direct() const { return direct_; }
    void advise_dontneed() const {
#if defined(POSIX_FADV_DONTNEED)
        if (fd_ >= 0 && !direct_) (void) ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
    }
    bool write_all(const uint8_t* p, size_t n) {
        if (n == 0) return true;
        while (n) {
            const ssize_t w = ::write(fd_, p, n);
            if (w < 0 && errno == EINTR) continue;
            // a filesystem that took O_DIRECT at open but refuses this transfer: nothing was written, go buffered
            if (w < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
            if (w <= 0) {
                const int e = w < 0 ? errno : 0;
                kind_ = w < 0 ? errno_kind(e) : SessionError::io;
                error_ = w < 0 ? std::strerror(e) : "short write";
                return false;
            }
            p += w; n -= (size_t) w;
        }
        return true;
    }
    // bytes read, 0 at the end of the file, -1 on error
    long long read_some(uint8_t* p, size_t n) {
        if (n == 0) return 0;
        for (;;) {
            const ssize_t r = ::read(fd_, p, n);
            if (r < 0 && errno == EINTR) continue;
            if (r < 0 && errno == EINVAL && direct_ && leave_direct()) {
                advise_sequential();
                continue;
            }
            if (r < 0) {
                const int e = errno;
                kind_ = errno_kind(e);
                error_ = std::strerror(e);
            }
            return (long long) r;
        }
    }
    bool read_at(uint64_t offset, uint8_t* p, size_t n) {
        if (n == 0) return true;
        if (p == nullptr) { kind_ = SessionError::io; error_ = "null read buffer"; return false; }
        while (n) {
            if (offset > (uint64_t) std::numeric_limits<off_t>::max()) {
                kind_ = SessionError::io;
                error_ = "file offset overflow";
                return false;
            }
            const ssize_t r = ::pread(fd_, p, n, (off_t) offset);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) {
                const int e = r < 0 ? errno : 0;
                kind_ = r < 0 ? errno_kind(e) : SessionError::io;
                error_ = r < 0 ? std::strerror(e) : "file ends early";
                return false;
            }
            p += r; n -= (size_t) r; offset += (uint64_t) r;
        }
        return true;
    }
    bool truncate(uint64_t n) {
        if (n > (uint64_t) std::numeric_limits<off_t>::max()) {
            kind_ = SessionError::storage;
            error_ = "file size overflow";
            return false;
        }
        for (;;) {
            if (::ftruncate(fd_, (off_t) n) == 0) return true;
            if (errno == EINTR) continue;
            const int e = errno;
            kind_ = errno_kind(e);
            error_ = std::strerror(e);
            return false;
        }
    }
    bool sync() {
        for (;;) {
            if (::fsync(fd_) == 0) return true;
            if (errno == EINTR) continue;
            const int e = errno;
            kind_ = errno_kind(e);
            error_ = std::strerror(e);
            return false;
        }
    }
    bool close() {
        if (fd_ < 0) return true;
        const bool ok = ::close(fd_) == 0;
        if (!ok) {
            const int e = errno;
            kind_ = errno_kind(e);
            error_ = std::strerror(e);
        }
        fd_ = -1;
        direct_ = false;
        return ok;
    }
    const std::string& error() const { return error_; }
    bool missing() const { return missing_; }
    SessionError kind() const { return kind_; }
    int last_errno() const { return last_errno_; }
    // a validation refusal (a link, not a regular file, ...): bad input, not an I/O failure
    bool refused() const { return refused_; }
private:
    void close_quietly() {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
            direct_ = false;
        }
    }
    void advise_sequential() const {
#if defined(POSIX_FADV_SEQUENTIAL)
        if (fd_ >= 0 && !direct_) (void) ::posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    }
    // O_DIRECT is switched on the open descriptor: a filesystem that refuses it (EINVAL, e.g. tmpfs) keeps buffered
    // I/O, and the file is never opened twice
    void try_direct() {
        if (O_DIRECT == 0 || buffered_forced()) return;
        const int fl = ::fcntl(fd_, F_GETFL);
        direct_ = fl >= 0 && ::fcntl(fd_, F_SETFL, fl | O_DIRECT) == 0;
    }
    bool leave_direct() {
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl < 0 || ::fcntl(fd_, F_SETFL, fl & ~O_DIRECT) != 0) return false;
        direct_ = false;
        return true;
    }
    int fd_ = -1;
    int last_errno_ = 0;
    bool direct_ = false, missing_ = false, refused_ = false;
    SessionError kind_ = SessionError::io;
    std::string error_;
};

// The destination directory is opened once; the temporary file is created in it exclusively, renamed over the
// final name in the same directory (a symbolic link at the final name is replaced, never written through), and the
// directory is flushed after the rename so the new name survives a power loss.
class Publisher {
public:
    bool open(const std::string& path, std::string& error) {
        if (dirfd_ >= 0) {
            ::close(dirfd_);
            dirfd_ = -1;
        }
        std::string dir;
        if (!split_path(path, dir, leaf_, error)) return false;
        for (;;) {
            dirfd_ = ::open(dir.empty() ? "." : dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            if (dirfd_ < 0 && errno == EINTR) continue;
            break;
        }
        if (dirfd_ < 0) {
            const int e = errno;
            kind_ = errno_kind(e);
            error = "session file: cannot open the directory of " + path + ": " + std::strerror(e);
            return false;
        }
        return true;
    }
    bool create_temp(RawFile& f, std::string& error) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            temp_ = temp_name(leaf_);
            if (f.create_new(dirfd_, temp_)) { own_ = true; return true; }
            if (f.last_errno() != EEXIST) break;
        }
        error = f.error();
        return false;
    }
    bool publish(std::string& error, bool durable, SessionStatus& st, const std::function<int(const char*)>* fault) {
        int e = injected(fault, "rename");
        if (e || ::renameat(dirfd_, temp_.c_str(), dirfd_, leaf_.c_str()) != 0) {
            if (!e) e = errno;
            error = std::strerror(e);
            st.error = errno_kind(e);
            return false;
        }
        own_ = false;
        st.published = true;   // the new file is at its name now: a failure below cannot bring the old one back
        if (!durable) return true;
        e = injected(fault, "dir_flush");
        if (!e) {
            for (;;) {
                if (::fsync(dirfd_) == 0) break;
                if (errno == EINTR) continue;
                e = errno;
                break;
            }
        }
        if (e == EINVAL) { st.dir_flush_unsupported = true; return true; }   // this filesystem cannot flush a folder
        if (e) {
            error = std::string("flushing the directory: ") + std::strerror(e);
            st.error = errno_kind(e);
            return false;
        }
        return true;
    }
    SessionError kind() const { return kind_; }
    ~Publisher() {
        if (own_) ::unlinkat(dirfd_, temp_.c_str(), 0);   // only the temporary file this call created
        if (dirfd_ >= 0) ::close(dirfd_);
    }
private:
    int dirfd_ = -1;
    std::string leaf_, temp_;
    bool own_ = false;
    SessionError kind_ = SessionError::io;
};

bool free_space(const std::string& path, uint64_t& out) {
    struct statvfs s {};
    const std::string dir = session_free_space_dir(path, false);
    for (;;) {
        if (::statvfs(dir.c_str(), &s) == 0) break;
        if (errno == EINTR) continue;
        return false;
    }
    const uint64_t blk = s.f_frsize ? (uint64_t) s.f_frsize : (uint64_t) s.f_bsize;
    const uint64_t avail = (uint64_t) s.f_bavail;
    out = (blk && avail > UINT64_MAX / blk) ? UINT64_MAX : avail * blk;
    return true;
}
#endif

class FileSink {
public:
    explicit FileSink(RawFile& f, uint64_t expected_bytes = kBlock)
        : cap_(aligned_buf_size(expected_bytes)), buf_(aligned_block(cap_)), f_(f) {}
    bool ok() const { return buf_ != nullptr; }
    std::string error() const {
        if (!buf_) return "out of memory for the write buffer";
        return fault_ ? fault_msg_ : f_.error();
    }
    SessionError kind() const { return buf_ ? (fault_ ? fault_kind_ : f_.kind()) : SessionError::memory; }
    // room in the block for in-place production (avoids a staging copy)
    uint8_t* span(size_t& room) { room = cap_ - used_; return buf_.get() + used_; }
    bool commit(size_t n) { if (n == 0) return true; if (n > cap_ - used_) return false; used_ += n; total_ += n; return used_ < cap_ || drain(); }
    bool write(const void* p, size_t n) {
        if (n == 0) return true;
        const uint8_t* s = static_cast<const uint8_t*>(p);
        while (n) {
            size_t room = 0;
            uint8_t* d = span(room);
            const size_t c = std::min(room, n);
            std::memcpy(d, s, c);
            if (!commit(c)) return false;
            s += c; n -= c;
        }
        return true;
    }
    // last block padded to the alignment for direct I/O, then the file cut back to its exact size and flushed
    bool finish(bool durable) {
        if (!f_.is_open()) return false;
        if (fault_) { f_.close(); return false; }
        bool ok = true;
        if (used_ > 0) {
            const size_t padded = f_.direct() ? (used_ + kAlign - 1) / kAlign * kAlign : used_;
            if (padded > used_) std::memset(buf_.get() + used_, 0, padded - used_);
            ok = f_.write_all(buf_.get(), padded);
            if (ok && progress) (*progress)(total_, expected);   // the last, partial block
            ok = ok && (padded == used_ || f_.truncate(total_));
        }
        if (ok && durable && phase) phase("flush", total_);
        if (ok && durable && flush_fault) { fail_with(flush_fault); ok = false; }
        ok = ok && (!durable || f_.sync());
        if (ok && durable) f_.advise_dontneed();
        ok = f_.close() && ok;
        return ok;
    }
    std::optional<Ticker> progress;
    SessionPhase phase;
    uint64_t expected = 0;
    int write_fault = 0, flush_fault = 0;   // tests: errno values injected at the first block write / the file flush
private:
    void fail_with(int e) { fault_ = true; fault_kind_ = errno_kind(e); fault_msg_ = std::strerror(e); }
    bool drain() {
        if (write_fault) { fail_with(write_fault); return false; }
        if (!f_.write_all(buf_.get(), used_)) return false;
        used_ = 0;
        if (progress) (*progress)(total_, expected);
        return true;
    }
    size_t cap_ = kBlock;
    Aligned buf_;
    RawFile& f_;
    bool fault_ = false;
    SessionError fault_kind_ = SessionError::io;
    std::string fault_msg_;
    size_t used_ = 0;
    uint64_t total_ = 0;
};

class FileSource {
public:
    explicit FileSource(RawFile& f, uint64_t expected_bytes = kBlock)
        : cap_(aligned_buf_size(expected_bytes)), buf_(aligned_block(cap_)), f_(f) {}
    bool ok() const { return buf_ != nullptr; }
    std::string error() const {
        if (!buf_) return "out of memory for the read buffer";
        if (eof_ && f_.error().empty()) return "unexpected end of file";
        return f_.error();
    }
    SessionError kind() const { return buf_ ? f_.kind() : SessionError::memory; }
    bool read(void* p, size_t n) {
        if (n == 0) return true;
        uint8_t* d = static_cast<uint8_t*>(p);
        while (n) {
            if (at_ == have_ && !fill()) return false;
            const size_t c = std::min(n, have_ - at_);
            std::memcpy(d, buf_.get() + at_, c);
            at_ += c; d += c; n -= c;
        }
        return true;
    }
    std::optional<Ticker> progress;
    uint64_t expected = 0;
private:
    bool fill() {
        at_ = have_ = 0;
        while (have_ < cap_) {
            const long long r = f_.read_some(buf_.get() + have_, cap_ - have_);
            if (r < 0) return false;
            if (r == 0) break;
            have_ += (size_t) r;
            if (f_.direct() && have_ % kAlign) break;   // short aligned read: end of file
        }
        const uint64_t before = total_;
        total_ += have_;
        if (progress && total_ > before) (*progress)(total_, expected);
        if (have_ == 0) eof_ = true;
        return have_ > 0;
    }
    size_t cap_ = kBlock;
    Aligned buf_;
    RawFile& f_;
    size_t at_ = 0, have_ = 0;
    uint64_t total_ = 0;
    bool eof_ = false;
};
