#pragma once
#include "common.hpp"
#include "host_source.hpp"
#include <string>
#include <string_view>
#include <vector>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <queue>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <fcntl.h>
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <thread>
#include <atomic>
#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

namespace fs = std::filesystem;

// ============================================================
// Lightweight Reusable Host Thread Pool (zero per-level spawn overhead!)
// ============================================================
struct VfsThreadPool {
    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    struct Job { // of one parallel_for()
        const std::function<void(size_t)>& fn;
        const size_t n;
        std::atomic<size_t> next{0};
        size_t workers = 0; // that are at it
        void work() { for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n; ) fn(i); }
    };
    std::vector<Job*> jobs; // several threads can have one each
    bool stop = false;

    static unsigned default_threads() {
        unsigned n = std::thread::hardware_concurrency();
        if (n > 16) n = 16;
        if (n < 2) n = 2;
        return n;
    }

    explicit VfsThreadPool(unsigned nthr = default_threads()) {
        workers.reserve(nthr);
        for (unsigned t = 0; t < nthr; t++) {
            workers.emplace_back([this]() {
                std::unique_lock<std::mutex> lk(mtx);
                while (true) {
                    Job* job = nullptr;
                    cv_work.wait(lk, [&]() {
                        for (Job* j : jobs) if (!job && j->next.load(std::memory_order_relaxed) < j->n) job = j;
                        return stop || job;
                    });
                    if (stop) return;
                    job->workers++;
                    lk.unlock();
                    job->work();
                    lk.lock();
                    if (--job->workers == 0) cv_done.notify_all();
                }
            });
        }
    }

    ~VfsThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_work.notify_all();
        for (auto& w : workers) if (w.joinable()) w.join();
    }

    template <typename Fn>
    void parallel_for(size_t n, Fn&& fn, size_t min_par = 8) {
        if (n == 0) return;
        if (n < min_par || workers.size() <= 1) {
            for (size_t i = 0; i < n; i++) fn(i);
            return;
        }
        const std::function<void(size_t)> f = std::ref(fn);
        Job job{f, n};
        {
            std::lock_guard<std::mutex> lk(mtx);
            jobs.push_back(&job);
        }
        cv_work.notify_all();
        job.work();
        std::unique_lock<std::mutex> lk(mtx);
        jobs.erase(std::find(jobs.begin(), jobs.end(), &job));
        cv_done.wait(lk, [&]() { return job.workers == 0; });
    }
};

inline VfsThreadPool& global_vfs_pool() {
    static VfsThreadPool* pool = new VfsThreadPool();
    return *pool;
}

// ============================================================
// Uninitialized-Alloc Raw Byte Buffer (avoids zero-fill before read/memcpy!)
// ============================================================
struct RawByteVec {
    std::unique_ptr<char[]> ptr;
    size_t sz = 0;
    size_t cap = 0;

    void alloc_uninit(size_t n) {
        if (n > cap) {
            size_t nc = (n + 63u) & ~size_t(63u);
            ptr.reset(new char[nc]);
            cap = nc;
        }
        sz = n;
    }
    char* data() { return ptr.get(); }
    const char* data() const { return ptr.get(); }
    size_t size() const { return sz; }
    bool empty() const { return sz == 0; }
};

struct VfsIncReq {
    bool is_quoted;
    bool is_next;
    std::string rel;
    bool maybe = false; // the name is only mentioned, by __has_include or a macro: load it if it exists
};

// ============================================================
// 64-Way Sharded mtime+size+ino Validated File, Missing-Probe & Dir Cache (--daemon!)
// ============================================================
struct DaemonCachedFile {
    dev_t    st_dev = 0;
    ino_t    st_ino = 0;
    off_t    st_size = 0;
    time_t   mtime_sec = 0;
    long     mtime_nsec = 0;
    RawByteVec data; // len = rd + 2 (ends with '\n', '\0')
    uint32_t rd_len = 0;
    uint64_t g_hash = 0;
    std::string g_name;
    bool     guard_checked = false;
    std::vector<VfsIncReq> incs;
};

struct DaemonDirPreload {
    time_t mtime_sec = 0;
    long   mtime_nsec = 0;
    bool   too_large = false;
    std::vector<std::string> files;
};

struct DaemonMissingEntry {
    time_t dir_mtime_sec = 0;
    long   dir_mtime_nsec = 0;
    bool   dir_absent = false;
};

struct DaemonVfsCache {
    static constexpr size_t NUM_SHARDS = 64;
    struct FileShard {
        std::mutex mtx;
        std::unordered_map<std::string, std::shared_ptr<DaemonCachedFile>> map;
    };
    struct MissShard {
        std::mutex mtx;
        std::unordered_map<std::string, DaemonMissingEntry> map;
    };
    FileShard fshards[NUM_SHARDS];
    MissShard mshards[NUM_SHARDS];

    std::mutex dir_mtx;
    std::unordered_map<std::string, DaemonDirPreload> preload_dirs;

    // Persistent PINNED pre-faulted host staging buffer for zero-page-fault assembly + 24 GB/s H2D!
    char*  pinned_upload_ptr = nullptr;
    size_t pinned_upload_cap = 0;

    char* ensure_pinned_upload(size_t bytes) {
        if (bytes > pinned_upload_cap) {
            if (pinned_upload_ptr) hipHostFree(pinned_upload_ptr);
            size_t nc = (bytes < 64ULL * 1024 * 1024) ? (64ULL * 1024 * 1024) : ((bytes + (bytes >> 2) + 4095u) & ~size_t(4095u));
            if (hipHostMalloc(&pinned_upload_ptr, nc) != hipSuccess) {
                pinned_upload_ptr = nullptr;
                pinned_upload_cap = 0;
                return nullptr;
            }
            pinned_upload_cap = nc;
        }
        return pinned_upload_ptr;
    }

    ~DaemonVfsCache() {
        if (pinned_upload_ptr) { hipHostFree(pinned_upload_ptr); pinned_upload_ptr = nullptr; }
    }

    static inline size_t shard_of(const std::string& s) {
        return (size_t)(fnv1a_hash(s.data(), (uint32_t)s.size()) & (NUM_SHARDS - 1));
    }

    std::shared_ptr<DaemonCachedFile> find_file(const std::string& np) {
        auto& sh = fshards[shard_of(np)];
        std::lock_guard<std::mutex> lk(sh.mtx);
        auto it = sh.map.find(np);
        return (it != sh.map.end()) ? it->second : nullptr;
    }
    void put_file(const std::string& np, std::shared_ptr<DaemonCachedFile> cf) {
        auto& sh = fshards[shard_of(np)];
        std::lock_guard<std::mutex> lk(sh.mtx);
        sh.map[np] = std::move(cf);
    }

    bool find_missing(const std::string& np, DaemonMissingEntry& out) {
        auto& sh = mshards[shard_of(np)];
        std::lock_guard<std::mutex> lk(sh.mtx);
        auto it = sh.map.find(np);
        if (it == sh.map.end()) return false;
        out = it->second;
        return true;
    }
    void put_missing(const std::string& np, const DaemonMissingEntry& e) {
        auto& sh = mshards[shard_of(np)];
        std::lock_guard<std::mutex> lk(sh.mtx);
        sh.map[np] = e;
    }
    void erase_missing(const std::string& np) {
        auto& sh = mshards[shard_of(np)];
        std::lock_guard<std::mutex> lk(sh.mtx);
        sh.map.erase(np);
    }
};

// Persistent single-slab GPU VFS allocation (reused across daemon compiles with ZERO hipMalloc!)
struct PersistentVfsSlab {
    char*    d_base = nullptr;
    size_t   cap = 0;
    uint32_t gen = 0;

    char* ensure(size_t bytes) {
        size_t need = bytes + 1024;
        if (need > cap) {
            if (d_base) HIP_CHECK(gpu_free(d_base));
            size_t alloc_sz = std::max<size_t>(need + (need >> 2), 16ULL * 1024 * 1024);
            HIP_CHECK(gpu_malloc(&d_base, alloc_sz));
            cap = alloc_sz;
        }
        gen++;
        return d_base + ((size_t)(gen & 15u) * 64u);
    }
    void release() {
        if (d_base) { gpu_free(d_base); d_base = nullptr; cap = 0; }
    }
};

// Files that only exist in the VFS: shared headers, and what comes in front of a file.
#define VIRTUAL_FILE_PREFIX "/__hip_cc_"

// 100%-sound mtime+size+ino+dir-validated VRAM VFS + Pass0 Snapshot for --daemon!
struct VfsTrackedFile {
    std::string path;
    dev_t  st_dev = 0;
    ino_t  st_ino = 0;
    off_t  st_size = 0;
    time_t mtime_sec = 0;
    long   mtime_nsec = 0;
};

struct VfsTrackedDir {
    std::string path;
    bool   exists = false;
    time_t mtime_sec = 0;
    long   mtime_nsec = 0;
};

struct DaemonVfsSnapshot {
    bool valid = false;
    std::string req_key;
    std::vector<VfsTrackedFile> tracked_files;
    std::vector<VfsTrackedDir>  tracked_dirs;
    GpuVfs cached_vfs{};
    std::vector<int32_t> cached_tu_fids;
    std::vector<uint64_t> cached_tu_weights;

    void invalidate() {
        valid = false;
        req_key.clear();
        tracked_files.clear();
        tracked_dirs.clear();
        cached_tu_fids.clear();
        cached_tu_weights.clear();
        memset(&cached_vfs, 0, sizeof(cached_vfs));
    }

    bool validate_disk_unchanged() const {
        if (!valid || !cached_vfs.d_data) return false;
        std::atomic<bool> ok{true};
        const size_t nf = tracked_files.size();
        const size_t nd = tracked_dirs.size();
        global_vfs_pool().parallel_for(nf + nd, [&](size_t idx) {
            if (!ok.load(std::memory_order_relaxed)) return;
            if (idx < nf) {
                const auto& tf = tracked_files[idx];
                struct stat st{};
                if (::stat(tf.path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) ||
                    st.st_dev != tf.st_dev || st.st_ino != tf.st_ino ||
                    st.st_size != tf.st_size ||
                    st.st_mtim.tv_sec != tf.mtime_sec || st.st_mtim.tv_nsec != tf.mtime_nsec) {
                    ok.store(false, std::memory_order_relaxed);
                }
            } else {
                const auto& td = tracked_dirs[idx - nf];
                struct stat st{};
                bool ex = (::stat(td.path.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
                if (ex != td.exists) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
                if (ex && (st.st_mtim.tv_sec != td.mtime_sec || st.st_mtim.tv_nsec != td.mtime_nsec)) {
                    ok.store(false, std::memory_order_relaxed);
                }
            }
        }, 16);
        return ok.load(std::memory_order_relaxed);
    }
};

// What one file of a merged batch has for itself, see UnitOpts in main.hip.
struct VfsUnit {
    std::vector<std::string> inc_dirs; // after the -I directories that all share
    std::vector<std::string> defines;  // -D and -U options, sorted: those that not all files have
    std::vector<std::string> force_includes; // after the -include files that all share
    static std::string source(const std::string& option) {
        Predefines one;
        one.apply(option);
        return "#undef " + Predefines::option_name(option) + "\n" + one.source();
    }
};

struct HostVfsBuilder {
    std::vector<std::string> inc_dirs;
    std::vector<int>         inc_dir_fds;
    // Set before build_host(). Its `user_inc_dirs` are the -I ones.
    std::vector<std::string> quote_dirs, system_dirs, after_dirs; // -iquote, -isystem, -idirafter
    std::vector<std::pair<std::string, int32_t>> extra_files;     // see find_unloaded()
    std::vector<VfsUnit> units; // one for each file, or none; set before build_host()
    std::set<std::string> macros_in_forced; // set by build_host() when the units can't be merged, see own_macros_in_forced()
    // The inc_dirs [own_lo, own_hi) are those of the units. A unit has a range of them, here by file id.
    int own_lo = 0, own_hi = 0;
    std::unordered_map<int32_t, std::pair<int, int>> own_range;
    std::vector<std::unordered_set<std::string>> own_names; // what is in each of these directories
    std::unordered_set<int32_t> unit_files;                 // see add_unit_files()
    std::vector<std::string> inc_dir_names; // the inc_dirs as spelled
    int                      num_quote_dirs = 0; // the first of the inc_dirs, which only #include "x" searches
    std::vector<std::string> display_names; // by file id, see set_display_name()
    struct Unnamed { int32_t target, from; VfsIncReq rq; };
    std::vector<Unnamed> unnamed; // headers whose includer has no name yet
    std::vector<std::string> option_errors; // of -D, -U and -include
    std::string predefs;
    std::string cached_cwd;

    std::string paths_buf;
    std::vector<VfsFileEntry> files;
    // Deferred zero-copy file payloads assembled in parallel at end of build_host!
    struct FilePayload {
        std::shared_ptr<DaemonCachedFile> cached;
        RawByteVec owned_bytes;
        std::string virt_bytes;
        std::vector<VfsIncReq> owned_incs;
        const char* ptr = nullptr;
        size_t len = 0;
        const std::vector<VfsIncReq>* incs_ptr = nullptr;
    };
    std::vector<FilePayload> payloads;
    uint32_t cur_data_off = 0;

    std::vector<std::vector<int32_t>> file_direct_incs;
    std::unordered_map<std::string, int32_t> path_to_id;
    std::unordered_set<std::string> missing_paths;
    std::unordered_map<std::string, int32_t> angle_inc_cache;

    // Per-run directory mtime cache (for 100%-sound negative probe caching in daemon mode!)
    struct DirStatInfo {
        bool exists = false;
        time_t mtime_sec = 0;
        long   mtime_nsec = 0;
    };
    static constexpr size_t DIR_SHARDS = 16;
    struct DirStatShard {
        std::mutex mtx;
        std::unordered_map<std::string, DirStatInfo> map;
    };
    DirStatShard dir_stat_shards[DIR_SHARDS];

    DirStatInfo get_dir_stat(const std::string& dir) {
        size_t s = (size_t)(fnv1a_hash(dir.data(), (uint32_t)dir.size()) & (DIR_SHARDS - 1));
        auto& sh = dir_stat_shards[s];
        {
            std::lock_guard<std::mutex> lk(sh.mtx);
            auto it = sh.map.find(dir);
            if (it != sh.map.end()) return it->second;
        }
        DirStatInfo info{};
        struct stat st{};
        if (::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
            info.exists = true;
            info.mtime_sec = st.st_mtim.tv_sec;
            info.mtime_nsec = st.st_mtim.tv_nsec;
        }
        {
            std::lock_guard<std::mutex> lk(sh.mtx);
            sh.map[dir] = info;
        }
        return info;
    }

    // Built in build_host(), uploaded in upload_to_gpu()
    std::vector<VfsLookupSlot> built_htab;
    uint32_t built_hash_cap = 0;
    std::vector<uint32_t> built_inc_off;
    std::vector<uint32_t> built_inc_len;
    std::vector<int32_t>  built_force_fids;

    // Contiguous packed upload buffer (either local owned or pointing to daemon_cache->reusable_upload_buf!)
    RawByteVec local_upload_buf;
    char*  upload_ptr = nullptr;
    size_t upload_total_bytes = 0;
    uint32_t raw_data_size = 0;
    size_t off_paths = 0, off_files = 0, off_hash = 0, off_inc_off = 0, off_inc_len = 0, off_predefs = 0;

    DaemonVfsCache* daemon_cache = nullptr;

    ~HostVfsBuilder() {
        close_inc_dir_fds();
    }

    void close_inc_dir_fds() {
        for (int fd : inc_dir_fds) {
            if (fd >= 0) ::close(fd);
        }
        inc_dir_fds.clear();
    }

    static std::string norm_path(const std::string& p) {
        if (p.find("/.") == std::string::npos && p.find("//") == std::string::npos &&
            (p.size() < 2 || p[0] != '.' || p[1] != '/')) {
            return p;
        }
        std::vector<std::string_view> parts;
        parts.reserve(16);
        bool abs = (!p.empty() && p[0] == '/');
        size_t i = 0, n = p.size();
        while (i < n) {
            while (i < n && p[i] == '/') i++;
            size_t j = i;
            while (j < n && p[j] != '/') j++;
            if (j > i) {
                std::string_view seg(p.data() + i, j - i);
                if (seg == ".") {
                } else if (seg == "..") {
                    if (!parts.empty() && parts.back() != "..") parts.pop_back();
                    else if (!abs) parts.push_back("..");
                } else {
                    parts.push_back(seg);
                }
            }
            i = j;
        }
        std::string res;
        res.reserve(p.size());
        if (abs) res.push_back('/');
        for (size_t k = 0; k < parts.size(); k++) {
            if (k > 0) res.push_back('/');
            res.append(parts[k].data(), parts[k].size());
        }
        if (res.empty()) res = abs ? "/" : ".";
        return res;
    }

    static std::string dirname_of(const std::string& p) {
        auto pos = p.find_last_of('/');
        if (pos == std::string::npos) return ".";
        if (pos == 0) return "/";
        return p.substr(0, pos);
    }

    std::string make_abs(const std::string& p) const {
        if (!p.empty() && p[0] == '/') return p;
        if (cached_cwd.empty()) return fs::absolute(p).string();
        std::string r;
        r.reserve(cached_cwd.size() + 1 + p.size());
        r.append(cached_cwd);
        if (r.back() != '/') r.push_back('/');
        r.append(p);
        return r;
    }

    // Finds the names in `__has_include(<x>)` and `#define NAME <x.h>`, so that they are loaded.
    static void find_mentioned_headers(const char* p, const char* le, bool is_define, std::vector<VfsIncReq>& reqs) {
        auto add = [&](const char* ns, const char* ne, bool quoted, bool next) {
            if (ne > ns) reqs.push_back({quoted, next, std::string(ns, (size_t)(ne - ns)), true});
        };
        if (is_define) {
            while (le > p && (src_is_blank(le[-1]) || le[-1] == '\n')) le--;
            if (le - p < 5 || (le[-1] != '>' && le[-1] != '"') || le[-3] != '.' || (le[-2] | 32) != 'h') return;
            const char open = le[-1] == '>' ? '<' : '"';
            const char* q = le - 2;
            while (q > p && *q != open) q--;
            if (q > p && *q == open && (q[-1] == ' ' || q[-1] == '\t')) add(q + 1, le - 1, open == '"', false);
            return;
        }
        while ((p = (const char*)memmem(p, (size_t)(le - p), "__has_include", 13)) != nullptr) {
            p += 13;
            const bool next = le - p > 5 && memcmp(p, "_next", 5) == 0;
            if (next) p += 5;
            while (p < le && (src_is_blank(*p) || *p == '(')) p++;
            if (p >= le || (*p != '<' && *p != '"')) continue;
            const char* e = (const char*)memchr(p + 1, *p == '<' ? '>' : '"', (size_t)(le - p - 1));
            if (!e) return;
            add(p + 1, e, *p == '"', next);
            p = e;
        }
    }

    // ============================================================
    // Fast Single-Pass AVX2 Scanner: '\r' -> ' ' AND extract #include/#define
    // Returns true if the file has a construct that needs SourceRewriter.
    // ============================================================
    static bool scan_source_avx2(char* buf, size_t rd, std::vector<VfsIncReq>& reqs, bool trigraphs) {
        reqs.clear();
        bool rare = trigraphs && ::memmem(buf, rd, "??", 2) != nullptr;
        if (rd >= 3 && memcmp(buf, "\xEF\xBB\xBF", 3) == 0) memset(buf, ' ', 3); // byte order mark
        char* const base = buf;
        char* const end = buf + rd;

        auto handle_hash = [&](const char* hp) {
            const char* b = hp;
            while (b > base && b[-1] != '\n') {
                char ch = b[-1];
                if (!src_is_blank(ch)) {
                    if (ch == '/' && b - 2 >= base && b[-2] == '*') rare = true; // a comment before the #
                    return;
                }
                b--;
            }
            const char* le = (const char*)memchr(hp, '\n', (size_t)(end - hp));
            if (!le) le = end;

            const char* p = hp + 1;
            while (p < le && (*p == ' ' || *p == '\t' || *p == '\r')) p++;
            if (p + 3 >= le) return;
            if (*p == '/') { rare = true; return; } // a comment before the directive's name
            if (*p == 'd' && memcmp(p, "def", 3) == 0) { find_mentioned_headers(p, le, true, reqs); return; }
            if ((*p == 'i' && p[1] == 'f') || (*p == 'e' && p[1] == 'l')) {
                if (le - p > 7 && memcmp(p, "elif", 4) == 0 && (p[4] == 'd' || p[4] == 'n')) rare = true;
                find_mentioned_headers(p, le, false, reqs);
                return;
            }
            bool is_next = false;
            if (p + 12 <= le && memcmp(p, "include_next", 12) == 0 &&
                (p + 12 == le || p[12] == ' ' || p[12] == '\t' || p[12] == '\r' || p[12] == '<' || p[12] == '"')) {
                is_next = true; p += 12;
            } else if (p + 7 <= le && memcmp(p, "include", 7) == 0 &&
                       (p + 7 == le || p[7] == ' ' || p[7] == '\t' || p[7] == '\r' || p[7] == '<' || p[7] == '"')) {
                p += 7;
            } else return;
            while (p < le && (*p == ' ' || *p == '\t' || *p == '\r')) p++;
            if (p >= le) return;
            char open_ch = *p;
            char close_ch = (open_ch == '"') ? '"' : (open_ch == '<' ? '>' : 0);
            if (!close_ch) return;
            p++;
            const char* ns = p;
            const char* ne = (const char*)memchr(p, close_ch, (size_t)(le - p));
            if (!ne || ne == ns) return;
            reqs.push_back({open_ch == '"', is_next, std::string(ns, (size_t)(ne - ns))});
        };

        // Line splices next to a space are handled on the GPU, the others when they split a token.
        auto handle_backslash = [&](const char* p) {
            if (rare || p + 1 >= end) return;
            const char c = p[1];
            if (c == '\n') {
                const char before = p > base ? p[-1] : '\n', after = p + 2 < end ? p[2] : '\n';
                if ((src_is_name(before) || before == '.') && (src_is_name(after) || after == '.')) rare = true;
                else if (after == '\\' || before == '\\') rare = true;
                else if ((before == '/' || before == '*' || before == '#') && (after == '/' || after == '*' || after == '#')) rare = true;
                else {
                    const char* ls = (const char*)memrchr(base, '\n', (size_t)(p - base));
                    ls = ls ? ls + 1 : base;
                    rare = ::memmem(ls, (size_t)(p - ls), "//", 2) != nullptr;
                }
            } else if (src_is_blank(c)) {
                const char* q = p + 1;
                while (q < end && src_is_blank(*q)) q++;
                rare = q < end && *q == '\n';
            } else if (c == 'u' || c == 'U') {
                rare = p + 5 < end && is_xdigit_ch((unsigned char)p[2]) && is_xdigit_ch((unsigned char)p[3]) &&
                       is_xdigit_ch((unsigned char)p[4]) && is_xdigit_ch((unsigned char)p[5]);
            }
        };

        size_t i = 0;
#if defined(__AVX2__)
        const __m256i v_vt   = _mm256_set1_epi8('\v'); // \v, \f and \r follow each other
        const __m256i v_two  = _mm256_set1_epi8(2);
        const __m256i v_hash = _mm256_set1_epi8('#');
        const __m256i v_bs   = _mm256_set1_epi8('\\');
        const __m256i v_pct  = _mm256_set1_epi8('%');
        for (; i + 32 <= rd; i += 32) {
            __m256i v = _mm256_loadu_si256((const __m256i*)(base + i));
            const __m256i d = _mm256_sub_epi8(v, v_vt);
            uint32_t m_ws = (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(
                _mm256_cmpeq_epi8(_mm256_min_epu8(d, v_two), d), _mm256_cmpeq_epi8(v, _mm256_setzero_si256())));
            while (__builtin_expect(m_ws != 0, 0)) {
                base[i + (uint32_t)__builtin_ctz(m_ws)] = ' ';
                m_ws &= m_ws - 1;
            }
            uint32_t m_h = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_hash));
            while (__builtin_expect(m_h != 0, 0)) {
                uint32_t bit = (uint32_t)__builtin_ctz(m_h);
                handle_hash(base + i + bit);
                m_h &= m_h - 1;
            }
            uint32_t m_b = (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpeq_epi8(v, v_bs), _mm256_cmpeq_epi8(v, v_pct)));
            while (__builtin_expect(m_b != 0, 0)) {
                const char* p = base + i + (uint32_t)__builtin_ctz(m_b);
                if (*p == '\\') handle_backslash(p);
                else if (p + 1 < end && p[1] == ':') rare = true;
                m_b &= m_b - 1;
            }
        }
#endif
        for (; i < rd; i++) {
            const char c = base[i];
            if (c == '\r' || c == '\f' || c == '\v' || c == '\0') base[i] = ' ';
            else if (c == '#') handle_hash(base + i);
            else if (c == '\\') handle_backslash(base + i);
            else if (c == '%' && i + 1 < rd && base[i + 1] == ':') rare = true;
        }
        return rare;
    }

    LangOpts lang; // set before build_host()
    std::vector<std::pair<std::string, std::string>> prefix_maps; // -fmacro-prefix-map=OLD=NEW, for __FILE__; set before build_host()

    // The daemon keeps files as prepare_source() left them, which depends on these options.
    std::string cache_key(const std::string& path) const {
        std::string k = path;
        if (lang.assembler || lang.trigraphs) { k += '\0'; k += lang.assembler ? 'S' : 'C'; k += lang.trigraphs ? '?' : ' '; }
        return k;
    }

    // Scans a file that has `rd` bytes and room for two more, and rewrites it if it has to be.
    void prepare_source(RawByteVec& buf, size_t& rd, std::vector<VfsIncReq>& incs) const {
        if (lang.assembler) std::replace(buf.data(), buf.data() + rd, '$', ASM_DOLLAR);
        if (scan_source_avx2(buf.data(), rd, incs, lang.trigraphs)) {
            const std::string text = SourceRewriter{buf.data(), rd, lang.trigraphs, {}, 0}.run();
            rd = text.size();
            buf.alloc_uninit(rd + 2);
            memcpy(buf.data(), text.data(), rd);
            scan_source_avx2(buf.data(), rd, incs, false);
        }
        buf.sz = rd + 2;
        buf.data()[rd] = '\n';
        buf.data()[rd + 1] = '\0';
    }

    static inline size_t find_interesting_in_line(const char* s, size_t pos, size_t len) {
#if defined(__AVX2__)
        const __m256i v_nl = _mm256_set1_epi8('\n');
        const __m256i v_dq = _mm256_set1_epi8('"');
        const __m256i v_sq = _mm256_set1_epi8('\'');
        const __m256i v_sl = _mm256_set1_epi8('/');
        while (pos + 32 <= len) {
            __m256i v = _mm256_loadu_si256((const __m256i*)(s + pos));
            __m256i m = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(v, v_nl), _mm256_cmpeq_epi8(v, v_sl)),
                _mm256_or_si256(_mm256_cmpeq_epi8(v, v_dq), _mm256_cmpeq_epi8(v, v_sq)));
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(m);
            if (mask) return pos + (size_t)__builtin_ctz(mask);
            pos += 32;
        }
#endif
        while (pos < len) {
            char c = s[pos];
            if (c == '\n' || c == '"' || c == '\'' || c == '/') return pos;
            pos++;
        }
        return len;
    }

    static void detect_include_guard(const char* s, size_t len, uint64_t& out_hash, std::string& out_name) {
        out_hash = 0;
        out_name.clear();
        size_t pos = 0;
        auto skip_ws_com = [&]() {
            while (pos < len) {
                if (is_space_ch((unsigned char)s[pos])) { pos++; continue; }
                if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '/') {
                    const char* nl = (const char*)memchr(s + pos + 2, '\n', len - (pos + 2));
                    pos = nl ? (size_t)(nl - s) : len;
                    continue;
                }
                if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '*') {
                    pos += 2;
                    while (pos + 1 < len) {
                        const char* st = (const char*)memchr(s + pos, '*', len - 1 - pos);
                        if (!st) { pos = len; break; }
                        pos = (size_t)(st - s);
                        if (s[pos + 1] == '/') { pos += 2; break; }
                        pos++;
                    }
                    continue;
                }
                break;
            }
        };
        skip_ws_com();
        if (pos >= len || s[pos] != '#') return;
        pos++;
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
        if (pos + 6 >= len || memcmp(s + pos, "ifndef", 6) != 0 || (s[pos+6] != ' ' && s[pos+6] != '\t')) return;
        pos += 6;
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
        size_t gs = pos;
        while (pos < len && is_ident_cont_ch((unsigned char)s[pos])) pos++;
        size_t ge = pos;
        if (ge <= gs) return;
        std::string gname(s + gs, ge - gs);
        const char* nl0 = (const char*)memchr(s + pos, '\n', len - pos);
        pos = nl0 ? (size_t)(nl0 - s) : len;

        int depth = 1;
        size_t endif_end = 0;
        bool ok = true;
        while (pos < len && depth > 0) {
            while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n')) pos++;
            if (pos >= len) break;
            if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '*') {
                pos += 2;
                while (pos + 1 < len) {
                    const char* st = (const char*)memchr(s + pos, '*', len - 1 - pos);
                    if (!st) { pos = len; break; }
                    pos = (size_t)(st - s);
                    if (s[pos + 1] == '/') { pos += 2; break; }
                    pos++;
                }
                continue;
            }
            if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '/') {
                const char* nl = (const char*)memchr(s + pos + 2, '\n', len - (pos + 2));
                pos = nl ? (size_t)(nl - s) : len;
                continue;
            }
            if (s[pos] == '#') {
                pos++;
                while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
                size_t ks = pos;
                while (pos < len && is_ident_cont_ch((unsigned char)s[pos])) pos++;
                size_t kl = pos - ks;
                if ((kl == 2 && memcmp(s + ks, "if", 2) == 0) ||
                    (kl == 5 && memcmp(s + ks, "ifdef", 5) == 0) ||
                    (kl == 6 && memcmp(s + ks, "ifndef", 6) == 0)) {
                    depth++;
                } else if (kl == 5 && memcmp(s + ks, "endif", 5) == 0) {
                    depth--;
                    if (depth == 0) {
                        const char* nl = (const char*)memchr(s + pos, '\n', len - pos);
                        pos = nl ? (size_t)(nl - s) : len;
                        endif_end = pos;
                        break;
                    }
                } else if (depth == 1 &&
                           ((kl == 4 && memcmp(s + ks, "else", 4) == 0) ||
                            (kl == 4 && memcmp(s + ks, "elif", 4) == 0))) {
                    ok = false;
                    break;
                }
            }
            while (pos < len && s[pos] != '\n') {
                pos = find_interesting_in_line(s, pos, len);
                if (pos >= len || s[pos] == '\n') break;
                if (s[pos] == '"' || s[pos] == '\'') {
                    char q = s[pos++];
                    while (pos < len && s[pos] != q && s[pos] != '\n') {
                        if (s[pos] == '\\' && pos + 1 < len) pos += 2;
                        else pos++;
                    }
                    if (pos < len && s[pos] == q) pos++;
                } else if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '*') {
                    pos += 2;
                    while (pos + 1 < len) {
                        const char* st = (const char*)memchr(s + pos, '*', len - 1 - pos);
                        if (!st) { pos = len; break; }
                        pos = (size_t)(st - s);
                        if (s[pos + 1] == '/') { pos += 2; break; }
                        pos++;
                    }
                } else if (pos + 1 < len && s[pos] == '/' && s[pos+1] == '/') {
                    const char* nl = (const char*)memchr(s + pos + 2, '\n', len - (pos + 2));
                    pos = nl ? (size_t)(nl - s) : len;
                    break;
                } else {
                    pos++;
                }
            }
        }
        if (ok && depth == 0 && endif_end > 0) {
            pos = endif_end;
            skip_ws_com();
            if (pos >= len) {
                out_name = std::move(gname);
                out_hash = fnv1a_hash(out_name.c_str(), (uint32_t)out_name.size());
            }
        }
    }

    struct RawFileBuf {
        std::string np;
        std::shared_ptr<DaemonCachedFile> cached;
        RawByteVec  data;
        uint32_t    rd_len = 0;
        uint64_t    g_hash = 0;
        std::string g_name;
        std::vector<VfsIncReq> incs;
        int32_t     inc_dir_id = -1;
        bool        ok = false;

        const char* bytes() const { return cached ? cached->data.data() : data.data(); }
        size_t      bytes_len() const { return cached ? cached->data.size() : data.size(); }
        uint32_t    raw_rd() const { return cached ? cached->rd_len : rd_len; }
        uint64_t    guard_hash() const { return cached ? cached->g_hash : g_hash; }
        const std::string& guard_name() const { return cached ? cached->g_name : g_name; }
    };

    RawFileBuf read_and_guard_file(
        const std::string& np, int32_t inc_dir_id, bool detect_guard,
        int dir_fd = -1, const char* rel_name = nullptr)
    {
        RawFileBuf rf;
        rf.np = np;
        rf.inc_dir_id = inc_dir_id;

        if (daemon_cache) {
            // Fast 100%-sound positive cache check FIRST (avoids wasted negative-map lookup on cache hits!)
            auto cf = daemon_cache->find_file(cache_key(np));
            if (cf) {
                struct stat st{};
                int sr = (dir_fd >= 0 && rel_name) ? ::fstatat(dir_fd, rel_name, &st, 0) : ::stat(np.c_str(), &st);
                if (sr == 0 && S_ISREG(st.st_mode) &&
                    st.st_dev == cf->st_dev && st.st_ino == cf->st_ino &&
                    st.st_size == cf->st_size &&
                    st.st_mtim.tv_sec == cf->mtime_sec && st.st_mtim.tv_nsec == cf->mtime_nsec)
                {
                    if (!detect_guard || cf->guard_checked) {
                        rf.cached = std::move(cf);
                        rf.ok = true;
                        return rf;
                    }
                }
            } else {
                // Fast 100%-sound negative cache check (validated by parent directory mtime!)
                DaemonMissingEntry me{};
                if (daemon_cache->find_missing(np, me)) {
                    DirStatInfo dsi = get_dir_stat(dirname_of(np));
                    if (me.dir_absent && !dsi.exists) return rf;
                    if (!me.dir_absent && dsi.exists &&
                        dsi.mtime_sec == me.dir_mtime_sec && dsi.mtime_nsec == me.dir_mtime_nsec) {
                        return rf;
                    }
                    daemon_cache->erase_missing(np);
                }
            }
        }

        int fd = (dir_fd >= 0 && rel_name) ? ::openat(dir_fd, rel_name, O_RDONLY) : ::open(np.c_str(), O_RDONLY);
        if (fd < 0) {
            if (daemon_cache) {
                DirStatInfo dsi = get_dir_stat(dirname_of(np));
                DaemonMissingEntry me{dsi.mtime_sec, dsi.mtime_nsec, !dsi.exists};
                daemon_cache->put_missing(np, me);
            }
            return rf;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) { ::close(fd); return rf; }
        size_t sz = (size_t)st.st_size;

        RawByteVec buf;
        buf.alloc_uninit(sz + 2);
        size_t rd = 0;
        while (rd < sz) {
            ssize_t n = ::read(fd, buf.data() + rd, sz - rd);
            if (n <= 0) break;
            rd += (size_t)n;
        }
        ::close(fd);

        std::vector<VfsIncReq> incs;
        prepare_source(buf, rd, incs);

        uint64_t g_hash = 0;
        std::string g_name;
        if (detect_guard) {
            detect_include_guard(buf.data(), rd, g_hash, g_name);
        }

        if (daemon_cache) {
            auto cf = std::make_shared<DaemonCachedFile>();
            cf->st_dev = st.st_dev;
            cf->st_ino = st.st_ino;
            cf->st_size = st.st_size;
            cf->mtime_sec = st.st_mtim.tv_sec;
            cf->mtime_nsec = st.st_mtim.tv_nsec;
            cf->data = std::move(buf);
            cf->rd_len = (uint32_t)rd;
            cf->g_hash = g_hash;
            cf->g_name = std::move(g_name);
            cf->guard_checked = detect_guard;
            cf->incs = std::move(incs);
            daemon_cache->put_file(cache_key(np), cf);
            rf.cached = std::move(cf);
        } else {
            rf.data = std::move(buf);
            rf.rd_len = (uint32_t)rd;
            rf.g_hash = g_hash;
            rf.g_name = std::move(g_name);
            rf.incs = std::move(incs);
        }
        rf.ok = true;
        return rf;
    }

    int32_t commit_raw_file(RawFileBuf& rf, std::queue<int32_t>& bfs) {
        auto it = path_to_id.find(rf.np);
        if (it != path_to_id.end()) return it->second;
        if (!rf.ok) { missing_paths.insert(rf.np); return -1; }

        uint32_t data_off = cur_data_off;
        size_t blen = rf.bytes_len();
        cur_data_off += (uint32_t)blen;
        uint32_t rd = rf.raw_rd();

        std::string dir = dirname_of(rf.np);
        uint32_t p_off = (uint32_t)paths_buf.size();
        paths_buf.append(rf.np);
        paths_buf.push_back('\0');
        uint32_t d_off = (uint32_t)paths_buf.size();
        paths_buf.append(dir);
        paths_buf.push_back('\0');

        uint64_t gh = rf.guard_hash();
        const std::string& gn = rf.guard_name();
        uint32_t g_off = 0, g_len = 0;
        if (gh != 0 && !gn.empty()) {
            g_off = (uint32_t)paths_buf.size();
            g_len = (uint32_t)gn.size();
            paths_buf.append(gn);
            paths_buf.push_back('\0');
        }

        VfsFileEntry e{};
        e.path_off = p_off;
        e.path_len = (uint32_t)rf.np.size();
        e.dir_off  = d_off;
        e.dir_len  = (uint32_t)dir.size();
        e.data_off = data_off;
        e.data_len = rd + 1;
        e.path_hash = fnv1a_hash(rf.np.c_str(), (uint32_t)rf.np.size());
        e.include_dir_id = rf.inc_dir_id;
        e.guard_hash = gh;
        e.guard_off  = g_off;
        e.guard_len  = g_len;

        int32_t id = (int32_t)files.size();
        files.push_back(e);

        FilePayload pl;
        if (rf.cached) {
            pl.cached = std::move(rf.cached);
            pl.ptr = pl.cached->data.data();
            pl.len = pl.cached->data.size();
            pl.incs_ptr = &pl.cached->incs;
        } else {
            pl.owned_bytes = std::move(rf.data);
            pl.owned_incs  = std::move(rf.incs);
            pl.ptr = pl.owned_bytes.data();
            pl.len = pl.owned_bytes.size();
            pl.incs_ptr = nullptr; // use pl.owned_incs
        }
        payloads.push_back(std::move(pl));

        file_direct_incs.emplace_back();
        path_to_id[rf.np] = id;
        bfs.push(id);
        return id;
    }

    const std::vector<VfsIncReq>& get_file_incs(int32_t fid) const {
        const auto& pl = payloads[fid];
        return pl.incs_ptr ? *pl.incs_ptr : pl.owned_incs;
    }

    int32_t load_file(const std::string& raw_path, int32_t inc_dir_id, std::queue<int32_t>& bfs, bool is_root_tu = false) {
        std::string np = norm_path(raw_path);
        auto it = path_to_id.find(np);
        if (it != path_to_id.end()) return it->second;
        if (missing_paths.count(np)) return -1;
        RawFileBuf rf = read_and_guard_file(np, inc_dir_id, !is_root_tu);
        return commit_raw_file(rf, bfs);
    }

    std::vector<int32_t> load_files_parallel(
        const std::vector<std::pair<std::string, int32_t>>& raw_items,
        bool is_root_tu,
        std::queue<int32_t>& bfs)
    {
        size_t n = raw_items.size();
        std::vector<int32_t> out_ids(n, -1);
        std::vector<std::string> nps(n);
        std::vector<size_t> to_load_idx;
        std::unordered_map<std::string, size_t> seen_batch;
        seen_batch.reserve(n);
        for (size_t i = 0; i < n; i++) {
            nps[i] = norm_path(raw_items[i].first);
            auto it = path_to_id.find(nps[i]);
            if (it != path_to_id.end()) { out_ids[i] = it->second; continue; }
            if (missing_paths.count(nps[i])) continue;
            if (seen_batch.emplace(nps[i], to_load_idx.size()).second) {
                to_load_idx.push_back(i);
            }
        }
        size_t m = to_load_idx.size();
        if (m == 0) return out_ids;
        std::vector<RawFileBuf> bufs(m);
        global_vfs_pool().parallel_for(m, [&](size_t k) {
            size_t idx = to_load_idx[k];
            bufs[k] = read_and_guard_file(nps[idx], raw_items[idx].second, !is_root_tu);
        }, 4);
        for (size_t k = 0; k < m; k++) commit_raw_file(bufs[k], bfs);
        for (size_t i = 0; i < n; i++) {
            if (out_ids[i] < 0) {
                auto it = path_to_id.find(nps[i]);
                if (it != path_to_id.end()) out_ids[i] = it->second;
            }
        }
        return out_ids;
    }

    int32_t add_virtual_file(const std::string& vpath, const std::string& content) {
        std::string vbuf = content;
        if (vbuf.empty() || vbuf.back() != '\n') vbuf.push_back('\n');
        uint32_t data_len = (uint32_t)vbuf.size();
        vbuf.push_back('\0');
        uint32_t data_off = cur_data_off;
        cur_data_off += (uint32_t)vbuf.size();

        std::string dir = dirname_of(vpath);
        uint32_t p_off = (uint32_t)paths_buf.size();
        paths_buf.append(vpath); paths_buf.push_back('\0');
        uint32_t d_off = (uint32_t)paths_buf.size();
        paths_buf.append(dir); paths_buf.push_back('\0');
        VfsFileEntry e{};
        e.path_off = p_off; e.path_len = (uint32_t)vpath.size();
        e.dir_off = d_off;  e.dir_len = (uint32_t)dir.size();
        e.data_off = data_off; e.data_len = data_len;
        e.path_hash = fnv1a_hash(vpath.c_str(), (uint32_t)vpath.size());
        e.include_dir_id = -1;
        int32_t id = (int32_t)files.size();
        files.push_back(e);

        FilePayload pl;
        pl.virt_bytes = std::move(vbuf);
        pl.ptr = nullptr; // resolved from virt_bytes during assembly
        pl.len = pl.virt_bytes.size();
        payloads.push_back(std::move(pl));

        file_direct_incs.emplace_back();
        path_to_id[vpath] = id;
        return id;
    }


    template <typename AddDir> void add_unit_dirs(AddDir& add_dir, std::vector<std::pair<int, int>>& ranges) {
        own_lo = own_hi = (int)inc_dirs.size();
        own_range.clear(); own_names.clear(); unit_files.clear();
        std::map<std::vector<std::string>, std::pair<int, int>> known;
        for (const VfsUnit& u : units) {
            auto [it, is_new] = known.emplace(u.inc_dirs, std::pair<int, int>{own_hi, own_hi + (int)u.inc_dirs.size()});
            if (is_new) { for (const auto& d : u.inc_dirs) add_dir(d); own_hi = (int)inc_dirs.size(); }
            ranges.push_back(it->second);
        }
        own_names.resize((size_t)(own_hi - own_lo));
        global_vfs_pool().parallel_for(own_names.size(), [&](size_t k) {
            DIR* d = ::opendir(inc_dirs[(size_t)own_lo + k].c_str());
            if (!d) return;
            while (const dirent* e = ::readdir(d)) own_names[k].insert(e->d_name);
            ::closedir(d);
        }, 4);
    }
    // The macros that only some units have, or that differ, and that the -include headers mention. These headers are
    // compiled once for all units, before the macros of a unit are known.
    std::set<std::string> own_macros_in_forced(const std::vector<int32_t>& force_fids) const {
        std::set<std::string> found;
        std::unordered_set<std::string> names;
        for (const VfsUnit& u : units) for (const auto& d : u.defines) names.insert(Predefines::option_name(d));
        std::unordered_set<int32_t> seen;
        std::vector<int32_t> todo = force_fids;
        while (!names.empty() && !todo.empty()) {
            const int32_t f = todo.back(); todo.pop_back();
            if (f < 0 || !seen.insert(f).second) continue;
            const FilePayload& pl = payloads[(size_t)f];
            const char* s = pl.ptr ? pl.ptr : pl.virt_bytes.data();
            for (size_t i = 0; i < pl.len;) {
                const size_t from = i;
                while (i < pl.len && src_is_name(s[i])) i++;
                if (i > from && names.count(std::string(s + from, i - from))) found.insert(std::string(s + from, i - from));
                if (i == from) i++;
            }
            for (int32_t g : file_direct_incs[(size_t)f]) todo.push_back(g);
        }
        return found;
    }
    // A unit is a file in memory that defines its macros and includes its -include files and the C file. `own_forced`: the former, by unit
    void add_unit_files(const std::vector<std::string>& tu_paths, const std::vector<std::pair<int, int>>& ranges, std::vector<int32_t>& ids,
                        std::vector<std::vector<int32_t>>& own_forced, std::queue<int32_t>& bfs) {
        own_forced.resize(ids.size());
        std::unordered_map<int32_t, int> uses;
        for (int32_t f : ids) uses[f]++;
        for (size_t i = 0; i < ids.size(); i++) {
            if (ids[i] < 0) continue;
            std::string text;
            for (const auto& d : units[i].defines) {
                const std::string err = Predefines().apply(d);
                if (!err.empty()) option_errors.push_back(err);
                text += VfsUnit::source(d);
            }
            auto include = [&](int32_t f) { text += "#include \"" + std::string(paths_buf.data() + files[(size_t)f].path_off, files[(size_t)f].path_len) + "\"\n"; };
            for (const auto& fi : units[i].force_includes) {
                const int32_t f = load_file(make_abs(fi), -1, bfs);
                if (f < 0) { option_errors.push_back(fi + ": No such file or directory"); continue; }
                display_names.resize(files.size());
                if (display_names[(size_t)f].empty()) display_names[(size_t)f] = fi;
                own_forced[i].push_back(f);
                include(f);
            }
            include(ids[i]);
            const int32_t f = add_virtual_file(VIRTUAL_FILE_PREFIX "unit_" + std::to_string(i) + ".c", text);
            files[(size_t)f].guard_off = (uint32_t)ranges[i].first;
            files[(size_t)f].guard_len = (uint32_t)(ranges[i].second - ranges[i].first);
            display_names.resize(files.size());
            display_names[(size_t)f] = tu_paths[i];
            unit_files.insert(f);
            if (uses[ids[i]] == 1) own_range[ids[i]] = ranges[i]; // else its includes can depend on the unit, too
            ids[i] = f;
        }
    }

    void process_bfs_level(const std::vector<int32_t>& level, std::queue<int32_t>& bfs) {
        size_t L = level.size();
        if (L == 0) return;

        struct LookupJob {
            bool is_quoted;
            bool is_next;
            int32_t inc_dir_id;
            std::string cur_dir;
            std::string rel;
            std::pair<int, int> own; // the directories of the unit, or {-1, -1} if several can include the file
        };
        std::vector<LookupJob> jobs;
        std::unordered_map<std::string, size_t> job_dedup;
        job_dedup.reserve(L * 4 + 64);
        std::vector<std::vector<int64_t>> req_ref(L);

        for (size_t i = 0; i < L; i++) {
            int32_t fid = level[i];
            const VfsFileEntry& f = files[fid];
            std::string cur_dir(paths_buf.c_str() + f.dir_off, f.dir_len);
            const auto& rq_vec = get_file_incs(fid);
            req_ref[i].resize(rq_vec.size(), -1);
            const auto own_it = own_range.find(fid);
            const std::pair<int, int> own = own_it != own_range.end() ? own_it->second : std::pair<int, int>{-1, -1};
            for (size_t r = 0; r < rq_vec.size(); r++) {
                const auto& rq = rq_vec[r];
                if (!rq.is_quoted && !rq.is_next) {
                    auto ait = angle_inc_cache.find(rq.rel);
                    if (ait != angle_inc_cache.end()) { req_ref[i][r] = ait->second; continue; }
                } else if (rq.is_quoted && !rq.is_next) {
                    std::string qcand = norm_path(cur_dir + "/" + rq.rel);
                    auto pit = path_to_id.find(qcand);
                    if (pit != path_to_id.end()) { req_ref[i][r] = pit->second; continue; }
                    if (missing_paths.count(qcand) && num_quote_dirs == 0) {
                        auto ait = angle_inc_cache.find(rq.rel);
                        if (ait != angle_inc_cache.end()) { req_ref[i][r] = ait->second; continue; }
                    }
                }
                std::string key;
                if (!rq.is_quoted && !rq.is_next) {
                    key.reserve(2 + rq.rel.size());
                    key.append("A\1", 2); key.append(rq.rel);
                } else if (rq.is_quoted && !rq.is_next) {
                    key.reserve(3 + cur_dir.size() + rq.rel.size());
                    key.append("Q\1", 2); key.append(cur_dir); key.push_back('\1'); key.append(rq.rel);
                } else {
                    key = "N\1" + std::to_string(f.include_dir_id) + "\1" + rq.rel;
                }
                if (own.first >= 0) { key.push_back('\2'); key += std::to_string(own.first) + "," + std::to_string(own.second); }
                auto [jit, ins] = job_dedup.emplace(std::move(key), jobs.size());
                if (ins) jobs.push_back({rq.is_quoted, rq.is_next, f.include_dir_id, rq.is_quoted ? cur_dir : std::string(), rq.rel, own});
                req_ref[i][r] = -2 - (int64_t)jit->second;
            }
        }

        size_t nj = jobs.size();
        struct LookupRes {
            int32_t existing_fid = -1;
            RawFileBuf rf;
            bool used_angle_fallback = false;
            std::string missed_quoted;
            std::vector<LookupRes> more; // what other units can find
        };
        std::vector<LookupRes> jres(nj);

        auto probe_inc_dir = [&](int k, const std::string& rel, LookupRes& out) -> bool {
            std::string np = norm_path(inc_dirs[k] + "/" + rel);
            auto pit = path_to_id.find(np);
            if (pit != path_to_id.end()) { out.existing_fid = pit->second; return true; }
            if (missing_paths.count(np)) return false;
            int dfd = (k < (int)inc_dir_fds.size()) ? inc_dir_fds[k] : -1;
            bool simple_rel = (dfd >= 0 && !rel.empty() && rel[0] != '/');
            RawFileBuf rf = read_and_guard_file(np, k, true,
                                                simple_rel ? dfd : -1,
                                                simple_rel ? rel.c_str() : nullptr);
            if (rf.ok) { out.rf = std::move(rf); return true; }
            return false;
        };

        auto may_have = [&](int k, const std::string& rel) {
            const std::string first = rel.substr(0, rel.find('/'));
            return first == "." || first == ".." || first.empty() || own_names[(size_t)(k - own_lo)].count(first) != 0;
        };
        // Searches the directories from `from` on. Whatever a directory of a unit has is only for that unit.
        auto search = [&](int from, const LookupJob& jb, LookupRes& out) {
            bool found = false, only_unit = false;
            for (int k = from; k < (int)inc_dirs.size(); k++) {
                if (k >= own_lo && k < own_hi) {
                    if (jb.own.first >= 0 && (k < jb.own.first || k >= jb.own.second)) continue;
                    if (!may_have(k, jb.rel)) continue;
                    LookupRes one;
                    if (!probe_inc_dir(k, jb.rel, one)) continue;
                    only_unit = true;
                    if (!found) { found = true; out.existing_fid = one.existing_fid; out.rf = std::move(one.rf); }
                    else out.more.push_back(std::move(one));
                    if (jb.own.first >= 0) return true;
                    continue;
                }
                LookupRes one;
                if (!probe_inc_dir(k, jb.rel, one)) continue;
                if (!found) { out.existing_fid = one.existing_fid; out.rf = std::move(one.rf); }
                else out.more.push_back(std::move(one));
                return only_unit;
            }
            return only_unit;
        };
        auto run_job = [&](size_t j) {
            const auto& jb = jobs[j];
            auto& out = jres[j];
            if (jb.is_quoted && !jb.is_next) {
                std::string qnp = norm_path(jb.cur_dir + "/" + jb.rel);
                auto pit = path_to_id.find(qnp);
                if (pit != path_to_id.end()) { out.existing_fid = pit->second; return; }
                if (!missing_paths.count(qnp)) {
                    RawFileBuf rf = read_and_guard_file(qnp, jb.inc_dir_id, true);
                    if (rf.ok) { out.rf = std::move(rf); return; }
                    out.missed_quoted = std::move(qnp);
                }
            }
            if (!jb.is_next) {
                if (jb.is_quoted) for (int k = 0; k < num_quote_dirs; k++) if (probe_inc_dir(k, jb.rel, out)) return;
                auto ait = angle_inc_cache.find(jb.rel);
                if (ait != angle_inc_cache.end()) { out.existing_fid = ait->second; return; }
                // A result that depends on the unit is not one for the cache.
                out.used_angle_fallback = !search(num_quote_dirs, jb, out) && (own_hi == own_lo || out.existing_fid >= 0 || out.rf.ok);
            } else search(std::max(jb.inc_dir_id + 1, jb.is_quoted ? 0 : num_quote_dirs), jb, out);
        };
        global_vfs_pool().parallel_for(nj, run_job, 4);

        // Deterministic single-threaded commit
        std::vector<int32_t> job_fid(nj, -1);
        std::vector<std::vector<int32_t>> job_more(nj);
        for (size_t j = 0; j < nj; j++) {
            auto& res = jres[j];
            if (!res.missed_quoted.empty()) missing_paths.insert(res.missed_quoted);
            int32_t fid = res.existing_fid;
            if (fid < 0 && res.rf.ok) {
                fid = commit_raw_file(res.rf, bfs);
            }
            job_fid[j] = fid;
            for (auto& o : res.more) {
                const int32_t other = o.existing_fid < 0 && o.rf.ok ? commit_raw_file(o.rf, bfs) : o.existing_fid;
                if (other >= 0) job_more[j].push_back(other);
            }
            if (res.used_angle_fallback) {
                angle_inc_cache.emplace(jobs[j].rel, fid);
            }
        }

        for (size_t i = 0; i < L; i++) {
            int32_t fid = level[i];
            const auto& rq_vec = get_file_incs(fid);
            std::vector<int32_t> resolved_all;
            resolved_all.reserve(rq_vec.size());
            for (size_t r = 0; r < rq_vec.size(); r++) {
                int64_t ref = req_ref[i][r];
                int32_t target = (ref <= -2) ? job_fid[(size_t)(-2 - ref)] : (int32_t)ref;
                if (target >= 0) set_display_name(target, fid, rq_vec[r]);
                if (ref <= -2) for (int32_t other : job_more[(size_t)(-2 - ref)]) {
                    set_display_name(other, fid, rq_vec[r]);
                    if (!rq_vec[r].maybe) resolved_all.push_back(other);
                }
                if (target >= 0 && !rq_vec[r].maybe) resolved_all.push_back(target);
            }
            file_direct_incs[fid] = std::move(resolved_all);
        }
    }

    // Gives a header the name that gcc shows in __FILE__: the directory it was found in, as spelled on the
    // command line or in the name of the file that includes it, and the name in the #include. A
    // header that is found in two ways keeps the first one.
    void set_display_name(int32_t target, int32_t from, const VfsIncReq& rq) {
        if (display_names.size() < files.size()) display_names.resize(files.size());
        std::string& d = display_names[(size_t)target];
        if (!d.empty()) return;
        const std::string path(paths_buf.data() + files[target].path_off, files[target].path_len);
        const std::string& by = display_names[(size_t)from];
        if (rq.is_quoted && !rq.is_next) {
            const std::string dir(paths_buf.data() + files[from].dir_off, files[from].dir_len);
            if (rq.rel[0] == '/') { d = rq.rel; return; }
            if (by.empty()) { // loaded with its whole directory, before anything that includes it
                if (norm_path(dir + "/" + rq.rel) == path) { unnamed.push_back({target, from, rq}); return; }
            } else if (norm_path(dir + "/" + rq.rel) == path) { d = by.substr(0, by.rfind('/') + 1) + rq.rel; return; }
        }
        const int k = files[target].include_dir_id;
        if (k >= 0 && (size_t)k < inc_dir_names.size() && norm_path(inc_dirs[(size_t)k] + "/" + rq.rel) == path) d = inc_dir_names[(size_t)k] + "/" + rq.rel;
        else d = path;
    }

    void name_the_rest() {
        for (bool more = true; more && !unnamed.empty();) {
            more = false;
            std::vector<Unnamed> list;
            list.swap(unnamed); // set_display_name() puts back what still has to wait
            for (const Unnamed& u : list) {
                set_display_name(u.target, u.from, u.rq);
                more |= !display_names[(size_t)u.target].empty();
            }
        }
        unnamed.clear();
    }

    // Looks on disk for a header the GPU could not find, because its name is not in a plain #include.
    // Returns its path if the next build_host() will load it (by `extra_files`), or "".
    // `unit_file`: the file id of the unit that needs it
    std::string find_unloaded(const std::string& includer_path, int includer_dir_id, const std::string& rel, bool quoted, bool next, int32_t unit_file, int32_t& dir_id) {
        auto probe = [&](const std::string& p) {
            struct stat st{};
            return !path_to_id.count(p) && ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
        };
        if (quoted && !next) {
            dir_id = includer_dir_id;
            const std::string p = norm_path(rel[0] == '/' ? rel : dirname_of(includer_path) + "/" + rel);
            if (probe(p)) return p;
        }
        for (int k = next ? includer_dir_id + 1 : 0; k < (int)inc_dirs.size(); k++) {
            if (k < num_quote_dirs && !quoted) continue;
            if (k >= own_lo && k < own_hi && (k < (int)files[(size_t)unit_file].guard_off || k >= (int)(files[(size_t)unit_file].guard_off + files[(size_t)unit_file].guard_len))) continue;
            const std::string p = norm_path(rel[0] == '/' ? rel : inc_dirs[(size_t)k] + "/" + rel);
            dir_id = k;
            if (probe(p)) return p;
        }
        return "";
    }

    static bool scan_dir_headers_posix(const std::string& root, std::vector<std::string>& found, size_t limit) {
        std::vector<std::string> stack;
        stack.push_back(root);
        while (!stack.empty()) {
            std::string cur = std::move(stack.back());
            stack.pop_back();
            DIR* d = ::opendir(cur.c_str());
            if (!d) continue;
            struct dirent* de;
            while ((de = ::readdir(d)) != nullptr) {
                const char* nm = de->d_name;
                if (nm[0] == '.' && (nm[1] == '\0' || (nm[1] == '.' && nm[2] == '\0'))) continue;
                unsigned char dt = de->d_type;
                if (dt == DT_DIR) {
                    stack.push_back(cur + "/" + nm);
                } else if (dt == DT_REG || dt == DT_UNKNOWN || dt == DT_LNK) {
                    size_t nl = strlen(nm);
                    bool match = (nl >= 2 && nm[nl-2] == '.' && nm[nl-1] == 'h') ||
                                 (nl >= 4 && memcmp(nm + nl - 4, ".inc", 4) == 0) ||
                                 (nl >= 4 && memcmp(nm + nl - 4, ".def", 4) == 0);
                    if (match || dt == DT_UNKNOWN) {
                        std::string full = cur + "/" + nm;
                        if (dt == DT_UNKNOWN) {
                            struct stat st{};
                            if (::stat(full.c_str(), &st) != 0) continue;
                            if (S_ISDIR(st.st_mode)) { stack.push_back(std::move(full)); continue; }
                            if (!S_ISREG(st.st_mode) || !match) continue;
                        }
                        found.push_back(std::move(full));
                        if (found.size() > limit) { ::closedir(d); return false; }
                    }
                }
            }
            ::closedir(d);
        }
        return true;
    }

    void preload_project_headers(const std::vector<std::string>& dirs, int32_t base_inc_idx, std::queue<int32_t>& bfs) {
        size_t nd = dirs.size();
        if (nd == 0) return;
        std::vector<std::vector<std::string>> per_dir(nd);
        std::vector<bool> ok_dir(nd, false);

        global_vfs_pool().parallel_for(nd, [&](size_t idx) {
            const std::string& d = dirs[idx];
            if (daemon_cache) {
                struct stat st{};
                if (::stat(d.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return;
                {
                    std::lock_guard<std::mutex> lk(daemon_cache->dir_mtx);
                    auto it = daemon_cache->preload_dirs.find(d);
                    if (it != daemon_cache->preload_dirs.end() &&
                        it->second.mtime_sec == st.st_mtim.tv_sec &&
                        it->second.mtime_nsec == st.st_mtim.tv_nsec) {
                        ok_dir[idx] = !it->second.too_large;
                        if (ok_dir[idx]) per_dir[idx] = it->second.files;
                        return;
                    }
                }
                std::vector<std::string> found;
                found.reserve(64);
                bool under = scan_dir_headers_posix(d, found, 400);
                ok_dir[idx] = under;
                {
                    std::lock_guard<std::mutex> lk(daemon_cache->dir_mtx);
                    DaemonDirPreload dp;
                    dp.mtime_sec = st.st_mtim.tv_sec;
                    dp.mtime_nsec = st.st_mtim.tv_nsec;
                    dp.too_large = !under;
                    if (under) dp.files = found;
                    daemon_cache->preload_dirs[d] = std::move(dp);
                }
                if (under) per_dir[idx] = std::move(found);
            } else {
                std::vector<std::string> found;
                found.reserve(64);
                if (scan_dir_headers_posix(d, found, 400)) {
                    ok_dir[idx] = true;
                    per_dir[idx] = std::move(found);
                }
            }
        }, 2);

        std::vector<std::pair<std::string, int32_t>> batch;
        for (size_t idx = 0; idx < nd; idx++) {
            if (!ok_dir[idx]) continue;
            int32_t id = (base_inc_idx >= 0) ? (int32_t)(base_inc_idx + idx) : -1;
            for (auto& p : per_dir[idx]) batch.emplace_back(std::move(p), id);
        }
        if (!batch.empty()) {
            load_files_parallel(batch, false, bfs);
        }
    }

    // ============================================================
    // Phase 0A (100% Pure CPU/Disk — ZERO HIP calls!)
    // ============================================================
    std::vector<int32_t> build_host(
        const std::vector<std::string>& tu_paths,
        const std::vector<std::string>& user_inc_dirs,
        const std::string& builtin_inc_dir,
        const std::vector<std::string>& cli_defines,
        const std::vector<std::string>& force_includes = {},
        bool nostdinc = false,
        uint32_t compile_flags = 0,
        DaemonVfsCache* dcache = nullptr)
    {
        daemon_cache = dcache;
        close_inc_dir_fds();
        cur_data_off = 0;
        payloads.clear();

        char cwdbuf[4096];
        if (::getcwd(cwdbuf, sizeof(cwdbuf))) cached_cwd = cwdbuf;
        else cached_cwd.clear();

        inc_dirs.clear();
        inc_dir_names.clear();
        display_names.clear();
        unnamed.clear();
        option_errors.clear();
        auto add_dir = [&](const std::string& d) {
            std::string name = d;
            while (name.size() > 1 && name.back() == '/') name.pop_back();
            inc_dirs.push_back(norm_path(make_abs(d)));
            inc_dir_names.push_back(std::move(name));
        };
        for (auto& d : quote_dirs) add_dir(d);
        num_quote_dirs = (int)inc_dirs.size();
        for (auto& d : user_inc_dirs) add_dir(d);
        std::vector<std::pair<int, int>> unit_dirs;
        add_unit_dirs(add_dir, unit_dirs);
        for (auto& d : system_dirs) add_dir(d);
        const size_t builtin_idx = inc_dirs.size();
        add_dir(builtin_inc_dir);
        if (!nostdinc) for (const char* d : {"/usr/local/include", "/usr/include/x86_64-linux-gnu", "/usr/include"}) add_dir(d);
        for (auto& d : after_dirs) add_dir(d);
        inc_dir_fds.resize(inc_dirs.size(), -1);
        for (size_t k = 0; k < inc_dirs.size(); k++) {
            inc_dir_fds[k] = ::open(inc_dirs[k].c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        }

        bool is_kernel = (compile_flags & CF_KERNEL_MODEL) != 0;
        for (auto& d : cli_defines) {
            if (d == "__KERNEL__" || d.rfind("__KERNEL__=", 0) == 0) is_kernel = true;
        }
        Predefines pre;
        pre.init(lang, is_kernel);
        for (auto& def : cli_defines) { // the -D and -U options, in order
            const std::string err = pre.apply(def);
            if (!err.empty()) option_errors.push_back(err);
        }
        predefs = pre.source();

        paths_buf.reserve(tu_paths.size() >= 256 ? (1024 * 1024) : (128 * 1024));
        files.reserve(tu_paths.size() + 512);
        payloads.reserve(tu_paths.size() + 512);
        path_to_id.reserve(tu_paths.size() * 2 + 1024);
        missing_paths.reserve(1024);
        angle_inc_cache.reserve(1024);

        std::queue<int32_t> bfs;
        std::vector<std::pair<std::string, int32_t>> tu_batch;
        tu_batch.reserve(tu_paths.size());
        for (auto& p : tu_paths) {
            const std::string path = make_abs(p == "-" ? "<stdin>" : p);
            struct stat st{};
            // Standard input, /dev/null and pipes: read them here, once, whatever their size says.
            const bool special = p == "-" || (::stat(path.c_str(), &st) == 0 && !S_ISREG(st.st_mode) && !S_ISDIR(st.st_mode));
            if (special && !path_to_id.count(path)) {
                const int fd = p == "-" ? ::dup(0) : ::open(path.c_str(), O_RDONLY);
                std::string text;
                char part[65536];
                for (ssize_t k; fd >= 0 && (k = ::read(fd, part, sizeof(part))) > 0;) text.append(part, (size_t)k);
                if (fd >= 0) ::close(fd);
                RawFileBuf rf;
                rf.np = path;
                rf.ok = fd >= 0;
                size_t rd = text.size();
                rf.data.alloc_uninit(rd + 2);
                memcpy(rf.data.data(), text.data(), rd);
                prepare_source(rf.data, rd, rf.incs);
                rf.rd_len = (uint32_t)rd;
                commit_raw_file(rf, bfs);
            }
            tu_batch.emplace_back(path, -1);
        }
        std::vector<int32_t> tu_file_ids = load_files_parallel(tu_batch, true, bfs);
        display_names.resize(files.size());
        for (size_t i = 0; i < tu_file_ids.size(); i++)
            if (tu_file_ids[i] >= 0 && display_names[(size_t)tu_file_ids[i]].empty()) display_names[(size_t)tu_file_ids[i]] = tu_paths[i] == "-" ? "<stdin>" : tu_paths[i];
        const std::vector<int32_t> c_files = tu_file_ids;
        std::vector<std::vector<int32_t>> own_forced;
        if (!units.empty()) add_unit_files(tu_paths, unit_dirs, tu_file_ids, own_forced, bfs);

        built_force_fids.clear();
        for (auto& fi : force_includes) {
            int32_t fid = load_file(make_abs(fi), -1, bfs);
            std::string name = fi;
            for (int k = 0; fid < 0 && k < (int)inc_dirs.size() && fi[0] != '/'; k++) {
                fid = load_file(inc_dirs[k] + "/" + fi, k, bfs);
                name = inc_dir_names[(size_t)k] + "/" + fi;
            }
            if (fid < 0) { option_errors.push_back(fi + ": No such file or directory"); continue; }
            display_names.resize(files.size());
            if (display_names[(size_t)fid].empty()) display_names[(size_t)fid] = name;
            built_force_fids.push_back(fid);
        }
        const std::vector<int32_t> forced = built_force_fids;
        if (built_force_fids.size() > 8) { // GpuVfs has room for 8, so one file includes them all
            std::string all;
            for (int32_t f : built_force_fids) all += "#include \"" + std::string(paths_buf.data() + files[f].path_off, files[f].path_len) + "\"\n";
            built_force_fids.assign(1, add_virtual_file(VIRTUAL_FILE_PREFIX "forced.h", all));
        }
        if (!extra_files.empty()) load_files_parallel(extra_files, false, bfs);

        const std::vector<std::string> preload_list(inc_dirs.begin() + num_quote_dirs, inc_dirs.begin() + (long)builtin_idx + 1);
        preload_project_headers(preload_list, num_quote_dirs, bfs);

        while (!bfs.empty()) {
            std::vector<int32_t> level;
            level.reserve(bfs.size());
            while (!bfs.empty()) {
                level.push_back(bfs.front());
                bfs.pop();
            }
            process_bfs_level(level, bfs);
        }

        close_inc_dir_fds();
        if (!units.empty()) {
            macros_in_forced = own_macros_in_forced(forced);
            if (!macros_in_forced.empty()) return tu_file_ids; // these units can't be merged
        }
        for (size_t i = 0; i < units.size(); i++) if (c_files[i] >= 0) {
            auto& direct = file_direct_incs[(size_t)tu_file_ids[i]];
            direct = own_forced[i];
            direct.push_back(c_files[i]);
        }

        // Build open-addressing hash table
        uint32_t cap = 64;
        while (cap < files.size() * 4) cap <<= 1;
        built_hash_cap = cap;
        built_htab.assign(cap, VfsLookupSlot{0, 0, 0, -1});
        for (uint32_t i = 0; i < files.size(); i++) {
            uint64_t h = files[i].path_hash;
            uint32_t slot = (uint32_t)(h & (cap - 1));
            while (built_htab[slot].file_id != -1) slot = (slot + 1) & (cap - 1);
            built_htab[slot].key_hash = h;
            built_htab[slot].key_off  = files[i].path_off;
            built_htab[slot].key_len  = files[i].path_len;
            built_htab[slot].file_id  = (int32_t)i;
        }

        name_the_rest();
        // The GPU finds a file by its slot in the table, so path_hash is free to say where its name is.
        for (size_t i = 0; i < files.size(); i++) {
            const bool named = i < display_names.size() && !display_names[i].empty();
            const std::string name = named ? display_names[i] : paths_buf.substr(files[i].path_off, files[i].path_len);
            std::string shown = name;
            for (size_t m = prefix_maps.size(); m-- > 0;) { // the last one that fits counts, as in gcc
                const std::string& from = prefix_maps[m].first;
                if (name.compare(0, from.size(), from) == 0) { shown = prefix_maps[m].second + name.substr(from.size()); break; }
            }
            files[i].path_hash = ((uint64_t)paths_buf.size() << 32) | (uint32_t)shown.size();
            paths_buf += shown;
            paths_buf += '\0';
            paths_buf += name; // dependencies and messages name the file itself
            paths_buf += '\0';
        }

        built_inc_off.resize(inc_dirs.size());
        built_inc_len.resize(inc_dirs.size());
        for (size_t i = 0; i < inc_dirs.size(); i++) {
            built_inc_off[i] = (uint32_t)paths_buf.size();
            built_inc_len[i] = (uint32_t)inc_dirs[i].size() | ((int)i < num_quote_dirs ? 0x80000000u : 0u); // see vfs_resolve_include()
            paths_buf.append(inc_dirs[i]);
            paths_buf.push_back('\0');
        }

        // Parallel zero-page-fault assembly into ONE contiguous upload buffer!
        auto al64 = [](size_t v) -> size_t { return (v + 63u) & ~size_t(63u); };
        raw_data_size = cur_data_off;
        size_t pos = al64((size_t)raw_data_size + 16);
        off_paths   = pos; pos += al64(paths_buf.size() + 16);
        off_files   = pos; pos += al64(sizeof(VfsFileEntry) * files.size());
        off_hash    = pos; pos += al64(sizeof(VfsLookupSlot) * cap);
        off_inc_off = pos; pos += al64(sizeof(uint32_t) * inc_dirs.size());
        off_inc_len = pos; pos += al64(sizeof(uint32_t) * inc_dirs.size());
        off_predefs = pos; pos += al64(predefs.size() + 16);

        char* up = daemon_cache ? daemon_cache->ensure_pinned_upload(pos) : nullptr;
        if (up) {
            upload_ptr = up;
        } else {
            local_upload_buf.alloc_uninit(pos);
            upload_ptr = local_upload_buf.data();
        }
        upload_total_bytes = pos;

        // Parallel memcpy of all file bytes into contiguous upload slab (45MB in ~1ms!)
        size_t nf = files.size();
        global_vfs_pool().parallel_for(nf, [&](size_t i) {
            const auto& pl = payloads[i];
            const char* src = pl.ptr ? pl.ptr : pl.virt_bytes.data();
            if (src && pl.len > 0) {
                memcpy(upload_ptr + files[i].data_off, src, pl.len);
            }
        }, 16);
        memset(upload_ptr + raw_data_size, 0, off_paths - raw_data_size);
        memcpy(upload_ptr + off_paths,   paths_buf.data(),     paths_buf.size());
        memset(upload_ptr + off_paths + paths_buf.size(), 0, 16);
        memcpy(upload_ptr + off_files,   files.data(),         sizeof(VfsFileEntry) * files.size());
        memcpy(upload_ptr + off_hash,    built_htab.data(),    sizeof(VfsLookupSlot) * cap);
        memcpy(upload_ptr + off_inc_off, built_inc_off.data(), sizeof(uint32_t) * inc_dirs.size());
        memcpy(upload_ptr + off_inc_len, built_inc_len.data(), sizeof(uint32_t) * inc_dirs.size());
        memcpy(upload_ptr + off_predefs, predefs.data(),       predefs.size());
        memset(upload_ptr + off_predefs + predefs.size(), 0, 16);

        return tu_file_ids;
    }

    // ============================================================
    // Phase 0B: Single-Slab Bulk H2D Upload (1 hipMalloc + 1 hipMemcpy!)
    // ============================================================
    void upload_to_gpu(GpuVfs& out_vfs, PersistentVfsSlab* slab = nullptr) {
        memset(&out_vfs, 0, sizeof(out_vfs));
        out_vfs.data_size    = raw_data_size;
        out_vfs.paths_size   = (uint32_t)paths_buf.size();
        out_vfs.num_files    = (uint32_t)files.size();
        out_vfs.hash_cap     = built_hash_cap;
        out_vfs.num_inc_dirs = (uint32_t)inc_dirs.size();
        out_vfs.own_lo       = (uint32_t)own_lo;
        out_vfs.own_hi       = (uint32_t)own_hi;
        out_vfs.predefs_len  = (uint32_t)predefs.size();

        char* d_slab = nullptr;
        if (slab) {
            d_slab = slab->ensure(upload_total_bytes);
        } else {
            HIP_CHECK(gpu_malloc(&d_slab, upload_total_bytes));
        }
        HIP_CHECK(hipMemcpy(d_slab, upload_ptr, upload_total_bytes, hipMemcpyHostToDevice));

        out_vfs.d_data    = d_slab;
        out_vfs.d_paths   = d_slab + off_paths;
        out_vfs.d_files   = (VfsFileEntry*)(d_slab + off_files);
        out_vfs.d_hash    = (VfsLookupSlot*)(d_slab + off_hash);
        out_vfs.d_inc_off = (uint32_t*)(d_slab + off_inc_off);
        out_vfs.d_inc_len = (uint32_t*)(d_slab + off_inc_len);
        out_vfs.d_predefs = d_slab + off_predefs;
        out_vfs.d_keys    = out_vfs.d_paths;
        out_vfs.num_force_inc = (uint32_t)(built_force_fids.size() < 8 ? built_force_fids.size() : 8);
        for (uint32_t k = 0; k < out_vfs.num_force_inc; k++) out_vfs.force_inc_fids[k] = built_force_fids[k];
    }

    std::vector<int32_t> build_and_upload(
        const std::vector<std::string>& tu_paths,
        const std::vector<std::string>& user_inc_dirs,
        const std::string& builtin_inc_dir,
        const std::vector<std::string>& cli_defines,
        GpuVfs& out_vfs,
        const std::vector<std::string>& force_includes = {},
        bool nostdinc = false,
        uint32_t compile_flags = 0)
    {
        auto fids = build_host(tu_paths, user_inc_dirs, builtin_inc_dir, cli_defines,
                               force_includes, nostdinc, compile_flags, nullptr);
        if (fids.empty() && !tu_paths.empty()) exit(1);
        upload_to_gpu(out_vfs, nullptr);
        return fids;
    }

    static void free_gpu(GpuVfs& v) {
        if (v.d_data) gpu_free(v.d_data);
        memset(&v, 0, sizeof(v));
    }

    // Fast parallel CPU-tail weight estimation for multi-wave Tail-Wave Scheduling (<1ms over 1,648 TUs!)
    // Heaviest / top-level-asm / inline-asm TUs get high weight (scheduled into Waves 0..W-2, hidden behind GPU),
    // while smallest pure-GPU TUs get lowest weight (scheduled into the final wave for minimal unhidden tail!).
    void compute_tu_tail_weights(const std::vector<int32_t>& tu_fids, std::vector<uint64_t>& out_w) const {
        const size_t n = tu_fids.size();
        out_w.assign(n, 0);
        global_vfs_pool().parallel_for(n, [&](size_t i) {
            int32_t fid = tu_fids[i];
            if (fid < 0 || (size_t)fid >= payloads.size()) return;
            const auto& pl = payloads[(size_t)fid];
            const char* ptr = pl.ptr ? pl.ptr : pl.virt_bytes.data();
            size_t len = pl.len;
            uint64_t w = (uint64_t)len;
            if (ptr && len > 0) {
                auto has = [&](const char* needle, size_t nlen) -> bool {
                    return ::memmem(ptr, len, needle, nlen) != nullptr;
                };
                if (has("STATIC_CALL", 11) || has("PCI_FIXUP", 9) || has("console_initcall", 16) ||
                    has("SYSCALL_DEFINE", 14) || has("asm(\"", 5) || has("asm (\"", 6) ||
                    has("__asm__(\"", 9) || has("__asm__ (\"", 10) || has("__asm(\"", 7)) {
                    w += 100000000ULL;
                } else if (has("asm", 3) || has("BUG", 3) || has("WARN", 4) ||
                           has("static_branch", 13) || has("static_key", 10) || has("cpu_has", 7) ||
                           has("ALTERNATIVE", 11) || has("set_bit", 7) || has("clear_bit", 9) ||
                           has("change_bit", 10) || has("test_and_", 9) || has("cmpxchg", 7) ||
                           has("xchg", 4) || has("atomic_", 7) || has("spin_", 5) ||
                           has("local_irq", 9) || has("get_user", 8) || has("put_user", 8) ||
                           has("copy_from_user", 14) || has("copy_to_user", 12) ||
                           has("per_cpu", 7) || has("this_cpu", 8) ||
                           has("rdmsr", 5) || has("wrmsr", 5) || has("cpuid", 5) || has("rdtsc", 5) ||
                           has("barrier(", 8) || has("smp_mb", 6) || has("inb(", 4) || has("outb(", 5) ||
                           has("inw(", 4) || has("outw(", 5) || has("inl(", 4) || has("outl(", 5)) {
                    w += 10000000ULL;
                }
            }
            out_w[i] = w;
        }, 32);
    }

    // Collect 100%-sound tracked file/dir metadata!
    bool collect_tracking(
        std::vector<VfsTrackedFile>& out_files,
        std::vector<VfsTrackedDir>& out_dirs)
    {
        out_files.clear();
        out_dirs.clear();

        std::unordered_set<std::string> dir_set;
        dir_set.reserve(inc_dirs.size() + 256);
        for (const auto& d : inc_dirs) dir_set.insert(d);
        for (size_t s = 0; s < DIR_SHARDS; s++) {
            for (const auto& kv : dir_stat_shards[s].map) dir_set.insert(kv.first);
        }

        const size_t nf = files.size();
        out_files.reserve(nf);
        for (size_t i = 0; i < nf; i++) {
            const auto& pl = payloads[i];
            if (!pl.virt_bytes.empty()) continue; // synthetic virtual file 
            if (!pl.cached) return false;         // only snapshot when backed by DaemonCachedFile stats
            VfsTrackedFile tf;
            tf.path.assign(paths_buf.data() + files[i].path_off, files[i].path_len);
            tf.st_dev     = pl.cached->st_dev;
            tf.st_ino     = pl.cached->st_ino;
            tf.st_size    = pl.cached->st_size;
            tf.mtime_sec  = pl.cached->mtime_sec;
            tf.mtime_nsec = pl.cached->mtime_nsec;
            dir_set.insert(dirname_of(tf.path));
            out_files.push_back(std::move(tf));
        }

        out_dirs.reserve(dir_set.size());
        for (const auto& d : dir_set) {
            DirStatInfo dsi = get_dir_stat(d);
            out_dirs.push_back({d, dsi.exists, dsi.mtime_sec, dsi.mtime_nsec});
        }
        std::sort(out_dirs.begin(), out_dirs.end(), [](const VfsTrackedDir& a, const VfsTrackedDir& b) {
            return a.path < b.path;
        });
        return true;
    }
};
