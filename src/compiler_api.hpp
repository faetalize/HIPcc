#pragma once
#include "common.hpp"
#include <vector>
#include <string>
#include <functional>
#include <memory>
#include <fcntl.h>
#include <unistd.h>
#include <sys/uio.h>

// Modular compilation unit API so each GPU architecture builds independently in ~15s!

struct OutputSink {
    std::vector<std::string> paths;     // full output paths
    std::vector<std::string> rel_names; // basenames for openat() and GNU ar member names
    int dir_fd = -1;                    // >= 0 when writing into --outdir via openat()
    std::string archive_path;           // non-empty when --emit-archive <file.a> is used
};

// Fast Zero-Copy GNU `ar` archive writer via writev() (1 sequential pass, ZERO 100MB buffer copy!)
inline bool write_gnu_ar_archive(
    const std::string& path,
    const std::vector<std::string>& names,
    const std::vector<const uint8_t*>& ptrs,
    const std::vector<size_t>& sizes,
    bool append = false)
{
    int flags = O_WRONLY | O_CREAT | (append ? O_APPEND : O_TRUNC);
    int fd = ::open(path.c_str(), flags, 0644);
    if (fd < 0) {
        fprintf(stderr, "hip-cc: failed to open archive %s\n", path.c_str());
        return false;
    }
    const size_t n = names.size();
    std::string ext_names;
    std::vector<size_t> ext_off(n, (size_t)-1);
    for (size_t i = 0; i < n; i++) {
        if (names[i].size() > 15) {
            ext_off[i] = ext_names.size();
            ext_names.append(names[i]);
            ext_names.append("/\n", 2);
        }
    }
    if (!ext_names.empty() && (ext_names.size() & 1)) ext_names.push_back('\n');

    // Pre-format all tiny 60-byte headers in one compact buffer (~110 KB for 1,891 files)
    std::vector<char> hdrs;
    hdrs.reserve((n + 2) * 60 + 8);
    auto push_hdr = [&](const char* nm, size_t sz) -> size_t {
        size_t off = hdrs.size();
        char hdr[96];
        snprintf(hdr, sizeof(hdr), "%-16.16s%-12d%-6d%-6d%-8o%-10llu`\n",
                 nm, 0, 0, 0, 0100644, (unsigned long long)sz);
        hdrs.insert(hdrs.end(), hdr, hdr + 60);
        return off;
    };

    size_t magic_off = 0;
    if (!append) {
        const char* mag = "!<arch>\n";
        hdrs.insert(hdrs.end(), mag, mag + 8);
    }
    size_t ext_hdr_off = (size_t)-1;
    if (!ext_names.empty()) ext_hdr_off = push_hdr("//", ext_names.size());
    std::vector<size_t> mem_hdr_off(n);
    for (size_t i = 0; i < n; i++) {
        char mname[32];
        if (ext_off[i] != (size_t)-1) snprintf(mname, sizeof(mname), "/%zu", ext_off[i]);
        else snprintf(mname, sizeof(mname), "%s/", names[i].c_str());
        mem_hdr_off[i] = push_hdr(mname, sizes[i]);
    }

    static const char nl_pad[1] = {'\n'};
    std::vector<struct iovec> iovs;
    iovs.reserve(n * 3 + 4);
    auto add_iov = [&](const void* p, size_t len) {
        if (len > 0) iovs.push_back(iovec{const_cast<void*>(p), len});
    };
    if (!append) add_iov(hdrs.data() + magic_off, 8);
    if (ext_hdr_off != (size_t)-1) {
        add_iov(hdrs.data() + ext_hdr_off, 60);
        add_iov(ext_names.data(), ext_names.size());
    }
    for (size_t i = 0; i < n; i++) {
        add_iov(hdrs.data() + mem_hdr_off[i], 60);
        add_iov(ptrs[i], sizes[i]);
        if (sizes[i] & 1) add_iov(nl_pad, 1);
    }

    size_t idx = 0;
    while (idx < iovs.size()) {
        int cnt = (int)((iovs.size() - idx > 512) ? 512 : (iovs.size() - idx));
        ssize_t w = ::writev(fd, iovs.data() + idx, cnt);
        if (w <= 0) { ::close(fd); return false; }
        size_t rem = (size_t)w;
        while (rem > 0 && idx < iovs.size()) {
            if (rem >= iovs[idx].iov_len) {
                rem -= iovs[idx].iov_len;
                idx++;
            } else {
                iovs[idx].iov_base = (uint8_t*)iovs[idx].iov_base + rem;
                iovs[idx].iov_len -= rem;
                rem = 0;
            }
        }
    }
    ::close(fd);
    return true;
}

struct CompiledObjResult {
    std::string error;               // set when a file could not be compiled; no objects are written
    uint32_t    error_tu = 0;        // index of that file in the batch
    uint32_t    error_off = UINT32_MAX; // where in the preprocessed text of the batch, if known
    // Set by the caller if it can compile a file again on its own. Then a few files that need larger tables don't cost the
    // others a second pass: they are listed in set_aside, and their objects are empty.
    bool        may_set_aside = false;
    std::vector<uint32_t> set_aside;
    std::vector<uint8_t> elf_buf;
    uint8_t* pinned_buf = nullptr;   // optional caller-owned hipHostMalloc buffer!
    size_t   pinned_cap = 0;
    uint32_t total_bytes = 0;
    std::vector<uint32_t> tu_off;
    std::vector<uint32_t> tu_size;
    std::vector<uint32_t> tu_text_size;
    // Optional callbacks: start_bg_pin invoked AFTER BackendPool hipMallocs (zero driver-lock contention!),
    // ensure_pinned_ready invoked right before D2H to join & populate pinned_buf/pinned_cap!
    std::function<void()> start_bg_pin;
    std::function<void(uint8_t*& pinned_buf, size_t& pinned_cap)> ensure_pinned_ready;
    // Optional wave-overlapped async finalizer (runs hybrid in-process + Mini-GAS + ELF64 merge + disk/archive write!)
    std::function<bool(const OutputSink&, bool /*append_archive*/)> async_finalize_and_write;
};

void gpu_release_backend_pool();
void gpu_frontend_release_cache();
void gpu_frontend_invalidate_pp_cache();
void gpu_frontend_use_headers(int which); // whose files the next calls are about: 0 to 7. What is known about each of them stays
void gpu_frontend_release_headers(); // of the current ones

// frontend.hip. The first part, following #include and #if, can run while the second is at work on another batch: see gpu_frontend_use_slot().
void gpu_start_frontend(const GpuVfs& vfs, TuDesc* d_tus, uint32_t num_tus, int slot);
void gpu_run_frontend(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    CompileProfile& prof,
    bool pass1_done = false); // by gpu_start_frontend()

// backend.hip (Decoupled Multi-Kernel GPU IR Pipeline: Parse->3AC IR, GPU Opt+RegAlloc, Parallel x86 Lowering, Parallel ELF)

// The back end has two halves. This one is done when it returns; `prof`, `out` and everything else have to stay until the second has run.
// Halves can run at the same time if they are of two batches with a different `slot`, 0 or 1.
// `compile_flags`: of each file. Those in CF_SHARED have to be the same for all.
struct BackendRun;
std::shared_ptr<BackendRun> gpu_start_backend(const TokenStreamSoA& ts, TuDesc* d_tus, uint32_t num_tus, CompileProfile& prof, CompiledObjResult& out,
                                              const std::vector<uint32_t>& compile_flags, int slot);
// The functions and the object files. For one batch at a time. own_thread: on a thread that stays, for callers that come from several
void gpu_finish_backend(BackendRun& run, bool own_thread);
