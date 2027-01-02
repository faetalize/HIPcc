#include "compiler_api.hpp"
#include "gpu_x86_enc.hpp"
#include "gpu_types.hpp"
#include "gpu_decl_pass.hpp"
#include "gpu_decl_any_order.hpp"
#include "gpu_func_codegen.hpp"
#include "gpu_ir.hpp"
#include "backend_optimize.hpp"
#include "gpu_elf.hpp"
#include "host_asm_emit.hpp"
#include "host_elf_merge.hpp"
#include "gpu_cub.hpp"
#include <array>
#include <chrono>
#include <tuple>
#include <memory>
#include <atomic>
#include <mutex>
#include <shared_mutex>
#include <condition_variable>
#include <map>
#include <thread>

// One warp per function
__global__ void k_opt_regalloc(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const TuEnv* __restrict__ d_envs,
    const char* __restrict__ d_src,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,
    IrOp* __restrict__ d_ir_arena,
    IrFuncMeta* __restrict__ d_meta,
    uint32_t opt_limit,
    OptTraceRec* __restrict__ d_opt_tr = nullptr)
{
    __shared__ OptWarpSmem s_warps[4];
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane    = threadIdx.x & 31u;
    OptWarpSmem& ws  = s_warps[warp_id];
    while (true) {
        uint32_t slot = 0u;
        if (lane == 0u) slot = atomicAdd(d_next_job, 1u);
        slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
        if (slot >= num_jobs) break;
        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
        opt_regalloc_warp(jid, lane, ws, d_jobs, d_envs, d_src, d_ir_arena, d_meta, opt_limit, d_opt_tr);
    }
}

__global__ void k_lower_x86(
    FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    uint32_t* __restrict__ d_ir_to_byte,
    uint8_t* __restrict__ d_code_arena,
    uint32_t* __restrict__ d_code_bump,
    uint32_t code_arena_cap,
    RelocRec* __restrict__ d_reloc_arena,
    uint32_t* __restrict__ d_reloc_bump,
    uint32_t reloc_arena_cap)
{
    uint32_t lane = threadIdx.x & 31u;
    while (true) {
        uint32_t slot = 0u;
        if (lane == 0u) slot = atomicAdd(d_next_job, 1u);
        slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
        if (slot >= num_jobs) break;
        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
        lower_x86_warp(jid, lane, d_jobs, d_ir_arena, d_meta, d_ir_to_byte,
                       d_code_arena, d_code_bump, code_arena_cap,
                       d_reloc_arena, d_reloc_bump, reloc_arena_cap);
    }
}

// Fused Raw-Job Compaction + Per-TU Exact-Range `d_sym_map` Init + BFS Root Seeding!
// Eliminates 114MB full-cap hipMemset(d_sym_map), wasted d_sort_keys/vals writes,
// and separate k_reach_seed pass (saving 158MB re-read of d_flat_raw on Linux!).
__global__ void k_compact_and_seed_d(
    const FuncJob* __restrict__ d_raw_jobs,
    const uint32_t* __restrict__ d_tu_counts,
    const uint32_t* __restrict__ d_tu_offsets,
    uint32_t num_tus,
    TuDesc* __restrict__ d_tus,
    const TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_flat_jobs,
    uint32_t* __restrict__ d_sym_to_job,
    uint32_t* __restrict__ d_job_alive,
    uint32_t* __restrict__ d_bfs_queue,
    uint32_t* __restrict__ d_q_tail)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid  = threadIdx.x;
    uint32_t lane = tid & 31u;

    const TuEnv& env = d_envs[tu];
    uint32_t cnt = d_tu_counts[tu];
    uint32_t dst_base = d_tu_offsets[tu];
    if (tid == 0u) d_tus[tu].func_start = dst_base;

    // 1. Clear ONLY [0 .. env.num_syms) in this TU's sym_to_job slice (vectorized uint4!)
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    uint32_t* my_s2j = d_sym_to_job + env.sym_base;
    uint32_t n4 = nsyms >> 2;
    uint4* s2j4 = (uint4*)my_s2j;
    uint4 ff4 = make_uint4(UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX);
    for (uint32_t i = tid; i < n4; i += 256u) s2j4[i] = ff4;
    for (uint32_t i = (n4 << 2) + tid; i < nsyms; i += 256u) my_s2j[i] = UINT32_MAX;
    __syncthreads();

    // 2. Coalesced uint32 raw FuncJob compaction (100% coalesced 128B transactions!)
    const FuncJob* src = d_raw_jobs + env.job_base;
    uint32_t total_u32 = cnt * (uint32_t)(sizeof(FuncJob) / sizeof(uint32_t));
    const uint32_t* src_u32 = (const uint32_t*)src;
    uint32_t* dst_u32 = (uint32_t*)(d_flat_jobs + dst_base);
    for (uint32_t w = tid; w < total_u32; w += 256u) dst_u32[w] = src_u32[w];

    // 3. Populate sym_to_job + warp-aggregated BFS root push!
    for (uint32_t base = 0u; base < cnt; base += 256u) {
        uint32_t i = base + tid;
        bool alive = false;
        uint32_t gidx = dst_base + i;
        if (i < cnt) {
            uint32_t sym_id = __ldg(&src[i].sym_id);
            uint32_t fflags = __ldg(&src[i].func_flags);
            if (sym_id < nsyms) my_s2j[sym_id] = gidx;
            alive = ((fflags & 1u) == 0u);
            if (!alive && sym_id < nsyms) {
                alive = (__ldg(&env.syms[sym_id].is_referenced) != 0);
            }
            d_job_alive[gidx] = alive ? 1u : 0u;
        }
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, alive);
        if (mask != 0u) {
            uint32_t wbase = 0u;
            if (lane == 0u) wbase = atomicAdd(d_q_tail, (uint32_t)__popc(mask));
            wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
            if (alive) {
                uint32_t off = (uint32_t)__popc(mask & ((1u << lane) - 1u));
                d_bfs_queue[wbase + off] = gidx;
            }
        }
    }
}

__global__ void k_extract_tu_toks(
    const TuDesc* __restrict__ d_tus, uint32_t num_tus,
    uint32_t* __restrict__ d_keys, uint32_t* __restrict__ d_vals)
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;
    d_keys[tu] = d_tus[tu].tok_count;
    d_vals[tu] = tu;
}

// Alignment-safe vectorized 128-bit block zeroing for [byte_off, byte_end)
static __device__ __forceinline__ void block_zero_bytes(
    void* ptr, size_t byte_off, size_t byte_end, uint32_t tid, uint32_t bsz)
{
    if (byte_off >= byte_end) return;
    uint8_t* base = (uint8_t*)ptr;
    uintptr_t p0 = (uintptr_t)(base + byte_off);
    uintptr_t p1 = (uintptr_t)(base + byte_end);
    uintptr_t a0 = (p0 + 15u) & ~uintptr_t(15u);
    uintptr_t a1 = p1 & ~uintptr_t(15u);
    if (a0 < a1) {
        for (uintptr_t p = p0 + tid; p < a0; p += bsz) *(uint8_t*)p = 0u;
        uint4* v4 = (uint4*)a0;
        size_t n4 = (a1 - a0) >> 4;
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (size_t i = tid; i < n4; i += bsz) v4[i] = z4;
        for (uintptr_t p = a1 + tid; p < p1; p += bsz) *(uint8_t*)p = 0u;
    } else {
        for (uintptr_t p = p0 + tid; p < p1; p += bsz) *(uint8_t*)p = 0u;
    }
}

// Finds the declarations of the segments, see SharedText. A part is up to PRE_PART tokens of one segment, for one worker.
static constexpr uint32_t PRE_PART = 2048u;
struct PrePart { uint32_t seg, k, n; };
__global__ void k_count_parts(const TuDesc* __restrict__ d_segs, uint32_t n_segs, uint32_t* __restrict__ d_n) {
    for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s <= n_segs; s += gridDim.x * blockDim.x) d_n[s] = s < n_segs ? std::max(1u, d_segs[s].tok_count / PRE_PART) : 0u;
}
__global__ void k_list_parts(const uint32_t* __restrict__ d_first, uint32_t n_segs, PrePart* __restrict__ d_parts) {
    for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < n_segs; s += gridDim.x * blockDim.x) {
        const uint32_t a = d_first[s], n = d_first[s + 1u] - a;
        for (uint32_t k = 0u; k < n; k++) d_parts[a + k] = {s, k, n};
    }
}
// A declaration has two tokens at least, so half of the number of a part's first token is a place for its list.
__host__ __device__ __forceinline__ uint32_t pre_part_room(uint32_t first_token, uint32_t part) { return first_token / 2u + part * 4u; }
// d_cuts: where each part begins, UINT32_MAX if no declaration begins in its share of the tokens. A table can have 260,000 tokens:
// a part that looked behind its share would go over the shares of all the others.
__global__ __launch_bounds__(32, 10) void k_pre_cuts(TokenStreamSoA ts, const PrePart* __restrict__ d_parts, uint32_t n_parts, uint32_t* __restrict__ d_next, uint32_t* __restrict__ d_cuts) {
    __shared__ uint32_t s_part;
    const uint32_t lane = threadIdx.x;
    while (true) {
        if (lane == 0) s_part = atomicAdd(d_next, 1u);
        __syncwarp();
        const uint32_t p = s_part;
        if (p >= n_parts) return;
        const PrePart part = d_parts[p];
        const uint32_t start = ts.shared.d_desc[part.seg].tok_start, count = ts.shared.d_desc[part.seg].tok_count, step = count / part.n, from = start + part.k * step;
        const uint32_t cut = part.k == 0u ? start : find_safe_tu_cut_warp(ts, from, part.k + 1u == part.n ? start + count : from + step, lane);
        if (lane == 0) d_cuts[p] = cut;
        __syncwarp();
    }
}
__global__ __launch_bounds__(32, 10) void k_decl_prescan(TokenStreamSoA ts, const PrePart* __restrict__ d_parts, const uint32_t* __restrict__ d_cuts, uint32_t n_parts, uint32_t* __restrict__ d_next, PreDeclItem* __restrict__ d_items, uint32_t* __restrict__ d_place, uint32_t* __restrict__ d_cnts) {
    __shared__ uint32_t s_part;
    const uint32_t lane = threadIdx.x;
    while (true) {
        if (lane == 0) s_part = atomicAdd(d_next, 1u);
        __syncwarp();
        const uint32_t p = s_part;
        if (p >= n_parts) return;
        const PrePart part = d_parts[p];
        const uint32_t from = d_cuts[p], start = ts.shared.d_desc[part.seg].tok_start;
        if (from == UINT32_MAX) {
            if (lane == 0) { d_place[p] = pre_part_room(start, p); d_cnts[p] = 0u; }
            continue;
        }
        uint32_t next = p + 1u; // the part that begins where this one ends
        while (next < p + part.n - part.k && d_cuts[next] == UINT32_MAX) next++;
        const uint32_t to = next < p + part.n - part.k ? d_cuts[next] : start + ts.shared.d_desc[part.seg].tok_count;
        uint32_t cnt = 0u;
        const uint32_t place = pre_part_room(from, p);
        if (from < to) run_giant_tu_prescan_warp(ts, from, to, d_items + place, (to - from) / 2u + 4u, cnt, lane);
        if (lane == 0) { d_place[p] = place; d_cnts[p] = cnt; }
        __syncwarp();
    }
}
// Moves the lists together. d_first: the number of the first declaration of each part
__global__ void k_pack_items(const PreDeclItem* __restrict__ d_items, const uint32_t* __restrict__ d_place, const uint32_t* __restrict__ d_cnts, const uint32_t* __restrict__ d_first, uint32_t n_parts, PreDeclItem* __restrict__ d_out) {
    for (uint32_t p = blockIdx.x; p < n_parts; p += gridDim.x)
        for (uint32_t i = threadIdx.x; i < d_cnts[p]; i += blockDim.x) d_out[d_first[p] + i] = d_items[d_place[p] + i];
}
// The lengths of the asm texts outside of functions, see measure_top_asm(). A worker shares the work of those with many strings.
__global__ void k_top_asm_measure(TokenStreamSoA ts, PreDeclItem* __restrict__ d_items, uint32_t n_items) {
    const uint32_t lane = threadIdx.x & 31u;
    for (uint32_t first = (blockIdx.x * blockDim.x + threadIdx.x) & ~31u; first < n_items; first += gridDim.x * blockDim.x) {
        const PreDeclItem* it = first + lane < n_items ? &d_items[first + lane] : nullptr;
        const bool is_asm = it && it->meta >> 24 == PRE_TOP_ASM, large = is_asm && it->aux1 - it->aux0 > 64u;
        if (is_asm && !large) measure_top_asm(ts, d_items[first + lane], 0u, 1u);
        for (uint32_t left = __ballot_sync(0xFFFFFFFFu, large); left; left &= left - 1u) measure_top_asm(ts, d_items[first + (uint32_t)__ffs(left) - 1u], lane, 32u);
    }
}
// How many declarations each entry of SharedText::d_segs has, and each file
__global__ void k_count_uses(SharedText st, const uint32_t* __restrict__ d_seg_parts, const uint32_t* __restrict__ d_first, uint32_t* __restrict__ d_n) {
    for (uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; k <= st.n_uses; k += gridDim.x * blockDim.x) {
        const uint32_t s = k < st.n_uses ? st.d_segs[k] : 0u;
        d_n[k] = k < st.n_uses ? d_first[d_seg_parts[s + 1u]] - d_first[d_seg_parts[s]] : 0u;
    }
}
__global__ void k_count_windows(SharedText st, const uint32_t* __restrict__ d_use_first, uint32_t num_tus, uint32_t* __restrict__ d_n) {
    for (uint32_t t = blockIdx.x * blockDim.x + threadIdx.x; t <= num_tus; t += gridDim.x * blockDim.x)
        d_n[t] = t < num_tus ? (d_use_first[st.d_tu_segs[t + 1u]] - d_use_first[st.d_tu_segs[t]] + PRE_WINDOW - 1u) / PRE_WINDOW : 0u;
}
__global__ void k_list_windows(SharedText st, const uint32_t* __restrict__ d_use_first, const uint32_t* __restrict__ d_file_windows, uint32_t num_tus, uint32_t* __restrict__ d_base, uint32_t* __restrict__ d_cnts, uint32_t* __restrict__ d_file_of) {
    for (uint32_t t = blockIdx.x; t < num_tus; t += gridDim.x) {
        const uint32_t first = d_use_first[st.d_tu_segs[t]], n = d_use_first[st.d_tu_segs[t + 1u]] - first, w0 = d_file_windows[t], w1 = d_file_windows[t + 1u];
        for (uint32_t w = w0 + threadIdx.x; w < w1; w += blockDim.x) {
            const uint32_t at = (w - w0) * PRE_WINDOW;
            d_base[w] = first + at; d_cnts[w] = std::min(+PRE_WINDOW, n - at); d_file_of[w] = t;
        }
    }
}
// Writes the declarations of all files, each with its number in the file, and counts the kinds that need room elsewhere:
// d_kinds[0] functions, [1] structs, [2] variables. d_room: how much room the asm texts outside of functions need, of each file, then the most.
__global__ __launch_bounds__(PRE_WINDOW) void k_file_items(SharedText st, const uint32_t* __restrict__ d_seg_parts, const uint32_t* __restrict__ d_first, const PreDeclItem* __restrict__ d_packed, const uint32_t* __restrict__ d_use_first,
                                                           const uint32_t* __restrict__ d_base, const uint32_t* __restrict__ d_cnts, const uint32_t* __restrict__ d_file_of, uint32_t n_windows, uint32_t num_tus, PreDeclItem* __restrict__ d_items, uint32_t* __restrict__ d_kinds, uint32_t* __restrict__ d_room) {
    __shared__ uint32_t s_use, s_kinds[3], s_room;
    const uint32_t lane = threadIdx.x;
    for (uint32_t w = blockIdx.x; w < n_windows; w += gridDim.x) {
        const uint32_t base = d_base[w], n = d_cnts[w], file = d_file_of[w], uses = st.d_tu_segs[file], end = st.d_tu_segs[file + 1u];
        if (lane == 0) { // the last use that begins at or before the first declaration
            uint32_t lo = uses, hi = end;
            while (hi - lo > 1u) { const uint32_t mid = (lo + hi) / 2u; if (d_use_first[mid] <= base) lo = mid; else hi = mid; }
            s_use = lo;
            s_kinds[0] = s_kinds[1] = s_kinds[2] = s_room = 0u;
        }
        __syncthreads();
        if (lane < n) {
            const uint32_t at = base + lane;
            uint32_t lo = s_use, hi = lo + 1u;
            for (uint32_t step = 1u; hi < end && d_use_first[hi] <= at; step *= 2u) { lo = hi; hi = std::min(hi + step, end); }
            while (hi - lo > 1u) { const uint32_t mid = (lo + hi) / 2u; if (d_use_first[mid] <= at) lo = mid; else hi = mid; }
            PreDeclItem it = d_packed[d_first[d_seg_parts[st.d_segs[lo]]] + at - d_use_first[lo]];
            it.order = at - d_use_first[uses];
            d_items[at] = it;
            const uint32_t kind = it.meta >> 24;
            if (kind == PRE_FUNC || kind == PRE_EXTERN_TYPEOF || kind == PRE_ADDRESSABLE) atomicAdd(&s_kinds[0], 1u);
            else if (kind == PRE_STRUCT) atomicAdd(&s_kinds[1], 1u);
            else if (kind == PRE_VAR) atomicAdd(&s_kinds[2], 1u);
            else if (kind == PRE_TOP_ASM) atomicAdd(&s_room, it.extra + 2u);
        }
        __syncthreads();
        if (lane < 3u && s_kinds[lane]) atomicAdd(&d_kinds[lane], s_kinds[lane]);
        if (lane == 0u && s_room) atomicMax(&d_room[num_tus], atomicAdd(&d_room[file], s_room) + s_room);
        __syncthreads();
    }
}

// The declarations of all files of a batch. A window is up to PRE_WINDOW of one file.
struct FileItems {
    uint32_t n_items, n_windows, kinds[3], asm_room; // kinds: see k_file_items(). asm_room: the most room that the asm texts outside of functions need in a file
    PreDeclItem* items;
    uint32_t *base, *cnts, *file_of; // of each window: its first declaration, how many, the file
    uint32_t* file_windows;          // [files + 1]: the first window of each file
};

// What a file declares, to choose the sizes of its tables
struct FileCounts { uint32_t of_kind[16], struct_tokens, enum_tokens, asm_room; };
__global__ void k_count_declared(FileItems f, const uint32_t* __restrict__ d_asm_room, FileCounts* __restrict__ d_counts) {
    const uint32_t w = blockIdx.x;
    if (w >= f.n_windows) return;
    const PreDeclItem* items = f.items + f.base[w];
    FileCounts& c = d_counts[f.file_of[w]];
    if (threadIdx.x == 0u) c.asm_room = d_asm_room[f.file_of[w]];
    uint32_t n[16] = {}, in_structs = 0u, in_enums = 0u;
    for (uint32_t i = threadIdx.x; i < f.cnts[w]; i += blockDim.x) {
        const PreDeclItem& it = items[i];
        const uint32_t kind = it.meta >> 24;
        n[kind & 15u]++;
        if (kind == PRE_STRUCT) in_structs += it.aux0 - it.end_pos;
        else if (kind == PRE_ENUM) in_enums += it.end_pos - it.start_pos;
    }
    for (uint32_t k = 0; k < 16u; k++) if (n[k]) atomicAdd(&c.of_kind[k], n[k]);
    if (in_structs) atomicAdd(&c.struct_tokens, in_structs);
    if (in_enums) atomicAdd(&c.enum_tokens, in_enums);
}

// Writes these texts to the places that k_decl_pass has given them.
__global__ void k_top_asm_copy(TokenStreamSoA ts, FileItems f, const TuEnv* __restrict__ d_envs) {
    const uint32_t w = blockIdx.x;
    if (w >= f.n_windows) return;
    char* text = d_envs[f.file_of[w]].asm_text;
    const PreDeclItem* items = f.items + f.base[w];
    for (uint32_t i = threadIdx.x; i < f.cnts[w]; i += blockDim.x) {
        const PreDeclItem& it = items[i];
        if (it.meta >> 24 != PRE_TOP_ASM || !(it.meta & TOP_ASM_COPY)) continue;
        uint32_t p = it.extra;
        for (uint32_t t = it.aux0; t < it.aux1; t++) p += decode_asm_str(ts, t, text + p);
        text[p] = '\n';
    }
}

// Persistent LPT work-stealing 32-Thread Warp-Cooperative Phase 3A Decl Pass!
// Uses ~9 KB SMEM (256 sym + 128 tag + ConstEval stacks + 32-func batch) -> 7 blocks/SM
__global__ __launch_bounds__(32, 7) void k_decl_pass(
    TokenStreamSoA ts,
    TuDesc* __restrict__ d_tus,
    const uint32_t* __restrict__ d_tu_order,
    uint32_t num_tus,
    uint32_t* __restrict__ d_next_tu,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_raw_jobs,
    uint32_t* __restrict__ d_tu_func_counts,
    DeclScratch* __restrict__ d_decl_scratches,
    DeferredFuncDecl* __restrict__ d_deferred,
    uint32_t* __restrict__ d_deferred_cnt,
    uint32_t max_deferred,
    DeferredStructDef* __restrict__ d_def_structs,
    uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    uint32_t* __restrict__ d_trace = nullptr,
    DeferredGlobalInit* __restrict__ d_def_inits = nullptr,
    uint32_t* __restrict__ d_def_init_cnt = nullptr,
    uint32_t max_def_inits = 0,
    FileItems files = {})
{
    __shared__ DeclHotCache s_hot;
    __shared__ WarpDeclSmem s_ws;
    __shared__ uint32_t     s_slot;
    uint32_t wid  = blockIdx.x;
    uint32_t lane = threadIdx.x;
    DeclScratch* my_dscr = &d_decl_scratches[wid];
    while (true) {
        if (lane == 0) s_slot = atomicAdd(d_next_tu, 1u);
        __syncwarp();
        uint32_t slot = s_slot;
        if (slot >= num_tus) break;
        uint32_t tu = d_tu_order ? d_tu_order[slot] : slot;
        uint64_t t0 = (lane == 0 && d_trace) ? clock64() : 0ULL;
        // 32-lane parallel SMEM hot-cache clear (~12 cycles!)
        for (uint32_t i = lane; i < DHC_SYM_CAP; i += 32u) s_hot.sym_meta[i] = 0u;
        for (uint32_t i = lane; i < DHC_TAG_CAP; i += 32u) s_hot.tag_len[i]  = 0u;
        __syncwarp();
        uint32_t init_jobs = 0;
        uint32_t cnt = 0;
        if (lane == 0) {
            d_envs[tu].hot_cache = &s_hot;
            init_jobs = d_tu_func_counts[tu];
            cnt = init_jobs;
        }
        uint32_t stats3a[3] = {0u, 0u, 0u};
        run_tu_decl_pass_dev_warp(
            ts, d_tus[tu], d_envs[tu], d_raw_jobs + d_envs[tu].job_base,
            d_envs[tu].max_jobs, cnt, my_dscr, init_jobs, s_ws,
            d_deferred, d_deferred_cnt, max_deferred,
            d_def_structs, d_def_struct_cnt, max_def_structs,
            d_def_inits, d_def_init_cnt, max_def_inits,
            d_trace ? stats3a : nullptr, files.items, files.base, files.cnts, files.file_windows[tu], files.file_windows[tu + 1u]);
        if (lane == 0) {
            d_envs[tu].hot_cache = nullptr;
            d_tu_func_counts[tu] = cnt;
            d_tus[tu].func_count = cnt;
            if (d_trace) {
                uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
                if (kclk > atomicMax(d_trace + 0, kclk)) {
                    d_trace[1] = tu;
                    d_trace[2] = d_tus[tu].tok_count;
                    d_trace[3] = stats3a[0];
                    d_trace[4] = stats3a[1];
                    d_trace[5] = stats3a[2];
                }
            }
        }
        __syncwarp();
    }
}

// Phase 3B-Struct Part 1A (TIER-1 FAST PATH): Ultra-Lean 32-Thread SMEM Parser (no stack)
// Captures ~78% of all structs (<=12 simple fields) in ~1.3ms/wave with ZERO warp divergence!
__global__ __launch_bounds__(32, 8) void k_decl_deferred_structs_fast(
    TokenStreamSoA ts,
    DeferredStructDef* __restrict__ d_def_structs,
    const uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    TuEnv* __restrict__ d_envs,
    uint32_t* __restrict__ d_slow_structs,
    uint32_t* __restrict__ d_slow_cnt)
{
    __shared__ FieldRec s_fbuf[32 * 12]; // 12,288 B SMEM -> 8 blocks/SM = 98 KB SMEM (256 threads/SM, STACK=0)!
    uint32_t n = *d_def_struct_cnt;
    if (n > max_def_structs) n = max_def_structs;
    if (n == 0u) return;
    uint32_t n_chunks = (n + 31u) >> 5;
    uint32_t lane = threadIdx.x;
    FieldRec* my_fbuf = s_fbuf + lane * 12u;
    for (uint32_t c = blockIdx.x; c < n_chunks; c += gridDim.x) {
        uint32_t idx = (c << 5) + lane;
        bool need_slow = false;
        if (idx < n) {
            DeferredStructDef& def = d_def_structs[idx];
            if (!def.done && !def.parsed) {
                if (!run_deferred_struct_parse_fast_dev(ts, def, d_envs[def.tu_id], my_fbuf, 12u)) {
                    need_slow = true;
                }
            }
        }
        uint32_t smask = __ballot_sync(0xFFFFFFFFu, need_slow);
        if (smask != 0u) {
            uint32_t base = 0u;
            if (lane == 0u) base = atomicAdd(d_slow_cnt, (uint32_t)__popc(smask));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (need_slow) {
                uint32_t off = (uint32_t)__popc(smask & ((1u << lane) - 1u));
                if (base + off < max_def_structs) d_slow_structs[base + off] = idx;
            }
        }
    }
}

// Reads the members of a struct. One of more than StructScratch::MAX_TOKENS goes into the list d_large, d_num_large
__device__ __forceinline__ void read_struct(const TokenStreamSoA& ts, uint32_t i, DeferredStructDef* d_structs, uint32_t* d_num_structs, uint32_t max_structs,
                                            TuEnv* d_envs, StructScratch& scratch, uint32_t* d_large, uint32_t* d_num_large) {
    DeferredStructDef& def = d_structs[i];
    if (def.done || def.parsed) return;
    if (def.rbrace - def.lbrace > StructScratch::MAX_TOKENS) { d_large[atomicAdd(d_num_large, 1u)] = i; return; }
    DeclScratchHdr h = scratch.start(d_structs, d_num_structs, max_structs, def.tu_id);
    run_deferred_struct_parse_dev(ts, def, d_envs[def.tu_id], &h);
}
// What k_decl_deferred_structs_fast() has left. A core that reads 4 structs takes less than twice as long as with one, because most of
// the time it waits for memory.
__global__ __launch_bounds__(StructScratch::LANES) void k_decl_deferred_structs_slow(
    TokenStreamSoA ts, DeferredStructDef* __restrict__ d_def_structs, const uint32_t* __restrict__ d_slow_structs, uint32_t n_slow, uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs, uint32_t* __restrict__ d_next_struct, TuEnv* __restrict__ d_envs, StructScratch* __restrict__ d_scratch, uint32_t* __restrict__ d_large, uint32_t* __restrict__ d_num_large)
{
    StructScratch& scratch = d_scratch[blockIdx.x * blockDim.x + threadIdx.x];
    for (uint32_t k; (k = atomicAdd(d_next_struct, 1u)) < n_slow; ) read_struct(ts, d_slow_structs[k], d_def_structs, d_def_struct_cnt, max_def_structs, d_envs, scratch, d_large, d_num_large);
}
// The structs of these two that are too large for StructScratch
__global__ void k_read_large_structs(
    TokenStreamSoA ts, DeferredStructDef* __restrict__ d_def_structs, const uint32_t* __restrict__ d_large, uint32_t n, uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs, TuEnv* __restrict__ d_envs, DeclScratch* __restrict__ d_scratch)
{
    DeclScratch& scratch = d_scratch[blockIdx.x];
    for (uint32_t k = blockIdx.x; k < n; k += gridDim.x) {
        DeferredStructDef& def = d_def_structs[d_large[k]];
        scratch.init(nullptr, d_def_structs, d_def_struct_cnt, max_def_structs, def.tu_id);
        run_deferred_struct_parse_dev(ts, def, d_envs[def.tu_id], (DeclScratchHdr*)&scratch);
    }
}

// Phase 3B-Struct Part 2 (Pass 0): Parallel SysV AMD64 byte/bitfield layout + compact active-list emission!
__global__ void k_layout_deferred_structs(
    DeferredStructDef* __restrict__ d_def_structs,
    const uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    TuEnv* __restrict__ d_envs,
    uint32_t pass_tag,
    uint32_t force_complete,
    uint32_t* __restrict__ d_pend_out,
    uint32_t* __restrict__ d_pend_cnt)
{
    uint32_t n = *d_def_struct_cnt;
    if (n > max_def_structs) n = max_def_structs;
    uint32_t lane = threadIdx.x & 31u;
    for (uint32_t base = (blockIdx.x * blockDim.x) + (threadIdx.x & ~31u); base < n; base += gridDim.x * blockDim.x) {
        uint32_t i = base + lane;
        bool still_pend = false;
        if (i < n) {
            DeferredStructDef& def = d_def_structs[i];
            if (!def.done) {
                run_deferred_struct_layout_dev(def, d_envs[def.tu_id], force_complete != 0u, d_def_structs, (uint8_t)pass_tag);
                if (!def.done) still_pend = true;
                if (def.parsed == STRUCT_WAITS) atomicAdd(d_pend_cnt + 1, 1u);
            }
        }
        {
            uint32_t pm = __ballot_sync(0xFFFFFFFFu, still_pend);
            if (pm != 0u) {
                uint32_t wbase = 0u;
                if (lane == 0u) wbase = atomicAdd(d_pend_cnt, (uint32_t)__popc(pm));
                wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
                if (still_pend) {
                    uint32_t off = (uint32_t)__popc(pm & ((1u << lane) - 1u));
                    if (wbase + off < max_def_structs) d_pend_out[wbase + off] = i;
                }
            }
        }
    }
}

// Phase 3B-Struct Part 2 (later passes): Active-list-only layout pass (reads ONLY still-incomplete structs!)
__global__ void k_layout_deferred_structs_list(
    DeferredStructDef* __restrict__ d_def_structs,
    const uint32_t* __restrict__ d_pend_in,
    uint32_t n_in,
    uint32_t max_def_structs,
    TuEnv* __restrict__ d_envs,
    uint32_t pass_tag,
    uint32_t force_complete,
    uint32_t* __restrict__ d_pend_out,
    uint32_t* __restrict__ d_pend_cnt)
{
    uint32_t lane = threadIdx.x & 31u;
    for (uint32_t base = (blockIdx.x * blockDim.x) + (threadIdx.x & ~31u); base < n_in; base += gridDim.x * blockDim.x) {
        uint32_t slot = base + lane;
        uint32_t idx = (slot < n_in) ? d_pend_in[slot] : 0u;
        bool still_pend = false;
        if (slot < n_in) {
            DeferredStructDef& def = d_def_structs[idx];
            if (!def.done) {
                run_deferred_struct_layout_dev(def, d_envs[def.tu_id], force_complete != 0u, d_def_structs, (uint8_t)pass_tag);
                if (!def.done) still_pend = true;
                if (def.parsed == STRUCT_WAITS) atomicAdd(d_pend_cnt + 1, 1u);
            }
        }
        {
            uint32_t pm = __ballot_sync(0xFFFFFFFFu, still_pend);
            if (pm != 0u) {
                uint32_t wbase = 0u;
                if (lane == 0u) wbase = atomicAdd(d_pend_cnt, (uint32_t)__popc(pm));
                wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
                if (still_pend) {
                    uint32_t off = (uint32_t)__popc(pm & ((1u << lane) - 1u));
                    if (wbase + off < max_def_structs) d_pend_out[wbase + off] = idx;
                }
            }
        }
    }
}

// Reads the members of the structs that waited for the size of another type, as far as it is known now; with `force`, of all.
__global__ __launch_bounds__(StructScratch::LANES) void k_read_waiting_structs(
    TokenStreamSoA ts, DeferredStructDef* __restrict__ d_defs, const uint32_t* __restrict__ d_pend, uint32_t n, uint32_t* __restrict__ d_def_cnt,
    uint32_t max_defs, TuEnv* __restrict__ d_envs, StructScratch* __restrict__ d_scratch, uint32_t force, uint32_t* __restrict__ d_large, uint32_t* __restrict__ d_num_large)
{
    const uint32_t worker = blockIdx.x * blockDim.x + threadIdx.x;
    for (uint32_t i = worker; i < n; i += gridDim.x * blockDim.x) {
        DeferredStructDef& def = d_defs[d_pend[i]];
        if (def.done || def.parsed != STRUCT_WAITS || !(force || struct_can_be_read(ts, def, d_envs[def.tu_id]))) continue;
        def.parsed = 0;
        read_struct(ts, d_pend[i], d_defs, d_def_cnt, max_defs, d_envs, d_scratch[worker], d_large, d_num_large);
    }
}

// Phase 3B-Func LAZY (Post-BFS!): Parses signatures ONLY for BFS-alive functions & prototypes actually referenced by live code!
// Cuts 4.87M raw deferred funcs down to ~200K (~20x fewer signatures parsed & TypeRec/ParamRec writes!)
__global__ __launch_bounds__(32, 10) void k_decl_deferred_funcs_lazy(
    TokenStreamSoA ts,
    DeferredFuncDecl* __restrict__ d_deferred,
    const uint32_t* __restrict__ d_live_def_idx,
    uint32_t n_live_def,
    uint32_t max_deferred,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_foff)
{
    __shared__ FuncParamRec s_pbuf[32 * 8]; // 6,144 B SMEM -> 10 blocks/SM = 320 threads/SM!
    uint32_t n_chunks = (n_live_def + 31u) >> 5;
    FuncParamRec* my_pbuf = s_pbuf + threadIdx.x * 8u;
    for (uint32_t c = blockIdx.x; c < n_chunks; c += gridDim.x) {
        uint32_t slot = (c << 5) + threadIdx.x;
        if (slot >= n_live_def) continue;
        uint32_t didx = d_live_def_idx[slot];
        if (didx >= max_deferred) continue;
        const DeferredFuncDecl& df = d_deferred[didx];
        if (df.skip) continue;
        FuncJob* tu_jobs = (df.job_slot != UINT32_MAX) ? (d_flat_raw + d_foff[df.tu_id]) : nullptr;
        run_deferred_func_decl_dev(ts, df, d_envs[df.tu_id], tu_jobs, my_pbuf, 8u, d_deferred);
    }
}

// Multi-Warp Expansion for Giant Phase 3B-Init Arrays & Structs (>4096 tokens):
// 1. Giant TY_STRUCT of braced array fields (e.g. FFmpeg `twinvqdec.c` `tab`, 195K tokens, 79 fields!) -> 1 warp per field on all cores
// 2. 2D int-expr arrays (e.g. Linux `crc32table_be[8][256]`) -> expand into R independent 1D row sub-jobs!
// 3. 1D positional braced arrays (e.g. FFmpeg `avcodec_options[]`) -> split into 8-16 warp-parallel slice sub-jobs!
__global__ void k_expand_big_inits(
    TokenStreamSoA ts,
    DeferredGlobalInit* __restrict__ d_inits,
    uint32_t orig_n,
    uint32_t* __restrict__ d_init_cnt,
    uint32_t max_def_inits,
    const TuEnv* __restrict__ d_envs)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= orig_n) return;
    DeferredGlobalInit di = d_inits[i];
    if (di.pad[0] != 0u || di.rbrace <= di.lbrace + 4096u || __ldg(ts.d_kind + di.lbrace) != TK_LBRACE) return;

    const TuEnv& env = d_envs[di.tu_id];
    if (di.decl_tid >= env.max_types) return;
    const TypeRec& vt = env.types[di.decl_tid];
    const uint8_t* kinds = ts.d_kind;
    if (!ts.d_match) return;

    // Case 0: Giant TY_STRUCT of braced fields (e.g. FFmpeg twinvqdec.c `tab`, 79 designated array fields = 195K tokens!)
    if (vt.kind == TY_STRUCT && vt.is_complete && vt.members_count >= 2u) {
        uint32_t p = di.lbrace + 1u;
        uint32_t fidx = 0u;
        uint32_t n_sub = 0u;
        uint64_t seen0 = 0ULL, seen1 = 0ULL;
        int32_t  last_fidx = -1;
        bool ok = true;
        while (p < di.rbrace) {
            uint8_t k = __ldg(kinds + p);
            if (k == TK_DOT) {
                if (p + 3u >= di.rbrace || __ldg(kinds + p + 1u) != TK_IDENT || __ldg(kinds + p + 2u) != TK_ASSIGN) {
                    ok = false; break;
                }
                uint64_t fh = __ldg(ts.d_val + p + 1u);
                uint32_t fl = __ldg(ts.d_len + p + 1u);
                uint32_t found = vt.members_count;
                for (uint32_t m = 0u; m < vt.members_count; m++) {
                    const FieldRec& cf = env.fields[vt.members_start + m];
                    if (!cf.is_anon && cf.name_hash == fh && cf.name_len == fl) { found = m; break; }
                }
                if (found >= vt.members_count) { ok = false; break; }
                fidx = found;
                p += 3u;
            }
            if (fidx >= vt.members_count) { ok = false; break; }
            const FieldRec& f = env.fields[vt.members_start + fidx];
            if (f.bit_width > 0 || f.is_anon || f.type_id >= env.max_types) { ok = false; break; }
            const TypeRec& ft = env.types[f.type_id];
            if (!ft.is_complete || ft.size == 0u) { ok = false; break; }
            if (__ldg(kinds + p) != TK_LBRACE) { ok = false; break; }
            uint32_t er = ts.d_match[p];
            if (er == UINT32_MAX || er >= di.rbrace) { ok = false; break; }
            // Guarantee zero duplicate writes to the same field!
            if (fidx < 64u) {
                uint64_t bit = 1ULL << fidx;
                if (seen0 & bit) { ok = false; break; }
                seen0 |= bit;
            } else if (fidx < 128u) {
                uint64_t bit = 1ULL << (fidx - 64u);
                if (seen1 & bit) { ok = false; break; }
                seen1 |= bit;
            } else {
                if ((int32_t)fidx <= last_fidx) { ok = false; break; }
            }
            last_fidx = (int32_t)fidx;
            n_sub++;
            fidx++;
            p = er + 1u;
            if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
        }
        if (ok && n_sub >= 2u) {
            uint32_t base = atomicAdd(d_init_cnt, n_sub);
            if (base + n_sub <= max_def_inits) {
                p = di.lbrace + 1u;
                fidx = 0u;
                uint32_t k = 0u;
                while (p < di.rbrace && k < n_sub) {
                    if (__ldg(kinds + p) == TK_DOT) {
                        uint64_t fh = __ldg(ts.d_val + p + 1u);
                        uint32_t fl = __ldg(ts.d_len + p + 1u);
                        for (uint32_t m = 0u; m < vt.members_count; m++) {
                            const FieldRec& cf = env.fields[vt.members_start + m];
                            if (!cf.is_anon && cf.name_hash == fh && cf.name_len == fl) { fidx = m; break; }
                        }
                        p += 3u;
                    }
                    const FieldRec& f = env.fields[vt.members_start + fidx];
                    const TypeRec& ft = env.types[f.type_id];
                    uint32_t er = ts.d_match[p];
                    d_inits[base + k++] = { di.tu_id, di.sid, f.type_id, di.doff + f.offset,
                                            ft.size, di.al, p, er, di.vsec, {0, 0, 0} };
                    fidx++;
                    p = er + 1u;
                    if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
                }
                d_inits[i].pad[0] = 255u; // mark original struct init expanded!
            }
        }
        return;
    }

    if (vt.kind != TY_ARRAY || !vt.is_complete || vt.base >= env.max_types) return;
    const TypeRec& et = env.types[vt.base];
    if (et.size == 0u) return;

    uint8_t fk1 = __ldg(kinds + di.lbrace + 1u);

    // Case 2b: Designated braced STRUCT array `[idx] = { ... }, [idx] = { ... }` (e.g. FFmpeg `av_pix_fmt_descriptors`, 18K tokens!)
    // Every element has its own explicit `[idx] =` designator -> every slice shares `di.doff` and runs across 8-16 warps in parallel!
    if (fk1 == TK_LBRACK && et.kind == TY_STRUCT) {
        uint32_t p = di.lbrace + 1u;
        uint32_t nelems = 0u;
        bool ok = true;
        while (p < di.rbrace) {
            if (__ldg(kinds + p) != TK_LBRACK) { ok = false; break; }
            uint32_t q = p + 1u;
            uint32_t qlim = (p + 64u < di.rbrace) ? (p + 64u) : di.rbrace;
            int brd = 1;
            while (q < qlim && brd > 0) {
                uint8_t qk = __ldg(kinds + q);
                if (qk == TK_LBRACK) brd++;
                else if (qk == TK_RBRACK) brd--;
                else if (qk == TK_ELLIPSIS) { ok = false; break; }
                if (brd > 0) q++;
            }
            if (!ok || brd != 0 || q + 2u >= di.rbrace || __ldg(kinds + q + 1u) != TK_ASSIGN ||
                __ldg(kinds + q + 2u) != TK_LBRACE) { ok = false; break; }
            uint32_t er = ts.d_match[q + 2u];
            if (er == UINT32_MAX || er >= di.rbrace) { ok = false; break; }
            nelems++;
            p = er + 1u;
            if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
        }
        if (ok && nelems >= 32u) {
            uint32_t S = (nelems >= 64u && (di.rbrace - di.lbrace) > 12288u) ? 16u : 8u;
            uint32_t per = (nelems + S - 1u) / S;
            uint32_t actual_s = (nelems + per - 1u) / per;
            uint32_t base = atomicAdd(d_init_cnt, actual_s);
            if (base + actual_s <= max_def_inits) {
                p = di.lbrace + 1u;
                uint32_t el = 0u;
                for (uint32_t s = 0u; s < actual_s; s++) {
                    uint32_t s_tok_start = p;
                    uint32_t s_tok_end   = p;
                    uint32_t target = (el + per < nelems) ? (el + per) : nelems;
                    while (el < target) {
                        uint32_t q = p + 1u;
                        int brd = 1;
                        while (q < di.rbrace && brd > 0) {
                            uint8_t qk = __ldg(kinds + q);
                            if (qk == TK_LBRACK) brd++; else if (qk == TK_RBRACK) brd--;
                            if (brd > 0) q++;
                        }
                        uint32_t er = ts.d_match[q + 2u];
                        s_tok_end = er + 1u;
                        p = er + 1u;
                        if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
                        el++;
                    }
                    d_inits[base + s] = { di.tu_id, di.sid, di.decl_tid, di.doff,
                                          di.sz, di.al, s_tok_start, s_tok_end, di.vsec, {1, 0, 0} };
                }
                d_inits[i].pad[0] = 255u; // mark original expanded!
            }
        }
        return;
    }

    if (fk1 != TK_LBRACE) return;

    // Validate all outer elements are positional `{ ... }` with valid d_match (no `[idx]=` designators!)
    uint32_t p = di.lbrace + 1u;
    uint32_t nelems = 0u;
    bool ok = true;
    while (p < di.rbrace) {
        if (__ldg(kinds + p) != TK_LBRACE) { ok = false; break; }
        uint32_t er = ts.d_match[p];
        if (er == UINT32_MAX || er >= di.rbrace) { ok = false; break; }
        nelems++;
        p = er + 1u;
        if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
    }
    if (!ok || nelems == 0u || nelems > vt.array_len) return;

    // Case 1: 2D/3D positional array with <=16 outer rows (e.g. Linux `crc32table_be[8][256]`, FFmpeg `long_codes_def[3][125][224]`)!
    if (et.kind == TY_ARRAY && et.is_complete && nelems >= 2u && nelems <= 16u) {
        uint32_t base = atomicAdd(d_init_cnt, nelems);
        if (base + nelems <= max_def_inits) {
            p = di.lbrace + 1u;
            for (uint32_t r = 0; r < nelems; r++) {
                uint32_t er = ts.d_match[p];
                d_inits[base + r] = { di.tu_id, di.sid, vt.base, di.doff + r * et.size,
                                      et.size, di.al, p, er, di.vsec, {0, 0, 0} };
                p = er + 1u;
                if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
            }
            d_inits[i].pad[0] = 255u; // mark original expanded!
        }
        return;
    }

    // Case 2: 1D positional braced STRUCT array (e.g. FFmpeg `avcodec_options[]`) -> split into 8-16 warp-sized slices!
    // (Skip pure-numeric 2D arrays so they stay on fast 32-lane `warp_exec_flat_struct_or_2d`!)
    if (et.kind == TY_STRUCT && nelems >= 32u) {
        uint32_t S = (nelems >= 64u && (di.rbrace - di.lbrace) > 16384u) ? 16u : 8u;
        uint32_t per = (nelems + S - 1u) / S;
        uint32_t actual_s = (nelems + per - 1u) / per;
        uint32_t base = atomicAdd(d_init_cnt, actual_s);
        if (base + actual_s <= max_def_inits) {
            p = di.lbrace + 1u;
            uint32_t el = 0u;
            for (uint32_t s = 0; s < actual_s; s++) {
                uint32_t s_start_el = el;
                uint32_t s_tok_start = p;
                uint32_t s_tok_end = p;
                uint32_t target = (el + per < nelems) ? (el + per) : nelems;
                while (el < target) {
                    uint32_t er = ts.d_match[p];
                    s_tok_end = er + 1u;
                    p = er + 1u;
                    if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
                    el++;
                }
                d_inits[base + s] = { di.tu_id, di.sid, di.decl_tid, di.doff + s_start_el * et.size,
                                      di.sz, di.al, s_tok_start, s_tok_end, di.vsec, {1, 0, 0} };
            }
            d_inits[i].pad[0] = 255u; // mark original expanded!
        }
    }
}

// Large values: each member or element becomes an entry of its own, so that one worker doesn't compute them one after the other.
// k_expand_big_inits() takes what has many small ones. A table in which each of 768 numbers is a formula of 77 tokens took a quarter of a second.
// Runs again for what is still large then.
static constexpr uint32_t SPLIT_TOKENS = 1500u, SPLIT_ENTRIES = 1024u;
__global__ void k_list_big_inits(TokenStreamSoA ts, const DeferredGlobalInit* __restrict__ d_inits, uint32_t from, uint32_t to, uint32_t* __restrict__ d_list, uint32_t cap, uint32_t* __restrict__ d_n) {
    for (uint32_t i = from + blockIdx.x * blockDim.x + threadIdx.x; i < to; i += gridDim.x * blockDim.x) {
        const DeferredGlobalInit& di = d_inits[i];
        if (di.pad[0] != 0u || di.rbrace < di.lbrace + SPLIT_TOKENS || __ldg(ts.d_kind + di.lbrace) != TK_LBRACE) continue;
        const uint32_t k = atomicAdd(d_n, 1u);
        if (k < cap) d_list[k] = i;
    }
}
__global__ __launch_bounds__(128) void k_split_big_inits(TokenStreamSoA ts, DeferredGlobalInit* __restrict__ d_inits, const uint32_t* __restrict__ d_list, uint32_t n_list, uint32_t* __restrict__ d_init_cnt, uint32_t max_inits, TuEnv* __restrict__ d_envs) {
    // Of each entry: the `,` after it, where its value starts, its index or member, and how many more indexes with `[a ... b] =`
    __shared__ uint32_t s_end[SPLIT_ENTRIES + 1u], s_value[SPLIT_ENTRIES], s_place[SPLIT_ENTRIES], s_more[SPLIT_ENTRIES];
    __shared__ uint32_t s_sum[4], s_seen[1024], s_n, s_ok, s_base;
    static constexpr uint32_t NEXT = UINT32_MAX; // no [index] or .member: the one after the entry before
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    for (uint32_t li = blockIdx.x; li < n_list; li += gridDim.x) {
        const uint32_t at = d_list[li];
        const DeferredGlobalInit di = d_inits[at];
        TuEnv& env = d_envs[di.tu_id];
        const TypeRec& t = env.types[di.decl_tid];
        const bool is_struct = t.kind == TY_STRUCT;
        const uint32_t places = is_struct ? t.members_count : t.array_len;
        if (!t.is_complete || (!is_struct && t.kind != TY_ARRAY) || places > 32u * 1024u) continue;
        const uint8_t* kinds = ts.d_kind;
        __syncthreads();
        if (tid == 0u) { s_n = 0u; s_ok = 1u; }
        __syncthreads();

        // The commas that are in no brackets
        int depth = 0;
        for (uint32_t w = di.lbrace + 1u; w < di.rbrace; w += 128u) {
            const uint32_t p = w + tid;
            const uint8_t k = p < di.rbrace ? __ldg(kinds + p) : (uint8_t)TK_EOF;
            const int step = k == TK_LPAREN || k == TK_LBRACK || k == TK_LBRACE ? 1 : k == TK_RPAREN || k == TK_RBRACK || k == TK_RBRACE ? -1 : 0;
            int sum = step;
            #pragma unroll
            for (uint32_t d = 1u; d < 32u; d *= 2u) { const int up = __shfl_up_sync(0xFFFFFFFFu, sum, d); if (lane >= d) sum += up; }
            if (lane == 31u) s_sum[warp] = (uint32_t)sum;
            __syncthreads();
            for (uint32_t q = 0u; q < warp; q++) sum += (int)s_sum[q];
            const bool cut = k == TK_COMMA && depth + sum == 0;
            depth += (int)(s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]);
            __syncthreads();
            uint32_t cuts = __ballot_sync(0xFFFFFFFFu, cut);
            if (lane == 31u) s_sum[warp] = (uint32_t)__popc(cuts);
            __syncthreads();
            uint32_t before = s_n + (uint32_t)__popc(cuts & ((1u << lane) - 1u));
            for (uint32_t q = 0u; q < warp; q++) before += s_sum[q];
            if (cut && before < SPLIT_ENTRIES) s_end[before] = p;
            __syncthreads();
            if (tid == 0u) s_n += s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
            __syncthreads();
            if (s_n >= SPLIT_ENTRIES) break;
        }
        if (s_n >= SPLIT_ENTRIES) continue;
        if (tid == 0u && (s_n == 0u || s_end[s_n - 1u] + 1u < di.rbrace)) s_end[s_n++] = di.rbrace; // else there is a `,` at the end
        __syncthreads();
        const uint32_t n = s_n;
        // One worker computes 32 small entries at a time.
        if (!is_struct && n > 64u && (di.rbrace - di.lbrace) / n < 48u) continue;

        // What each entry says about its place
        for (uint32_t i = tid; i < n; i += 128u) {
            uint32_t p = i ? s_end[i - 1u] + 1u : di.lbrace + 1u, place = NEXT;
            const uint32_t end = s_end[i];
            uint32_t more = 0u;
            bool ok = p < end;
            const uint8_t k = ok ? __ldg(kinds + p) : (uint8_t)TK_EOF;
            if (k == TK_LBRACK) {
                uint32_t q = p + 1u, dots = 0u;
                for (int d = 1; q < end; q++) {
                    const uint8_t x = __ldg(kinds + q);
                    if (x == TK_ELLIPSIS) dots = q;
                    if (x == TK_LBRACK) d++; else if (x == TK_RBRACK && --d == 0) break;
                }
                ok = ok && !is_struct && q + 2u < end && __ldg(kinds + q + 1u) == TK_ASSIGN;
                if (ok) {
                    TokCursor c{&ts, p + 1u, dots ? dots : q, nullptr};
                    const int64_t v = parse_const_expr(c, env, 0);
                    int64_t last = v;
                    if (dots) { TokCursor c2{&ts, dots + 1u, q, nullptr}; last = parse_const_expr(c2, env, 0); ok = ty_is_int(env.types[t.base]); }
                    ok = ok && v >= 0 && v <= last && last < (int64_t)places;
                    place = (uint32_t)v; more = (uint32_t)(last - v);
                    p = q + 2u;
                }
            } else if (k == TK_DOT) {
                ok = is_struct && p + 3u < end && __ldg(kinds + p + 1u) == TK_IDENT && __ldg(kinds + p + 2u) == TK_ASSIGN;
                if (ok) {
                    const uint64_t h = __ldg(ts.d_val + p + 1u);
                    const uint32_t len = __ldg(ts.d_len + p + 1u);
                    for (place = 0u; place < t.members_count; place++) { const FieldRec& f = env.fields[t.members_start + place]; if (!f.is_anon && f.name_hash == h && f.name_len == len) break; }
                    ok = place < t.members_count;
                    p += 3u;
                }
            } else if (k == TK_IDENT && p + 1u < end && __ldg(kinds + p + 1u) == TK_COLON) ok = false;
            s_value[i] = p; s_place[i] = place; s_more[i] = more;
            if (!ok) s_ok = 0u;
        }
        __syncthreads();
        if (!s_ok) continue;
        for (uint32_t i = tid; i < 1024u; i += 128u) s_seen[i] = 0u;
        __syncthreads();
        if (tid == 0u) {
            uint32_t next = 0u;
            for (uint32_t i = 0u; i < n && s_ok; i++) {
                uint32_t place = s_place[i];
                if (place == NEXT) { place = next; if (is_struct) while (place < t.members_count && field_is_padding(env.fields[t.members_start + place])) place++; }
                if (place >= places) { s_ok = 0u; break; }
                for (uint32_t q = place; q <= place + s_more[i]; q++) { // Each only once: the last one would count, and they are computed in any order
                    if (s_seen[q / 32u] >> (q % 32u) & 1u) s_ok = 0u;
                    s_seen[q / 32u] |= 1u << (q % 32u);
                }
                s_place[i] = place;
                next = place + s_more[i] + 1u;
            }
        }
        __syncthreads();
        if (!s_ok) continue;
        auto type_of = [&](uint32_t i) { return is_struct ? env.fields[t.members_start + s_place[i]].type_id : t.base; };
        for (uint32_t i = tid; i < n; i += 128u) {
            const TypeRec& c = env.types[type_of(i)];
            const uint8_t k = __ldg(kinds + s_value[i]);
            bool ok = c.is_complete && c.size != 0u;
            if (is_struct) { const FieldRec& f = env.fields[t.members_start + s_place[i]]; ok = ok && f.bit_width == 0 && !f.is_anon; } // two bit-fields can be in one byte
            if (c.kind == TY_STRUCT || c.kind == TY_UNION || c.kind == TY_ARRAY) ok = ok && k == TK_LBRACE && ts.d_match[s_value[i]] + 1u == s_end[i]; // else it has no braces of its own
            if (!ok) s_ok = 0u;
        }
        __syncthreads();
        if (!s_ok) continue;
        if (tid == 0u) s_base = atomicAdd(d_init_cnt, n);
        __syncthreads();
        if (s_base + n > max_inits) { for (uint32_t i = tid; i < n; i += 128u) if (s_base + i < max_inits) d_inits[s_base + i].pad[0] = 255u; continue; }
        for (uint32_t i = tid; i < n; i += 128u) {
            const uint32_t type = type_of(i), size = env.types[type].size;
            const uint32_t off = is_struct ? env.fields[t.members_start + s_place[i]].offset : s_place[i] * size;
            d_inits[s_base + i] = {di.tu_id, di.sid, type, di.doff + off, size, di.al, s_value[i], s_end[i] - 1u, di.vsec, {s_more[i] ? INIT_REPEAT : (uint8_t)0, 0, 0}, s_more[i]};
        }
        if (tid == 0u) d_inits[at].pad[0] = 255u;
    }
}

__global__ void k_extract_init_lens(
    const DeferredGlobalInit* __restrict__ d_inits, uint32_t n,
    uint32_t* __restrict__ d_keys, uint32_t* __restrict__ d_vals)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        d_keys[i] = (d_inits[i].pad[0] == 255u) ? 0u : (d_inits[i].rbrace - d_inits[i].lbrace);
        d_vals[i] = i;
    }
}

// Places the variables that were declared before the size of their type was known, one worker for each file. They go in the
// order of the file, whoever has declared them: k_unplaced_keys gives the keys to sort them by.
static constexpr uint64_t NOT_UNPLACED = ~0ull;
__global__ void k_unplaced_keys(const DeferredGlobalInit* __restrict__ d_inits, uint32_t n, const TuEnv* __restrict__ d_envs, uint64_t* __restrict__ d_keys, uint32_t* __restrict__ d_vals) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const DeferredGlobalInit& di = d_inits[i];
    d_keys[i] = di.pad[0] == INIT_PLACE ? (uint64_t)di.tu_id << 32 | di.order : NOT_UNPLACED;
    d_vals[i] = i;
}
__global__ void k_place_vars(TokenStreamSoA ts, DeferredGlobalInit* __restrict__ d_inits, TuEnv* __restrict__ d_envs, uint32_t num_tus, const uint64_t* __restrict__ d_keys, const uint32_t* __restrict__ d_order, uint32_t n) {
    const uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    auto first_of = [&](uint64_t file) {
        uint32_t lo = 0u, hi = n;
        while (lo < hi) { const uint32_t m = (lo + hi) / 2u; if (d_keys[m] < file << 32) lo = m + 1u; else hi = m; }
        return lo;
    };
    const uint32_t from = first_of(tu), to = first_of(tu + 1u);
    if (from < to) place_vars(ts, d_envs[tu], d_inits, d_order + from, to - from);
}

// Phase 3B-Init: Massively parallel 32-lane warp-cooperative global initializer pass on all cores
// Runs AFTER Phase 3B-Struct so all struct layouts are complete and sym_hash is RO!
__global__ __launch_bounds__(32, 7) void k_decl_deferred_inits(
    TokenStreamSoA ts,
    const DeferredGlobalInit* __restrict__ d_def_inits,
    const uint32_t* __restrict__ d_init_order,
    const uint32_t* __restrict__ d_def_init_cnt,
    uint32_t max_def_inits,
    uint32_t* __restrict__ d_next_init,
    TuEnv* __restrict__ d_envs,
    DeferredFuncDecl* __restrict__ d_deferred = nullptr,
    uint32_t* __restrict__ d_init_trace = nullptr)
{
    __shared__ WarpDeclSmem s_ws;
    __shared__ uint32_t     s_idx;
    uint32_t n = *d_def_init_cnt;
    if (n > max_def_inits) n = max_def_inits;
    if (n == 0u) return;
    uint32_t lane = threadIdx.x;
    while (true) {
        if (lane == 0) s_idx = atomicAdd(d_next_init, 1u);
        __syncwarp();
        uint32_t slot = s_idx;
        if (slot >= n) break;
        uint32_t idx = d_init_order ? d_init_order[slot] : slot;
        const DeferredGlobalInit di = d_def_inits[idx];
        if (di.pad[0] == 255u) continue;
        uint64_t t0 = (lane == 0 && d_init_trace) ? clock64() : 0ULL;
        uint32_t mode_fb = 0u;
        run_deferred_global_init_warp(ts, di, d_envs[di.tu_id], s_ws, lane, d_deferred,
                                      d_init_trace ? &mode_fb : nullptr);
        if (di.pad[0] == INIT_REPEAT) {
            __syncwarp();
            uint8_t* const to = d_envs[di.tu_id].data + di.doff;
            for (uint32_t b = lane; b < di.order * di.sz; b += 32u) to[di.sz + b] = to[b % di.sz];
        }
        if (lane == 0 && d_init_trace) {
            if (mode_fb & 1u) atomicAdd(d_init_trace + 6, 1u);
            uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
            if (kclk > atomicMax(d_init_trace + 0, kclk)) {
                const TuEnv& te = d_envs[di.tu_id];
                uint32_t vtk = (di.decl_tid < te.max_types) ? te.types[di.decl_tid].kind : 255u;
                uint32_t etk = (vtk == TY_ARRAY && te.types[di.decl_tid].base < te.max_types)
                               ? te.types[te.types[di.decl_tid].base].kind : 255u;
                d_init_trace[1] = di.tu_id;
                d_init_trace[2] = di.sid;
                d_init_trace[3] = di.rbrace - di.lbrace;
                d_init_trace[4] = (vtk << 8) | etk;
                d_init_trace[5] = mode_fb;
            }
        }
        __syncwarp();
    }
}

// Writes the characters of the long strings, one worker for each string. Each lane decodes one of its tokens.
__global__ __launch_bounds__(256) void k_long_strings(TokenStreamSoA ts, uint32_t n) {
    __shared__ uint32_t s_count[8], s_sum;
    if (blockIdx.x >= n) return;
    const uint32_t lane = threadIdx.x;
    const LongString s = ts.strings->at[blockIdx.x];
    if (!s.env) return;
    uint8_t* const data = s.env->data + s.off;
    const uint32_t cap = s.env->data_cap, room = s.off < cap ? min(s.room, cap - s.off) : 0u;
    uint32_t done = 0u;
    for (uint32_t t = s.first; t < s.end && done < room; t += 256u) {
        const char* text = nullptr;
        uint32_t last = 0u, count = 0u;
        if (t + lane < s.end) {
            text = ts.d_src + __ldg(ts.d_off + t + lane);
            const uint32_t len = __ldg(ts.d_len + t + lane);
            last = len ? len - 1u : 0u;
            for (uint32_t i = 1u; i < last; count++) next_str_char(text, i, last, 1u);
        }
        // How many characters come before those of this lane
        uint32_t before = count;
        #pragma unroll
        for (uint32_t d = 1u; d < 32u; d *= 2u) { const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, before, d); if (lane % 32u >= d) before += up; }
        if (lane % 32u == 31u) s_count[lane / 32u] = before;
        __syncthreads();
        before += done - count;
        for (uint32_t w = 0u; w < lane / 32u; w++) before += s_count[w];
        if (lane == 0u) { uint32_t all = 0u; for (uint32_t w = 0u; w < 8u; w++) all += s_count[w]; s_sum = all; }
        __syncthreads();
        done += s_sum;
        for (uint32_t i = 1u; i < last && before < room; before++) data[before] = (uint8_t)next_str_char(text, i, last, 1u);
        __syncthreads();
    }
}

__global__ void k_clear_sym_hash_ro(TuEnv* __restrict__ d_envs, uint32_t num_tus) {
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;
    TuEnv& env = d_envs[tu];
    env.sym_hash_ro   = 0u;
    env.settled_types = env.num_types;
    env.settled_syms  = env.num_syms;
}

// ============================================================
// 3-Stage Zero-Stack-Overhead Post-BFS Inline Classifier (ONLY on ~55K live funcs!)
// ============================================================
// Conservative zero-stack O(N) pre-filter for check_const_p_range(s, e):
// Mirrors check_const_p_range's exact top-level ?: / || / && / & 0 semantics,
// strictly requiring `is_inline_asm == 2` for called functions (not all LINK_STATIC wrappers!)
// and properly skipping sizeof/builtin(...) args without falsely accepting non-const siblings!
// Helper for Pass 1: returns true ONLY if [s, e) actually contains a call `fn(...)`
// to at least one function currently marked `is_inline_asm == 2`!
// (Any expression without such a call is guaranteed to return the exact same `false` as Pass 0!)
__device__ __forceinline__ bool range_calls_any_inline2(
    const uint8_t* f_kind, const uint32_t* f_off, const uint32_t* f_len,
    const uint64_t* f_val, const char* f_src,
    const char* wave_src, const TuEnv& env,
    uint32_t s, uint32_t e)
{
    for (uint32_t p = s; p + 1 < e; p++) {
        if (__ldg(f_kind + p) == TK_IDENT && __ldg(f_kind + p + 1) == TK_LPAREN) {
            int32_t sid = tu_find_sym_ro(env, wave_src, env.sym_hash,
                                         __ldg(f_val + p), f_src + __ldg(f_off + p), __ldg(f_len + p));
            if (sid >= 0 && __ldg(&env.syms[sid].kind) == SYM_FUNC &&
                __ldg(&env.syms[sid].is_inline_asm) == 2) {
                return true;
            }
        }
    }
    return false;
}

__device__ __forceinline__ bool fast_atom_may_be_const(
    const uint8_t* f_kind, const uint32_t* f_off, const uint32_t* f_len,
    const uint64_t* f_val, const char* f_src,
    const char* wave_src, const TuEnv& env,
    uint32_t s, uint32_t e, bool allow_nested_sc)
{
    if (s >= e) return false;
    while (s + 1 < e && __ldg(f_kind + s) == TK_BANG) s++;
    while (s + 1 < e && __ldg(f_kind + s) == TK_LPAREN && __ldg(f_kind + e - 1) == TK_RPAREN) {
        int d = 0; bool enc = true;
        for (uint32_t p = s; p < e - 1; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) d++;
            else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
        }
        if (enc) { s++; e--; } else break;
    }
    if (allow_nested_sc) {
        // Handle 1 nested level of || / && (e.g. `(c>='0' && c<='9') || ...`) without deferring!
        int pd = 0, bd = 0, sd = 0;
        uint32_t n_lor = UINT32_MAX, n_land = UINT32_MAX;
        for (uint32_t p = s; p < e; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
            else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
            else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
            else if (pd == 0 && bd == 0 && sd == 0) {
                if (tk == TK_QUEST || tk == TK_AMP) return true;
                if (tk == TK_LOR && n_lor == UINT32_MAX) n_lor = p;
                if (tk == TK_LAND && n_land == UINT32_MAX) n_land = p;
            }
        }
        if (n_lor != UINT32_MAX || n_land != UINT32_MAX) {
            uint8_t want = (n_lor != UINT32_MAX) ? TK_LOR : TK_LAND;
            uint32_t seg_s = s;
            uint32_t p = (want == TK_LOR) ? n_lor : n_land;
            pd = 0; bd = 0; sd = 0;
            while (true) {
                if (fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, seg_s, p, false)) {
                    return true;
                }
                if (p >= e) return false;
                seg_s = p + 1; p = seg_s;
                while (p < e) {
                    uint8_t tk = __ldg(f_kind + p);
                    if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
                    else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
                    else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && tk == want) break;
                    p++;
                }
            }
        }
    }
    for (uint32_t p = s; p < e; p++) {
        uint8_t tk = __ldg(f_kind + p);
        if (tk == TK_IDENT) {
            uint64_t h  = __ldg(f_val + p);
            uint32_t ln = __ldg(f_len + p);
            int32_t sid = tu_find_sym_ro(env, wave_src, env.sym_hash, h, f_src + __ldg(f_off + p), ln);
            if (sid < 0) return false;
            uint8_t sk = __ldg(&env.syms[sid].kind);
            if (sk == SYM_ENUMVAL || sk == SYM_TYPEDEF) continue;
            if (sk == SYM_FUNC && __ldg(&env.syms[sid].is_inline_asm) == 2 &&
                p + 1 < e && __ldg(f_kind + p + 1) == TK_LPAREN) {
                int d = 1; p += 2;
                while (p < e && d > 0) {
                    uint8_t ak = __ldg(f_kind + p);
                    if (ak == TK_LPAREN) d++; else if (ak == TK_RPAREN) d--;
                    p++;
                }
                p--;
                continue;
            }
            return false;
        } else if (tk == TK_SIZEOF || tk == TK_ALIGNOF || tk == TK_BUILTIN_OFFSETOF ||
                   tk == TK_BUILTIN_TYPES_COMPAT || tk == TK_BUILTIN_CONSTANT_P) {
            if (p + 1 < e && __ldg(f_kind + p + 1) == TK_LPAREN) {
                int d = 1; p += 2;
                while (p < e && d > 0) {
                    uint8_t ak = __ldg(f_kind + p);
                    if (ak == TK_LPAREN) d++; else if (ak == TK_RPAREN) d--;
                    p++;
                }
                p--;
            }
        } else if (tk == TK_STR || tk == TK_INC || tk == TK_DEC || tk == TK_ARROW || tk == TK_DOT ||
                   tk == TK_LBRACK || tk == TK_LBRACE || tk == TK_SEMI ||
                   (tk >= TK_ASSIGN && tk <= TK_OR_ASSIGN)) {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ bool fast_may_be_const_range(
    const uint8_t* f_kind, const uint32_t* f_off, const uint32_t* f_len,
    const uint64_t* f_val, const char* f_src,
    const char* wave_src, const TuEnv& env,
    uint32_t s, uint32_t e)
{
    if (s >= e || e - s > 4096u) return false;
    // O(1) fast-accept for Linux cpu_feature_enabled / static_cpu_has expressions starting with `(__builtin_constant_p(`!
    if (s + 1 < e && (__ldg(f_kind + s) == TK_BUILTIN_CONSTANT_P ||
        (__ldg(f_kind + s) == TK_LPAREN && __ldg(f_kind + s + 1) == TK_BUILTIN_CONSTANT_P))) {
        return true;
    }
    while (s + 1 < e && __ldg(f_kind + s) == TK_LPAREN && __ldg(f_kind + e - 1) == TK_RPAREN) {
        int d = 0; bool enc = true;
        for (uint32_t p = s; p < e - 1; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) d++;
            else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
        }
        if (enc) { s++; e--; } else break;
    }

    uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
    uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX;
    bool has_top_bin_amp = false;
    {
        int pd = 0, bd = 0, sd = 0, qd = 0;
        for (uint32_t p = s; p < e; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
            else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
            else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
            else if (pd == 0 && bd == 0 && sd == 0) {
                if (tk == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                else if (tk == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                else if (tk == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                else if (tk == TK_LAND && first_land == UINT32_MAX) first_land = p;
                else if (tk == TK_AMP && p > s) {
                    uint8_t pk = __ldg(f_kind + p - 1);
                    if (pk == TK_IDENT || pk == TK_INT || pk == TK_CHAR || pk == TK_RPAREN ||
                        pk == TK_RBRACK || pk == TK_RBRACE || pk == TK_INC || pk == TK_DEC) {
                        if (!(p + 2 == e && __ldg(f_kind + p + 1) == TK_INT && __ldg(f_val + p + 1) != 0ULL)) {
                            has_top_bin_amp = true;
                        }
                    }
                }
            }
        }
    }

    if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
        return fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, s, qpos, true);
    }

    if (first_lor != UINT32_MAX || first_land != UINT32_MAX) {
        uint8_t want = (first_lor != UINT32_MAX) ? TK_LOR : TK_LAND;
        uint32_t seg_s = s;
        uint32_t p = (want == TK_LOR) ? first_lor : first_land;
        int pd = 0, bd = 0, sd = 0;
        while (true) {
            if (fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, seg_s, p, true)) {
                return true;
            }
            if (p >= e) return false;
            seg_s = p + 1; p = seg_s;
            while (p < e) {
                uint8_t tk = __ldg(f_kind + p);
                if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
                else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
                else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0 && tk == want) break;
                p++;
            }
        }
    }

    if (has_top_bin_amp) {
        int pd = 0, bd = 0, sd = 0;
        for (uint32_t p = s; p < e; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
            else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
            else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
            else if (pd == 0 && bd == 0 && sd == 0 && tk == TK_AMP && p > s) {
                uint8_t pk = __ldg(f_kind + p - 1);
                if (pk == TK_IDENT || pk == TK_INT || pk == TK_CHAR || pk == TK_RPAREN ||
                    pk == TK_RBRACK || pk == TK_RBRACE || pk == TK_INC || pk == TK_DEC) {
                    if (!(p + 2 == e && __ldg(f_kind + p + 1) == TK_INT && __ldg(f_val + p + 1) != 0ULL)) {
                        if (fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, p + 1, e, true)) {
                            return true;
                        }
                    }
                }
            }
        }
    }

    return fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, s, e, false);
}

// Finds the functions whose parameters have to be constants, because an asm takes them with a constraint such as "i".
// They have to be inlined where the value is known. first: those with the asm. Then, once for each level of calls,
// those that pass a parameter on to one: static_key_false(key) { return arch_static_branch(key, false); }
__global__ void k_classify_const_params(
    TokenStreamSoA ts, FuncJob* __restrict__ d_flat_raw, const uint32_t* __restrict__ d_bfs_queue,
    const uint32_t* __restrict__ d_job_alive, uint32_t bfs_alive, TuEnv* __restrict__ d_envs, bool first, uint32_t* __restrict__ d_found)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    const uint32_t jid = d_bfs_queue[idx];
    FuncJob& fj = d_flat_raw[jid];
    if (!(d_job_alive[jid] & 4u) || !(fj.func_flags & 128u) || !(fj.func_flags & 1u) || fj.tok_len > 512u) return;
    TuEnv& env = d_envs[fj.tu_id];
    if (fj.sym_id >= env.max_syms || fj.type_id >= env.max_types) return;
    SymRec& self = env.syms[fj.sym_id];
    if ((self.marks & SM_CONST_PARAM) || (first ? self.is_inline_asm != 1 : self.is_inline_asm != 0 && self.is_inline_asm != 1 && self.is_inline_asm != 4)) return;
    const TokenStreamSoA& t = ts;
    const uint32_t s = fj.body_start, e = fj.body_end;
    const uint32_t ms = env.types[fj.type_id].members_start, np = env.types[fj.type_id].members_count;
    // Is there a parameter in the parentheses that open at p? p moves to the closing one.
    auto takes_param = [&](uint32_t& p) {
        bool found = false;
        int depth = 0;
        for (; p <= e; p++) {
            const uint8_t k = __ldg(t.d_kind + p);
            if (k == TK_LPAREN) depth++;
            else if (k == TK_RPAREN) { if (--depth == 0) break; }
            else if (k == TK_IDENT && !found) {
                const uint64_t h = __ldg(t.d_val + p);
                for (uint32_t i = 0; i < np && ms + i < env.max_params; i++) found = found || (env.params[ms + i].name_len && env.params[ms + i].name_hash == h);
            }
        }
        return found;
    };
    bool needs = false;
    for (uint32_t p = s; p < e && !needs; p++) {
        const uint8_t k = __ldg(t.d_kind + p);
        if (first) { // a constraint for constants only, in front of its operand
            if (k != TK_STR || __ldg(t.d_kind + p + 1u) != TK_LPAREN) continue;
            const char* c = t.d_src + __ldg(t.d_off + p);
            bool constant = false, other = false;
            for (uint32_t i = 0; i < __ldg(t.d_len + p); i++) {
                const char x = c[i];
                if (x == 'i' || x == 'n' || x == 's' || x == 'e' || x == 'Z' || (x >= 'I' && x <= 'P')) constant = true;
                else if ((x >= 'a' && x <= 'z') || (x >= 'A' && x <= 'Z') || (x >= '0' && x <= '9')) other = true;
            }
            if (constant && !other) { p++; needs = takes_param(p); }
        } else if (k == TK_IDENT && __ldg(t.d_kind + p + 1u) == TK_LPAREN) {
            const int32_t callee = tu_find_sym_ro(env, t.d_src, env.sym_hash, __ldg(t.d_val + p), t.d_src + __ldg(t.d_off + p), __ldg(t.d_len + p));
            if (callee < 0 || (uint32_t)callee == fj.sym_id || env.syms[callee].kind != SYM_FUNC || !(*(volatile uint8_t*)&env.syms[callee].marks & SM_CONST_PARAM)) continue;
            uint32_t q = p + 1u; // calls in the arguments are looked at too
            needs = takes_param(q);
        }
    }
    if (!needs) return;
    self.is_inline_asm = 1;
    self.body_start = s;
    self.body_end   = e;
    self.marks |= SM_CONST_PARAM;
    fj.func_flags |= 2u; // no copy of its own
    atomicAdd(d_found, 1u);
}

// Stage A1 (ZERO STACK): detects `is_inline_asm == 1` (TK_ASM) and trivial `is_inline_asm == 2`
// ONLY on functions that are ACTUALLY directly called somewhere in their TU (`d_job_alive[jid] & 4u`)!
__global__ void k_classify_trivial(
    TokenStreamSoA ts,
    FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_bfs_queue,
    const uint32_t* __restrict__ d_job_alive,
    uint32_t bfs_alive,
    TuEnv* __restrict__ d_envs)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    uint32_t jid = d_bfs_queue[idx];
    if ((d_job_alive[jid] & 4u) == 0u) return; // NEVER directly called -> inlining/const-folding can NEVER fire!
    FuncJob& fj = d_flat_raw[jid];
    if (!(fj.func_flags & 128u)) return;

    TuEnv& env = d_envs[fj.tu_id];
    uint32_t sid = fj.sym_id;
    if (sid >= env.max_syms || env.syms[sid].is_inline_asm != 0) return;

    const uint8_t*  f_kind = ts.d_kind;
    const uint32_t* f_off  = ts.d_off;
    const uint32_t* f_len  = ts.d_len;
    const uint64_t* f_val  = ts.d_val;
    const char*     f_src  = ts.d_src;

    uint32_t body_s = fj.body_start;
    uint32_t body_e = fj.body_end;
    uint32_t tlen   = fj.tok_len;
    uint32_t decl_tid = fj.type_id;
    bool is_si = (fj.func_flags & 1u) != 0;

    // 1. Detect `is_inline_asm == 1` (small `static inline` containing `TK_ASM` that ACTUALLY needs inlining!)
    // Simple register/memory-only asm helpers (e.g. `readl`, `writel`, `__ffs`, `fls`) work 100% out-of-line
    // and avoid 58x re-parsing `gen_inline_asm` inside hot callers like `e1000_update_stats` & `arch_show_interrupts`!
    if (is_si && tlen <= 320u && decl_tid < env.max_types && env.types[decl_tid].members_count > 0) {
        uint32_t ms = env.types[decl_tid].members_start;
        uint32_t np = env.types[decl_tid].members_count;
        uint64_t phash[8];
        uint32_t nph = (np <= 8u) ? np : 8u;
        bool param_has_as = false;
        for (uint32_t pi = 0; pi < nph; pi++) {
            if (ms + pi < env.max_params) {
                phash[pi] = env.params[ms + pi].name_hash;
                uint32_t ptid = env.params[ms + pi].type_id;
                if (ptid < env.max_types) {
                    const TypeRec& pt = env.types[ptid];
                    if (pt.addr_space != 0 || (pt.kind == TY_PTR && pt.base < env.max_types && env.types[pt.base].addr_space != 0)) {
                        param_has_as = true;
                    }
                }
            } else {
                phash[pi] = 0ULL;
            }
        }
        bool has_asm = false, asm_uses_param = false, must_inline = param_has_as;
        for (uint32_t ap = body_s; ap <= body_e; ap++) {
            uint8_t ak = __ldg(f_kind + ap);
            if (ak == TK_BUILTIN_CONSTANT_P || ak == TK_IF) {
                must_inline = true;
            } else if (ak == TK_ASM) {
                has_asm = true;
                uint32_t q = ap + 1u;
                while (q <= body_e && __ldg(f_kind + q) != TK_LPAREN && __ldg(f_kind + q) != TK_SEMI) {
                    if (__ldg(f_kind + q) == TK_GOTO) must_inline = true;
                    q++;
                }
                if (q <= body_e && __ldg(f_kind + q) == TK_LPAREN) {
                    int pd = 1; q++;
                    int colon_cnt = 0;
                    while (q <= body_e && pd > 0) {
                        uint8_t qk = __ldg(f_kind + q);
                        if (qk == TK_LPAREN) pd++;
                        else if (qk == TK_RPAREN) pd--;
                        else if (qk == TK_COLON && pd == 1) colon_cnt++;
                        else if (qk == TK_STR && pd == 1 && !must_inline) {
                            uint32_t soff = __ldg(f_off + q);
                            uint32_t slen = __ldg(f_len + q);
                            const char* sp = f_src + soff;
                            if (colon_cnt == 0) {
                                // Asm template: check for %P/%c/%a/%n/%%gs/%%fs/.pushsection
                                for (uint32_t k = 0; k + 1u < slen; k++) {
                                    char c0 = sp[k], c1 = sp[k + 1u];
                                    if (c0 == '%' && (c1 == 'P' || c1 == 'c' || c1 == 'a' || c1 == 'n')) { must_inline = true; break; }
                                    if (c0 == '%' && c1 == '%' && k + 3u < slen &&
                                        ((sp[k + 2u] == 'g' && sp[k + 3u] == 's') || (sp[k + 2u] == 'f' && sp[k + 3u] == 's'))) {
                                        must_inline = true; break;
                                    }
                                    if (c0 == '.' && c1 == 'p' && k + 11u < slen && sp[k + 2u] == 'u' && sp[k + 3u] == 's' && sp[k + 4u] == 'h') {
                                        must_inline = true; break;
                                    }
                                }
                            } else if (colon_cnt == 1 || colon_cnt == 2) {
                                // Operand constraint string: check for immediate/port/symbol/const constraints
                                for (uint32_t k = 0; k < slen; k++) {
                                    char c = sp[k];
                                    if (c == 'i' || c == 'n' || c == 'e' || c == 's' ||
                                        c == 'I' || c == 'J' || c == 'K' || c == 'L' ||
                                        c == 'M' || c == 'N' || c == 'O' || c == 'p' ||
                                        c == 'X' || c == 'g' || c == 'Z') {
                                        must_inline = true; break;
                                    }
                                }
                            }
                        } else if (qk == TK_IDENT && !asm_uses_param) {
                            uint64_t qh = __ldg(f_val + q);
                            for (uint32_t pi = 0; pi < nph; pi++) {
                                if (phash[pi] != 0ULL && qh == phash[pi]) { asm_uses_param = true; break; }
                            }
                        }
                        q++;
                    }
                }
            }
        }
        if (has_asm && must_inline) {
            env.syms[sid].is_inline_asm = 1;
            env.syms[sid].body_start = body_s;
            env.syms[sid].body_end   = body_e;
            // Only suppress out-of-line emission when asm() references a parameter (may require constant "i" constraint!)
            if (asm_uses_param) fj.func_flags |= 2u;
            return;
        }
    }

    // 2. Trivial `is_inline_asm == 2`: `{ return INT / -INT / ~INT / !INT / ENUMVAL / (void*)0; }`
    if (tlen >= 4u && tlen <= 16u && __ldg(f_kind + body_s) == TK_LBRACE &&
        __ldg(f_kind + body_s + 1) == TK_RETURN && __ldg(f_kind + body_e - 1) == TK_SEMI) {
        uint32_t rs = body_s + 2, re = body_e - 1;
        while (re - rs >= 3u && re - rs <= 8u &&
               __ldg(f_kind + rs) == TK_LPAREN && __ldg(f_kind + re - 1) == TK_RPAREN) {
            int d = 0; bool enc = true;
            for (uint32_t p = rs; p < re - 1; p++) {
                uint8_t tk = __ldg(f_kind + p);
                if (tk == TK_LPAREN) d++; else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
            }
            if (enc) { rs++; re--; } else break;
        }
        if (re - rs == 1u) {
            uint8_t k0 = __ldg(f_kind + rs);
            if (k0 == TK_INT) {
                uint64_t uv = __ldg(f_val + rs);
                env.syms[sid].is_inline_asm = 2;
                env.syms[sid].body_start = (uint32_t)(uv & 0xFFFFFFFFULL);
                env.syms[sid].body_end   = (uint32_t)(uv >> 32);
                return;
            }
            if (k0 == TK_IDENT) {
                int32_t esid = tu_find_sym_ro(env, ts.d_src, env.sym_hash,
                                              __ldg(f_val + rs), f_src + __ldg(f_off + rs), __ldg(f_len + rs));
                if (esid >= 0 && __ldg(&env.syms[esid].kind) == SYM_ENUMVAL) {
                    uint64_t uv = (uint64_t)env.syms[esid].val;
                    env.syms[sid].is_inline_asm = 2;
                    env.syms[sid].body_start = (uint32_t)(uv & 0xFFFFFFFFULL);
                    env.syms[sid].body_end   = (uint32_t)(uv >> 32);
                }
                return;
            }
        }
        if (re - rs == 2u && __ldg(f_kind + rs + 1) == TK_INT) {
            uint8_t uo = __ldg(f_kind + rs);
            uint64_t uv = __ldg(f_val + rs + 1);
            if (uo == TK_MINUS || uo == TK_TILDE || uo == TK_BANG) {
                uint64_t cv = (uo == TK_MINUS) ? (uint64_t)(-(int64_t)uv)
                            : ((uo == TK_TILDE) ? ~uv : ((uv == 0ULL) ? 1ULL : 0ULL));
                env.syms[sid].is_inline_asm = 2;
                env.syms[sid].body_start = (uint32_t)(cv & 0xFFFFFFFFULL);
                env.syms[sid].body_end   = (uint32_t)(cv >> 32);
                return;
            }
        }
        if (re - rs == 5u && __ldg(f_kind + rs) == TK_LPAREN && __ldg(f_kind + rs + 1) == TK_VOID &&
            __ldg(f_kind + rs + 2) == TK_STAR && __ldg(f_kind + rs + 3) == TK_RPAREN &&
            __ldg(f_kind + rs + 4) == TK_INT) {
            uint64_t uv = __ldg(f_val + rs + 4);
            env.syms[sid].is_inline_asm = 2;
            env.syms[sid].body_start = (uint32_t)(uv & 0xFFFFFFFFULL);
            env.syms[sid].body_end   = (uint32_t)(uv >> 32);
            return;
        }
    }
}

// Stage A2 (ZERO STACK): strictly filters directly-called `bfs_alive` using `fast_may_be_const_range`
__global__ void k_classify_filter(
    TokenStreamSoA ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_bfs_queue,
    const uint32_t* __restrict__ d_job_alive,
    uint32_t bfs_alive,
    TuEnv* __restrict__ d_envs,
    uint32_t* __restrict__ d_const_cands,
    uint32_t* __restrict__ d_cand_cnt,
    uint32_t pass1_only_calls_inline2)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    uint32_t jid = d_bfs_queue[idx];
    if ((d_job_alive[jid] & 4u) == 0u) return; // NEVER directly called anywhere in this TU!
    const FuncJob& fj = d_flat_raw[jid];
    if (!(fj.func_flags & 128u)) return;

    TuEnv& env = d_envs[fj.tu_id];
    uint32_t sid = fj.sym_id;
    if (sid >= env.max_syms || env.syms[sid].is_inline_asm != 0) return;

    const uint8_t*  f_kind = ts.d_kind;
    const uint32_t* f_off  = ts.d_off;
    const uint32_t* f_len  = ts.d_len;
    const uint64_t* f_val  = ts.d_val;
    const char*     f_src  = ts.d_src;

    uint32_t body_s = fj.body_start;
    uint32_t body_e = fj.body_end;
    uint32_t tlen   = fj.tok_len;
    if (tlen < 4u || __ldg(f_kind + body_s) != TK_LBRACE) return;

    uint8_t k1 = __ldg(f_kind + body_s + 1);
    bool is_ret_cand = (tlen <= 4096u && k1 == TK_RETURN && __ldg(f_kind + body_e - 1) == TK_SEMI);
    bool is_if_cand  = (!is_ret_cand && k1 == TK_IF && body_s + 2 < body_e && __ldg(f_kind + body_s + 2) == TK_LPAREN);
    if (!is_ret_cand && !is_if_cand) return;

    bool accept = false;
    if (is_ret_cand) {
        uint32_t rs = body_s + 2, re = body_e - 1;
        if (!pass1_only_calls_inline2 ||
            range_calls_any_inline2(f_kind, f_off, f_len, f_val, f_src, ts.d_src, env, rs, re)) {
            accept = fast_may_be_const_range(f_kind, f_off, f_len, f_val, f_src, ts.d_src, env, rs, re);
        }
    } else {
        uint32_t lp = body_s + 2, rp = 0u;
        int pd = 1; uint32_t q = lp + 1;
        while (q < body_e && pd > 0) {
            uint8_t k = __ldg(f_kind + q);
            if (k == TK_LPAREN) pd++; else if (k == TK_RPAREN) { pd--; if (pd == 0) { rp = q; break; } }
            q++;
        }
        if (rp > lp + 1 && rp + 3 < body_e && __ldg(f_kind + rp + 1) == TK_RETURN) {
            uint32_t sp = rp + 2;
            while (sp < body_e && __ldg(f_kind + sp) != TK_SEMI) sp++;
            if (sp < body_e && sp > rp + 2 && sp - (rp + 2) <= 256u) {
                if (!pass1_only_calls_inline2 ||
                    range_calls_any_inline2(f_kind, f_off, f_len, f_val, f_src, ts.d_src, env, lp + 1, sp)) {
                    accept = fast_may_be_const_range(f_kind, f_off, f_len, f_val, f_src, ts.d_src, env, lp + 1, rp);
                }
            }
        }
    }
    if (!accept) return;

    uint32_t pos = atomicAdd(d_cand_cnt, 1u);
    d_const_cands[pos] = jid;
}

// Match `(` <-> `)` and `[` <-> `]` for ONLY the deduplicated `d_const_cands` (~50-1000 funcs, ~0.03ms!)
// Enables O(1) paren peeling and O(1) sub-expression skipping inside `eval_const_cand_range`!
__global__ void k_match_cand_parens(
    TokenStreamSoA ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_const_cands,
    uint32_t n_cands)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_cands) return;
    const FuncJob fj = d_flat_raw[d_const_cands[idx]];
    const uint8_t* kinds = ts.d_kind;
    uint32_t*      match = ts.d_match;
    uint32_t bs = fj.body_start, be = fj.body_end;
    if (!match || bs >= be) return;
    // For huge `if (cond) return expr; ...` funcs (e.g. t=9606), only match through the end of the `if` condition + return stmt!
    uint32_t lim = be;
    if (be - bs > 4096u && __ldg(kinds + bs + 1) == TK_IF && bs + 2 < be && __ldg(kinds + bs + 2) == TK_LPAREN) {
        int pd = 1; uint32_t q = bs + 3;
        while (q < be && pd > 0) {
            uint8_t k = __ldg(kinds + q);
            if (k == TK_LPAREN) pd++; else if (k == TK_RPAREN) pd--;
            q++;
        }
        uint32_t sp = q;
        while (sp < be && __ldg(kinds + sp) != TK_SEMI && sp - q < 260u) sp++;
        if (sp < be) lim = sp;
    }
    uint32_t pstk[128], bstk[64];
    int psp = 0, bsp = 0;
    for (uint32_t p = bs; p <= lim; p++) {
        uint8_t k = __ldg(kinds + p);
        if (k == TK_LPAREN) { if (psp < 128) pstk[psp] = p; psp++; }
        else if (k == TK_RPAREN && psp > 0) { psp--; if (psp < 128) { uint32_t lp = pstk[psp]; match[lp] = p; match[p] = lp; } }
        else if (k == TK_LBRACK) { if (bsp < 64) bstk[bsp] = p; bsp++; }
        else if (k == TK_RBRACK && bsp > 0) { bsp--; if (bsp < 64) { uint32_t lb = bstk[bsp]; match[lb] = p; match[p] = lb; } }
    }
}

// Fast zero-recursion integer/enum/inline2 arithmetic evaluator for `k_classify_const_eval`
// Kept __noinline__ so recursive `eval_const_cand_range` carries ZERO local array/spill frame!
// Returns: 1 = constant (out_val set), 0 = definitely non-const, -1 = complex (defer to general/ConstEval)
__device__ __noinline__ int cand_try_fast_arith(
    const uint8_t* f_kind, const uint32_t* f_off, const uint32_t* f_len,
    const uint64_t* f_val, const char* f_src, const uint32_t* dm,
    const char* wave_src, const TuEnv& env,
    uint32_t s, uint32_t e, int64_t& out_val)
{
    int64_t vst[32] = {};
    uint8_t ost[32] = {}; // 0 = '(', 201 = u+, 202 = u-, 203 = u~, 204 = u!, else binary TK_*
    int vsp = 0, osp = 0;
    bool expect_val = true;

    auto op_prec = [](uint8_t op) -> int {
        switch (op) {
            case 201: case 202: case 203: case 204: return 11;
            case TK_STAR: case TK_SLASH: case TK_PERCENT: return 10;
            case TK_PLUS: case TK_MINUS: return 9;
            case TK_SHL:  case TK_SHR:   return 8;
            case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 7;
            case TK_EQ: case TK_NE: return 6;
            case TK_AMP:   return 5;
            case TK_CARET: return 4;
            case TK_PIPE:  return 3;
            case TK_LAND:  return 2;
            case TK_LOR:   return 1;
            default: return 0;
        }
    };
    auto apply_top = [&]() -> bool {
        if (osp <= 0) return false;
        uint8_t op = ost[--osp];
        if (op >= 201u) {
            if (vsp < 1) return false;
            int64_t a = vst[vsp - 1];
            if (op == 202u) vst[vsp - 1] = -a;
            else if (op == 203u) vst[vsp - 1] = ~a;
            else if (op == 204u) vst[vsp - 1] = (a == 0) ? 1 : 0;
            return true;
        }
        if (vsp < 2) return false;
        int64_t b = vst[--vsp], a = vst[vsp - 1], r = 0;
        switch (op) {
            case TK_STAR:    r = a * b; break;
            case TK_SLASH:   r = b ? (a / b) : 0; break;
            case TK_PERCENT: r = b ? (a % b) : 0; break;
            case TK_PLUS:    r = a + b; break;
            case TK_MINUS:   r = a - b; break;
            case TK_SHL:     r = (int64_t)((uint64_t)a << (b & 63)); break;
            case TK_SHR:     r = a >> (b & 63); break;
            case TK_LT:      r = a < b; break;
            case TK_LE:      r = a <= b; break;
            case TK_GT:      r = a > b; break;
            case TK_GE:      r = a >= b; break;
            case TK_EQ:      r = a == b; break;
            case TK_NE:      r = a != b; break;
            case TK_AMP:     r = a & b; break;
            case TK_CARET:   r = a ^ b; break;
            case TK_PIPE:    r = a | b; break;
            case TK_LAND:    r = (a && b) ? 1 : 0; break;
            case TK_LOR:     r = (a || b) ? 1 : 0; break;
            default: return false;
        }
        vst[vsp - 1] = r;
        return true;
    };

    for (uint32_t p = s; p < e; p++) {
        uint8_t k = __ldg(f_kind + p);
        if (expect_val) {
            if (k == TK_INT || k == TK_CHAR) {
                if (vsp >= 32) return -1;
                vst[vsp++] = (int64_t)__ldg(f_val + p);
                expect_val = false;
            } else if (k == TK_LPAREN) {
                if (osp >= 32) return -1;
                ost[osp++] = 0u;
            } else if (k == TK_PLUS || k == TK_MINUS || k == TK_TILDE || k == TK_BANG) {
                if (osp >= 32) return -1;
                ost[osp++] = (k == TK_PLUS) ? 201u : ((k == TK_MINUS) ? 202u : ((k == TK_TILDE) ? 203u : 204u));
            } else if (k == TK_IDENT) {
                int32_t sid = tu_find_sym_ro(env, wave_src, env.sym_hash,
                                             __ldg(f_val + p), f_src + __ldg(f_off + p), __ldg(f_len + p));
                if (sid < 0) return 0; // local/param -> definitely non-const!
                uint8_t sk = __ldg(&env.syms[sid].kind);
                if (sk == SYM_ENUMVAL) {
                    if (vsp >= 32) return -1;
                    vst[vsp++] = env.syms[sid].val;
                    expect_val = false;
                } else if (sk == SYM_FUNC && __ldg(&env.syms[sid].is_inline_asm) == 2 &&
                           p + 1 < e && __ldg(f_kind + p + 1) == TK_LPAREN) {
                    uint32_t rp = dm ? __ldg(dm + p + 1) : UINT32_MAX;
                    if (rp == UINT32_MAX || rp >= e) return -1;
                    if (vsp >= 32) return -1;
                    uint64_t cv = (uint64_t)env.syms[sid].body_start | ((uint64_t)env.syms[sid].body_end << 32);
                    vst[vsp++] = (int64_t)cv;
                    p = rp;
                    expect_val = false;
                } else if (sk == SYM_TYPEDEF) {
                    return -1; // type cast -> fallback
                } else {
                    return 0; // non-const var/func!
                }
            } else if (k == TK_STR || k == TK_INC || k == TK_DEC || k == TK_LBRACE) {
                return 0;
            } else {
                return -1; // sizeof, cast keyword, __builtin_*, etc.
            }
        } else {
            if (k == TK_RPAREN) {
                while (osp > 0 && ost[osp - 1] != 0u) { if (!apply_top()) return -1; }
                if (osp == 0) return -1;
                osp--;
            } else {
                int pr = op_prec(k);
                if (pr > 0) {
                    while (osp > 0 && ost[osp - 1] != 0u && op_prec(ost[osp - 1]) >= pr) {
                        if (!apply_top()) return -1;
                    }
                    if (osp >= 32) return -1;
                    ost[osp++] = k;
                    expect_val = true;
                } else if (k == TK_ARROW || k == TK_DOT || k == TK_LBRACK || k == TK_LPAREN ||
                           k == TK_INC || k == TK_DEC || k == TK_COMMA ||
                           (k >= TK_ASSIGN && k <= TK_OR_ASSIGN)) {
                    return 0;
                } else {
                    return -1; // TK_QUEST, etc.
                }
            }
        }
    }
    if (expect_val) return -1;
    while (osp > 0) {
        if (ost[osp - 1] == 0u) return -1;
        if (!apply_top()) return -1;
    }
    if (vsp != 1) return -1;
    out_val = vst[0];
    return 1;
}

    // Rare fallback wrapper kept __noinline__ so recursive `eval_const_cand_range` never allocates a ConstEval frame!
__device__ __noinline__ bool cand_fallback_const_eval(
    const TokenStreamSoA& fts, TuEnv& env, uint32_t s, uint32_t e, int cdep, int64_t& out_val)
{
    TokCursor rc{&fts, s, e, nullptr};
    ConstEval rev{rc, env, 0, nullptr};
    return rev.check_const_p_range(s, e, cdep, &out_val);
}

// Fast d_match-accelerated constant range evaluator (O(top-level tokens) instead of O(3720 * depth)!):
// Evaluates Linux `cpu_feature_enabled` / `DISABLED_MASK_BIT_SET` / `BUILD_BUG_ON_ZERO` in ~2us instead of 4.8ms!
__device__ bool eval_const_cand_range(
    const TokenStreamSoA& fts, const char* wave_src, TuEnv& env,
    uint32_t s, uint32_t e, int cdep, int64_t& out_val)
{
    const uint8_t*  f_kind = fts.d_kind;
    const uint32_t* f_off  = fts.d_off;
    const uint32_t* f_len  = fts.d_len;
    const uint64_t* f_val  = fts.d_val;
    const char*     f_src  = fts.d_src;
    const uint32_t* dm     = fts.d_match;
    bool invert_res = false;

    while (true) {
        if (cdep > 48 || s >= e || e - s > 16384u) return false;

        // 1. O(1) peel outer matching parentheses using d_match!
        while (s + 1 < e && __ldg(f_kind + s) == TK_LPAREN && __ldg(f_kind + e - 1) == TK_RPAREN) {
            if (dm) {
                uint32_t m = __ldg(dm + s);
                if (m == e - 1) { s++; e--; continue; }
                break;
            }
            int d = 0; bool enc = true;
            for (uint32_t p = s; p < e - 1; p++) {
                uint8_t tk = __ldg(f_kind + p);
                if (tk == TK_LPAREN) d++; else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
            }
            if (enc) { s++; e--; } else break;
        }

        // 2. O(1) fast path for Linux `BUILD_BUG_ON_ZERO(e)` == `(int)sizeof(struct { int : (-!!(e)); })` == 0!
        if (dm && e - s >= 8u) {
            uint32_t ps = s, pe = e;
            if (__ldg(f_kind + ps) == TK_LPAREN && __ldg(f_kind + ps + 1) == TK_INT_KW &&
                __ldg(f_kind + ps + 2) == TK_RPAREN) {
                ps += 3;
                while (ps + 1 < pe && __ldg(f_kind + ps) == TK_LPAREN && __ldg(dm + ps) == pe - 1) { ps++; pe--; }
            }
            if (pe - ps >= 8u && __ldg(f_kind + ps) == TK_SIZEOF &&
                __ldg(f_kind + ps + 1) == TK_LPAREN && __ldg(dm + ps + 1) == pe - 1 &&
                __ldg(f_kind + ps + 2) == TK_STRUCT && __ldg(f_kind + ps + 3) == TK_LBRACE) {
                uint32_t rb = __ldg(dm + ps + 3);
                if (rb == pe - 2 && __ldg(f_kind + ps + 4) == TK_INT_KW &&
                    __ldg(f_kind + ps + 5) == TK_COLON && __ldg(f_kind + rb - 1) == TK_SEMI) {
                    out_val = invert_res ? 1 : 0;
                    return true;
                }
            }
        }

        // 3. O(1) fast path for `__builtin_constant_p(arg)`!
        if (dm && e - s >= 4u && __ldg(f_kind + s) == TK_BUILTIN_CONSTANT_P &&
            __ldg(f_kind + s + 1) == TK_LPAREN && __ldg(dm + s + 1) == e - 1) {
            int64_t dummy = 0;
            int64_t v = eval_const_cand_range(fts, wave_src, env, s + 2, e - 1, cdep + 1, dummy) ? 1 : 0;
            out_val = invert_res ? (v == 0 ? 1 : 0) : v;
            return true;
        }

        // 4. Single O(top-level tokens) scan for `?:`, `||`, `&&`, `&` using O(1) d_match jumps!
        uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
        uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX;
        bool has_top_amp = false;
        {
            int pd = 0, bd = 0, sd = 0, qd = 0;
            for (uint32_t p = s; p < e; p++) {
                uint8_t tk = __ldg(f_kind + p);
                if (tk == TK_LPAREN || tk == TK_LBRACE || tk == TK_LBRACK) {
                    if (dm) {
                        uint32_t m = __ldg(dm + p);
                        if (m != UINT32_MAX && m < e) { p = m; continue; }
                    }
                    if (tk == TK_LPAREN) pd++; else if (tk == TK_LBRACE) bd++; else sd++;
                } else if (tk == TK_RPAREN) pd--;
                else if (tk == TK_RBRACE) bd--;
                else if (tk == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0) {
                    if (tk == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                    else if (tk == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                    else if (tk == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                    else if (tk == TK_LAND && first_land == UINT32_MAX) first_land = p;
                    else if (tk == TK_AMP && p > s) has_top_amp = true;
                }
            }
        }

        // 5. Top-level ternary `C ? T : F`: evaluate ONLY C, then tail-loop into the taken branch!
        if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
            int64_t cv = 0;
            if (!eval_const_cand_range(fts, wave_src, env, s, qpos, cdep + 1, cv)) return false;
            if (cv != 0) {
                if (qpos + 1 == cpos) { out_val = invert_res ? (cv == 0 ? 1 : 0) : cv; return true; }
                s = qpos + 1; e = cpos; cdep++; continue;
            }
            s = cpos + 1; cdep++; continue;
        }

        // 6. Top-level `||` or `&&` (O(top-level tokens) with O(1) d_match jumps!)
        if (first_lor != UINT32_MAX || first_land != UINT32_MAX) {
            uint8_t want = (first_lor != UINT32_MAX) ? TK_LOR : TK_LAND;
            uint32_t seg_s = s;
            uint32_t p = (want == TK_LOR) ? first_lor : first_land;
            bool all_const = true, all_pure = true;
            int pd = 0, bd = 0, sd = 0;
            while (true) {
                int64_t sv = 0;
                if (eval_const_cand_range(fts, wave_src, env, seg_s, p, cdep + 1, sv)) {
                    if (want == TK_LOR  && sv != 0 && all_pure) { out_val = invert_res ? 0 : 1; return true; }
                    if (want == TK_LAND && sv == 0 && all_pure) { out_val = invert_res ? 1 : 0; return true; }
                } else {
                    all_const = false;
                    if (all_pure) {
                        for (uint32_t q = seg_s; q < p; q++) {
                            uint8_t qk = __ldg(f_kind + q);
                            if (qk == TK_INC || qk == TK_DEC || qk == TK_ASM || qk == TK_LBRACE ||
                                (qk >= TK_ASSIGN && qk <= TK_OR_ASSIGN) ||
                                (qk == TK_IDENT && q + 1 < p && __ldg(f_kind + q + 1) == TK_LPAREN)) {
                                all_pure = false; break;
                            }
                        }
                    }
                    if (!all_pure) return false;
                }
                if (p >= e) {
                    if (!all_const) return false;
                    int64_t v = (want == TK_LOR) ? 0 : 1;
                    out_val = invert_res ? (v == 0 ? 1 : 0) : v;
                    return true;
                }
                seg_s = p + 1; p = seg_s;
                while (p < e) {
                    uint8_t tk = __ldg(f_kind + p);
                    if (tk == TK_LPAREN || tk == TK_LBRACE || tk == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                        if (tk == TK_LPAREN) pd++; else if (tk == TK_LBRACE) bd++; else sd++;
                    } else if (tk == TK_RPAREN) pd--;
                    else if (tk == TK_RBRACE) bd--;
                    else if (tk == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && tk == want) break;
                    p++;
                }
            }
        }

        // 7. Leading `!` (tail-loop!)
        if (s + 1 < e && __ldg(f_kind + s) == TK_BANG) {
            invert_res = !invert_res;
            s++; cdep++; continue;
        }

        // 8. Out-of-line zero-recursion fast arithmetic path (keeps recursive frame tiny!)
        int64_t v = 0;
        int fast_r = cand_try_fast_arith(f_kind, f_off, f_len, f_val, f_src, dm, wave_src, env, s, e, v);
        if (fast_r == 1) { out_val = invert_res ? (v == 0 ? 1 : 0) : v; return true; }
        if (fast_r == 0 && !has_top_amp) return false;

        // 9. Rare out-of-line fallback to full ConstEval!
        if (!cand_fallback_const_eval(fts, env, s, e, cdep, v)) return false;
        out_val = invert_res ? (v == 0 ? 1 : 0) : v;
        return true;
    }
}

// Stage B (1-thread/block persistent workers on ONLY deduplicated candidates!):
__global__ void k_classify_const_eval(
    TokenStreamSoA ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_const_cands,
    uint32_t n_cands,
    uint32_t* __restrict__ d_next_cand,
    TuEnv* __restrict__ d_envs,
    uint32_t* __restrict__ d_found_cnt,
    uint32_t* __restrict__ d_slow_trace = nullptr)
{
    while (true) {
        uint32_t idx = atomicAdd(d_next_cand, 1u);
        if (idx >= n_cands) break;
        uint32_t jid = d_const_cands[idx];
        const FuncJob& fj = d_flat_raw[jid];
        TuEnv& env = d_envs[fj.tu_id];
        uint32_t sid = fj.sym_id;
        if (sid >= env.max_syms || env.syms[sid].is_inline_asm != 0) continue;

        uint64_t t0 = d_slow_trace ? clock64() : 0ULL;
        const TokenStreamSoA& fts = ts;
        uint32_t body_s = fj.body_start;
        uint32_t body_e = fj.body_end;
        uint32_t tlen   = fj.tok_len;

        uint32_t rs = UINT32_MAX, re = UINT32_MAX;
        if (tlen <= 4096u && __ldg(fts.d_kind + body_s + 1) == TK_RETURN && __ldg(fts.d_kind + body_e - 1) == TK_SEMI) {
            rs = body_s + 2; re = body_e - 1;
        } else if (__ldg(fts.d_kind + body_s + 1) == TK_IF && body_s + 2 < body_e && __ldg(fts.d_kind + body_s + 2) == TK_LPAREN) {
            uint32_t lp = body_s + 2;
            uint32_t rp = fts.d_match ? __ldg(fts.d_match + lp) : UINT32_MAX;
            if (rp == UINT32_MAX || rp >= body_e) {
                int pd = 1; uint32_t q = lp + 1;
                while (q < body_e && pd > 0) {
                    uint8_t k = __ldg(fts.d_kind + q);
                    if (k == TK_LPAREN) pd++; else if (k == TK_RPAREN) { pd--; if (pd == 0) { rp = q; break; } }
                    q++;
                }
            }
            if (rp != UINT32_MAX && rp > lp + 1 && rp + 3 < body_e && __ldg(fts.d_kind + rp + 1) == TK_RETURN) {
                int64_t cond_v = 0;
                if (eval_const_cand_range(fts, ts.d_src, env, lp + 1, rp, 0, cond_v) && cond_v != 0) {
                    uint32_t sp = rp + 2;
                    while (sp < body_e && __ldg(fts.d_kind + sp) != TK_SEMI) sp++;
                    if (sp < body_e && sp > rp + 2 && sp - (rp + 2) <= 256u) { rs = rp + 2; re = sp; }
                }
            }
        }
        if (rs != UINT32_MAX && rs < re) {
            int64_t cv = 0;
            if (eval_const_cand_range(fts, ts.d_src, env, rs, re, 0, cv)) {
                uint32_t vlo = (uint32_t)((uint64_t)cv & 0xFFFFFFFFULL);
                uint32_t vhi = (uint32_t)((uint64_t)cv >> 32);
                env.syms[sid].is_inline_asm = 2;
                env.syms[sid].body_start = vlo;
                env.syms[sid].body_end   = vhi;
                if (d_found_cnt) atomicAdd(d_found_cnt, 1u);
            }
        }
        if (d_slow_trace) {
            uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
            if (kclk > atomicMax(d_slow_trace + 0, kclk)) {
                d_slow_trace[1] = fj.tu_id;
                d_slow_trace[2] = sid;
                d_slow_trace[3] = tlen;
            }
        }
    }
}

// Stage C (ZERO STACK, NO ConstEval, KERNEL-ONLY!): detects `is_inline_asm == 4` on ONLY directly-called live funcs!
__global__ void k_classify_inline4(
    TokenStreamSoA ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_bfs_queue,
    const uint32_t* __restrict__ d_job_alive,
    uint32_t bfs_alive,
    TuEnv* __restrict__ d_envs)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    uint32_t jid = d_bfs_queue[idx];
    if ((d_job_alive[jid] & 4u) == 0u) return; // NEVER directly called!
    const FuncJob& fj = d_flat_raw[jid];
    if (!(fj.func_flags & 128u)) return;
    uint32_t tlen = fj.tok_len;
    if (tlen > 1024u) return;

    TuEnv& env = d_envs[fj.tu_id];
    if (!(env.compile_flags & CF_KERNEL_MODEL)) return;
    uint32_t sid = fj.sym_id;
    uint32_t decl_tid = fj.type_id;
    if (sid >= env.max_syms || env.syms[sid].is_inline_asm != 0 || decl_tid >= env.max_types) return;
    const TypeRec& dt = env.types[decl_tid];
    if (dt.kind != TY_FUNC || dt.is_variadic || ty_is_agg(env.types[dt.base]) ||
        dt.members_count == 0 || dt.members_count > 8) return;

    uint32_t ms = dt.members_start;
    uint32_t np = dt.members_count;
    uint64_t phash[8];
    for (uint32_t pi = 0; pi < np; pi++) {
        if (ms + pi >= env.max_params || ty_is_agg(env.types[env.params[ms + pi].type_id])) return;
        phash[pi] = env.params[ms + pi].name_hash;
    }

    const uint8_t*  f_kind = ts.d_kind;
    const uint32_t* f_off  = ts.d_off;
    const uint32_t* f_len  = ts.d_len;
    const uint64_t* f_val  = ts.d_val;
    const char*     f_src  = ts.d_src;
    uint32_t body_s = fj.body_start;
    uint32_t body_e = fj.body_end;
    uint64_t self_h = env.syms[sid].name_hash;
    uint32_t if_param_mask = 0u;
    bool needs_inline4 = false; // ONLY inline as i4 when body actually has asm / i1 call / guard!

    auto has_sub = [](const char* s, uint32_t n, const char* sub, uint32_t m) -> bool {
        if (m > n) return false;
        for (uint32_t i = 0; i + m <= n; i++) {
            bool ok = true;
            for (uint32_t j = 0; j < m; j++) { if (s[i + j] != sub[j]) { ok = false; break; } }
            if (ok) return true;
        }
        return false;
    };

    for (uint32_t bp = body_s; bp <= body_e; bp++) {
        uint8_t bk = __ldg(f_kind + bp);
        if ((bk == TK_IF || bk == TK_SWITCH) && bp + 1 <= body_e && __ldg(f_kind + bp + 1) == TK_LPAREN) {
            int pd = 1; uint32_t q = bp + 2;
            while (q <= body_e && pd > 0) {
                uint8_t qk = __ldg(f_kind + q);
                if (qk == TK_LPAREN) pd++;
                else if (qk == TK_RPAREN) pd--;
                else if (qk == TK_BUILTIN_CONSTANT_P) if_param_mask = 0xFFu;
                else if (qk == TK_IDENT) {
                    uint64_t qh = __ldg(f_val + q);
                    for (uint32_t pi = 0; pi < np; pi++) {
                        if (phash[pi] != 0 && qh == phash[pi]) { if_param_mask |= (1u << pi); break; }
                    }
                }
                q++;
            }
        } else if (bk == TK_ASM) {
            needs_inline4 = true;
        } else if (bk == TK_GOTO || bk == TK_STATIC ||
                   bk == TK_WHILE || bk == TK_FOR || bk == TK_DO) {
            return;
        } else if (bk == TK_IDENT) {
            uint64_t bh = __ldg(f_val + bp);
            if (bh == self_h) return;
            // For `static inline`, only inline as i4 if it calls an i1 asm helper or a compiletime-assert/bug/overflow/ia32 guard!
            if (!needs_inline4 && bp + 1u <= body_e && __ldg(f_kind + bp + 1u) == TK_LPAREN) {
                uint32_t nl = __ldg(f_len + bp);
                const char* nm = f_src + __ldg(f_off + bp);
                if (has_sub(nm, nl, "assert", 6) || has_sub(nm, nl, "BUG", 3) ||
                    has_sub(nm, nl, "bad_", 4) || has_sub(nm, nl, "overflow", 8) ||
                    has_sub(nm, nl, "panic", 5) || has_sub(nm, nl, "ia32", 4) ||
                    has_sub(nm, nl, "compat", 6) || has_sub(nm, nl, "fortify", 7) ||
                    has_sub(nm, nl, "invalid", 7) || has_sub(nm, nl, "unsup", 5) ||
                    has_sub(nm, nl, "fxsr", 4) || has_sub(nm, nl, "xstate", 6) ||
                    has_sub(nm, nl, "32bit", 5)) {
                    needs_inline4 = true;
                } else {
                    int32_t csid = tu_find_sym_ro(env, f_src, env.sym_hash, bh, nm, nl);
                    if (csid >= 0 && env.syms[csid].is_inline_asm == 1) needs_inline4 = true;
                }
            }
        }
    }
    if (if_param_mask != 0u && needs_inline4) {
        env.syms[sid].is_inline_asm = 4;
        env.syms[sid].body_start = body_s;
        env.syms[sid].body_end   = body_e;
        env.syms[sid].val        = (int64_t)if_param_mask;
    }
}

// ============================================================
// GPU-Parallel Dead `static inline` Function Elimination (BFS)
// ============================================================
// Zero-stack inline function-only hash lookup (raw pointers -> STACK: 0!):
// Skips d_src string fetches for 98% of tokens (locals, typedefs, enums, vars, already-alive calls)!
__global__ void k_reach_expand_block(
    TokenStreamSoA ts,
    FuncJob* __restrict__ d_flat_raw,
    TuEnv* __restrict__ d_envs,
    const uint32_t* __restrict__ d_sym_to_job,
    const uint32_t* __restrict__ d_front_curr,
    uint32_t front_cnt,
    uint32_t* __restrict__ d_job_alive,
    uint32_t* __restrict__ d_bfs_queue,
    uint32_t* __restrict__ d_q_tail,
    uint32_t* __restrict__ d_def_claimed,
    uint32_t* __restrict__ d_live_def_idx,
    uint32_t* __restrict__ d_live_def_cnt,
    uint32_t max_deferred)
{
    uint32_t b = blockIdx.x;
    if (b >= front_cnt) return;
    uint32_t jid = d_front_curr[b];
    const FuncJob fj = d_flat_raw[jid];
    if (fj.body_start + threadIdx.x > fj.body_end) return;

    uint32_t tu_id = fj.tu_id;
    const TuEnv& env = d_envs[tu_id];
    const uint8_t*  f_kind = ts.d_kind;
    const uint32_t* f_off  = ts.d_off;
    const uint32_t* f_len  = ts.d_len;
    const uint64_t* f_val  = ts.d_val;
    const char*     f_src  = ts.d_src;
    const uint32_t* my_s2j = d_sym_to_job + env.sym_base;
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    const int32_t* sym_hash = env.sym_hash;
    const SymRec*  syms     = env.syms;
    uint32_t bs = fj.body_start;
    uint32_t be = fj.body_end;

    // Lazy Phase 3B-Func self-claim: every BFS-alive function claims its DeferredFuncDecl (or syncs on-demand tid)!
    if (threadIdx.x == 0u && fj.sym_id < nsyms) {
        const SymRec& self_s = syms[fj.sym_id];
        if (self_s.type_id == UINT32_MAX && self_s.kind == SYM_FUNC && d_def_claimed) {
            uint32_t didx = (uint32_t)self_s.val;
            if (didx < max_deferred) {
                uint32_t w = didx >> 5, bit = 1u << (didx & 31u);
                if ((__ldg(d_def_claimed + w) & bit) == 0u &&
                    (atomicOr(d_def_claimed + w, bit) & bit) == 0u) {
                    uint32_t pos = atomicAdd(d_live_def_cnt, 1u);
                    if (pos < max_deferred) d_live_def_idx[pos] = didx;
                }
            }
        } else if (fj.type_id == 0u && self_s.type_id != UINT32_MAX) {
            d_flat_raw[jid].type_id = self_s.type_id;
        }
    }

    for (uint32_t p = bs + threadIdx.x; p <= be; p += blockDim.x) {
        uint8_t tk = __ldg(f_kind + p);
        uint64_t h = 0ULL;
        uint32_t len = 0u;
        const char* tname = nullptr;
        bool is_builtin_fn = false;
        if (tk == TK_IDENT) {
            if (p > bs) {
                uint8_t prev = __ldg(f_kind + p - 1);
                if (prev == TK_DOT || prev == TK_ARROW) continue;
            }
            h   = __ldg(f_val + p);
            len = __ldg(f_len + p);
        } else if (tk == TK_BUILTIN_MEMCPY || tk == TK_BUILTIN_MEMSET ||
                   tk == TK_BUILTIN_MEMMOVE || tk == TK_BUILTIN_MEMCMP || tk == TK_BUILTIN_STRLEN) {
            // ParseIR lowers __builtin_mem*/str* via tu_find_sym("memcpy"/etc.) -> claim its deferred signature!
            static constexpr uint64_t H_MEMCPY  = decl_fnv1a_cstr("memcpy");
            static constexpr uint64_t H_MEMSET  = decl_fnv1a_cstr("memset");
            static constexpr uint64_t H_MEMMOVE = decl_fnv1a_cstr("memmove");
            static constexpr uint64_t H_MEMCMP  = decl_fnv1a_cstr("memcmp");
            static constexpr uint64_t H_STRLEN  = decl_fnv1a_cstr("strlen");
            h     = (tk == TK_BUILTIN_MEMCPY) ? H_MEMCPY : (tk == TK_BUILTIN_MEMSET) ? H_MEMSET :
                    (tk == TK_BUILTIN_MEMMOVE) ? H_MEMMOVE : (tk == TK_BUILTIN_MEMCMP) ? H_MEMCMP : H_STRLEN;
            len   = (tk == TK_BUILTIN_MEMMOVE) ? 7u : 6u;
            tname = (tk == TK_BUILTIN_MEMCPY) ? "memcpy" : (tk == TK_BUILTIN_MEMSET) ? "memset" :
                    (tk == TK_BUILTIN_MEMMOVE) ? "memmove" : (tk == TK_BUILTIN_MEMCMP) ? "memcmp" : "strlen";
            is_builtin_fn = true;
        } else {
            continue;
        }
        int32_t cur  = __ldg(sym_hash + (uint32_t)(h & (TU_SYM_HASH_CAP - 1u)));
        int steps = 0;
        while (cur >= 0 && (uint32_t)cur < nsyms && steps++ < 4096) {
            const SymRec& s = syms[cur];
            if (s.name_hash == h && s.name_len == len) {
                uint32_t tjid = __ldg(my_s2j + cur);
                bool is_def_proto = (tjid == UINT32_MAX) && (s.kind == SYM_FUNC) && (s.type_id == UINT32_MAX) && (d_def_claimed != nullptr);
                if (tjid != UINT32_MAX || is_def_proto) {
                    bool is_direct_call = is_builtin_fn || (p + 1 <= be && __ldg(f_kind + p + 1) == TK_LPAREN);
                    if (tjid != UINT32_MAX && is_direct_call && (d_job_alive[tjid] & 5u) == 5u) break;
                    if (is_def_proto) {
                        uint32_t didx = (uint32_t)s.val;
                        if (didx < max_deferred && (__ldg(d_def_claimed + (didx >> 5)) & (1u << (didx & 31u))) != 0u) break;
                    }
                    const char* sname = tu_str_ptr(env, ts.d_src, s.name_off);
                    const char* cmp_t = is_builtin_fn ? tname : (f_src + __ldg(f_off + p));
                    if (dev_streq(sname, len, cmp_t, len)) {
                        if (tjid != UINT32_MAX) {
                            if (is_direct_call) {
                                if ((d_job_alive[tjid] & 4u) == 0u) atomicOr(&d_job_alive[tjid], 4u);
                            } else {
                                if (env.syms[cur].is_referenced == 0) {
                                    d_envs[tu_id].syms[cur].is_referenced = 1;
                                }
                            }
                            if ((d_job_alive[tjid] & 1u) == 0u && (atomicOr(&d_job_alive[tjid], 1u) & 1u) == 0u) {
                                uint32_t pos = atomicAdd(d_q_tail, 1u);
                                d_bfs_queue[pos] = tjid;
                            }
                        } else {
                            uint32_t didx = (uint32_t)s.val;
                            if (didx < max_deferred) {
                                uint32_t w = didx >> 5, bit = 1u << (didx & 31u);
                                if ((atomicOr(d_def_claimed + w, bit) & bit) == 0u) {
                                    uint32_t pos = atomicAdd(d_live_def_cnt, 1u);
                                    if (pos < max_deferred) d_live_def_idx[pos] = didx;
                                }
                            }
                        }
                        break;
                    }
                }
            }
            cur = s.next_hash;
        }
    }
}

__global__ void k_reach_prune_and_count(
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_raw_tu_off,
    const uint32_t* __restrict__ d_raw_tu_cnt,
    uint32_t num_tus,
    TuEnv* __restrict__ d_envs,
    uint32_t* __restrict__ d_job_alive,
    uint32_t* __restrict__ d_live_tu_cnt)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;
    uint32_t rs  = d_raw_tu_off[tu];
    uint32_t rc  = d_raw_tu_cnt[tu];
    TuEnv& env   = d_envs[tu];
    __shared__ uint32_t s_cnt;
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();
    uint32_t local = 0u;
    for (uint32_t i = tid; i < rc; i += 256u) {
        uint32_t jid = rs + i;
        uint32_t alive = d_job_alive[jid];
        uint32_t sid = d_flat_raw[jid].sym_id;
        if (alive & 1u) {
            bool is_inline_only = ((d_flat_raw[jid].func_flags & 2u) != 0) && (env.syms[sid].is_referenced == 0);
            if (!is_inline_only) {
                d_job_alive[jid] = 2u; // mark standalone live for zero-env coalesced compaction!
                local++;
            } else {
                env.syms[sid].linkage = LINK_LOCAL;
                env.syms[sid].is_defined = 0;
            }
        } else {
            env.syms[sid].linkage = LINK_LOCAL;
            env.syms[sid].is_defined = 0;
        }
    }
    // Warp-shuffle reduce before block atomicAdd
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(0xFFFFFFFFu, local, off);
    if ((tid & 31u) == 0u && local > 0u) atomicAdd(&s_cnt, local);
    __syncthreads();
    if (tid == 0u) d_live_tu_cnt[tu] = s_cnt;
}

// 256-Thread Block-Parallel Order-Preserving Compaction (replaces 1-thread/TU serial loop!)
// Reads ONLY coalesced d_job_alive[rs+i] == 2u (zero d_envs random accesses -> 40x faster!)
__global__ void k_reach_compact_live(
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_raw_tu_off,
    const uint32_t* __restrict__ d_raw_tu_cnt,
    const uint32_t* __restrict__ d_live_tu_off,
    const uint32_t* __restrict__ d_live_tu_cnt,
    uint32_t num_tus,
    const uint32_t* __restrict__ d_job_alive,
    TuDesc* __restrict__ d_tus,
    FuncJob* __restrict__ d_live_jobs,
    uint32_t* __restrict__ d_sort_keys,
    uint32_t* __restrict__ d_sort_vals)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid  = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid  = tid >> 5;

    uint32_t rs = d_raw_tu_off[tu];
    uint32_t rc = d_raw_tu_cnt[tu];
    uint32_t dst_cur = d_live_tu_off[tu];
    uint32_t lcnt    = d_live_tu_cnt[tu];
    if (tid == 0u) {
        d_tus[tu].func_start = dst_cur;
        d_tus[tu].func_count = lcnt;
    }
    if (lcnt == 0u) return;

    __shared__ uint32_t s_warp[8];
    for (uint32_t base = 0u; base < rc; base += 256u) {
        uint32_t i = base + tid;
        bool keep = (i < rc) && (__ldg(d_job_alive + rs + i) == 2u);
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        uint32_t lane_off = (uint32_t)__popc(mask & ((1u << lane) - 1u));
        if (lane == 31u) s_warp[wid] = (uint32_t)__popc(mask);
        __syncthreads();
        if (wid == 0u) {
            uint32_t wv = (lane < 8u) ? s_warp[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wv, off);
                if (lane >= (uint32_t)off) wv += n;
            }
            if (lane < 8u) s_warp[lane] = wv;
        }
        __syncthreads();
        uint32_t w_off = (wid > 0u) ? s_warp[wid - 1u] : 0u;
        uint32_t chunk_tot = s_warp[7];
        if (keep) {
            uint32_t dst = dst_cur + w_off + lane_off;
            FuncJob fj = d_flat_raw[rs + i];
            d_live_jobs[dst] = fj;
            d_sort_keys[dst] = fj.tok_len;
            d_sort_vals[dst] = dst;
        }
        dst_cur += chunk_tot;
        __syncthreads();
    }
}

// ============================================================
// Cross-TU GPU Identical-Function Deduplication (GPU ICF of static inline functions)
// ============================================================
struct IcfHtEntry {
    uint64_t key_lo; // 0 = empty
    uint64_t key_hi;
    uint32_t canon_jid;
    uint32_t pad;
};
static constexpr uint32_t ICF_HT_CAP = 131072u; // power of 2 (3 MB in VRAM)

__device__ __forceinline__ void icf_mix(uint64_t& h0, uint64_t& h1, uint64_t v) {
    h0 ^= v;
    h0 *= 1099511628211ULL;
    h1 ^= (v + 0x9e3779b97f4a7c15ULL);
    h1 = (h1 ^ (h1 >> 30)) * 0xbf58476d1ce4e5b9ULL;
}

__device__ inline bool icf_hash_type_deep(
    const TuEnv& env, uint32_t tid, int depth, uint64_t& h0, uint64_t& h1)
{
    if (tid >= env.max_types || depth > 2) return false;
    const TypeRec& t = env.types[tid];
    uint64_t meta = ((uint64_t)t.kind) | ((uint64_t)t.is_unsigned << 8) |
                    ((uint64_t)t.addr_space << 16) | ((uint64_t)t.is_variadic << 24) |
                    ((uint64_t)t.size << 32);
    icf_mix(h0, h1, meta);
    icf_mix(h0, h1, ((uint64_t)t.align << 32) | (uint64_t)t.members_count);
    if (t.kind == TY_PTR) {
        return icf_hash_type_deep(env, t.base, depth + 1, h0, h1);
    }
    if (t.kind == TY_ARRAY) {
        icf_mix(h0, h1, (uint64_t)t.array_len ^ 0xA11AULL);
        return icf_hash_type_deep(env, t.base, depth + 1, h0, h1);
    }
    if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
        if (t.members_count > 48u || t.size == 0u) return false;
        if (t.members_start + t.members_count > env.max_fields) return false;
        for (uint32_t i = 0; i < t.members_count; i++) {
            const FieldRec& f = env.fields[t.members_start + i];
            icf_mix(h0, h1, f.name_hash);
            uint64_t fm = ((uint64_t)f.offset) | ((uint64_t)f.bit_offset << 32) | ((uint64_t)f.bit_width << 48);
            icf_mix(h0, h1, fm);
            if (!icf_hash_type_deep(env, f.type_id, depth + 1, h0, h1)) return false;
        }
        return true;
    }
    if (t.kind == TY_FUNC) return false;
    return true;
}

__device__ inline bool icf_hash_func_sig(const TuEnv& env, uint32_t ftid, uint64_t& h0, uint64_t& h1) {
    if (ftid >= env.max_types) return false;
    const TypeRec& ft = env.types[ftid];
    if (ft.kind != TY_FUNC || ft.members_count > 12u) return false;
    if (ft.members_start + ft.members_count > env.max_params) return false;
    icf_mix(h0, h1, ((uint64_t)ft.is_variadic << 16) | (uint64_t)ft.members_count | 0xF0C00000ULL);
    if (!icf_hash_type_deep(env, ft.base, 0, h0, h1)) return false;
    for (uint32_t i = 0; i < ft.members_count; i++) {
        if (!icf_hash_type_deep(env, env.params[ft.members_start + i].type_id, 0, h0, h1)) return false;
    }
    return true;
}

__device__ inline bool icf_compute_key(
    const TokenStreamSoA& ts,
    const TuEnv* __restrict__ d_envs,
    const FuncJob& fj,
    uint64_t& out_lo,
    uint64_t& out_hi)
{
    const TuEnv& env = d_envs[fj.tu_id];
    // A `static inline` function: fingerprint of its signature, tokens and symbols. Those of other files can have other numbers,
    // so their names count, and calls of external or static functions and global variables are fine.
    if (!(fj.func_flags & 1u) || fj.tok_len < 4u || fj.tok_len > 2048u) return false;
    if (fj.type_id >= env.max_types) return false;
    const TypeRec& ft = env.types[fj.type_id];
    if (ft.kind != TY_FUNC || ft.is_variadic || ft.members_count > 12u) return false;
    if (ft.members_start + ft.members_count > env.max_params) return false;

    uint64_t h0 = 14695981039346656037ULL;
    uint64_t h1 = 0x243f6a8885a308d3ULL;
    icf_mix(h0, h1, (uint64_t)env.compile_flags);
    icf_mix(h0, h1, (uint64_t)fj.tok_len);
    if (!icf_hash_type_deep(env, ft.base, 0, h0, h1)) return false;

    uint64_t phash[12];
    uint32_t np = ft.members_count;
    for (uint32_t i = 0; i < np; i++) {
        const FuncParamRec& pr = env.params[ft.members_start + i];
        phash[i] = pr.name_hash;
        icf_mix(h0, h1, pr.name_hash);
        if (!icf_hash_type_deep(env, pr.type_id, 0, h0, h1)) return false;
    }

    uint32_t bs = fj.body_start, be = fj.body_end;
    uint8_t prev_k = 0;
    for (uint32_t p = bs; p <= be; p++) {
        uint8_t k = __ldg(ts.d_kind + p);
        if (k == TK_ASM || k == TK_STATIC || k == TK_STR ||
            k == TK_ENUM || k == TK_TYPEOF || k == TK_GENERIC) {
            return false;
        }
        if (k == TK_STRUCT || k == TK_UNION) {
            if (p + 1u <= be && __ldg(ts.d_kind + p + 1u) == TK_IDENT &&
                !(p + 2u <= be && __ldg(ts.d_kind + p + 2u) == TK_LBRACE)) {
                uint32_t toff = __ldg(ts.d_off + p + 1u), tlen = __ldg(ts.d_len + p + 1u);
                uint64_t th = __ldg(ts.d_val + p + 1u);
                int32_t tsid = tu_find_sym_ro(env, ts.d_src, env.tag_hash, th, ts.d_src + toff, tlen);
                if (tsid < 0) return false;
                icf_mix(h0, h1, ((uint64_t)k << 56) ^ th);
                if (!icf_hash_type_deep(env, env.syms[tsid].type_id, 0, h0, h1)) return false;
                p++;
                prev_k = TK_IDENT;
                continue;
            }
            return false;
        }
        uint64_t tv = (k == TK_INT || k == TK_CHAR || k == TK_IDENT) ? __ldg(ts.d_val + p) : 0ULL;
        icf_mix(h0, h1, ((uint64_t)k << 56) ^ tv);
        if (k == TK_FLOAT) {
            uint32_t off = __ldg(ts.d_off + p), len = __ldg(ts.d_len + p);
            icf_mix(h0, h1, fnv1a_hash(ts.d_src + off, len));
        } else if (k == TK_IDENT && prev_k != TK_DOT && prev_k != TK_ARROW) {
            bool is_param = false;
            for (uint32_t i = 0; i < np; i++) {
                if (phash[i] == tv && tv != 0ULL) { is_param = true; break; }
            }
            if (!is_param) {
                uint32_t off = __ldg(ts.d_off + p), len = __ldg(ts.d_len + p);
                int32_t sid = tu_find_sym_ro(env, ts.d_src, env.sym_hash, tv, ts.d_src + off, len);
                if (sid >= 0) {
                    const SymRec& sr = env.syms[sid];
                    if (sr.kind == SYM_ENUMVAL) {
                        icf_mix(h0, h1, (uint64_t)sr.val ^ 0xE11EULL);
                    } else if (sr.kind == SYM_TYPEDEF) {
                        if (!icf_hash_type_deep(env, sr.type_id, 0, h0, h1)) return false;
                    } else if (sr.kind == SYM_FUNC) {
                        if (sr.is_inline_asm == 1 || sr.is_inline_asm == 4) return false;
                        uint64_t fmeta = ((uint64_t)sr.is_inline_asm << 16) | ((uint64_t)sr.linkage << 8) |
                                         ((sr.is_defined && sr.section != SEC_UNDEF) ? 1ULL : 0ULL) | 0xF1000000ULL | ((uint64_t)(sr.marks & SM_NORETURN) << 32);
                        icf_mix(h0, h1, fmeta);
                        icf_mix(h0, h1, sr.name_hash ^ ((uint64_t)sr.name_len << 48));
                        if (sr.is_inline_asm == 2) {
                            icf_mix(h0, h1, ((uint64_t)sr.body_end << 32) | (uint64_t)sr.body_start);
                        }
                        if (sr.is_inline_asm != 3) {
                            if (!icf_hash_func_sig(env, sr.type_id, h0, h1)) return false;
                        }
                    } else if (sr.kind == SYM_VAR) {
                        if (sr.type_id >= env.max_types || env.types[sr.type_id].addr_space != 0) return false;
                        uint64_t vmeta = ((uint64_t)sr.linkage << 8) |
                                         ((sr.is_defined && sr.section != SEC_UNDEF) ? 1ULL : 0ULL) | 0xB1000000ULL;
                        icf_mix(h0, h1, vmeta);
                        icf_mix(h0, h1, sr.name_hash ^ ((uint64_t)sr.name_len << 48));
                        if (!icf_hash_type_deep(env, sr.type_id, 0, h0, h1)) return false;
                    } else {
                        return false;
                    }
                }
            }
        }
        prev_k = k;
    }

    out_lo = h0 | 1ULL;
    out_hi = h1;
    return true;
}

__global__ void k_icf_claim(
    TokenStreamSoA ts,
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    uint32_t total_funcs,
    IcfHtEntry* __restrict__ d_ht,
    uint64_t* __restrict__ d_job_keys) // [2 * jid] = key_lo, [2 * jid + 1] = key_hi (0 = ineligible)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    uint64_t klo = 0ULL, khi = 0ULL;
    const FuncJob fj = d_jobs[jid];
    if (!(fj.func_flags & 1u) || !icf_compute_key(ts, d_envs, fj, klo, khi)) {
        d_job_keys[jid * 2u] = 0ULL;
        return;
    }
    d_job_keys[jid * 2u]      = klo;
    d_job_keys[jid * 2u + 1u] = khi;

    uint32_t slot = (uint32_t)((klo ^ (klo >> 32) ^ khi) & (ICF_HT_CAP - 1u));
    for (int pr = 0; pr < 32; pr++) {
        uint64_t prev = (uint64_t)atomicCAS((unsigned long long*)&d_ht[slot].key_lo, 0ULL, (unsigned long long)klo);
        if (prev == 0ULL) {
            d_ht[slot].key_hi    = khi;
            d_ht[slot].canon_jid = jid;
            return;
        }
        if (prev == klo) return; // someone already claimed this key_lo; Pass 2 verifies key_hi!
        slot = (slot + 1u) & (ICF_HT_CAP - 1u);
    }
}

__global__ void k_icf_assign(
    FuncJob* __restrict__ d_jobs,
    uint32_t total_funcs,
    const IcfHtEntry* __restrict__ d_ht,
    const uint64_t* __restrict__ d_job_keys,
    uint32_t* __restrict__ d_job_par_id,
    uint32_t* __restrict__ d_icf_canon,
    uint8_t* __restrict__ d_icf_has_dup,
    uint32_t* __restrict__ d_icf_stats) // [0]: duplicates, [1]: of these, compiled on their own after all
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    d_icf_canon[jid] = UINT32_MAX;
    uint64_t klo = d_job_keys[jid * 2u];
    if (klo == 0ULL) return;
    uint64_t khi = d_job_keys[jid * 2u + 1u];

    uint32_t slot = (uint32_t)((klo ^ (klo >> 32) ^ khi) & (ICF_HT_CAP - 1u));
    for (int pr = 0; pr < 32; pr++) {
        uint64_t hlo = d_ht[slot].key_lo;
        if (hlo == 0ULL) return;
        if (hlo == klo && d_ht[slot].key_hi == khi) {
            uint32_t cid = d_ht[slot].canon_jid;
            if (cid != jid && cid < total_funcs) {
                d_icf_canon[jid] = cid;
                d_jobs[jid].func_flags |= 512u; // FJ_ICF_DUP
                d_job_par_id[jid] = 0xFFFFFFFDu;
                d_icf_has_dup[cid] = 1u;
                atomicAdd(&d_icf_stats[0], 1u);
            }
            return;
        }
        slot = (slot + 1u) & (ICF_HT_CAP - 1u);
    }
}

__global__ void k_icf_verify_canons(
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    const uint8_t* __restrict__ d_icf_has_dup,
    uint8_t* __restrict__ d_icf_ok,
    uint32_t total_funcs)
{
    uint32_t wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t stride = (gridDim.x * blockDim.x) >> 5;
    for (uint32_t cid = wid; cid < total_funcs; cid += stride) {
        if (!d_icf_has_dup[cid]) continue;
        const FuncJob& fj = d_jobs[cid];
        const TuEnv& env = d_envs[fj.tu_id];
        const IrFuncMeta fm = d_meta[cid];
        uint32_t bad = (fj.error_code != 0 || fm.ir_len == 0u) ? 1u : 0u;
        uint32_t remap = 0u;
        const IrOp* ops = d_ir_arena + fm.ir_off;
        for (uint32_t k = lane; k < fm.ir_len && !bad; k += 32u) {
            const IrOp o = ops[k];
            if (o.op == IR_INLINE_ASM || o.op == IR_CLABEL || o.op == IR_ASM_BARRIER) {
                bad = 1u;
            } else if (o.op == IR_LEA_RIP_RELOC) {
                if (o.r2 != REL_SYM) {
                    bad = 1u; // rodata / data / bss offset is TU-local!
                } else {
                    uint32_t sid = (uint32_t)o.imm;
                    if (sid >= env.num_syms) bad = 1u;
                    else remap = 1u;
                }
            } else if (ir_refs_sym(o.op, o.r2)) {
                uint32_t sid = (uint32_t)o.imm;
                if (sid >= env.num_syms) bad = 1u;
                else remap = 1u;
            }
        }
        bool any_bad   = (__ballot_sync(0xFFFFFFFFu, bad != 0u) != 0u);
        bool any_remap = (__ballot_sync(0xFFFFFFFFu, remap != 0u) != 0u);
        if (lane == 0u) d_icf_ok[cid] = any_bad ? 0u : (any_remap ? 2u : 1u);
    }
}

#include "gpu_ir_flow.hpp"

__global__ void k_icf_resolve_dups(
    const char* __restrict__ d_src,
    const TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    IrFuncMeta* __restrict__ d_meta,
    const uint32_t* __restrict__ d_icf_canon,
    const uint8_t* __restrict__ d_icf_ok,
    uint32_t* __restrict__ d_icf_fb,
    uint32_t* __restrict__ d_icf_fb_cnt,
    uint32_t total_funcs)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    FuncJob& fj = d_jobs[jid];
    if (!(fj.func_flags & 512u)) return;
    uint32_t cid = d_icf_canon[jid];
    uint8_t ok = (cid < total_funcs) ? d_icf_ok[cid] : 0u;
    if (ok == 1u) {
        d_meta[jid] = d_meta[cid];
        return;
    }
    if (ok == 2u) {
        // Verify every sym_id referenced by canonical IR resolves with matching linkage in dup TU!
        const TuEnv& dup_env = d_envs[fj.tu_id];
        const TuEnv& can_env = d_envs[d_jobs[cid].tu_id];
        bool is_kern = (dup_env.compile_flags & CF_KERNEL_MODEL) != 0;
        const IrFuncMeta fm = d_meta[cid];
        const IrOp* ops = d_ir_arena + fm.ir_off;
        bool all_ok = true;
        for (uint32_t k = 0; k < fm.ir_len; k++) {
            const IrOp o = ops[k];
            if (ir_refs_sym(o.op, o.r2)) {
                uint32_t csid = (uint32_t)o.imm;
                int32_t dsid = icf_remap_sym(can_env, dup_env, d_src, csid);
                if (dsid < 0) { all_ok = false; break; }
                if (!is_kern && o.op != IR_CALL_SYM) {
                    const SymRec& csr = can_env.syms[csid];
                    const SymRec& dsr = dup_env.syms[dsid];
                    bool c_loc = (csr.linkage == LINK_STATIC || (csr.is_defined && csr.section != SEC_UNDEF));
                    bool d_loc = (dsr.linkage == LINK_STATIC || (dsr.is_defined && dsr.section != SEC_UNDEF));
                    if (c_loc != d_loc) { all_ok = false; break; }
                }
            }
        }
        if (all_ok) {
            d_meta[jid] = fm;
            return;
        }
    }
    fj.func_flags &= ~512u;
    uint32_t pos = atomicAdd(d_icf_fb_cnt, 1u);
    d_icf_fb[pos] = jid;
}

__global__ void k_icf_mark_keep(
    FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_icf_canon,
    uint32_t total_funcs)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    uint32_t fl = d_jobs[jid].func_flags;
    if ((fl & 512u) && (fl & 4u)) {
        uint32_t cid = d_icf_canon[jid];
        if (cid < total_funcs) atomicOr(&d_jobs[cid].func_flags, 1024u); // FJ_ICF_KEEP_IR
    }
}

__global__ void k_icf_scatter_code(
    const char* __restrict__ d_src,
    const TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    IrFuncMeta* __restrict__ d_meta,
    const uint32_t* __restrict__ d_icf_canon,
    const uint8_t* __restrict__ d_icf_ok,
    RelocRec* __restrict__ d_reloc_arena,
    uint32_t* __restrict__ d_reloc_bump,
    uint32_t reloc_arena_cap,
    uint32_t total_funcs)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    FuncJob& fj = d_jobs[jid];
    if ((fj.func_flags & 512u) && !(fj.func_flags & 16u)) {
        uint32_t cid = d_icf_canon[jid];
        const FuncJob& cj = d_jobs[cid];
        fj.code_off    = cj.code_off;
        fj.code_len    = cj.code_len;
        fj.error_code  = cj.error_code;
        d_meta[jid].used_callee_mask = d_meta[cid].used_callee_mask;
        for (uint32_t r = 0; r < NUM_CALLEE_SAVED; r++) d_meta[jid].callee_slot[r] = d_meta[cid].callee_slot[r];
        if (d_icf_ok[cid] == 2u && cj.reloc_count > 0u) {
            uint32_t roff = atomicAdd(d_reloc_bump, cj.reloc_count);
            if (roff + cj.reloc_count <= reloc_arena_cap) {
                const TuEnv& dup_env = d_envs[fj.tu_id];
                const TuEnv& can_env = d_envs[cj.tu_id];
                for (uint32_t r = 0; r < cj.reloc_count; r++) {
                    RelocRec rr = d_reloc_arena[cj.reloc_off + r];
                    if (rr.target_kind == REL_SYM) {
                        int32_t dsid = icf_remap_sym(can_env, dup_env, d_src, rr.target_id);
                        if (dsid >= 0) rr.target_id = (uint32_t)dsid;
                    }
                    d_reloc_arena[roff + r] = rr;
                }
                fj.reloc_off   = roff;
                fj.reloc_count = cj.reloc_count;
            } else {
                fj.reloc_off   = 0;
                fj.reloc_count = 0;
                fj.error_code  = -99;
            }
        } else {
            fj.reloc_off   = cj.reloc_off;
            fj.reloc_count = cj.reloc_count;
        }
    }
}

__global__ void k_icf_clear_dead_canons(
    FuncJob* __restrict__ d_jobs,
    IrFuncMeta* __restrict__ d_meta,
    uint32_t total_funcs)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    FuncJob& fj = d_jobs[jid];
    if ((fj.func_flags & 16u) && (fj.func_flags & 1024u)) {
        fj.code_len = 0;
        fj.reloc_count = 0;
        d_meta[jid].ir_len = 0;
    }
}

// Kernel D1: Zero-Divergence 1-Warp-Per-Function Parser -> Compact Flat IR Arena!
// Launched as <<<min(total_funcs, 640), 1>>> (up to 640 independent warps across 40 SMs = 16 blocks/SM, ZERO divergence!).
// Warp-cooperative ballot-accelerated `(` <-> `)` and `[` <-> `]` matcher for all live functions!
// Populates `ts.d_match` in <0.4ms so O(1) paren peeling, const_memo, & paren fast-paths fire!
__global__ void k_match_func_parens(
    TokenStreamSoA ts,
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const uint32_t* __restrict__ d_job_par_id,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,
    uint32_t* __restrict__ d_wave_has_asm)
{
    __shared__ uint32_t s_pstack[4][128];
    __shared__ uint32_t s_bstack[4][64];
    uint32_t wid  = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t* pstk = s_pstack[wid];
    uint32_t* bstk = s_bstack[wid];

    while (true) {
        uint32_t slot = 0u;
        if (lane == 0u) slot = atomicAdd(d_next_job, 1u);
        slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
        if (slot >= num_jobs) break;
        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
        const FuncJob fj = d_jobs[jid];
        const uint8_t* kinds = ts.d_kind;
        uint32_t*      match = ts.d_match;
        uint32_t bs = fj.body_start;
        uint32_t be = fj.body_end;
        if (!match || bs >= be) continue;

        int psp = 0, bsp = 0;
        for (uint32_t base = bs; base <= be; base += 32u) {
            uint32_t p = base + lane;
            uint8_t k = (p <= be) ? __ldg(kinds + p) : 0u;
            uint32_t lp_mask = __ballot_sync(0xFFFFFFFFu, k == TK_LPAREN);
            uint32_t rp_mask = __ballot_sync(0xFFFFFFFFu, k == TK_RPAREN);
            uint32_t p_mask  = lp_mask | rp_mask;
            uint32_t lb_mask = __ballot_sync(0xFFFFFFFFu, k == TK_LBRACK);
            uint32_t rb_mask = __ballot_sync(0xFFFFFFFFu, k == TK_RBRACK);
            uint32_t b_mask  = lb_mask | rb_mask;
            if (d_wave_has_asm && __any_sync(0xFFFFFFFFu, k == TK_ASM)) {
                if (lane == 0u) atomicOr(d_wave_has_asm, 1u);
            }
            if (lane == 0u) {
                while (p_mask) {
                    int bit = __ffs(p_mask) - 1;
                    p_mask &= (p_mask - 1u);
                    uint32_t idx = base + (uint32_t)bit;
                    if (lp_mask & (1u << bit)) {
                        if (psp < 128) pstk[psp] = idx;
                        psp++;
                    } else if (psp > 0) {
                        psp--;
                        if (psp < 128) {
                            uint32_t lp = pstk[psp];
                            match[lp]  = idx;
                            match[idx] = lp;
                        }
                    }
                }
                while (b_mask) {
                    int bit = __ffs(b_mask) - 1;
                    b_mask &= (b_mask - 1u);
                    uint32_t idx = base + (uint32_t)bit;
                    if (lb_mask & (1u << bit)) {
                        if (bsp < 64) bstk[bsp] = idx;
                        bsp++;
                    } else if (bsp > 0) {
                        bsp--;
                        if (bsp < 64) {
                            uint32_t lb = bstk[bsp];
                            match[lb]  = idx;
                            match[idx] = lb;
                        }
                    }
                }
            }
        }
    }
}

// Match `(` <-> `)` & `[` <-> `]` for pruned inline-only helpers (`is_inline_asm == 1`) that get inlined into callers!
// Runs ONLY on `bfs_alive` functions (~55K instead of 3.04M)!
__global__ void k_match_inline_helper_parens(
    TokenStreamSoA ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_bfs_queue,
    uint32_t bfs_alive,
    uint32_t* __restrict__ d_wave_has_asm)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    uint32_t jid = d_bfs_queue[idx];
    const FuncJob fj = d_flat_raw[jid];
    if (!(fj.func_flags & 2u)) return; // only pruned inline-only helpers (standalone live funcs matched above!)
    const uint8_t* kinds = ts.d_kind;
    uint32_t*      match = ts.d_match;
    uint32_t bs = fj.body_start, be = fj.body_end;
    if (!match || bs >= be) return;
    uint32_t pstk[64], bstk[32];
    int psp = 0, bsp = 0;
    for (uint32_t p = bs; p <= be; p++) {
        uint8_t k = __ldg(kinds + p);
        if (k == TK_ASM && d_wave_has_asm) atomicOr(d_wave_has_asm, 1u);
        if (k == TK_LPAREN) { if (psp < 64) pstk[psp] = p; psp++; }
        else if (k == TK_RPAREN && psp > 0) { psp--; if (psp < 64) { uint32_t lp = pstk[psp]; match[lp] = p; match[p] = lp; } }
        else if (k == TK_LBRACK) { if (bsp < 32) bstk[bsp] = p; bsp++; }
        else if (k == TK_RBRACK && bsp > 0) { bsp--; if (bsp < 32) { uint32_t lb = bstk[bsp]; match[lb] = p; match[p] = lb; } }
    }
}

// Puts the code of the tasks that other workers took into the holes of their functions, see gpu_fork.hpp. One group for each
// function. A function with a task that failed is compiled again by one worker, which also finds out the error.
struct ForkNode { uint32_t ir_off, ir_len, base, size, first_hole, holes, filled, task; }; // size: with the tasks inside. task: FORK_NONE if nobody needs it. base: where it starts in the whole
struct ForkHole { uint32_t at, more, node; }; // more: how much longer than all holes up to here the code in them is
__global__ void k_fork_join(ForkQueue q, const char* __restrict__ d_src, const TuEnv* __restrict__ d_envs, FuncJob* __restrict__ d_jobs, IrOp* __restrict__ d_ir, uint32_t* __restrict__ d_ir_bump,
                            uint32_t ir_cap, IrFuncMeta* __restrict__ d_meta, uint32_t* __restrict__ d_again) {
    const ForkRoot& root = q.roots[blockIdx.x];
    const uint32_t lane = threadIdx.x;
    __shared__ uint32_t s_nodes, s_num, s_out;
    if (lane == 0u) {
        s_out = FORK_NONE;
        uint32_t n = 0u;
        for (uint32_t t = root.last; t != FORK_NONE; t = q.tasks[t].next) n++;
        s_num = n;
        s_nodes = n && root.code.status == FORK_DONE ? fork_alloc(q, (uint32_t)(sizeof(ForkNode) * (n + 1u) + sizeof(ForkHole) * (n + 1u))) : FORK_NONE;
        if (s_nodes != FORK_NONE) {
            ForkNode* const nodes = (ForkNode*)(q.mem + s_nodes);
            ForkHole* const holes = (ForkHole*)(nodes + n + 1u);
            nodes[0] = {root.code.ir_off, root.code.ir_len, 0u, root.code.ir_len, 0u, 0u, 0u, FORK_NONE};
            // The list goes from the last task to the first, and whoever makes a task exists before it.
            uint32_t i = n;
            for (uint32_t t = root.last; t != FORK_NONE; t = q.tasks[t].next, i--) { nodes[i].task = t; q.tasks[t].node = i; }
            auto parent = [&](uint32_t k) { const uint32_t p = q.tasks[nodes[k].task].parent; return p == FORK_NONE ? 0u : q.tasks[p].node; };
            bool ok = true;
            for (i = 1u; i <= n; i++) {
                const ForkTask& t = q.tasks[nodes[i].task];
                const ForkNode& p = nodes[parent(i)];
                // An expression can be compiled twice, and the code of the first time dropped. Then nobody needs its tasks.
                const bool only_hole = t.kind == FORK_CASES || t.kind == FORK_DEFAULT;
                const ForkCode& c = only_hole ? q.tasks[t.value_tid].code : t.code; // that of the task with the cases
                const uint32_t ir_off = c.ir_off + (only_hole ? c.ir_len : 0u) + (t.kind == FORK_DEFAULT ? c.cases_len : 0u), ir_len = t.kind == FORK_CASES ? c.cases_len : t.kind == FORK_DEFAULT ? c.has_default : c.ir_len;
                const bool used = p.size != 0u && t.hole < p.ir_len && d_ir[p.ir_off + t.hole].op == IR_HOLE && d_ir[p.ir_off + t.hole].imm == nodes[i].task;
                ok = ok && (!used || c.status == FORK_DONE);
                nodes[i] = {ir_off, used ? ir_len : 0u, 0u, used ? ir_len + HOLE_OPS : 0u, 0u, 0u, 0u, nodes[i].task}; // for now, the size is at least HOLE_OPS for a task that is used
            }
            for (i = n; i > 0u; i--) if (nodes[i].size) {
                nodes[i].size -= HOLE_OPS;
                ForkNode& p = nodes[parent(i)];
                p.size += nodes[i].size - HOLE_OPS;
                p.holes++;
            } else nodes[i].task = FORK_NONE;
            uint32_t first = 0u;
            int32_t frame = root.code.frame_used;
            for (i = 0u; i <= n; i++) {
                nodes[i].first_hole = first;
                first += nodes[i].holes;
                if (i && nodes[i].task != FORK_NONE && q.tasks[nodes[i].task].code.frame_used > frame) frame = q.tasks[nodes[i].task].code.frame_used;
            }
            for (i = 1u; i <= n; i++) if (nodes[i].task != FORK_NONE) {
                ForkNode& p = nodes[parent(i)];
                ForkHole* const h = holes + p.first_hole;
                h[p.filled++] = {q.tasks[nodes[i].task].hole, 0u, i};
            }
            for (i = 0u; i <= n; i++) {
                uint32_t more = 0u;
                for (uint32_t k = nodes[i].first_hole, e = k + nodes[i].holes; k < e; k++) {
                    nodes[holes[k].node].base = nodes[i].base + holes[k].at + more;
                    holes[k].more = more += nodes[holes[k].node].size - HOLE_OPS;
                }
            }
            const uint32_t out = ok ? atomicAdd(d_ir_bump, nodes[0].size) : FORK_NONE;
            if (ok && out + nodes[0].size <= ir_cap) {
                s_out = out;
                d_ir[root.code.ir_off + root.frame_imm_at].imm = ((uint32_t)frame + 15u) & ~15u;
            }
        }
    }
    __threadfence();
    __syncthreads();
    __threadfence(); // the lanes of a group don't all share a cache
    if (s_out == FORK_NONE) {
        if (lane == 0u && root.last != FORK_NONE) d_again[atomicAdd(q.ctl + FQ_FAILED, 1u)] = root.jid;
        return;
    }
    const ForkNode* const nodes = (const ForkNode*)(q.mem + s_nodes);
    const ForkHole* const holes = (const ForkHole*)(nodes + s_num + 1u);
    IrOp* const out = d_ir + s_out;
    // How many holes of a node begin before a place in it
    auto holes_before = [&](const ForkNode& n, uint32_t at) {
        uint32_t lo = 0u, hi = n.holes;
        while (lo < hi) { const uint32_t m = (lo + hi) / 2u; if (holes[n.first_hole + m].at < at) lo = m + 1u; else hi = m; }
        return lo;
    };
    auto place = [&](const ForkNode& n, uint32_t at) {
        const uint32_t k = holes_before(n, at);
        return n.base + at + (k ? holes[n.first_hole + k - 1u].more : 0u);
    };
    for (uint32_t i = 0u; i <= s_num; i++) {
        const ForkNode n = nodes[i];
        for (uint32_t k = lane; k < n.ir_len; k += blockDim.x) {
            const uint32_t h = holes_before(n, k + 1u);
            if (h && k < holes[n.first_hole + h - 1u].at + HOLE_OPS) continue;
            IrOp o = d_ir[n.ir_off + k];
            if (ir_is_branch(o.op) && o.imm != UINT32_MAX) {
                const uint32_t kind = i ? q.tasks[n.task].kind : 0u;
                ForkNode in = kind == FORK_CASES || kind == FORK_DEFAULT ? nodes[q.tasks[q.tasks[n.task].value_tid].node] : n;
                while (o.imm >= FORK_BREAK) { // out of a task: to where the jump at its hole goes
                    const ForkTask& t = q.tasks[in.task];
                    in = nodes[t.parent == FORK_NONE ? 0u : q.tasks[t.parent].node];
                    o.imm = d_ir[in.ir_off + t.hole + 1u + (uint32_t)(o.imm - FORK_BREAK)].imm;
                }
                o.imm = place(in, (uint32_t)o.imm);
            }
            out[n.base + k + (h ? holes[n.first_hole + h - 1u].more : 0u)] = o;
        }
    }
    __threadfence();
    __syncthreads();
    if (lane == 0u) s_nodes = 1u; // from here on: all labels were found
    __syncthreads();
    const TuEnv& env = d_envs[d_jobs[root.jid].tu_id];
    auto code = [&](uint32_t i) -> const ForkCode& { return i ? q.tasks[nodes[i].task].code : root.code; };
    auto used = [&](uint32_t i) { return i == 0u || nodes[i].task != FORK_NONE; };
    uint32_t turn = 0u;
    for (uint32_t i = 0u; i <= s_num; i++) if (used(i)) for (uint32_t g = 0u, n = code(i).num_gotos; g < n; g++) {
        if (turn++ % blockDim.x != lane) continue;
        const GotoPatch gp = ((const GotoPatch*)(q.mem + code(i).gotos))[g];
        const char* const name = tu_str_ptr(env, d_src, gp.off);
        bool found = false;
        for (uint32_t j = 0u; j <= s_num && !found; j++) if (used(j)) for (uint32_t l = 0u, m = code(j).num_labels; l < m && !found; l++) {
            const LabelRec& lr = ((const LabelRec*)(q.mem + code(j).labels))[l];
            found = lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len && dev_streq(tu_str_ptr(env, d_src, lr.off), lr.len, name, gp.len);
            if (found) out[place(nodes[i], gp.jmp_disp_at)].imm = place(nodes[j], lr.code_pos);
        }
        if (!found) s_nodes = 0u;
    }
    __threadfence();
    __syncthreads();
    if (lane != 0u) return;
    const bool found = s_nodes != 0u;
    if (found) d_meta[root.jid] = {s_out, nodes[0].size, 0u, 0u};
    else d_again[atomicAdd(q.ctl + FQ_FAILED, 1u)] = root.jid;
}

// ============================================================
// 256-Thread-Per-Array GPU-Parallel Deferred Local Static Array Initializer!
// Crushes FFmpeg xbmdec.c:get_nibble & xpmdec.c:hex_char_to_number (75K toks: 98ms -> <0.3ms!)
// ============================================================
__device__ __noinline__ bool par_static_eval_int(
    const TokenStreamSoA& cts, const TuEnv& env, const char* wave_src,
    uint32_t s, uint32_t e, int64_t& out_val)
{
    int64_t vst[24];
    uint8_t ust[24];
    uint8_t ost[24];
    vst[0] = 0; ust[0] = 0; ost[0] = 0;
    int vsp = 0, osp = 0;
    bool expect_val = true;
    auto op_prec = [](uint8_t op) -> int {
        if (op >= 200u) return 11;
        switch (op) {
            case TK_STAR: case TK_SLASH: case TK_PERCENT: return 10;
            case TK_PLUS: case TK_MINUS:                  return 9;
            case TK_SHL:  case TK_SHR:                    return 8;
            case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 7;
            case TK_EQ: case TK_NE:                       return 6;
            case TK_AMP:                                  return 5;
            case TK_CARET:                                return 4;
            case TK_PIPE:                                 return 3;
            case TK_LAND:                                 return 2;
            case TK_LOR:                                  return 1;
            default: return 0;
        }
    };
    auto apply_top = [&]() -> bool {
        uint8_t op = ost[--osp];
        if (op >= 200u) {
            if (vsp < 1) return false;
            if (op == 201u) vst[vsp - 1] = -vst[vsp - 1];
            else if (op == 202u) vst[vsp - 1] = ~vst[vsp - 1];
            else if (op == 203u) { vst[vsp - 1] = (vst[vsp - 1] == 0) ? 1 : 0; ust[vsp - 1] = 0; }
            return true;
        }
        if (vsp < 2) return false;
        int64_t r = vst[--vsp]; uint8_t ru = ust[vsp];
        int64_t l = vst[vsp - 1]; uint8_t lu = ust[vsp - 1];
        uint8_t cu = lu | ru;
        int64_t res = 0; uint8_t res_u = cu;
        switch (op) {
            case TK_PLUS:    res = l + r; break;
            case TK_MINUS:   res = l - r; break;
            case TK_STAR:    res = l * r; break;
            case TK_SLASH:   if (r == 0) return false; res = cu ? (int64_t)((uint64_t)l / (uint64_t)r) : (l / r); break;
            case TK_PERCENT: if (r == 0) return false; res = cu ? (int64_t)((uint64_t)l % (uint64_t)r) : (l % r); break;
            case TK_SHL:     res = (int64_t)((uint64_t)l << ((uint64_t)r & 63u)); res_u = lu; break;
            case TK_SHR:     res = lu ? (int64_t)((uint64_t)l >> ((uint64_t)r & 63u)) : (l >> ((uint64_t)r & 63u)); res_u = lu; break;
            case TK_AMP:     res = l & r; break;
            case TK_CARET:   res = l ^ r; break;
            case TK_PIPE:    res = l | r; break;
            case TK_EQ:      res = (l == r) ? 1 : 0; res_u = 0; break;
            case TK_NE:      res = (l != r) ? 1 : 0; res_u = 0; break;
            case TK_LT:      res = (cu ? ((uint64_t)l <  (uint64_t)r) : (l <  r)) ? 1 : 0; res_u = 0; break;
            case TK_LE:      res = (cu ? ((uint64_t)l <= (uint64_t)r) : (l <= r)) ? 1 : 0; res_u = 0; break;
            case TK_GT:      res = (cu ? ((uint64_t)l >  (uint64_t)r) : (l >  r)) ? 1 : 0; res_u = 0; break;
            case TK_GE:      res = (cu ? ((uint64_t)l >= (uint64_t)r) : (l >= r)) ? 1 : 0; res_u = 0; break;
            case TK_LAND:    res = (l != 0 && r != 0) ? 1 : 0; res_u = 0; break;
            case TK_LOR:     res = (l != 0 || r != 0) ? 1 : 0; res_u = 0; break;
            default: return false;
        }
        vst[vsp - 1] = res;
        ust[vsp - 1] = res_u;
        return true;
    };
    for (uint32_t p = s; p < e; p++) {
        uint8_t k = __ldg(cts.d_kind + p);
        if (expect_val) {
            if (k == TK_INT) {
                if (vsp >= 24) return false;
                vst[vsp] = (int64_t)__ldg(cts.d_val + p);
                ust[vsp] = (__ldg(cts.d_flags + p) & TF_UNSIGNED) ? 1u : 0u;
                vsp++; expect_val = false;
            } else if (k == TK_CHAR) {
                if (vsp >= 24) return false;
                vst[vsp] = (int64_t)__ldg(cts.d_val + p);
                ust[vsp] = 0u;
                vsp++; expect_val = false;
            } else if (k == TK_LPAREN) {
                if (osp >= 24) return false;
                ost[osp++] = 0u;
            } else if (k == TK_PLUS || k == TK_MINUS || k == TK_TILDE || k == TK_BANG) {
                if (osp >= 24) return false;
                ost[osp++] = (k == TK_PLUS) ? 200u : (k == TK_MINUS) ? 201u : (k == TK_TILDE) ? 202u : 203u;
            } else if (k == TK_IDENT) {
                uint64_t h = __ldg(cts.d_val + p);
                int32_t sid = tu_find_sym_ro(env, wave_src, env.sym_hash, h, cts.d_src + __ldg(cts.d_off + p), __ldg(cts.d_len + p));
                if (sid >= 0 && env.syms[sid].kind == SYM_ENUMVAL) {
                    if (vsp >= 24) return false;
                    vst[vsp] = env.syms[sid].val; ust[vsp] = 0u;
                    vsp++; expect_val = false;
                } else return false;
            } else return false;
        } else {
            if (k == TK_RPAREN) {
                while (osp > 0 && ost[osp - 1] != 0u) { if (!apply_top()) return false; }
                if (osp == 0) return false;
                osp--;
            } else {
                int pr = op_prec(k);
                if (pr <= 0) return false;
                while (osp > 0 && ost[osp - 1] != 0u && op_prec(ost[osp - 1]) >= pr) {
                    if (!apply_top()) return false;
                }
                if (osp >= 24) return false;
                ost[osp++] = k; expect_val = true;
            }
        }
    }
    if (expect_val) return false;
    while (osp > 0) { if (ost[osp - 1] == 0u || !apply_top()) return false; }
    if (vsp != 1) return false;
    out_val = vst[0];
    return true;
}

__device__ __noinline__ bool par_static_eval_fp(
    const TokenStreamSoA& cts, uint32_t s, uint32_t e, double& out_d)
{
    double vst[24];
    uint8_t ost[24];
    vst[0] = 0.0; ost[0] = 0u;
    int vsp = 0, osp = 0;
    bool expect_val = true;
    auto prec = [](uint8_t op) -> int {
        if (op >= 200u) return 4;
        if (op == 3u || op == 4u) return 3;
        if (op == 1u || op == 2u) return 2;
        return 0;
    };
    auto apply_top = [&]() -> bool {
        uint8_t op = ost[--osp];
        if (op >= 200u) {
            if (vsp < 1) return false;
            if (op == 201u) vst[vsp - 1] = -vst[vsp - 1];
            else if (op == 202u) vst[vsp - 1] = (double)(int64_t)vst[vsp - 1];
            else if (op == 203u) vst[vsp - 1] = (double)(float)vst[vsp - 1];
            return true;
        }
        if (vsp < 2) return false;
        double r = vst[--vsp], l = vst[vsp - 1];
        if (op == 1u) vst[vsp - 1] = l + r;
        else if (op == 2u) vst[vsp - 1] = l - r;
        else if (op == 3u) vst[vsp - 1] = l * r;
        else if (op == 4u) { if (r == 0.0) return false; vst[vsp - 1] = l / r; }
        else return false;
        return true;
    };
    for (uint32_t p = s; p < e; p++) {
        uint8_t k = __ldg(cts.d_kind + p);
        if (expect_val) {
            if (k == TK_FLOAT) {
                if (vsp >= 24) return false;
                uint64_t bits = __ldg(cts.d_val + p);
                double dv; memcpy(&dv, &bits, 8);
                if (__ldg(cts.d_flags + p) & TF_FLOAT32) dv = (double)(float)dv;
                vst[vsp++] = dv; expect_val = false;
            } else if (k == TK_INT) {
                if (vsp >= 24) return false;
                vst[vsp++] = (double)__ldg(cts.d_val + p); expect_val = false;
            } else if (k == TK_LPAREN) {
                if (p + 2u < e && __ldg(cts.d_kind + p + 2u) == TK_RPAREN) {
                    uint8_t tk1 = __ldg(cts.d_kind + p + 1u);
                    if (tk1 == TK_INT_KW || tk1 == TK_FLOAT_KW || tk1 == TK_DOUBLE) {
                        if (osp >= 24) return false;
                        ost[osp++] = (tk1 == TK_INT_KW) ? 202u : (tk1 == TK_FLOAT_KW) ? 203u : 204u;
                        p += 2u; continue;
                    }
                }
                if (osp >= 24) return false;
                ost[osp++] = 0u;
            } else if (k == TK_PLUS || k == TK_MINUS) {
                if (osp >= 24) return false;
                ost[osp++] = (k == TK_PLUS) ? 200u : 201u;
            } else return false;
        } else {
            if (k == TK_RPAREN) {
                while (osp > 0 && ost[osp - 1] != 0u) { if (!apply_top()) return false; }
                if (osp == 0) return false;
                osp--;
            } else {
                uint8_t mop = (k == TK_PLUS) ? 1u : (k == TK_MINUS) ? 2u : (k == TK_STAR) ? 3u : (k == TK_SLASH) ? 4u : 0u;
                if (mop == 0u) return false;
                int pr = prec(mop);
                while (osp > 0 && ost[osp - 1] != 0u && prec(ost[osp - 1]) >= pr) { if (!apply_top()) return false; }
                if (osp >= 24) return false;
                ost[osp++] = mop; expect_val = true;
            }
        }
    }
    if (expect_val) return false;
    while (osp > 0) { if (ost[osp - 1] == 0u || !apply_top()) return false; }
    if (vsp != 1) return false;
    out_d = vst[0];
    return true;
}

__global__ void k_par_local_static_init(
    TokenStreamSoA ts,
    TuEnv* __restrict__ d_envs,
    const DeferredLocalStaticInit* __restrict__ d_items,
    uint32_t n_items)
{
    uint32_t bi = blockIdx.x;
    if (bi >= n_items) return;
    uint32_t tid = threadIdx.x;

    __shared__ uint32_t s_es[2048];
    __shared__ uint32_t s_ee[2048];
    __shared__ uint32_t s_vs[2048];
    __shared__ int32_t  s_idx[2048];
    __shared__ uint32_t s_seen[128]; // 4096-bit duplicate-index guard for designated inits
    __shared__ uint32_t s_nelems;
    __shared__ uint32_t s_fallback;
    __shared__ uint32_t s_has_desig;

    const DeferredLocalStaticInit it = d_items[bi];
    TuEnv& env = d_envs[it.tu_id];
    const TokenStreamSoA& cts = ts;
    const uint8_t*  kinds = cts.d_kind;
    const uint32_t* dm    = cts.d_match;
    const TypeRec& at = env.types[it.decl_tid];
    const TypeRec& et = env.types[at.base];
    bool is_fp   = (et.kind == TY_F32 || et.kind == TY_F64);
    bool is_bool = (et.kind == TY_BOOL);
    uint32_t esz = et.size;
    uint32_t rb  = it.rb_pos;

    if (tid == 0u) {
        s_nelems    = 0u;
        s_fallback  = 0u;
        s_has_desig = 0u;
        uint32_t p = it.brace_pos + 1u;
        while (p < rb) {
            uint8_t k = __ldg(kinds + p);
            if (k == TK_DOT || k == TK_LBRACE) { s_fallback = 1u; break; }
            if (k == TK_LBRACK) s_has_desig = 1u;
            if (s_nelems >= 2048u) { s_fallback = 1u; break; }
            uint32_t es = p;
            int pd = 0, bd = 0, sd = 0;
            while (p < rb) {
                uint8_t vk = __ldg(kinds + p);
                if (vk == TK_LPAREN || vk == TK_LBRACE || vk == TK_LBRACK) {
                    uint32_t m = __ldg(dm + p);
                    if (m != UINT32_MAX && m < rb) { p = m + 1u; continue; }
                    if (vk == TK_LPAREN) pd++; else if (vk == TK_LBRACE) bd++; else sd++;
                } else if (vk == TK_RPAREN) pd--;
                else if (vk == TK_RBRACE) bd--;
                else if (vk == TK_RBRACK) sd--;
                else if (vk == TK_COMMA && pd == 0 && bd == 0 && sd == 0) break;
                p++;
            }
            if (p > es) {
                s_es[s_nelems] = es;
                s_ee[s_nelems] = p;
                s_nelems++;
            }
            if (p < rb && __ldg(kinds + p) == TK_COMMA) p++;
        }
    }
    if (tid < 128u) s_seen[tid] = 0u;
    __syncthreads();

    if (!s_fallback) {
        // Phase 2a: Parse optional `[idx] =` designators in parallel across all 256 threads!
        for (uint32_t i = tid; i < s_nelems; i += blockDim.x) {
            uint32_t es = s_es[i], ee = s_ee[i];
            if (__ldg(kinds + es) == TK_LBRACK) {
                uint32_t rbr = __ldg(dm + es);
                if (rbr == UINT32_MAX || rbr >= ee || rbr <= es + 1u) {
                    atomicOr(&s_fallback, 1u);
                } else {
                    int64_t iv = 0;
                    if (!par_static_eval_int(cts, env, ts.d_src, es + 1u, rbr, iv) || iv < 0 || iv > 65536LL) {
                        atomicOr(&s_fallback, 1u);
                    } else {
                        s_idx[i] = (int32_t)iv;
                        uint32_t vp = rbr + 1u;
                        if (vp < ee && __ldg(kinds + vp) == TK_ASSIGN) vp++;
                        s_vs[i] = vp;
                    }
                }
            } else {
                s_idx[i] = -1;
                s_vs[i]  = es;
            }
        }
        __syncthreads();

        // Phase 2b: Resolve final element indices & guard against duplicate designated indices!
        if (tid == 0u && !s_fallback) {
            if (s_has_desig && it.arr_len > 4096u) {
                s_fallback = 1u;
            } else {
                uint32_t cur_i = 0u;
                for (uint32_t i = 0u; i < s_nelems; i++) {
                    if (s_idx[i] >= 0) cur_i = (uint32_t)s_idx[i];
                    else s_idx[i] = (int32_t)cur_i;
                    if (s_has_desig && cur_i < 4096u) {
                        uint32_t w = cur_i >> 5, b = 1u << (cur_i & 31u);
                        if (s_seen[w] & b) { s_fallback = 1u; break; }
                        s_seen[w] |= b;
                    }
                    cur_i++;
                }
            }
        }
        __syncthreads();

        // Phase 2c: ALL 256 threads evaluate element values & write to env.data in parallel!
        if (!s_fallback) {
            for (uint32_t i = tid; i < s_nelems; i += blockDim.x) {
                uint32_t val_s = s_vs[i], val_e = s_ee[i];
                uint64_t uv = 0ULL;
                bool ok = false;
                if (is_fp) {
                    double dv = 0.0;
                    if (par_static_eval_fp(cts, val_s, val_e, dv)) {
                        if (et.kind == TY_F32) { float fv = (float)dv; uint32_t fb; memcpy(&fb, &fv, 4); uv = fb; }
                        else memcpy(&uv, &dv, 8);
                        ok = true;
                    }
                } else {
                    int64_t ev = 0;
                    uint32_t es = val_s, ee = val_e;
                    for (int t_iter = 0; t_iter < 32 && es < ee; t_iter++) {
                        while (es + 1u < ee && __ldg(kinds + es) == TK_LPAREN && __ldg(dm + es) == ee - 1u) {
                            es++; ee--;
                        }
                        uint32_t qpos = UINT32_MAX;
                        for (uint32_t q = es; q < ee; ) {
                            uint8_t qk = __ldg(kinds + q);
                            if (qk == TK_LPAREN || qk == TK_LBRACE || qk == TK_LBRACK) {
                                uint32_t m = __ldg(dm + q);
                                if (m != UINT32_MAX && m < ee) { q = m + 1u; continue; }
                                qpos = UINT32_MAX; break;
                            }
                            if (qk == TK_QUEST) { qpos = q; break; }
                            q++;
                        }
                        if (qpos == UINT32_MAX) {
                            ok = par_static_eval_int(cts, env, ts.d_src, es, ee, ev);
                            break;
                        }
                        uint32_t colpos = UINT32_MAX;
                        int qd = 0;
                        for (uint32_t q = qpos + 1u; q < ee; ) {
                            uint8_t qk = __ldg(kinds + q);
                            if (qk == TK_LPAREN || qk == TK_LBRACE || qk == TK_LBRACK) {
                                uint32_t m = __ldg(dm + q);
                                if (m != UINT32_MAX && m < ee) { q = m + 1u; continue; }
                                break;
                            }
                            if (qk == TK_QUEST) qd++;
                            else if (qk == TK_COLON) {
                                if (qd == 0) { colpos = q; break; }
                                qd--;
                            }
                            q++;
                        }
                        if (colpos == UINT32_MAX) break;
                        int64_t cv = 0;
                        if (!par_static_eval_int(cts, env, ts.d_src, es, qpos, cv)) break;
                        if (cv != 0) { es = qpos + 1u; ee = colpos; }
                        else         { es = colpos + 1u; }
                    }
                    if (!ok) {
                        double dv = 0.0;
                        if (par_static_eval_fp(cts, val_s, val_e, dv)) { ev = (int64_t)dv; ok = true; }
                    }
                    if (ok) {
                        if (is_bool) ev = (ev != 0) ? 1 : 0;
                        uv = (uint64_t)ev;
                    }
                }
                if (!ok) {
                    atomicOr(&s_fallback, 1u);
                } else {
                    uint32_t idx = (uint32_t)s_idx[i];
                    if (idx < it.arr_len && it.doff + (idx + 1u) * esz <= env.data_cap) {
                        uint8_t* dst = env.data + it.doff + idx * esz;
                        for (uint32_t b = 0; b < esz; b++) dst[b] = (uint8_t)((uv >> (b * 8u)) & 0xFFu);
                    }
                }
            }
        }
    }
    __syncthreads();

    // Phase 3: Rare exact fallback to serial emit_global_init if any element had non-trivial exprs/relocs!
    if (s_fallback && tid == 0u) {
        uint32_t sz = at.size ? at.size : 8u;
        for (uint32_t z = 0; z < sz && it.doff + z < env.data_cap; z++) env.data[it.doff + z] = 0u;
        TokCursor ec{&cts, it.brace_pos, it.rb_pos + 1u, nullptr};
        emit_global_init(ec, env, it.doff, it.decl_tid, 0, it.ssec, nullptr);
    }
}

// In backend_parse_*.hip
template <bool ENABLE_ASM, bool KERNEL_MODEL>
__global__ void k_parse_to_ir(TokenStreamSoA ts, TuEnv* __restrict__ d_envs, FuncJob* __restrict__ d_jobs, const uint32_t* __restrict__ d_sorted_job_idx, uint32_t num_jobs, uint32_t* __restrict__ d_next_job,
    FuncScratch* __restrict__ d_scratches, IrOp* __restrict__ d_ir_arena, uint32_t* __restrict__ d_ir_bump, uint32_t ir_arena_cap, IrFuncMeta* __restrict__ d_meta, ForkQueue forks, const uint32_t* __restrict__ d_skip,
    const uint32_t* __restrict__ d_again, uint32_t n_again, DeferredLocalStaticInit* __restrict__ d_def_static, uint32_t* __restrict__ d_def_static_cnt, uint32_t table_mul, ParseTraceRec* __restrict__ d_trace);

// Kernel D1b: 32-Lane Warp-Parallel Global Post-IR Dead `static inline` Pruning on all cores
// Crushes SQLite (2 TUs, 3017 funcs) from 22.84ms -> <0.5ms and FFmpeg from 13.08ms -> ~1.5ms!
// SymRec::is_referenced bit 2: something that stays in the object file refers to the symbol.
__device__ __forceinline__ bool mark_used(TuEnv& env, uint32_t sid) {
    if (env.syms[sid].is_referenced & 4u) return false;
    return !(atomicOr((uint32_t*)&env.syms[sid].is_referenced, 4u) & 4u);
}
// For each 4 bytes of the data of a file, the static variable that they belong to. Laid out like the data.
__device__ __forceinline__ uint32_t* data_owners(const TuEnv& env, uint32_t* d_owners, const uint8_t* d_data) {
    return d_owners + (size_t)(env.data - d_data) / 4u;
}

// Marks the names in asm outside of functions, before k_post_ir_seed. A generated file can have megabytes of it, so
// `per_file` blocks share the text of each file.
__global__ void k_post_ir_asm_names(const char* __restrict__ d_src, TuEnv* __restrict__ d_envs, uint32_t num_tus, uint32_t per_file) {
    if (blockIdx.x >= num_tus * per_file) return;
    TuEnv& env = d_envs[blockIdx.x / per_file];
    const uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    for (uint32_t k = 0; k < env.num_top_asms && k < MAX_TOP_ASMS; k++) {
        const char* text = env.asm_text + env.top_asm_offs[k];
        const uint32_t len = env.top_asm_lens[k];
        auto in_name = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '$' || c == '.'; };
        for (uint32_t p = blockIdx.x % per_file * blockDim.x + threadIdx.x; p < len; p += blockDim.x * per_file) {
            if (!in_name(text[p]) || (p > 0u && in_name(text[p - 1u]))) continue;
            uint32_t e = p + 1u;
            while (e < len && in_name(text[e])) e++;
            const int32_t s = tu_find_sym_ro(env, d_src, env.sym_hash, fnv1a_hash(text + p, e - p), text + p, e - p);
            if (s >= 0 && (uint32_t)s < nsyms) mark_used(env, (uint32_t)s);
        }
    }
}

__global__ void k_post_ir_seed(
    uint32_t* __restrict__ d_owners,
    const uint8_t* __restrict__ d_data,
    const char* __restrict__ d_src,
    const TuDesc* __restrict__ d_tus,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    uint32_t num_tus)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;
    uint32_t fs = d_tus[tu].func_start;
    uint32_t fc = d_tus[tu].func_count;
    TuEnv& env = d_envs[tu];
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    // Variables that others can see, and the first owner of every 4 bytes of .data
    uint32_t* owner = data_owners(env, d_owners, d_data);
    const uint32_t words = env.data_size / 4u + 1u;
    for (uint32_t w = tid; w < words && w < env.data_cap / 4u; w += blockDim.x) owner[w] = UINT32_MAX;
    __syncthreads();
    for (uint32_t s = tid; s < nsyms; s += blockDim.x) {
        const SymRec& v = env.syms[s];
        if (v.kind != SYM_VAR || !v.is_defined || v.is_alias) continue;
        if (v.linkage != LINK_STATIC || v.section >= SEC_FIRST_CUSTOM || (v.marks & SM_USED)) mark_used(env, s);
        else if (v.section == SEC_DATA && v.type_id < env.max_types) {
            const uint32_t from = (uint32_t)v.val, to = std::min(from + env.types[v.type_id].size, env.data_size);
            for (uint32_t w = from / 4u; w * 4u < to; w++) owner[w] = s;
        }
    }
    for (uint32_t s = tid; s < nsyms; s += blockDim.x) {
        if (env.syms[s].is_alias && env.syms[s].alias_len > 0) {
            const char* anm = tu_str_ptr(env, d_src, env.syms[s].alias_off);
            uint64_t ah = fnv1a_hash(anm, env.syms[s].alias_len);
            int32_t tsid = tu_find_sym_ro(env, d_src, env.sym_hash, ah, anm, env.syms[s].alias_len);
            if (tsid >= 0 && (uint32_t)tsid < nsyms) {
                atomicOr((uint32_t*)&env.syms[tsid].is_referenced, 4u);
            }
        }
    }
    if (fc == 0) {
        if (tid == 0) env.has_real_asm = (env.num_top_asms > 0) ? 1u : 0u;
        return;
    }
    __syncthreads();
    for (uint32_t i = tid; i < fc; i += blockDim.x) {
        FuncJob& fj = d_jobs[fs + i];
        bool is_root = ((fj.func_flags & 32u) != 0) ||
                       (fj.sym_id < nsyms && (env.syms[fj.sym_id].linkage != LINK_STATIC || (env.syms[fj.sym_id].is_referenced & 6u) != 0));
        if (is_root) fj.func_flags |= 4u;
    }
}

// The variable that has this byte of .data, or UINT32_MAX. With odd sizes and packed structs, two can share the 4 bytes that
// have one entry in the table.
__device__ inline uint32_t owner_of(const TuEnv& env, const uint32_t* owner, uint32_t nsyms, uint32_t at) {
    if (at >= env.data_size) return UINT32_MAX;
    auto has = [&](uint32_t s) {
        const SymRec& v = env.syms[s];
        return v.kind == SYM_VAR && v.is_defined && !v.is_alias && v.section == SEC_DATA && v.type_id < env.max_types && at >= (uint32_t)v.val && at - (uint32_t)v.val < env.types[v.type_id].size;
    };
    const uint32_t s = owner[at / 4u];
    if (s == UINT32_MAX || has(s)) return s;
    for (uint32_t k = 0u; k < nsyms; k++) if (has(k)) return env.syms[k].linkage == LINK_STATIC ? k : UINT32_MAX;
    return UINT32_MAX;
}

// Marks what the data of used variables refers to. A reference in data without a known variable counts.
__global__ void k_post_ir_data(TuEnv* __restrict__ d_envs, uint32_t* __restrict__ d_owners, const uint8_t* __restrict__ d_data, uint32_t num_tus, uint32_t* __restrict__ d_changed) {
    __shared__ uint32_t s_again;
    if (blockIdx.x >= num_tus) return;
    TuEnv& env = d_envs[blockIdx.x];
    const uint32_t nsyms = env.num_syms <= env.max_syms ? env.num_syms : env.max_syms;
    const uint32_t* owner = data_owners(env, d_owners, d_data);
    uint32_t any = 0u;
    for (;;) {
        __syncthreads();
        if (threadIdx.x == 0u) s_again = 0u;
        __syncthreads();
        uint32_t found = 0u;
        for (uint32_t k = threadIdx.x; k < env.num_data_relocs; k += blockDim.x) {
            RelocRec& r = env.data_relocs[k];
            if (r.pad) continue;
            const uint32_t from = r.src_sec < SEC_FIRST_CUSTOM ? owner_of(env, owner, nsyms, (uint32_t)r.offset) : UINT32_MAX;
            if (from != UINT32_MAX && !(env.syms[from].is_referenced & 4u)) continue;
            r.pad = 1; // stays
            const uint32_t to = r.target_kind == REL_SYM ? r.target_id : r.target_kind == REL_DATA ? owner_of(env, owner, nsyms, r.target_id) : UINT32_MAX;
            if (to < nsyms && mark_used(env, to)) found = 1u;
        }
        if (found) { atomicOr(&s_again, 1u); any = 1u; }
        __syncthreads();
        if (!s_again) break;
    }
    if (any) atomicOr(d_changed, 1u);
}

// Removes unused static variables from the symbol table, and what they refer to. Their bytes stay.
__global__ void k_post_ir_drop_data(TuEnv* __restrict__ d_envs, uint32_t num_tus) {
    __shared__ uint32_t s_count[256 / 32];
    if (blockIdx.x >= num_tus) return;
    TuEnv& env = d_envs[blockIdx.x];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, w = tid >> 5, warps = blockDim.x >> 5;
    const uint32_t nsyms = env.num_syms <= env.max_syms ? env.num_syms : env.max_syms;
    for (uint32_t s = tid; s < nsyms; s += blockDim.x) {
        SymRec& v = env.syms[s];
        if (v.kind == SYM_VAR && v.is_defined && v.linkage == LINK_STATIC && !v.is_alias && !(v.is_referenced & 4u)) { v.linkage = LINK_LOCAL; v.is_defined = 0; }
    }
    const uint32_t n = env.num_data_relocs;
    uint32_t to = 0u;
    for (uint32_t base = 0u; base < n; base += blockDim.x) {
        RelocRec r{};
        if (base + tid < n) r = env.data_relocs[base + tid];
        const uint32_t keep = __ballot_sync(0xFFFFFFFFu, base + tid < n && r.pad);
        if (lane == 0u) s_count[w] = (uint32_t)__popc(keep);
        __syncthreads(); // all have read their entry before any is written
        uint32_t at = to;
        for (uint32_t k = 0; k < warps; k++) { if (k < w) at += s_count[k]; to += s_count[k]; }
        if (keep >> lane & 1u) { r.pad = 0; env.data_relocs[at + (uint32_t)__popc(keep & ((1u << lane) - 1u))] = r; }
        __syncthreads();
    }
    if (tid == 0u) env.num_data_relocs = to;
}

__global__ void k_post_ir_scan(
    uint32_t* __restrict__ d_owners,
    const uint8_t* __restrict__ d_data,
    const char* __restrict__ d_src,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    const uint32_t* __restrict__ d_icf_canon,
    const uint8_t* __restrict__ d_icf_ok,
    uint32_t total_funcs)
{
    uint32_t wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t stride = (gridDim.x * blockDim.x) >> 5;
    for (uint32_t jid = wid; jid < total_funcs; jid += stride) {
        uint32_t fl = d_jobs[jid].func_flags;
        if (!(fl & 4u) || (fl & 8u)) continue;
        uint32_t tu = d_jobs[jid].tu_id;
        TuEnv& env = d_envs[tu];
        uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
        bool need_remap = false;
        uint32_t can_tu = tu;
        if ((fl & 512u) && d_icf_canon && d_icf_ok) {
            uint32_t cid = d_icf_canon[jid];
            if (cid < total_funcs && d_icf_ok[cid] == 2u) {
                need_remap = true;
                can_tu = d_jobs[cid].tu_id;
            }
        }
        const IrFuncMeta fm = d_meta[jid];
        const IrOp* ops = d_ir_arena + fm.ir_off;
        uint32_t my_asm = 0u;
        for (uint32_t k = lane; k < fm.ir_len; k += 32u) {
            const IrOp o = ops[k];
            if (o.op == IR_INLINE_ASM) my_asm = 1u;
            if (ir_refs_sym(o.op, o.r2)) {
                uint32_t tsid = (uint32_t)o.imm;
                if (need_remap) {
                    int32_t dsid = icf_remap_sym(d_envs[can_tu], env, d_src, tsid);
                    if (dsid < 0) continue;
                    tsid = (uint32_t)dsid;
                }
                if (tsid < nsyms) mark_used(env, tsid);
            } else if (o.op == IR_LEA_RIP_RELOC && o.r2 == REL_DATA && o.imm < env.data_size) {
                const uint32_t v = owner_of(env, data_owners(env, d_owners, d_data), nsyms, (uint32_t)o.imm);
                if (v < nsyms) mark_used(env, v);
            }
        }
        bool any_asm = (__ballot_sync(0xFFFFFFFFu, my_asm != 0u) != 0u);
        if (lane == 0u) {
            d_jobs[jid].func_flags = fl | 8u | (any_asm ? 64u : 0u);
        }
    }
}

__global__ void k_post_ir_mark(
    const TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    uint32_t total_funcs,
    uint32_t* __restrict__ d_changed)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    FuncJob& fj = d_jobs[jid];
    if (fj.func_flags & 4u) return;
    const TuEnv& env = d_envs[fj.tu_id];
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    if (fj.sym_id < nsyms && (env.syms[fj.sym_id].is_referenced & 4u)) {
        fj.func_flags |= 4u;
        atomicOr(d_changed, 1u);
    }
}

__global__ void k_post_ir_finalize(
    const TuDesc* __restrict__ d_tus,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    IrFuncMeta* __restrict__ d_meta,
    uint32_t num_tus)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;
    uint32_t fs = d_tus[tu].func_start;
    uint32_t fc = d_tus[tu].func_count;
    TuEnv& env = d_envs[tu];
    if (fc == 0) return;
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    __shared__ uint32_t s_live_asm;
    if (tid == 0) s_live_asm = 0;
    __syncthreads();
    uint32_t my_asm = 0;
    for (uint32_t i = tid; i < fc; i += blockDim.x) {
        FuncJob& fj = d_jobs[fs + i];
        if (!(fj.func_flags & 4u)) {
            fj.func_flags |= 16u;
            if (!(fj.func_flags & 1024u)) d_meta[fs + i].ir_len = 0; // keep IR alive if live ICF dup needs it!
            if (fj.sym_id < nsyms) {
                env.syms[fj.sym_id].linkage = LINK_LOCAL;
                env.syms[fj.sym_id].is_defined = 0;
            }
        } else if (fj.func_flags & 64u) {
            my_asm++;
            if (fj.sym_id < nsyms) atomicOr((uint32_t*)&env.syms[fj.sym_id].is_referenced, 8u);
        }
    }
    if (my_asm) atomicAdd(&s_live_asm, my_asm);
    __syncthreads();
    if (tid == 0) {
        if (env.num_top_asms > 0 || s_live_asm > 0) env.has_real_asm = 1u;
        else env.has_real_asm = 0u;
    }
}

// ============================================================
// GPU-Compacted Single-Buffer Mini-GAS Packer (eliminates 49K hipMemcpy + 1.08 GB h_src_wave!)
// ============================================================
struct MiniTuCounts {
    uint32_t n_funcs;
    uint32_t n_aliases;
    uint32_t n_ops;
    uint32_t n_str_bytes;
    uint32_t n_asm_bytes;
    uint32_t n_top_asm_bytes;
};

__device__ __forceinline__ void mini_sym_name_slice(
    const TuEnv& env, const char* d_src, uint32_t sid, const char*& ptr, uint32_t& len)
{
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    if (sid >= nsyms) { ptr = "__hip_cc_unk"; len = 11; return; }
    const SymRec& s = env.syms[sid];
    if (s.asm_name_len > 0) { ptr = tu_str_ptr(env, d_src, s.asm_name_off); len = s.asm_name_len; return; }
    ptr = tu_str_ptr(env, d_src, s.name_off);
    len = s.name_len;
}

// Counts the files of the wave that contain asm
// Eliminates 945KB h_envs_post D2H on non-kernel builds (FFmpeg, SQLite, zlib, single_c99)!
__global__ void k_check_real_asm(
    const TuEnv* __restrict__ d_envs,
    uint32_t num_tus,
    uint32_t* __restrict__ d_flags)
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;
    uint32_t h = d_envs[tu].has_real_asm;
    if (h == 1u) atomicAdd(d_flags, 1u);
}

// Block-Parallel Coalesced Mini-GAS Count (one block of 256 threads per file)
// Eliminates ~80ms/wave uncoalesced 1-thread-per-TU SymRec scan across 40,000 syms/TU!
__global__ void k_mini_gas_count(
    const char* __restrict__ d_src,
    const TuDesc* __restrict__ d_tus,
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    uint32_t num_tus,
    MiniTuCounts* __restrict__ d_cnts)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid  = threadIdx.x;
    uint32_t lane = tid & 31u;
    const TuEnv& env = d_envs[tu];
    if (env.has_real_asm != 1u) {
        if (tid == 0u) d_cnts[tu] = MiniTuCounts{0, 0, 0, 0, 0, 0};
        return;
    }

    __shared__ uint32_t s_tot[6];
    if (tid < 6u) s_tot[tid] = 0u;
    __syncthreads();

    if (tid == 0u) {
        uint32_t top_b = 0u;
        for (uint32_t k = 0; k < env.num_top_asms && k < 64u; k++) top_b += env.top_asm_lens[k];
        s_tot[5] = top_b;
        s_tot[4] = top_b;
    }

    const TuDesc& td = d_tus[tu];
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    uint32_t ncs   = (env.custom_secs && env.num_custom_secs <= env.max_custom_secs) ? env.num_custom_secs : 0u;

    uint32_t lf = 0u, la = 0u, lops = 0u, lstr = 0u, lasm = 0u;

    for (uint32_t j = tid; j < td.func_count; j += 256u) {
        uint32_t gidx = td.func_start + j;
        const FuncJob& fj = d_jobs[gidx];
        if ((fj.func_flags & 16u) || !(fj.func_flags & 64u)) continue;
        lf++;
        const char* p; uint32_t l;
        mini_sym_name_slice(env, d_src, fj.sym_id, p, l);
        lstr += l;
        if (fj.sym_id < nsyms) {
            uint8_t sec = env.syms[fj.sym_id].section;
            if (sec >= SEC_FIRST_CUSTOM && (uint32_t)(sec - SEC_FIRST_CUSTOM) < ncs) {
                lstr += env.custom_secs[sec - SEC_FIRST_CUSTOM].name_len;
            }
        }
        const IrFuncMeta& fm = d_meta[gidx];
        lops += fm.ir_len;
        const IrOp* ops = d_ir_arena + fm.ir_off;
        for (uint32_t k = 0; k < fm.ir_len; k++) {
            const IrOp& o = ops[k];
            if (ir_refs_sym(o.op, o.r2)) {
                mini_sym_name_slice(env, d_src, (uint32_t)o.imm, p, l);
                lstr += l;
            } else if (o.op == IR_CLABEL) {
                lstr += (uint32_t)(o.imm >> 32);
            } else if (o.op == IR_INLINE_ASM) {
                lasm += (uint32_t)(o.imm >> 32);
            }
        }
    }

    // Coalesced 256-thread scan for rare __attribute__((alias)) targeting FJ_HAS_ASM funcs!
    for (uint32_t s = tid; s < nsyms; s += 256u) {
        if (__ldg(&env.syms[s].is_alias) == 0u) continue;
        const SymRec& sym = env.syms[s];
        if (sym.alias_len == 0u) continue;
        const char* anm = tu_str_ptr(env, d_src, sym.alias_off);
        int32_t tsid = tu_find_sym_ro(env, d_src, env.sym_hash, fnv1a_hash(anm, sym.alias_len), anm, sym.alias_len);
        if (tsid >= 0 && (uint32_t)tsid < nsyms && (env.syms[tsid].is_referenced & 8u)) {
            la++;
            const char* p; uint32_t l;
            mini_sym_name_slice(env, d_src, s, p, l);
            lstr += l + sym.alias_len;
        }
    }

    // Warp reduction + SMEM atomicAdd (at most 8 warps -> zero contention!)
    for (int off = 16; off > 0; off >>= 1) {
        lf   += __shfl_down_sync(0xFFFFFFFFu, lf,   off);
        la   += __shfl_down_sync(0xFFFFFFFFu, la,   off);
        lops += __shfl_down_sync(0xFFFFFFFFu, lops, off);
        lstr += __shfl_down_sync(0xFFFFFFFFu, lstr, off);
        lasm += __shfl_down_sync(0xFFFFFFFFu, lasm, off);
    }
    if (lane == 0u) {
        if (lf)   atomicAdd(&s_tot[0], lf);
        if (la)   atomicAdd(&s_tot[1], la);
        if (lops) atomicAdd(&s_tot[2], lops);
        if (lstr) atomicAdd(&s_tot[3], lstr);
        if (lasm) atomicAdd(&s_tot[4], lasm);
    }
    __syncthreads();
    if (tid == 0u) {
        d_cnts[tu] = MiniTuCounts{s_tot[0], s_tot[1], s_tot[2], s_tot[3], s_tot[4], s_tot[5]};
    }
}

// Block-Parallel Coalesced Mini-GAS Pack (one block of 256 threads per file)
__global__ void k_mini_gas_pack(
    const char* __restrict__ d_src,
    const TuDesc* __restrict__ d_tus,
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    uint32_t num_tus,
    const MiniTuCounts* __restrict__ d_offs,
    host_asm::MiniFuncDesc* __restrict__ d_funcs,
    host_asm::MiniAliasDesc* __restrict__ d_aliases,
    IrOp* __restrict__ d_ops,
    char* __restrict__ d_strs,
    char* __restrict__ d_asms)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;
    const TuEnv& env = d_envs[tu];
    if (env.has_real_asm != 1u) return;

    __shared__ uint32_t s_pos[5]; // 0=fpos, 1=apos, 2=opos, 3=spos, 4=mpos
    for (uint32_t k = 0, mpos = d_offs[tu].n_asm_bytes; k < env.num_top_asms && k < 64u; k++) { // the text of asm outside of functions comes first
        const uint32_t aoff = env.top_asm_offs[k], alen = env.top_asm_lens[k];
        if (aoff + alen <= env.asm_text_cap) for (uint32_t i = tid; i < alen; i += blockDim.x) d_asms[mpos + i] = env.asm_text[aoff + i];
        mpos += alen;
    }
    if (tid == 0u) {
        s_pos[0] = d_offs[tu].n_funcs;
        s_pos[1] = d_offs[tu].n_aliases;
        s_pos[2] = d_offs[tu].n_ops;
        s_pos[3] = d_offs[tu].n_str_bytes;
        uint32_t mpos = d_offs[tu].n_asm_bytes;
        for (uint32_t k = 0; k < env.num_top_asms && k < 64u; k++) mpos += env.top_asm_lens[k];
        s_pos[4] = mpos;
    }
    __syncthreads();

    const TuDesc& td = d_tus[tu];
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    uint32_t ncs   = (env.custom_secs && env.num_custom_secs <= env.max_custom_secs) ? env.num_custom_secs : 0u;

    for (uint32_t j = tid; j < td.func_count; j += 256u) {
        uint32_t gidx = td.func_start + j;
        const FuncJob& fj = d_jobs[gidx];
        if ((fj.func_flags & 16u) || !(fj.func_flags & 64u)) continue;

        const char* fn_p; uint32_t fn_l;
        mini_sym_name_slice(env, d_src, fj.sym_id, fn_p, fn_l);
        uint32_t sc_len = 0;
        const char* sc_p = nullptr;
        uint8_t link = LINK_STATIC, weak = 0;
        if (fj.sym_id < nsyms) {
            const SymRec& fs = env.syms[fj.sym_id];
            link = fs.linkage;
            weak = fs.is_weak;
            if (fs.section >= SEC_FIRST_CUSTOM && (uint32_t)(fs.section - SEC_FIRST_CUSTOM) < ncs) {
                const CustomSecRec& cs = env.custom_secs[fs.section - SEC_FIRST_CUSTOM];
                sc_len = cs.name_len;
                sc_p = tu_str_ptr(env, d_src, cs.name_off);
            }
        }

        const IrFuncMeta& fm = d_meta[gidx];
        const IrOp* src_ops = d_ir_arena + fm.ir_off;
        uint32_t need_str = fn_l + sc_len;
        uint32_t need_asm = 0u;
        for (uint32_t k = 0; k < fm.ir_len; k++) {
            const IrOp& o = src_ops[k];
            if (ir_refs_sym(o.op, o.r2)) {
                const char* p; uint32_t l;
                mini_sym_name_slice(env, d_src, (uint32_t)o.imm, p, l);
                need_str += l;
            } else if (o.op == IR_CLABEL) {
                need_str += (uint32_t)(o.imm >> 32);
            } else if (o.op == IR_INLINE_ASM) {
                need_asm += (uint32_t)(o.imm >> 32);
            }
        }

        uint32_t my_fpos = atomicAdd(&s_pos[0], 1u);
        uint32_t my_opos = (fm.ir_len > 0u) ? atomicAdd(&s_pos[2], fm.ir_len) : d_offs[tu].n_ops;
        uint32_t my_spos = (need_str > 0u)  ? atomicAdd(&s_pos[3], need_str)  : d_offs[tu].n_str_bytes;
        uint32_t my_mpos = (need_asm > 0u)  ? atomicAdd(&s_pos[4], need_asm)  : d_offs[tu].n_asm_bytes;

        auto push_str = [&](const char* src, uint32_t len) -> uint32_t {
            uint32_t o = my_spos;
            for (uint32_t i = 0; i < len; i++) d_strs[my_spos + i] = src[i];
            my_spos += len;
            return o;
        };

        uint32_t nm_off = push_str(fn_p, fn_l);
        uint32_t sc_off = (sc_len > 0u) ? push_str(sc_p, sc_len) : 0u;

        uint32_t op_start = my_opos;
        for (uint32_t k = 0; k < fm.ir_len; k++) {
            IrOp o = src_ops[k];
            if (ir_refs_sym(o.op, o.r2)) {
                const char* p; uint32_t l;
                mini_sym_name_slice(env, d_src, (uint32_t)o.imm, p, l);
                uint32_t so = push_str(p, l);
                o.imm = ((uint64_t)l << 32) | (uint64_t)so;
            } else if (o.op == IR_CLABEL) {
                uint32_t loff = (uint32_t)(o.imm & 0xFFFFFFFFULL);
                uint32_t llen = (uint32_t)(o.imm >> 32);
                uint32_t so = push_str(tu_str_ptr(env, d_src, loff), llen);
                o.imm = ((uint64_t)llen << 32) | (uint64_t)so;
            } else if (o.op == IR_INLINE_ASM) {
                uint32_t aoff = (uint32_t)(o.imm & 0xFFFFFFFFULL);
                uint32_t alen = (uint32_t)(o.imm >> 32);
                uint32_t mo = my_mpos;
                if (aoff + alen <= env.asm_text_cap) {
                    for (uint32_t i = 0; i < alen; i++) d_asms[my_mpos + i] = env.asm_text[aoff + i];
                }
                my_mpos += alen;
                o.imm = ((uint64_t)alen << 32) | (uint64_t)mo;
            }
            d_ops[my_opos++] = o;
        }

        host_asm::MiniFuncDesc fd{};
        fd.sym_id           = fj.sym_id;
        fd.name_off         = nm_off;
        fd.name_len         = fn_l;
        fd.sec_off          = sc_off;
        fd.sec_len          = sc_len;
        fd.op_off           = op_start;
        fd.op_len           = fm.ir_len;
        fd.linkage          = link;
        fd.is_weak          = weak;
        fd.used_callee_mask = fm.used_callee_mask;
        for (uint32_t r = 0; r < NUM_CALLEE_SAVED; r++) fd.callee_slot[r] = fm.callee_slot[r];
        d_funcs[my_fpos] = fd;
    }

    for (uint32_t s = tid; s < nsyms; s += 256u) {
        if (__ldg(&env.syms[s].is_alias) == 0u) continue;
        const SymRec& sym = env.syms[s];
        if (sym.alias_len == 0u) continue;
        const char* anm = tu_str_ptr(env, d_src, sym.alias_off);
        int32_t tsid = tu_find_sym_ro(env, d_src, env.sym_hash, fnv1a_hash(anm, sym.alias_len), anm, sym.alias_len);
        if (tsid >= 0 && (uint32_t)tsid < nsyms && (env.syms[tsid].is_referenced & 8u)) {
            const char* p; uint32_t l;
            mini_sym_name_slice(env, d_src, s, p, l);
            uint32_t my_apos = atomicAdd(&s_pos[1], 1u);
            uint32_t my_spos = atomicAdd(&s_pos[3], l + sym.alias_len);
            uint32_t no = my_spos;
            for (uint32_t i = 0; i < l; i++) d_strs[my_spos + i] = p[i];
            my_spos += l;
            uint32_t to = my_spos;
            for (uint32_t i = 0; i < sym.alias_len; i++) d_strs[my_spos + i] = anm[i];
            d_aliases[my_apos] = host_asm::MiniAliasDesc{no, l, to, sym.alias_len, sym.linkage, sym.is_weak, 0};
        }
    }
}

// ============================================================
// Persistent Grow-on-Demand VRAM Pool across Multi-Wave Builds
// (Eliminates 32 hipMalloc + 32 hipFree calls per wave!)
// ============================================================
struct DevBuf {
    void*  ptr = nullptr;
    size_t cap = 0;

    template <typename T>
    T* ensure(size_t count) {
        size_t bytes = count * sizeof(T);
        if (bytes == 0) bytes = 16;
        if (bytes > cap) {
            if (ptr) HIP_CHECK(gpu_free(ptr));
            HIP_CHECK(gpu_malloc(&ptr, bytes));
            cap = bytes;
            // To find what is read before it is written: the leftovers of other programs that are there otherwise are often zeros.
            static const bool poison = getenv("HIP_CC_POISON") != nullptr;
            if (poison) HIP_CHECK(hipMemset(ptr, 0x5B, bytes));
        }
        return (T*)ptr;
    }
    void release() {
        if (ptr) { gpu_free(ptr); ptr = nullptr; cap = 0; }
    }
};

struct BackendPool {
    DevBuf types, fields, params, syms, shash, thash;
    DevBuf rodata, data, drelocs, synth, envs;
    DevBuf csecs, cdata, asm_text;
    DevBuf raw_jobs, fcnt, foff, decl_scratches, deferred_decls, deferred_structs, deferred_inits;
    DevBuf def_claimed, live_def_idx, slow_structs, struct_scratches, large_structs, pend_a, pend_b;
    DevBuf set_batch, set_lists, set_tables, set_moved;
    DevBuf file_counts, big_inits, top_asm_room, pre_kinds, pre_items, pre_cnts, pre_next, pre_seg_n, pre_seg_parts, pre_parts, pre_cuts, pre_place, pre_part_n, pre_part_first, pre_raw, pre_packed, pre_use_n, pre_use_first, pre_win_n, pre_file_windows, pre_file_of, ao_base, ao_info, ao_names, ao_heads, ao_bloom, ao_counts, ao_packs, ao_progress, ao_rest, place_keys, place_vals, long_strings;
    DevBuf jobs, raw_flat_jobs, job_alive, front_a, front_b, live_cnt, live_off;
    DevBuf keys_in, keys_out, vals_in, vals_out;
    DevBuf ir_arena, meta, bumps, scratches, outgrown, flow_scratch, flow_trace, ir_info, ir_edges, ir_level, data_owners;
    DevBuf ir_to_byte, code_arena, reloc_arena;
    DevBuf elf_out, elf_szs, elf_offs, sym_map, elf_buf, prim_tmp;
    DevBuf mini_cnts, mini_offs, mini_funcs, mini_aliases, mini_ops, mini_strs, mini_asms;
    DevBuf parse_trace, opt_trace;
    DevBuf fork_tasks, fork_roots, fork_mem, fork_again, job_skip, parse_ctl, static_inits;
    DevBuf icf_ht, icf_keys, icf_canon, icf_has_dup, icf_ok, icf_fb, icf_stats;
    hipEvent_t ev0 = nullptr, ev1 = nullptr;

    void init_events() {
        if (!ev0) {
            HIP_CHECK(hipEventCreate(&ev0));
        }
        if (!ev1) HIP_CHECK(hipEventCreate(&ev1));
    }

    void release_all() {
        types.release(); fields.release(); params.release(); syms.release();
        shash.release(); thash.release(); rodata.release(); data.release();
        drelocs.release(); synth.release(); envs.release();
        csecs.release(); cdata.release(); asm_text.release();
        raw_jobs.release(); fcnt.release(); foff.release(); decl_scratches.release();
        deferred_decls.release(); deferred_structs.release(); deferred_inits.release();
        def_claimed.release(); live_def_idx.release(); slow_structs.release(); struct_scratches.release(); large_structs.release(); pend_a.release(); pend_b.release();
        file_counts.release(); big_inits.release(); top_asm_room.release(); for (DevBuf* b : {&set_batch, &set_lists, &set_tables, &set_moved, &pre_kinds, &ao_base, &ao_info, &ao_names, &ao_heads, &ao_bloom, &ao_counts, &ao_packs, &ao_progress, &ao_rest, &place_keys, &place_vals, &long_strings, &pre_next, &pre_seg_n, &pre_seg_parts, &pre_parts, &pre_cuts, &pre_place, &pre_part_n, &pre_part_first, &pre_raw, &pre_packed, &pre_use_n, &pre_use_first, &pre_win_n, &pre_file_windows, &pre_file_of}) b->release(); pre_items.release(); pre_cnts.release();
        jobs.release(); raw_flat_jobs.release(); job_alive.release();
        front_a.release(); front_b.release(); live_cnt.release(); live_off.release();
        keys_in.release(); keys_out.release(); vals_in.release(); vals_out.release();
        ir_arena.release(); meta.release(); bumps.release(); scratches.release(); flow_scratch.release(); flow_trace.release(); ir_info.release(); ir_edges.release(); ir_level.release(); data_owners.release();
        ir_to_byte.release(); code_arena.release(); reloc_arena.release();
        elf_out.release(); elf_szs.release(); elf_offs.release();
        sym_map.release(); elf_buf.release(); prim_tmp.release();
        mini_cnts.release(); mini_offs.release(); mini_funcs.release();
        mini_aliases.release(); mini_ops.release(); mini_strs.release(); mini_asms.release();
        parse_trace.release(); opt_trace.release();
        for (DevBuf* b : {&fork_tasks, &fork_roots, &fork_mem, &fork_again, &job_skip, &parse_ctl, &static_inits}) b->release();
        icf_ht.release(); icf_keys.release(); icf_canon.release();
        icf_has_dup.release(); icf_ok.release(); icf_fb.release(); icf_stats.release();
        if (ev0) { hipEventDestroy(ev0); ev0 = nullptr; }
        if (ev1) { hipEventDestroy(ev1); ev1 = nullptr; }
    }
};

// Two batches can be in the back end: the functions of one are compiled while another thread does the declarations of the
// next. What holds declarations exists twice, what only one of the halves needs once.
static BackendPool g_backend_pools[2], g_declarations_pool, g_functions_pool;
static BackendPool g_sets_pool; // the tables of sets of declarations while they are made

#include "gpu_decl_sets.hpp"

// How much stack the GPU code that is launched next has. The setting counts for all threads, and with more stack than usual there
// is only enough memory for one of them at a time.
class StackLimit {
    static std::shared_mutex& all() { static std::shared_mutex m; return m; }
    uint32_t mul = 1u;
public:
    explicit StackLimit(uint32_t m) { all().lock_shared(); set(m); }
    ~StackLimit() { set(1u); all().unlock_shared(); }
    StackLimit(const StackLimit&) = delete;
    void set(uint32_t m) { // times the usual size
        if (m == mul) return;
        if (mul == 1u) { all().unlock_shared(); all().lock(); }
        HIP_CHECK(hipDeviceSetLimit(hipLimitStackSize, GPU_STACK_BYTES * m));
        if (m == 1u) { all().unlock(); all().lock_shared(); }
        mul = m;
    }
};

// For HIP_CC_TRACE: the first n tokens from k on
static std::string tokens_text(const TokenStreamSoA& ts, uint32_t k, uint32_t n) {
    std::string text;
    for (const uint32_t e = k + n; k < e && k < ts.total_tokens; k++) {
        uint32_t off = 0, len = 0;
        char b[40] = {};
        HIP_CHECK(hipMemcpy(&off, ts.d_off + k, 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(&len, ts.d_len + k, 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(b, ts.d_src + off, std::min(len, 39u), hipMemcpyDeviceToHost));
        text += std::string(" ") + b;
    }
    return text;
}

void gpu_release_backend_pool() {
    for (BackendPool* p : {&g_backend_pools[0], &g_backend_pools[1], &g_declarations_pool, &g_functions_pool, &g_sets_pool}) p->release_all();
    g_decl_sets.clear();
    ir_optimize_flat_release();
}

static const char* const TU_TABLE_NAMES[TBL_COUNT] = {
    "types", "struct fields", "parameters", "symbols", "read-only data", "data", "data relocations", "generated names", "asm text", "functions", "IR operations", "bytes of code", "relocations", "nested code levels", "entries of a function", "function declarations"
};

// Capacity multiplier per TuTable, raised for the tables that turned out too small.
struct TableScale {
    // The IR, code and relocation buffers are shared by the whole batch and already large.
    static constexpr uint32_t MAX_STACK = 4u;
    static uint32_t max_of(uint32_t t) { return t == TBL_STACK ? MAX_STACK : (t >= TBL_IR && t < TBL_FUNC) ? 8u : 64u; }
    uint32_t mul[TBL_COUNT];
    float need[TBL_COUNT] = {}; // of the last try, see tu_table_needs()
    TableScale() { for (uint32_t& m : mul) m = 1u; }
    // Returns the name of a table that is already at its maximum, or nullptr.
    const char* grow(uint32_t full) {
        for (uint32_t t = 0; t < TBL_COUNT; t++) {
            if (!(full & (1u << t))) continue;
            if (mul[t] >= max_of(t)) return TU_TABLE_NAMES[t];
            const uint32_t old = mul[t];
            mul[t] *= (t >= TBL_IR && t < TBL_FUNC) ? 2u : 4u;
            while ((float)mul[t] < (float)old * need[t] && mul[t] < max_of(t)) mul[t] *= 2u; // each try costs a whole pass
        }
        return nullptr;
    }
    void trace(const char* what, uint32_t full) {
        const TableScale& s = *this; float need[TBL_COUNT];
        for (uint32_t t = 0; t < TBL_COUNT; t++) { need[t] = s.need[t]; this->need[t] = 0.0f; }
        if (!getenv("HIP_CC_TRACE")) return;
        for (uint32_t t = 0; t < TBL_COUNT; t++)
            if (full & (1u << t)) fprintf(stderr, "[TRACE] %s: table of %s was full (needs %.1f times as much), retrying with x%u\n", what, TU_TABLE_NAMES[t], need[t], mul[t]);
    }
};

// A daemon compiles many similar batches. One starts with the sizes that were enough for an earlier batch of the same
// kind, because finding out again that a table is too small costs a second pass.
struct ScaleMemory {
    struct Entry { uint32_t kind, count; TableScale scale; };
    std::vector<Entry> known;
    // Only for at most as many files as that batch had: the tables are per file, and these are known to fit in memory.
    TableScale start(uint32_t kind, uint32_t count) const {
        for (const Entry& e : known) if (e.kind == kind && count <= e.count) return e.scale;
        return {};
    }
    void keep(uint32_t kind, uint32_t count, TableScale scale) {
        // Deep nesting and huge functions are rare, and these two sizes leave fewer cores to work with.
        scale.mul[TBL_STACK] = scale.mul[TBL_FUNC] = 1u;
        if (std::all_of(scale.mul, scale.mul + TBL_COUNT, [](uint32_t m) { return m == 1u; })) return;
        for (Entry& e : known) if (e.kind == kind) {
            bool more = false;
            for (uint32_t t = 0; t < TBL_COUNT; t++) more |= scale.mul[t] > e.scale.mul[t];
            if (count >= e.count || more) e = {kind, count, scale};
            return;
        }
        known.push_back({kind, count, scale});
    }
};

// Lays out all deferred structs, one level of by-value nesting per pass: a struct is ready once
// everything it holds was finished by an earlier pass. `d_cnt` needs two counters.
// What the kernels that read structs need
struct StructReaders {
    StructScratch* d_scratch; uint32_t cores;      // of StructScratch::LANES each
    DeclScratch* d_large_scratch; uint32_t larges; // for k_read_large_structs()
    uint32_t* d_large;                             // [0]: how many, then their numbers
    uint32_t groups(uint32_t n) const { return std::min((n + StructScratch::LANES - 1u) / StructScratch::LANES, cores); }
    void start() const { HIP_CHECK(hipMemsetAsync(d_large, 0, sizeof(uint32_t))); }
    void read_large(const TokenStreamSoA& ts, DeferredStructDef* d_defs, uint32_t* d_def_cnt, uint32_t max_defs, TuEnv* d_envs) const {
        uint32_t n = 0u;
        HIP_CHECK(hipMemcpy(&n, d_large, sizeof(n), hipMemcpyDeviceToHost));
        if (n) k_read_large_structs<<<std::min(n, larges), 1>>>(ts, d_defs, d_large + 1, n, d_def_cnt, max_defs, d_envs, d_large_scratch);
    }
};
static void layout_all_deferred_structs(
    BackendPool& P, const TokenStreamSoA& ts, DeferredStructDef* d_defs, uint32_t* d_def_cnt, uint32_t max_defs, TuEnv* d_envs, const StructReaders& readers,
    uint32_t* d_cnt, uint32_t first_blocks, uint32_t sm_cnt, uint32_t& passes, uint32_t& first_rem, bool& is_stuck)
{
    uint32_t* d_in  = P.pend_a.ensure<uint32_t>(max_defs);
    uint32_t* d_out = P.pend_b.ensure<uint32_t>(max_defs);
    uint32_t cnt[2] = {}; // structs without a size, and those of them whose members are not read yet
    auto read_pending = [&]() -> uint32_t {
        HIP_CHECK(hipMemcpy(cnt, d_cnt, sizeof(cnt), hipMemcpyDeviceToHost));
        return (cnt[0] < max_defs) ? cnt[0] : max_defs;
    };
    auto count_defs = [&]() -> uint32_t {
        uint32_t n = 0u;
        HIP_CHECK(hipMemcpy(&n, d_def_cnt, sizeof(n), hipMemcpyDeviceToHost));
        return std::min(n, max_defs);
    };
    HIP_CHECK(hipMemsetAsync(d_cnt, 0, sizeof(cnt)));
    k_layout_deferred_structs<<<first_blocks, 128>>>(
        d_defs, d_def_cnt, max_defs, d_envs, 2u, 0u, d_in, d_cnt);
    uint32_t pend = first_rem = read_pending();
    uint32_t known = cnt[1] ? count_defs() : 0u;
    passes = 1u;
    // Tags repeat after 254 passes, which can hide a finished struct for one pass; two passes
    // without progress mean the rest contain themselves, which only invalid code can do.
    for (uint32_t tag = 3u, stuck = 0u, waiting = cnt[1]; pend > 0u; tag = (tag < 255u) ? tag + 1u : 2u) {
        const bool force = (stuck == 2u);
        is_stuck |= force;
        if (waiting) {
            readers.start();
            k_read_waiting_structs<<<readers.groups(pend), StructScratch::LANES>>>(ts, d_defs, d_in, pend, d_def_cnt, max_defs, d_envs, readers.d_scratch, force ? 1u : 0u, readers.d_large + 1, readers.d_large);
            readers.read_large(ts, d_defs, d_def_cnt, max_defs, d_envs);
            const uint32_t now = count_defs(); // unnamed structs in them that have to wait for others are new in the table
            if (now > known) {
                std::vector<uint32_t> added(now - known);
                for (uint32_t i = 0; i < added.size(); i++) added[i] = known + i;
                HIP_CHECK(hipMemcpy(d_in + pend, added.data(), sizeof(uint32_t) * added.size(), hipMemcpyHostToDevice));
                pend += now - known; known = now;
            }
        }
        HIP_CHECK(hipMemsetAsync(d_cnt, 0, sizeof(cnt)));
        uint32_t blocks = (pend + 127u) / 128u;
        if (blocks > sm_cnt * 4u) blocks = sm_cnt * 4u;
        k_layout_deferred_structs_list<<<blocks, 128>>>(
            d_defs, d_in, pend, max_defs, d_envs, tag, force ? 1u : 0u, d_out, d_cnt);
        passes++;
        if (force) break;
        const uint32_t left = read_pending();
        stuck   = (left == pend && cnt[1] == waiting) ? stuck + 1u : 0u;
        waiting = cnt[1];
        pend    = left;
        std::swap(d_in, d_out);
    }
}

// Declares most names of the files, see gpu_decl_any_order.hpp. r: without the tables that only this needs
static void declare_in_any_order(BackendPool& P, AoRun r, const FileItems& f, uint32_t workers, uint32_t& items, uint32_t& rounds) {
    const uint32_t chunks = r.n_chunks = f.n_windows;
    items = f.n_items;
    r.items = f.items; r.base = f.base; r.cnts = f.cnts; r.file_of = f.file_of; r.file_chunks = f.file_windows;
    if (!items) return;
    r.info     = P.ao_info.ensure<AoItem>(items);
    r.names    = P.ao_names.ensure<AoName>((size_t)items * 2u);
    r.heads    = P.ao_heads.ensure<int32_t>((size_t)r.n_files * 2u * AO_HEADS);
    r.bloom    = P.ao_bloom.ensure<uint32_t>((size_t)r.n_files * AO_BLOOM_WORDS);
    r.counts   = P.ao_counts.ensure<AoCounts>(chunks);
    r.packs    = P.ao_packs.ensure<AoPacks>(r.n_files);
    r.rest     = P.ao_rest.ensure<uint32_t>(items);
    r.progress = P.ao_progress.ensure<uint32_t>(4u);
    HIP_CHECK(hipMemsetAsync(r.heads, 0xFF, sizeof(int32_t) * r.n_files * 2u * AO_HEADS));
    HIP_CHECK(hipMemsetAsync(r.bloom, 0, sizeof(uint32_t) * r.n_files * AO_BLOOM_WORDS));
    const uint32_t settle = (r.n_files + 63u) / 64u;
    k_ao_enter<<<chunks, 32>>>(r);
    k_ao_classify<<<chunks, 32>>>(r);
    k_ao_offsets<<<r.n_files, 32>>>(r);
    k_ao_tags<<<chunks, 32>>>(r);
    k_ao_settle<<<settle, 64>>>(r, 0u);
    for (rounds = 0u; rounds < AO_MAX_ROUNDS;) {
        HIP_CHECK(hipMemsetAsync(r.progress, 0, sizeof(uint32_t) * 4u));
        k_ao_round<<<chunks, 32>>>(r, rounds++);
        k_ao_settle<<<settle, 64>>>(r, 0u);
        uint32_t now[2];
        HIP_CHECK(hipMemcpy(now, r.progress, sizeof(now), hipMemcpyDeviceToHost));
        if (!now[0] || !now[1]) break;
    }
    k_ao_list<<<chunks, 32>>>(r);
    uint32_t rest = 0u;
    HIP_CHECK(hipMemcpy(&rest, r.progress + 2, sizeof(rest), hipMemcpyDeviceToHost));
    if (rest) k_ao_rest<<<std::min(rest, workers), 32>>>(r, rest);
    k_ao_finish<<<chunks, 32>>>(r);
    k_ao_settle<<<settle, 64>>>(r, 1u);
}

// The sums of all entries before each, and of all n.
static uint32_t sum_up(BackendPool& P, const uint32_t* in, uint32_t* out, uint32_t n) {
    size_t bytes = 0;
    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, bytes, in, out, n));
    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(P.prim_tmp.ensure<uint8_t>(bytes + 16), bytes, in, out, n));
    uint32_t all = 0;
    HIP_CHECK(hipMemcpy(&all, out + n - 1u, sizeof(all), hipMemcpyDeviceToHost));
    return all;
}
// The declarations of the segments: those of segment s begin at d_first[d_seg_parts[s]]
struct SegItems { PreDeclItem* d_items; uint32_t n; uint32_t *d_seg_parts, *d_first; };
// Finds them. Each different segment of text is looked at once.
static SegItems find_declarations(BackendPool& P, const TokenStreamSoA& ts) {
    const SharedText& st = ts.shared;
    const uint32_t cores = (uint32_t)gpu_dev_info().sm_count;
    auto groups = [&](uint32_t n) { return std::max(1u, std::min(cores * 16u, (n + 255u) / 256u)); };
    uint32_t* d_next = P.pre_next.ensure<uint32_t>(2); // for k_decl_prescan, for k_pre_cuts
    HIP_CHECK(hipMemsetAsync(d_next, 0, 2u * sizeof(uint32_t)));
    uint32_t* d_seg_n = P.pre_seg_n.ensure<uint32_t>(st.n_segs + 1u);
    uint32_t* d_seg_parts = P.pre_seg_parts.ensure<uint32_t>(st.n_segs + 1u);
    k_count_parts<<<groups(st.n_segs + 1u), 256>>>(st.d_desc, st.n_segs, d_seg_n);
    const uint32_t n_parts = sum_up(P, d_seg_n, d_seg_parts, st.n_segs + 1u);
    PrePart* d_parts = P.pre_parts.ensure<PrePart>(n_parts + 1u);
    uint32_t* d_cuts = P.pre_cuts.ensure<uint32_t>(n_parts + 1u);
    uint32_t* d_place = P.pre_place.ensure<uint32_t>(n_parts + 1u);
    uint32_t* d_cnts = P.pre_part_n.ensure<uint32_t>(n_parts + 1u);
    uint32_t* d_first = P.pre_part_first.ensure<uint32_t>(n_parts + 1u);
    PreDeclItem* d_raw = P.pre_raw.ensure<PreDeclItem>((size_t)pre_part_room(ts.total_tokens, n_parts) + 8u);
    HIP_CHECK(hipMemsetAsync(d_cnts + n_parts, 0, sizeof(uint32_t)));
    if (n_parts) {
        k_list_parts<<<groups(st.n_segs), 256>>>(d_seg_parts, st.n_segs, d_parts);
        k_pre_cuts<<<std::min(n_parts, cores * 32u), 32>>>(ts, d_parts, n_parts, d_next + 1, d_cuts);
        k_decl_prescan<<<std::min(n_parts, cores * 10u), 32>>>(ts, d_parts, d_cuts, n_parts, d_next, d_raw, d_place, d_cnts);
    }
    const uint32_t different = sum_up(P, d_cnts, d_first, n_parts + 1u);
    PreDeclItem* d_packed = P.pre_packed.ensure<PreDeclItem>(different + 1u);
    if (different) k_pack_items<<<std::min(n_parts, cores * 32u), 32>>>(d_raw, d_place, d_cnts, d_first, n_parts, d_packed);
    if (different) k_top_asm_measure<<<groups(different), 256>>>(ts, d_packed, different);
    return {d_packed, different, d_seg_parts, d_first};
}
// Lists the declarations of each file. st: the text of the batch, but the files can have fewer segments than there
static FileItems list_declarations(BackendPool& P, const SharedText& st, const SegItems& segs, uint32_t num_tus) {
    FileItems f{};
    const uint32_t cores = (uint32_t)gpu_dev_info().sm_count;
    auto groups = [&](uint32_t n) { return std::max(1u, std::min(cores * 16u, (n + 255u) / 256u)); };
    uint32_t* d_kinds = P.pre_kinds.ensure<uint32_t>(3); // see k_file_items()
    HIP_CHECK(hipMemsetAsync(d_kinds, 0, 3u * sizeof(uint32_t)));
    uint32_t* d_use_n = P.pre_use_n.ensure<uint32_t>(st.n_uses + 1u);
    uint32_t* d_use_first = P.pre_use_first.ensure<uint32_t>(st.n_uses + 1u);
    k_count_uses<<<groups(st.n_uses + 1u), 256>>>(st, segs.d_seg_parts, segs.d_first, d_use_n);
    f.n_items = sum_up(P, d_use_n, d_use_first, st.n_uses + 1u);
    uint32_t* d_win_n = P.pre_win_n.ensure<uint32_t>(num_tus + 1u);
    f.file_windows = P.pre_file_windows.ensure<uint32_t>(num_tus + 1u);
    k_count_windows<<<groups(num_tus + 1u), 256>>>(st, d_use_first, num_tus, d_win_n);
    f.n_windows = sum_up(P, d_win_n, f.file_windows, num_tus + 1u);
    f.items   = P.pre_items.ensure<PreDeclItem>(f.n_items + 1u);
    f.base    = P.ao_base.ensure<uint32_t>(f.n_windows + 1u);
    f.cnts    = P.pre_cnts.ensure<uint32_t>(f.n_windows + 1u);
    f.file_of = P.pre_file_of.ensure<uint32_t>(f.n_windows + 1u);
    if (!f.n_items) return f;
    k_list_windows<<<std::min(num_tus, cores * 16u), 64>>>(st, d_use_first, f.file_windows, num_tus, f.base, f.cnts, f.file_of);
    uint32_t* d_room = P.top_asm_room.ensure<uint32_t>(num_tus + 1u);
    HIP_CHECK(hipMemsetAsync(d_room, 0, sizeof(uint32_t) * (num_tus + 1u)));
    k_file_items<<<std::min(f.n_windows, cores * 8u), PRE_WINDOW>>>(st, segs.d_seg_parts, segs.d_first, segs.d_items, d_use_first, f.base, f.cnts, f.file_of, f.n_windows, num_tus, f.items, d_kinds, d_room);
    HIP_CHECK(hipMemcpy(&f.asm_room, d_room + num_tus, sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(f.kinds, d_kinds, sizeof(f.kinds), hipMemcpyDeviceToHost));
    return f;
}

static std::vector<FileCounts> count_declared(BackendPool& P, const FileItems& f, uint32_t num_tus) {
    std::vector<FileCounts> h(num_tus);
    if (!f.n_items) return h;
    FileCounts* d = P.file_counts.ensure<FileCounts>(num_tus);
    HIP_CHECK(hipMemsetAsync(d, 0, sizeof(FileCounts) * num_tus));
    k_count_declared<<<f.n_windows, 128>>>(f, (const uint32_t*)P.top_asm_room.ptr, d);
    HIP_CHECK(hipMemcpy(h.data(), d, sizeof(FileCounts) * num_tus, hipMemcpyDeviceToHost));
    return h;
}

// Places the variables that are only noted so far, see INIT_PLACE. n: all records in d_inits
static void place_noted_vars(BackendPool& P, const TokenStreamSoA& ts, DeferredGlobalInit* d_inits, uint32_t n, TuEnv* d_envs, uint32_t num_tus) {
    if (!n) return;
    uint64_t* d_keys = P.place_keys.ensure<uint64_t>((size_t)n * 2u);
    uint32_t* d_vals = P.place_vals.ensure<uint32_t>((size_t)n * 2u);
    k_unplaced_keys<<<(n + 255u) / 256u, 256>>>(d_inits, n, d_envs, d_keys, d_vals);
    size_t bytes = 0;
    HIP_CHECK(hipcub::DeviceRadixSort::SortPairs(nullptr, bytes, d_keys, d_keys + n, d_vals, d_vals + n, n, 0, 48));
    void* d_tmp = P.prim_tmp.ensure<uint8_t>(bytes + 16);
    HIP_CHECK(hipcub::DeviceRadixSort::SortPairs(d_tmp, bytes, d_keys, d_keys + n, d_vals, d_vals + n, n, 0, 48)); // 16 bits are enough for the files
    k_place_vars<<<num_tus, 1>>>(ts, d_inits, d_envs, num_tus, d_keys + n, d_vals + n, n);
}

// Finds a live function that has no complete machine code.
__global__ void k_find_failed_func(const FuncJob* d_jobs, uint32_t num_jobs, uint32_t* d_first) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= num_jobs) return;
    const FuncJob& fj = d_jobs[j];
    if (fj.func_flags & (16u | 64u)) return; // dead (live duplicates already copied its code), or assembled on the host
    if (fj.error_code != 0 || fj.code_len == 0u) atomicMin(d_first, j);
}
struct FailedFunc { uint32_t tu_id, tokens, src_off; int32_t error_code; char name[128]; };
__global__ void k_describe_func(const FuncJob* d_jobs, const TuEnv* d_envs, const char* d_src, const uint32_t* d_tok_off, uint32_t jid, FailedFunc* d_out) {
    const FuncJob& fj = d_jobs[jid];
    const TuEnv& env = d_envs[fj.tu_id];
    const SymRec& s = env.syms[fj.sym_id];
    const char* nm = tu_str_ptr(env, d_src, s.name_off);
    uint32_t n = (s.name_len < 127u) ? s.name_len : 127u;
    for (uint32_t i = 0; i < n; i++) d_out->name[i] = nm[i];
    d_out->name[n] = 0;
    d_out->tu_id = fj.tu_id; d_out->tokens = fj.tok_len; d_out->error_code = fj.error_code;
    d_out->src_off = d_tok_off[fj.code_off > fj.body_start && fj.code_off <= fj.body_end ? fj.code_off : fj.body_start];
}

// The rest of the sentence "could not compile ...: ".
static const char* error_text(int32_t code) {
    switch (code) {
        case ERR_NESTING:     return "it is nested too deeply";
        case -98: case ERR_TABLES: return "it is too large";
        case -99:             return "out of compiler memory";
        case ERR_UNION_CAST:  return "it casts a value to a union that has no member of its type";
        case ERR_NO_LABEL:    return "it jumps to a label that does not exist";
        case ERR_INIT:        return "an initializer does not fit the type of its object";
        case ERR_NO_MEMBER:   return "it names a struct member that does not exist";
        case ERR_UNDECLARED:  return "it uses a name that is not declared";
        case ERR_OPERANDS:    return "the types of an operator, conversion or argument do not fit";
        case ERR_COMPLEX:     return "arithmetic with _Complex is not supported";
        case ERR_NESTED_FUNC: return "functions inside functions are not supported";
        case ERR_ALLOCA: return "it calls alloca in the arguments of another call";
        case ERR_VLA: return "an array of variable length can't be static or extern";
        case ERR_BUILTIN:     return "it uses a compiler builtin that is not supported";
        case ERR_ASM_OPERAND: return "it has an inline asm operand that is not supported";
        case ERR_VECTOR:      return "it uses a vector operation or type that is not supported";
        case ERR_CLEANUP:     return "a cleanup function is not declared";
        case ERR_EXPRESSION:  return "an expression is missing or not supported";
        case ERR_DECL_ATTR:   return "an attribute is not supported there";
        case ERR_INCOMPLETE:  return "it needs the size of a type that is not complete";
        case ERR_ARG_COUNT:   return "a call has the wrong number of arguments";
        case ERR_LVALUE:      return "it needs an object to assign to or to take the address of";
        case ERR_ASSERT:      return "a static assertion is false";
        case ERR_ARRAY_SIZE:  return "the size of an array is negative or too large";
        case ERR_SYNTAX:      return "a `;`, `)` or `]` is missing";
        case ERR_TYPE_NAME:   return "its type is not declared";
        case ERR_REDECLARED:  return "it declares a name twice in one block, or has two defaults in a switch";
        case ERR_STRAY_CASE:  return "a case is not in a switch";
        default:              return "no code was generated";
    }
}
// A file-scope declaration that can't be compiled, or an initializer that is not constant or does not fit.
static bool report_bad_init(const std::vector<TuEnv>& envs, const char* d_src, CompiledObjResult& out) {
    for (uint32_t tu = 0; tu < envs.size(); tu++) {
        const TuEnv& e = envs[tu];
        if (e.init_error_len == 0u) continue;
        char text[64] = {};
        const uint32_t n = e.init_error_len < sizeof(text) - 1 ? e.init_error_len : (uint32_t)sizeof(text) - 1;
        HIP_CHECK(hipMemcpy(text, d_src + e.init_error_off, n, hipMemcpyDeviceToHost));
        out.error = e.init_error_code != 0 ? std::string("the declaration at '") + text + "': " + error_text(e.init_error_code)
                                           : std::string("the initializer at '") + text + "' is not constant or does not fit the type of its object";
        out.error_tu = tu;
        out.error_off = e.init_error_off;
        return true;
    }
    return false;
}

// HIP_CC_POISON=1: fills the scratch memory of the function workers with garbage. New VRAM is mostly
// zero, so a field that is used without being set only goes wrong after the pool was used before.
__global__ void k_poison(uint32_t* d_mem, size_t words) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) d_mem[i] = 0x5B5B5B5Bu;
}

// Lists the functions that need larger tables (bit 0 of d_ctrl[1]) or a larger stack (bit 1).
__global__ void k_find_outgrown(const FuncJob* d_jobs, uint32_t num_jobs, uint32_t* d_list, uint32_t cap, uint32_t* d_ctrl) {
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < num_jobs; j += gridDim.x * blockDim.x) {
        const int32_t code = d_jobs[j].error_code;
        const uint32_t need = (code == ERR_TABLES || code == -98) ? 1u : (code == ERR_NESTING) ? 2u : 0u;
        if (need == 0u) continue;
        atomicOr(&d_ctrl[1], need);
        const uint32_t i = atomicAdd(&d_ctrl[0], 1u);
        if (i < cap) d_list[i] = j;
    }
}
// Before a function is compiled again: the statics that it has put into custom sections are there from the first time.
// Programs go through such sections as a list, so they become ordinary variables, which are removed because nothing uses them.
__global__ void k_forget_entries(const FuncJob* d_jobs, const uint32_t* d_list, uint32_t n, TuEnv* d_envs) {
    if (blockIdx.x >= n) return;
    const FuncJob& fj = d_jobs[d_list[blockIdx.x]];
    TuEnv& env = d_envs[fj.tu_id];
    char own[16] = {'.', 'L', 's'}; // see "unique synthetic name" in the function parser
    uint32_t len = 3u, unit = 1u;
    while (fj.sym_id / unit >= 10u) unit *= 10u;
    for (; unit; unit /= 10u) own[len++] = (char)('0' + fj.sym_id / unit % 10u);
    own[len++] = '_';
    const uint32_t items = std::min(env.num_cdata_items, env.max_cdata_items), syms = std::min(env.num_syms, env.max_syms), relocs = std::min(env.num_data_relocs, env.max_data_relocs);
    for (uint32_t i = threadIdx.x; i < items; i += blockDim.x) {
        CustomDataItem& it = env.cdata_items[i];
        if (it.sym_id >= syms || !(env.syms[it.sym_id].name_off & 0x80000000u)) continue;
        SymRec& s = env.syms[it.sym_id];
        const char* name = env.synth_names + (s.name_off & 0x7FFFFFFFu);
        bool mine = s.name_len > len;
        for (uint32_t c = 0; c < len && mine; c++) mine = name[c] == own[c];
        if (!mine) continue;
        const bool data = it.data_off != UINT32_MAX;
        for (uint32_t k = 0; k < relocs && data; k++) {
            RelocRec& r = env.data_relocs[k];
            if (r.src_sec >= SEC_FIRST_CUSTOM && r.offset >= it.data_off && r.offset < it.data_off + it.size) r.src_sec = SEC_DATA;
        }
        s.section = data ? SEC_DATA : SEC_BSS;
        s.marks = 0;
        it.sec_idx = 0xFFu; // no section
    }
}
// `again`: before the functions run again that didn't have enough
__global__ void k_set_stack_bytes(TuEnv* d_envs, uint32_t num_tus, uint32_t bytes, bool again) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < num_tus; i += gridDim.x * blockDim.x) {
        d_envs[i].stack_bytes = bytes;
        TuEnv& e = d_envs[i];
        // What is left in `deep` was not in one of these functions: the whole batch has to run again.
        if (again && !(e.deep[0] | e.deep[1] | e.deep[2] | e.deep[3])) e.overflow &= ~(1u << TBL_STACK);
    }
}

// Compiles the batch once; returns the full tables as a TuTable bit mask, in
// which case `out` holds no objects.
// Declares everything and finds the functions to compile. `functions` is what is left to do with them, in whichever thread.
// What is known after the declarations of some files.
struct Declared {
    uint32_t full = 0u;           // a table that was too small, or 0: see TuTable
    bool stuck = false;           // some structs need the size of something that has none
    std::vector<TuEnv> h_envs;    // as they were at first
    TuEnv* d_envs; uint64_t n_syms, n_data; uint8_t* d_all_data;
    FuncJob* d_raw_jobs; uint32_t *d_fcnt, *d_foff, *d_bumps;
    DeferredFuncDecl* d_deferred; uint32_t h_n_def_pre, h_n_str_pre, h_ni_pre, h_n_slow_str, layout_passes, layout_p0_rem;
    hipEvent_t de_cl = nullptr, de_pre = nullptr, de_3a = nullptr, de_3sf = nullptr, de_3ss = nullptr, de_3s = nullptr, de_3f = nullptr, de_3i = nullptr; // for HIP_CC_TRACE
    std::array<hipEvent_t*, 8> events() { return {&de_cl, &de_pre, &de_3a, &de_3sf, &de_3ss, &de_3s, &de_3f, &de_3i}; }
};
// The sets that the files of a batch use, with their places in it.
struct SetsInUse {
    std::vector<SetUse> uses; std::vector<SetTables> tables;
    SetUse* d_uses = nullptr; SetTables* d_tables = nullptr;
    uint32_t funcs = 0u; // all entries that the files get of SetTables::funcs
    const SetTables* of(uint32_t file) const { return uses[file].set == UINT32_MAX ? nullptr : &tables[uses[file].set]; }
};
// Declares everything that is in `files`. sets: what some of them start with, or null. P: for the results, D: for what is only needed until
// the functions are compiled
static void declare_files(Declared& R, BackendPool& P, BackendPool& D, const TokenStreamSoA& ts, const FileItems& files, const SetsInUse* sets, TuDesc* d_tus, uint32_t num_tus,
                          const std::vector<uint32_t>& flags_of, const TableScale& scale, std::function<void()>* start_bg_pin, bool tr)
{

    // The tables of all files together decide how many files fit into memory, so each file gets what its declarations are likely to need:
    // about a third more than the most of any file of Linux, GCC, curl, waytator, SQLite and others. One that needs more is set aside,
    // or the batch is done again.
    std::vector<TuEnv>& h_envs = R.h_envs;
    h_envs.resize(num_tus);
    uint64_t n_types = 0, n_fields = 0, n_params = 0, n_syms = 0, n_rodata = 0, n_data = 0, n_drelocs = 0, n_synth = 0, n_cdata = 0, n_asm = 0, n_jobs = 0;
    {
        const std::vector<FileCounts> counts = count_declared(D, files, num_tus);
        const bool few = num_tus <= 8u; // memory doesn't matter, doing it again would
        for (uint32_t t = 0; t < num_tus; t++) {
            const FileCounts& c = counts[t];
            const uint32_t* k = c.of_kind;
            const uint32_t vars = k[PRE_EXTERN_VAR] + k[PRE_EXTERN_TYPEOF] + k[PRE_VAR] + k[PRE_SERIAL] + k[PRE_TYPEDEF], more = few ? 4u : 1u;
            TuEnv& e = h_envs[t];
            memset(&e, 0, sizeof(e));
            const SetTables* set = sets ? sets->of(t) : nullptr;
            // `n` and how much the table has to grow, in multiples of `step`
            auto size = [&](uint32_t table, uint32_t n, uint32_t step = 64u) { return scale.mul[table] * ((more * n + step - 1u) / step * step); };
            e.max_types       = size(TBL_TYPES, 4096u + (k[PRE_STRUCT] + vars + k[PRE_FUNC] / 4u + c.struct_tokens / 16u) * 3u / 2u);
            e.max_fields      = size(TBL_FIELDS, 4096u + c.struct_tokens / 4u);
            e.max_params      = size(TBL_PARAMS, 8192u + k[PRE_FUNC] * 3u / 4u);
            e.max_syms        = size(TBL_SYMS, 4096u + (k[PRE_FUNC] + vars + k[PRE_ADDRESSABLE] * 2u + c.enum_tokens / 4u) * 5u / 4u);
            e.max_jobs        = size(TBL_JOBS, 5120u + (k[PRE_FUNC] + k[PRE_ADDRESSABLE] + k[PRE_SERIAL]) * 5u / 8u);
            e.max_data_relocs = size(TBL_DRELOCS, 8192u + (k[PRE_VAR] + k[PRE_ADDRESSABLE]) * 2u);
            e.rodata_cap      = size(TBL_RODATA, few ? 1u << 20 : 192u << 10, 4096u);
            e.data_cap        = size(TBL_DATA, few ? 1u << 20 : 384u << 10, 4096u);
            e.synth_cap       = size(TBL_SYNTH, 64u << 10);
            e.asm_text_cap    = size(TBL_ASM, ((flags_of[t] & CF_KERNEL_MODEL) ? 128u << 10 : 16u << 10) + c.asm_room + c.asm_room / 8u);
            e.max_cdata_items = scale.mul[TBL_SYMS] * MAX_CDATA_ITEMS_TU;
            if (set) { // the file starts with a copy of its tables
                e.max_types += e.num_types = set->n_types; e.max_fields += e.num_fields = set->n_fields; e.max_params += e.num_params = set->n_params;
                e.max_syms += e.num_syms = set->n_syms; e.synth_cap += e.synth_used = set->n_synth; e.max_jobs += set->n_jobs;
            }
            e.sym_base = (uint32_t)n_syms; e.job_base = (uint32_t)n_jobs;
            n_types += e.max_types; n_fields += e.max_fields; n_params += e.max_params; n_syms += e.max_syms; n_rodata += e.rodata_cap; n_data += e.data_cap;
            n_drelocs += e.max_data_relocs; n_synth += e.synth_cap; n_cdata += e.max_cdata_items; n_asm += e.asm_text_cap; n_jobs += e.max_jobs;
        }
    }
    TypeRec*      d_all_types   = P.types.ensure<TypeRec>(n_types);
    FieldRec*     d_all_fields  = P.fields.ensure<FieldRec>(n_fields);
    FuncParamRec* d_all_params  = P.params.ensure<FuncParamRec>(n_params);
    SymRec*       d_all_syms    = P.syms.ensure<SymRec>(n_syms);
    int32_t*      d_all_shash   = P.shash.ensure<int32_t>((size_t)num_tus * TU_SYM_HASH_CAP);
    int32_t*      d_all_thash   = P.thash.ensure<int32_t>((size_t)num_tus * TU_SYM_HASH_CAP);
    uint8_t*      d_all_rodata  = P.rodata.ensure<uint8_t>(n_rodata);
    uint8_t*      d_all_data    = P.data.ensure<uint8_t>(n_data);
    RelocRec*     d_all_drelocs = P.drelocs.ensure<RelocRec>(n_drelocs);
    char*         d_all_synth   = P.synth.ensure<char>(n_synth);
    CustomSecRec* d_all_csecs   = P.csecs.ensure<CustomSecRec>((size_t)num_tus * MAX_CUSTOM_SECS_TU);
    CustomDataItem* d_all_cdata = P.cdata.ensure<CustomDataItem>(n_cdata);
    char*         d_all_asm_txt = P.asm_text.ensure<char>(n_asm);
    TuEnv*        d_envs        = P.envs.ensure<TuEnv>(num_tus);

    auto be_t0 = std::chrono::high_resolution_clock::now();
    HIP_CHECK(hipMemsetAsync(d_all_shash, 0xFF, (size_t)num_tus * TU_SYM_HASH_CAP * sizeof(int32_t)));
    HIP_CHECK(hipMemsetAsync(d_all_thash, 0xFF, (size_t)num_tus * TU_SYM_HASH_CAP * sizeof(int32_t)));
    HIP_CHECK(hipMemsetAsync(d_all_data,  0x00, n_data));
    HIP_CHECK(hipMemsetAsync(d_all_syms,  0x00, n_syms * sizeof(SymRec)));

    for (uint32_t t = 0; t < num_tus; t++) {
        TuEnv& e = h_envs[t];
        e.types           = d_all_types;   d_all_types   += e.max_types;
        e.fields          = d_all_fields;  d_all_fields  += e.max_fields;
        e.params          = d_all_params;  d_all_params  += e.max_params;
        e.syms            = d_all_syms + e.sym_base;
        e.sym_hash        = d_all_shash + (size_t)t * TU_SYM_HASH_CAP;
        e.tag_hash        = d_all_thash + (size_t)t * TU_SYM_HASH_CAP;
        e.rodata          = d_all_rodata;  d_all_rodata  += e.rodata_cap;
        e.data            = t ? h_envs[t - 1u].data + h_envs[t - 1u].data_cap : d_all_data;
        e.data_relocs     = d_all_drelocs; d_all_drelocs += e.max_data_relocs;
        e.synth_names     = d_all_synth;   d_all_synth   += e.synth_cap;
        e.single_threaded = 1u;
        e.compile_flags   = flags_of[t];
        e.custom_secs     = d_all_csecs + (size_t)t * MAX_CUSTOM_SECS_TU; e.max_custom_secs = MAX_CUSTOM_SECS_TU;
        e.cdata_items     = d_all_cdata;   d_all_cdata   += e.max_cdata_items;
        e.asm_text        = d_all_asm_txt; d_all_asm_txt += e.asm_text_cap;
        e.wave_src        = ts.d_src;
        e.text            = ts.shared;
        e.text_base       = ts.shared.d_base + (size_t)t * ts.shared.n_segs;
        e.stack_bytes     = GPU_STACK_BYTES * scale.mul[TBL_STACK];
    }
    HIP_CHECK(hipMemcpy(d_envs, h_envs.data(), sizeof(TuEnv) * num_tus, hipMemcpyHostToDevice));

    float fms = 0;
    FuncJob*     d_raw_jobs       = D.raw_jobs.ensure<FuncJob>(n_jobs);
    uint32_t*    d_fcnt           = D.fcnt.ensure<uint32_t>(num_tus + 1);
    uint32_t*    d_foff           = P.foff.ensure<uint32_t>(num_tus + 1);
    const uint32_t sm_cnt         = (uint32_t)gpu_dev_info().sm_count;
    uint32_t     max_decl_w       = sm_cnt * 7u;
    uint32_t     decl_workers     = (num_tus < max_decl_w) ? num_tus : max_decl_w;
    if (decl_workers < 1) decl_workers = 1;
    uint32_t     struct_workers   = sm_cnt * 32u; // as many as have room for their registers
    DeclScratch* d_decl_scratches = D.decl_scratches.ensure<DeclScratch>(decl_workers);
    uint32_t     max_deferred     = files.kinds[0] + num_tus * 512u + 8192u; // and what isn't as plain
    max_deferred *= scale.mul[TBL_DECLS];
    if (sets) max_deferred += sets->funcs;
    DeferredFuncDecl* d_deferred  = D.deferred_decls.ensure<DeferredFuncDecl>(max_deferred);
    uint32_t     max_def_structs  = files.kinds[1] + num_tus * 256u + 4096u;
    DeferredStructDef* d_def_structs = D.deferred_structs.ensure<DeferredStructDef>(max_def_structs);
    uint32_t     max_def_inits    = files.kinds[2] + num_tus * 1024u + 16384u;
    DeferredGlobalInit* d_def_inits = D.deferred_inits.ensure<DeferredGlobalInit>(max_def_inits);
    uint32_t*    d_bumps          = P.bumps.ensure<uint32_t>(48); // [8..23]=counters, [24..31]=3A trace, [32..39]=3Bi trace
    uint32_t*    d_slow_structs   = D.slow_structs.ensure<uint32_t>(max_def_structs);
    const StructReaders readers{D.struct_scratches.ensure<StructScratch>((size_t)struct_workers * StructScratch::LANES), struct_workers, d_decl_scratches, decl_workers, D.large_structs.ensure<uint32_t>(max_def_structs + 1u)};
    HIP_CHECK(hipMemsetAsync(d_fcnt, 0, (num_tus + 1) * sizeof(uint32_t)));
    HIP_CHECK(hipMemsetAsync(d_bumps + 8, 0, sizeof(uint32_t) * 32));
    if (sets) {
        std::vector<uint32_t> jobs(num_tus);
        for (uint32_t t = 0; t < num_tus; t++) jobs[t] = sets->of(t) ? sets->of(t)->n_jobs : 0u;
        HIP_CHECK(hipMemcpy(d_fcnt, jobs.data(), sizeof(uint32_t) * num_tus, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_bumps + 9, &sets->funcs, sizeof(uint32_t), hipMemcpyHostToDevice));
        k_set_copy<<<num_tus * SET_COPY_PARTS, 256>>>(sets->d_tables, sets->d_uses, d_envs, num_tus, d_raw_jobs, d_deferred);
        k_set_places<<<num_tus, 256>>>(sets->d_tables, sets->d_uses, d_envs, num_tus);
    }

    // The files with the most tokens first
    uint32_t* d_tu_order = nullptr;
    if (num_tus > 1) {
        uint32_t* d_tk_in  = P.keys_in.ensure<uint32_t>(num_tus);
        uint32_t* d_tk_out = D.keys_out.ensure<uint32_t>(num_tus);
        uint32_t* d_tv_in  = D.vals_in.ensure<uint32_t>(num_tus);
        uint32_t* d_tv_out = P.vals_out.ensure<uint32_t>(num_tus);
        k_extract_tu_toks<<<(num_tus + 63) / 64, 64>>>(d_tus, num_tus, d_tk_in, d_tv_in);
        size_t tb_ds = 0;
        HIP_CHECK(hipcub::DeviceRadixSort::SortPairsDescending(nullptr, tb_ds, d_tk_in, d_tk_out, d_tv_in, d_tv_out, num_tus));
        void* dt = D.prim_tmp.ensure<uint8_t>(tb_ds + 16);
        HIP_CHECK(hipcub::DeviceRadixSort::SortPairsDescending(dt, tb_ds, d_tk_in, d_tk_out, d_tv_in, d_tv_out, num_tus));
        d_tu_order = d_tv_out;
    }

    // Start background pinned-host alloc NOW (all Frontend + BackendPool hipMallocs are DONE -> zero lock contention!)
    if (start_bg_pin && *start_bg_pin) { (*start_bg_pin)(); *start_bg_pin = nullptr; }
    // Phase 3: LPT Work-Stealing Decl Pass (non-atomic/non-volatile!)
    if (tr) {
        double setup_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - be_t0).count();
        fprintf(stderr, "[TRACE] Decl start (setup=%.2fms)\n", setup_ms); fflush(stderr);
    }
    HIP_CHECK(hipEventRecord(P.ev0));
    if (tr) for (hipEvent_t* e : R.events()) HIP_CHECK(hipEventCreate(e));
    if (tr) HIP_CHECK(hipEventRecord(R.de_cl));
    if (tr) HIP_CHECK(hipEventRecord(R.de_pre));
    TokenStreamSoA decl_ts = ts;
    decl_ts.strings = D.long_strings.ensure<LongStrings>(1u);
    HIP_CHECK(hipMemsetAsync(&decl_ts.strings->n, 0, sizeof(uint32_t)));
    if (!getenv("HIP_CC_IN_ORDER")) { // to compare the two ways
        AoRun r{};
        r.ts = ts; r.n_files = num_tus; r.envs = d_envs;
        r.jobs = d_raw_jobs; r.num_jobs = d_fcnt;
        r.funcs = d_deferred; r.num_funcs = d_bumps + 9; r.max_funcs = max_deferred;
        r.structs = d_def_structs; r.num_structs = d_bumps + 10; r.max_structs = max_def_structs;
        uint32_t items = 0u, left = 0u, rounds = 0u;
        const auto t0 = std::chrono::high_resolution_clock::now();
        r.inits = d_def_inits; r.num_inits = d_bumps + 17; r.max_inits = max_def_inits;
        declare_in_any_order(D, r, files, sm_cnt * 6u, items, rounds);
        if (tr && items) {
            std::vector<uint32_t> n(files.n_windows), base(files.n_windows), file_of(files.n_windows), per_file(num_tus);
            HIP_CHECK(hipMemcpy(n.data(), files.cnts, sizeof(uint32_t) * n.size(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(base.data(), files.base, sizeof(uint32_t) * n.size(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(file_of.data(), files.file_of, sizeof(uint32_t) * n.size(), hipMemcpyDeviceToHost));
            left = 0u; uint32_t most = 0u;
            for (uint32_t c = 0; c < n.size(); c++) { left += n[c]; most = std::max(most, per_file[file_of[c]] += n[c]); }
            if (const char* e = getenv("HIP_CC_LEFT")) { // what is left, for HIP_CC_LEFT examples of each kind
                std::map<std::string, std::pair<uint32_t, std::vector<std::string>>> kinds;
                std::vector<PreDeclItem> part(PRE_WINDOW);
                for (uint32_t c = 0; c < n.size(); c++) if (n[c]) {
                    HIP_CHECK(hipMemcpy(part.data(), files.items + base[c], sizeof(PreDeclItem) * n[c], hipMemcpyDeviceToHost));
                    for (uint32_t i = 0; i < n[c]; i++) {
                        const PreDeclItem& it = part[i];
                        uint32_t at[2] = {}, end = 0;
                        HIP_CHECK(hipMemcpy(&at[0], ts.d_off + it.start_pos, 4, hipMemcpyDeviceToHost)); HIP_CHECK(hipMemcpy(&end, ts.d_off + std::max(it.end_pos, it.start_pos), 4, hipMemcpyDeviceToHost));
                        std::string text(std::min<uint32_t>(end > at[0] ? end - at[0] + 1u : 1u, 150u), ' ');
                        HIP_CHECK(hipMemcpy(&text[0], ts.d_src + at[0], text.size(), hipMemcpyDeviceToHost));
                        for (char& ch : text) if (ch == '\n') ch = ' ';
                        auto& k = kinds[std::to_string(it.meta >> 24) + "/" + std::to_string(it.meta >> 16 & 0xFF)];
                        k.first++; if (k.second.size() < (size_t)atoi(e)) k.second.push_back(text);
                    }
                }
                for (auto& k : kinds) { fprintf(stderr, "[LEFT] kind %s: %u\n", k.first.c_str(), k.second.first); for (auto& t : k.second.second) fprintf(stderr, "    %s\n", t.c_str()); }
            }
            fprintf(stderr, "[TRACE] in any order: %u of %u declarations in %u rounds, %.2f ms; at most %u are left of one file\n", items - left, items, rounds, std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count(), most);
        }
    }
    k_decl_pass<<<decl_workers, 32>>>(
        decl_ts, d_tus, d_tu_order, num_tus, d_bumps + 8, d_envs, d_raw_jobs,
        d_fcnt, d_decl_scratches, d_deferred, d_bumps + 9, max_deferred,
        d_def_structs, d_bumps + 10, max_def_structs,
        tr ? (d_bumps + 24) : nullptr,
        d_def_inits, d_bumps + 17, max_def_inits,
        files);
    if (files.asm_room) k_top_asm_copy<<<files.n_windows, 256>>>(ts, files, d_envs);
    if (tr) HIP_CHECK(hipEventRecord(R.de_3a));
    // Phase 3B-Struct Part 1A (FAST): 32-thread SMEM 12-field zero-divergence parser (256 thr/SM on all cores)
    k_decl_deferred_structs_fast<<<sm_cnt * 8u, 32>>>(
        ts, d_def_structs, d_bumps + 10, max_def_structs, d_envs, d_slow_structs, d_bumps + 19);
    // Read [9]=n_def, [10]=n_def_structs, [17]=n_def_inits, [19]=n_slow_str in ONE tiny D2H!
    uint32_t h_3a_cnts[12] = {};
    HIP_CHECK(hipMemcpy(h_3a_cnts, d_bumps + 9, sizeof(uint32_t) * 12, hipMemcpyDeviceToHost));
    if (h_3a_cnts[0] > max_deferred) { R.full = 1u << TBL_DECLS; return; }
    uint32_t h_n_def_pre    = (h_3a_cnts[0]  < max_deferred)    ? h_3a_cnts[0]  : max_deferred;
    uint32_t h_n_str_pre    = (h_3a_cnts[1]  < max_def_structs) ? h_3a_cnts[1]  : max_def_structs;
    uint32_t h_ni_pre       = (h_3a_cnts[8]  < max_def_inits)   ? h_3a_cnts[8]  : max_def_inits;
    uint32_t h_n_slow_str   = (h_3a_cnts[10] < max_def_structs) ? h_3a_cnts[10] : max_def_structs;
    if (tr) HIP_CHECK(hipEventRecord(R.de_3sf));
    if (h_n_slow_str > 0u) {
        readers.start();
        k_decl_deferred_structs_slow<<<readers.groups(h_n_slow_str), StructScratch::LANES>>>(
            ts, d_def_structs, d_slow_structs, h_n_slow_str, d_bumps + 10, max_def_structs, d_bumps + 16, d_envs, readers.d_scratch, readers.d_large + 1, readers.d_large);
        readers.read_large(ts, d_def_structs, d_bumps + 10, max_def_structs, d_envs);
    }
    if (tr) HIP_CHECK(hipEventRecord(R.de_3ss));
    // Phase 3B-Struct Part 2: iterative SysV AMD64 layout
    uint32_t layout_passes = 0u, layout_p0_rem = 0u;
    if (h_n_str_pre > 0u) {
        uint32_t lg0 = (h_n_str_pre + 127u) / 128u;
        if (lg0 > sm_cnt * 4u) lg0 = sm_cnt * 4u;
        layout_all_deferred_structs(D, ts, d_def_structs, d_bumps + 10, max_def_structs, d_envs, readers,
                                    d_bumps + 20, lg0, sm_cnt, layout_passes, layout_p0_rem, R.stuck);
    }
    k_ao_size_arrays<<<num_tus * 8u, 64>>>(num_tus, d_envs);
    if (tr) HIP_CHECK(hipEventRecord(R.de_3s));
    // Phase 3B-Func is now LAZY (runs AFTER BFS on ONLY ~4% live/called functions!)
    if (tr) HIP_CHECK(hipEventRecord(R.de_3f));
    if (h_ni_pre > 0u) {
        place_noted_vars(D, ts, d_def_inits, h_ni_pre, d_envs, num_tus);
        uint32_t* d_big = D.big_inits.ensure<uint32_t>(4097u);
        for (uint32_t pass = 0u, from = 0u; pass < 5u; pass++) {
            uint32_t to = 0u, big = 0u;
            HIP_CHECK(hipMemcpy(&to, d_bumps + 17, sizeof(uint32_t), hipMemcpyDeviceToHost));
            if (to > max_def_inits || from == to) break;
            HIP_CHECK(hipMemsetAsync(d_big + 4096, 0, sizeof(uint32_t)));
            k_list_big_inits<<<std::min((to - from + 127u) / 128u, sm_cnt * 16u), 128>>>(ts, d_def_inits, from, to, d_big, 4096u, d_big + 4096);
            HIP_CHECK(hipMemcpy(&big, d_big + 4096, sizeof(uint32_t), hipMemcpyDeviceToHost));
            if (!big) break;
            big = std::min(big, 4096u);
            k_split_big_inits<<<std::min(big, sm_cnt * 2u), 128>>>(ts, d_def_inits, d_big, big, d_bumps + 17, max_def_inits, d_envs);
            from = to;
        }
        HIP_CHECK(hipMemcpy(&h_ni_pre, d_bumps + 17, sizeof(uint32_t), hipMemcpyDeviceToHost));
        h_ni_pre = std::min(h_ni_pre, max_def_inits);
        // Multi-warp expansion for giant 2D int-expr arrays (`crc32table_be`) & 1D braced arrays (`avcodec_options`)!
        k_expand_big_inits<<<(h_ni_pre + 63u) / 64u, 64>>>(
            ts, d_def_inits, h_ni_pre, d_bumps + 17, max_def_inits, d_envs);
        HIP_CHECK(hipMemcpy(&h_ni_pre, d_bumps + 17, sizeof(uint32_t), hipMemcpyDeviceToHost));
        if (h_ni_pre > max_def_inits) h_ni_pre = max_def_inits;
        uint32_t* d_init_order = nullptr;
        if (h_ni_pre > 32u) {
            uint32_t* d_ik_in  = P.keys_in.ensure<uint32_t>(h_ni_pre);
            uint32_t* d_ik_out = D.keys_out.ensure<uint32_t>(h_ni_pre);
            uint32_t* d_iv_in  = D.vals_in.ensure<uint32_t>(h_ni_pre);
            uint32_t* d_iv_out = P.vals_out.ensure<uint32_t>(h_ni_pre);
            k_extract_init_lens<<<(h_ni_pre + 63u) / 64u, 64>>>(d_def_inits, h_ni_pre, d_ik_in, d_iv_in);
            size_t tb_is = 0;
            HIP_CHECK(hipcub::DeviceRadixSort::SortPairsDescending(nullptr, tb_is, d_ik_in, d_ik_out, d_iv_in, d_iv_out, h_ni_pre));
            void* dt_i = D.prim_tmp.ensure<uint8_t>(tb_is + 16);
            HIP_CHECK(hipcub::DeviceRadixSort::SortPairsDescending(dt_i, tb_is, d_ik_in, d_ik_out, d_iv_in, d_iv_out, h_ni_pre));
            d_init_order = d_iv_out;
        }
        uint32_t init_w = std::min(h_ni_pre, sm_cnt * 24u);
        k_decl_deferred_inits<<<init_w, 32>>>(
            decl_ts, d_def_inits, d_init_order, d_bumps + 17, max_def_inits, d_bumps + 18, d_envs,
            d_deferred, tr ? (d_bumps + 32) : nullptr);
    }
    uint32_t long_strings = 0u;
    HIP_CHECK(hipMemcpy(&long_strings, &decl_ts.strings->n, sizeof(uint32_t), hipMemcpyDeviceToHost));
    long_strings = std::min(long_strings, (uint32_t)LongStrings::MAX);
    if (long_strings) k_long_strings<<<long_strings, 256>>>(decl_ts, long_strings);
    if (tr) HIP_CHECK(hipEventRecord(R.de_3i));
    R.d_envs = d_envs; R.n_syms = n_syms; R.n_data = n_data; R.d_all_data = h_envs[0].data; R.d_raw_jobs = d_raw_jobs; R.d_fcnt = d_fcnt; R.d_foff = d_foff; R.d_bumps = d_bumps; R.d_deferred = d_deferred;
    R.h_n_def_pre = h_n_def_pre; R.h_n_str_pre = h_n_str_pre; R.h_ni_pre = h_ni_pre; R.h_n_slow_str = h_n_slow_str; R.layout_passes = layout_passes; R.layout_p0_rem = layout_p0_rem;
}

template <class T> static std::vector<T> read_back(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n) HIP_CHECK(hipMemcpy(h.data(), d, sizeof(T) * n, hipMemcpyDeviceToHost));
    return h;
}
template <class T> static void write_to(T* d, const std::vector<T>& h) { if (!h.empty()) HIP_CHECK(hipMemcpy(d, h.data(), sizeof(T) * h.size(), hipMemcpyHostToDevice)); }

// What the CPU needs to choose sets for a batch.
static SetBatch read_batch(BackendPool& D, const TokenStreamSoA& ts, const SegItems& segs, uint32_t num_tus, const std::vector<uint32_t>& flags_of) {
    const SharedText& st = ts.shared;
    const uint32_t cores = (uint32_t)gpu_dev_info().sm_count;
    auto groups = [&](uint32_t n) { return std::max(1u, std::min(cores * 16u, (n + 255u) / 256u)); };
    constexpr uint32_t MOST_PRAGMAS = 65536u;
    SetBatch B;
    B.num_tus = num_tus; B.n_segs = st.n_segs; B.flags = flags_of;
    uint32_t* d = D.set_batch.ensure<uint32_t>(1u + (size_t)st.n_segs * 2u + MOST_PRAGMAS * 3u);
    SetPragma* d_pragmas = (SetPragma*)(d + 1 + st.n_segs * 2u);
    HIP_CHECK(hipMemsetAsync(d, 0, sizeof(uint32_t)));
    k_seg_places<<<groups(st.n_segs), 256>>>(st, d + 1, d + 1 + st.n_segs);
    if (segs.n) k_list_pragmas<<<groups(segs.n), 256>>>(ts, segs.d_items, segs.n, d_pragmas, MOST_PRAGMAS, d);
    const std::vector<uint32_t> h = read_back(d, 1u + (size_t)st.n_segs * 2u);
    B.tok.assign(h.begin() + 1, h.begin() + 1 + st.n_segs); B.count.assign(h.begin() + 1 + st.n_segs, h.end());
    B.tu_segs = read_back(st.d_tu_segs, num_tus + 1u); B.uses = read_back(st.d_segs, st.n_uses); B.text = read_back(st.d_text, st.n_segs);
    B.names.resize(st.n_segs);
    HIP_CHECK(hipMemcpy(B.names.data(), st.d_names, sizeof(SegName) * st.n_segs, hipMemcpyDeviceToHost));
    if (h[0] > MOST_PRAGMAS) { B.packed.assign(B.uses.size(), 1u); return B; } // no sets
    B.pragmas = read_back(d_pragmas, h[0]);
    B.find_packed();
    return B;
}

static const char* error_text(int32_t code);

// Declares the drafts like files, and keeps the tables of those that are fine. Returns how many.
static uint32_t declare_sets(BackendPool& D, const TokenStreamSoA& ts, const SegItems& segs, const SetBatch& B, const std::vector<SetDraft>& drafts, bool tr) {
    BackendPool& P = g_sets_pool;
    P.init_events();
    const uint32_t n = (uint32_t)drafts.size();
    std::vector<uint32_t> tu_segs{0u}, uses, flags;
    std::vector<uint32_t> base((size_t)n * B.n_segs, 0u);
    std::vector<TuDesc> tus(n);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t at = 0u;
        for (uint32_t s : drafts[i].segs) {
            uses.push_back(s);
            base[(size_t)i * B.n_segs + s] = at;
            at += (s + 1u < B.n_segs ? B.text[s + 1u] : ts.src_size) - B.text[s];
        }
        tu_segs.push_back((uint32_t)uses.size());
        flags.push_back(drafts[i].flags);
        memset(&tus[i], 0, sizeof(TuDesc));
        tus[i].tu_id = i; tus[i].tok_count = (uint32_t)drafts[i].tokens;
    }
    TokenStreamSoA text = ts;
    uint32_t* d_lists = P.set_lists.ensure<uint32_t>(tu_segs.size() + uses.size() + base.size());
    text.shared.d_tu_segs = d_lists; text.shared.d_segs = d_lists + tu_segs.size(); text.shared.d_base = d_lists + tu_segs.size() + uses.size();
    text.shared.n_uses = (uint32_t)uses.size();
    write_to(text.shared.d_tu_segs, tu_segs); write_to(text.shared.d_segs, uses); write_to(text.shared.d_base, base);
    TuDesc* d_tus = P.set_batch.ensure<TuDesc>(n);
    write_to(d_tus, tus);
    const FileItems files = list_declarations(D, text.shared, segs, n);
    Declared R;
    std::vector<TuEnv> envs;
    for (TableScale scale;;) {
        R = Declared{};
        declare_files(R, P, D, text, files, nullptr, d_tus, n, flags, scale, nullptr, false);
        uint32_t full = R.full;
        if (!full) {
            envs = read_back(R.d_envs, n);
            for (const TuEnv& e : envs) { full |= tu_full_tables(e); tu_table_needs(e, scale.need); }
        }
        if (!full) break;
        if (scale.grow(full)) return 0u;
        scale.trace("new sets", full);
        list_declarations(D, text.shared, segs, n); // the lists were used up
    }
    const std::vector<uint32_t> n_jobs = read_back(R.d_fcnt, n);
    uint32_t made = 0u;
    for (uint32_t i = 0; i < n; i++) {
        const TuEnv& e = envs[i];
        auto give_up = [&](const char* why) { if (tr) fprintf(stderr, "[TRACE] set %u of %u segments can't be used: %s\n", i, (uint32_t)drafts[i].segs.size(), why); };
        if (R.stuck) { give_up("the size of a type is missing"); continue; }
        if (e.init_error_len || e.init_error_code) {
            std::string why = "a mistake";
            if (tr && !(e.init_error_off & 0x80000000u)) { const std::vector<char> text = read_back(ts.d_src + (e.init_error_off > 120u ? e.init_error_off - 120u : 0u), 200u); why = std::string(e.init_error_code ? error_text(e.init_error_code) : "a value") + " at " + std::string(text.begin(), text.end()); }
            for (char& ch : why) if (ch < ' ') ch = ' ';
            give_up(why.c_str());
            continue;
        }
        if (e.rodata_size || e.data_size || e.bss_size || e.num_data_relocs || e.num_custom_secs || e.num_cdata_items || e.asm_text_used || e.num_top_asms || e.has_real_asm) { give_up("it has data"); continue; }
        std::vector<TypeRec>  types = read_back(e.types, e.num_types);
        std::vector<FieldRec> fields = read_back(e.fields, e.num_fields);
        std::vector<FuncParamRec> params = read_back(e.params, e.num_params);
        std::vector<SymRec>   syms = read_back(e.syms, e.num_syms);
        std::vector<FuncJob>  jobs = read_back(R.d_raw_jobs + e.job_base, n_jobs[i]);
        std::vector<char>     synth = read_back(e.synth_names, e.synth_used);
        const std::vector<int32_t> sym_hash = read_back(e.sym_hash, TU_SYM_HASH_CAP), tag_hash = read_back(e.tag_hash, TU_SYM_HASH_CAP);
        const std::vector<DeferredFuncDecl> all_funcs = read_back(R.d_deferred, R.h_n_def_pre);
        // A member whose type has no size has got one of 0. In a file, the type may be complete
        bool sizes = true;
        std::string where;
        for (TypeRec& t : types) if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
            t.base = 0u; // was the number of its DeferredStructDef
            for (uint32_t k = 0; k < t.members_count && t.is_complete; k++) {
                uint32_t of = fields[t.members_start + k].type_id;
                while (types[of].kind == TY_ARRAY) of = types[of].base;
                if ((types[of].kind != TY_STRUCT && types[of].kind != TY_UNION) || types[of].is_complete) continue;
                const FieldRec& f = fields[t.members_start + k];
                if (sizes && tr && f.name_len && !(f.name_off & 0x80000000u)) { const std::vector<char> name = read_back(ts.d_src + f.name_off - 40u, f.name_len + 60u); where = "the size of a member is missing: " + std::string(name.begin(), name.end()); }
                sizes = false;
            }
        }
        if (!sizes) { give_up(where.c_str()); continue; }
        std::vector<DeferredFuncDecl> funcs;
        for (SymRec& s : syms) if (s.kind == SYM_FUNC && s.type_id == UINT32_MAX) {
            funcs.push_back(all_funcs[(size_t)s.val]);
            s.val = (int64_t)funcs.size() - 1;
        }
        std::vector<SetPlace> typedefs;
        if (!drafts[i].typedefs.empty()) {
            std::unordered_map<uint64_t, uint32_t> sid;
            for (uint32_t k = 0; k < syms.size(); k++) if (syms[k].kind == SYM_TYPEDEF && syms[k].name_len) sid.emplace(syms[k].name_hash, k);
            for (const auto& [name, off] : drafts[i].typedefs) if (const auto it = sid.find(name); it != sid.end()) typedefs.push_back({it->second, off});
        }
        // All in one piece
        std::unique_ptr<DeclSet> set(new DeclSet);
        SetTables& T = set->tables;
        T.n_types = e.num_types; T.n_fields = e.num_fields; T.n_params = e.num_params; T.n_syms = e.num_syms; T.n_synth = e.synth_used; T.n_jobs = n_jobs[i]; T.n_funcs = (uint32_t)funcs.size(); T.n_places = (uint32_t)typedefs.size();
        std::vector<uint32_t> order = drafts[i].segs; // by their places
        std::sort(order.begin(), order.end());
        std::vector<uint32_t> places;
        for (uint32_t s : order) places.push_back(B.text[s]);
        for (uint32_t s : order) places.push_back(B.tok[s]);
        uint32_t slots = 64u;
        while (slots < drafts[i].open.size() * 2u) slots *= 2u;
        std::vector<uint64_t> open(slots, 0u);
        for (uint64_t key : drafts[i].open) { uint32_t s = (uint32_t)key & (slots - 1u); while (open[s]) s = (s + 1u) & (slots - 1u); open[s] = key; }
        const size_t tables = T.place(nullptr);
        set->size = tables + sizeof(uint64_t) * open.size() + sizeof(uint32_t) * places.size();
        HIP_CHECK(gpu_malloc(&set->memory, set->size));
        T.place(set->memory);
        write_to(T.types, types); write_to(T.fields, fields); write_to(T.params, params); write_to(T.syms, syms); write_to(T.sym_hash, sym_hash); write_to(T.tag_hash, tag_hash);
        write_to(T.synth, synth); write_to(T.jobs, jobs); write_to(T.funcs, funcs); write_to(T.places, typedefs);
        uint64_t* d_open = (uint64_t*)(set->memory + tables);
        write_to(d_open, open);
        set->open = {d_open, slots - 1u};
        set->d_old_text = (uint32_t*)(d_open + slots); set->d_old_tok = set->d_old_text + order.size();
        write_to(set->d_old_text, places);
        set->flags = drafts[i].flags; set->tokens = drafts[i].tokens; set->data_align = e.data_align;
        for (uint32_t s : order) {
            const uint32_t number = g_decl_sets.known.emplace(B.names[s], (uint32_t)g_decl_sets.known.size()).first->second;
            set->segs.push_back(number);
            if (set->bits.size() <= number / 64u) set->bits.resize(number / 64u + 1u, 0u);
            set->bits[number / 64u] |= 1ull << (number % 64u);
        }
        if (tr) fprintf(stderr, "[TRACE] new set: %zu segments, %llu tokens, %u symbols, %u types, %u functions, %zu open names, %.1f MB\n", order.size(), (unsigned long long)set->tokens, T.n_syms, T.n_types, T.n_funcs, drafts[i].open.size(), (double)set->size / 1e6);
        g_decl_sets.add(std::move(set));
        made++;
    }
    return made;
}
// Makes sets from what the files of a batch have in common.
static uint32_t make_sets(BackendPool& D, const TokenStreamSoA& ts, const SegItems& segs, const SetBatch& B, bool tr) {
    const auto t0 = std::chrono::high_resolution_clock::now();
    const uint32_t cores = (uint32_t)gpu_dev_info().sm_count;
    SetPlanner plan(B);
    uint32_t* d_seg_items = D.set_lists.ensure<uint32_t>(B.n_segs + 1u);
    k_seg_items<<<std::max(1u, std::min(cores * 16u, (B.n_segs + 256u) / 256u)), 256>>>(segs.d_seg_parts, segs.d_first, B.n_segs, d_seg_items);
    plan.seg_items = read_back(d_seg_items, B.n_segs + 1u);
    SetItemName* d_names = D.set_tables.ensure<SetItemName>(segs.n + 1u);
    if (segs.n) k_item_names<<<std::max(1u, std::min(cores * 16u, (segs.n + 255u) / 256u)), 256>>>(ts, segs.d_items, segs.n, d_names);
    plan.item_names = read_back(d_names, segs.n); plan.items = read_back(segs.d_items, segs.n);
    plan.kind = read_back(ts.d_kind, ts.total_tokens); plan.val = read_back(ts.d_val, ts.total_tokens);
    std::vector<uint8_t> refused(B.n_segs, 0u);
    for (uint32_t s = 0; s < B.n_segs; s++) refused[s] = g_decl_sets.refused.count(B.names[s]) ? 1u : 0u;
    std::map<uint32_t, std::vector<uint32_t>> files; // by their options
    for (uint32_t t = 0; t < B.num_tus; t++) files[B.flags[t]].push_back(t);
    std::vector<SetDraft> drafts;
    for (const auto& f : files) if (f.second.size() > 1u) for (SetDraft& d : plan.plan(f.second, refused)) drafts.push_back(std::move(d));
    for (uint32_t s = 0; s < B.n_segs; s++) if (!plan.can_be_part(s)) g_decl_sets.refused.emplace(B.names[s], (uint8_t)1);
    const auto t1 = std::chrono::high_resolution_clock::now();
    uint64_t all = 0, covered = 0;
    for (uint32_t u : B.uses) all += B.count[u];
    for (const SetDraft& d : drafts) covered += d.tokens * d.files;
    if ((double)covered < set_share() * (double)all) { if (tr) fprintf(stderr, "[TRACE] sets would only have %.0f %% of all tokens\n", 100.0 * (double)covered / (double)all); drafts.clear(); }
    const uint32_t made = drafts.empty() ? 0u : declare_sets(D, ts, segs, B, drafts, tr);
    g_sets_pool.release_all(); // not needed again for a long time
    const auto t2 = std::chrono::high_resolution_clock::now();
    if (tr) fprintf(stderr, "[TRACE] %u new sets of declarations: %.1f ms to choose them, %.1f ms to declare them\n", made, std::chrono::duration<double, std::milli>(t1 - t0).count(), std::chrono::duration<double, std::milli>(t2 - t1).count());
    return made;
}

// Lists what the files declare, apart from what is in the sets that they start with.
static FileItems prepare_files(BackendPool& D, const TokenStreamSoA& ts, uint32_t num_tus, const std::vector<uint32_t>& flags_of, SetsInUse& use, bool with_sets, bool tr) {
    const SegItems segs = find_declarations(D, ts);
    DeclSets& S = g_decl_sets;
    if (!with_sets || (S.sets.empty() && num_tus < 4u) || !ts.shared.n_segs || getenv("HIP_CC_NO_SETS") || getenv("HIP_CC_IN_ORDER")) return list_declarations(D, ts.shared, segs, num_tus);
    const auto t0 = std::chrono::high_resolution_clock::now();
    const SetBatch B = read_batch(D, ts, segs, num_tus, flags_of);
    S.clock++;
    std::vector<std::vector<const DeclSet*>> denied(num_tus);
    DeclSets::Choice c = S.choose(B, denied);
    if (S.wait) S.wait--;
    else if (S.lacks(B, c)) {
        make_sets(D, ts, segs, B, tr);
        c = S.choose(B, denied);
        if (S.lacks(B, c)) { S.wait = S.patience; S.patience = std::min(S.patience * 4u, 64u); } else S.patience = 1u;
    }
    if ((double)c.covered < set_share() * (double)c.all) { c.sets.clear(); c.of_file.assign(num_tus, UINT32_MAX); }
    SharedText rest = ts.shared;
    FileItems files;
    uint32_t conflicts = 0u;
    while (true) {
        if (c.sets.empty()) {
            use = {};
            if (tr) fprintf(stderr, "[TRACE] no sets for this batch; %.0f %% of its tokens are in several files. %u conflicts\n", 100.0 * (double)c.could / (double)c.all, conflicts);
            return list_declarations(D, ts.shared, segs, num_tus);
        }
        std::vector<uint32_t> tu_segs{0u}, uses;
        std::vector<uint32_t> part_of(B.n_segs, UINT32_MAX); // of the sets of the last file
        use.uses.assign(num_tus, SetUse{UINT32_MAX, 0u});
        use.funcs = 0u;
        std::vector<std::vector<uint32_t>> here(c.sets.size()); // the segments of each set in this batch
        for (size_t i = 0; i < c.sets.size(); i++) for (uint32_t k : c.sets[i]->segs) here[i].push_back(c.here[k]);
        for (uint32_t t = 0; t < num_tus; t++) {
            const uint32_t set = c.of_file[t];
            if (set != UINT32_MAX) {
                for (uint32_t s : here[set]) part_of[s] = t;
                use.uses[t] = {set, use.funcs};
                use.funcs += c.sets[set]->tables.n_funcs;
            }
            for (uint32_t k = B.tu_segs[t]; k < B.tu_segs[t + 1u]; k++) if (part_of[B.uses[k]] != t) uses.push_back(B.uses[k]);
            tu_segs.push_back((uint32_t)uses.size());
        }
        uint32_t* d_lists = D.set_lists.ensure<uint32_t>(tu_segs.size() + uses.size() + 1u);
        rest.d_tu_segs = d_lists; rest.d_segs = d_lists + tu_segs.size(); rest.n_uses = (uint32_t)uses.size();
        write_to(rest.d_tu_segs, tu_segs); write_to(rest.d_segs, uses);
        files = list_declarations(D, rest, segs, num_tus);

        const size_t n = c.sets.size();
        std::vector<SetOpenNames> open;
        for (const DeclSet* s : c.sets) open.push_back(s->open);
        char* d = D.set_tables.ensure<char>(sizeof(SetOpenNames) * n + sizeof(SetTables) * n + (sizeof(SetUse) + sizeof(uint32_t)) * num_tus + 64u);
        SetOpenNames* d_open = (SetOpenNames*)d;
        use.d_tables = (SetTables*)(d_open + n); use.d_uses = (SetUse*)(use.d_tables + n);
        uint32_t* d_bad = (uint32_t*)(use.d_uses + num_tus);
        write_to(d_open, open); write_to(use.d_uses, use.uses);
        HIP_CHECK(hipMemsetAsync(d_bad, 0, sizeof(uint32_t) * num_tus));
        if (files.n_windows) k_set_conflicts<<<std::min(files.n_windows, (uint32_t)gpu_dev_info().sm_count * 8u), PRE_WINDOW>>>(ts, files, use.d_uses, d_open, d_bad);
        const std::vector<uint32_t> bad = read_back(d_bad, num_tus);
        uint32_t found = 0u;
        for (uint32_t t = 0; t < num_tus; t++) if (bad[t]) { denied[t].push_back(c.sets[c.of_file[t]]); found++; }
        if (found) { conflicts += found; c = S.choose(B, denied); continue; }

        // The tables of the sets, with their places in this batch
        size_t room = 0, places = 0;
        for (const DeclSet* s : c.sets) { SetTables x = s->tables; room += x.place(nullptr); places += s->segs.size(); }
        char* d_moved = D.set_moved.ensure<char>(room + sizeof(uint32_t) * 2u * places);
        uint32_t* d_places = (uint32_t*)(d_moved + room);
        std::vector<uint32_t> all_places;
        for (size_t i = 0; i < n; i++) { for (uint32_t s : here[i]) all_places.push_back(B.text[s]); for (uint32_t s : here[i]) all_places.push_back(B.tok[s]); }
        write_to(d_places, all_places);
        use.tables.clear();
        for (size_t i = 0; i < n; i++) {
            const DeclSet& s = *c.sets[i];
            SetTables x = s.tables;
            d_moved += x.place(d_moved);
            const uint32_t k = (uint32_t)s.segs.size(), most = std::max({x.n_syms, x.n_funcs, x.n_types, x.n_fields, x.n_params, x.n_jobs});
            k_set_move<<<std::max(1u, std::min((uint32_t)gpu_dev_info().sm_count * 4u, most / 256u)), 256>>>(s.tables, x, SetMoves{s.d_old_text, s.d_old_tok, d_places, d_places + k, k});
            d_places += 2u * k;
            use.tables.push_back(x);
        }
        write_to(use.d_tables, use.tables);
        break;
    }
    if (tr) {
        uint32_t with = 0u;
        for (const SetUse& u : use.uses) with += u.set != UINT32_MAX;
        fprintf(stderr, "[TRACE] sets: %u of %u files start with one of %zu, which has %.0f %% of all tokens; at most %.0f %% are in several files. %u conflicts, %.2f ms\n", with, num_tus, c.sets.size(), 100.0 * (double)c.covered / (double)c.all, 100.0 * (double)c.could / (double)c.all, conflicts, std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count());
    }
    return files;
}

static uint32_t run_backend_once(
    std::function<uint32_t()>& functions, BackendPool& P,
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out,
    const std::vector<uint32_t>& flags_of, // each file
    TableScale& scale, bool first,
    bool& with_sets) // may it use sets of declarations? And did it?
{
    uint32_t compile_flags = 0u; // that any file has
    for (uint32_t f : flags_of) compile_flags |= f;
    const StackLimit stack(scale.mul[TBL_STACK]);
    P.init_events();

    BackendPool& D = g_declarations_pool; // for what is not needed after this half
    static ScaleMemory sizes;
    static std::mutex sizes_lock;
    const uint32_t kind = compile_flags * 2u + (num_tus <= 8u ? 1u : 0u);
    if (first) {
        std::lock_guard<std::mutex> lk(sizes_lock);
        scale = sizes.start(kind, num_tus);
    }
    Declared R;
    SetsInUse sets;
    bool tr = (getenv("HIP_CC_TRACE") != nullptr);
    const FileItems files = prepare_files(D, ts, num_tus, flags_of, sets, with_sets, tr);
    with_sets = sets.d_uses != nullptr;
    declare_files(R, P, D, ts, files, sets.d_uses ? &sets : nullptr, d_tus, num_tus, flags_of, scale, &out.start_bg_pin, tr);
    if (R.full) return R.full;
    std::vector<TuEnv>& h_envs = R.h_envs;
    TuEnv* const d_envs = R.d_envs;
    uint32_t *const d_fcnt = R.d_fcnt, *const d_foff = R.d_foff, *const d_bumps = R.d_bumps;
    FuncJob* const d_raw_jobs = R.d_raw_jobs;
    DeferredFuncDecl* const d_deferred = R.d_deferred;
    uint8_t* const d_all_data = R.d_all_data;
    const uint64_t n_syms = R.n_syms, n_data = R.n_data;
    const uint32_t h_n_def_pre = R.h_n_def_pre, h_n_str_pre = R.h_n_str_pre, h_ni_pre = R.h_ni_pre, h_n_slow_str = R.h_n_slow_str, layout_passes = R.layout_passes, layout_p0_rem = R.layout_p0_rem;
    const uint32_t sm_cnt = (uint32_t)gpu_dev_info().sm_count;
    const auto [de_cl, de_pre, de_3a, de_3sf, de_3ss, de_3s, de_3f, de_3i] = std::tie(R.de_cl, R.de_pre, R.de_3a, R.de_3sf, R.de_3ss, R.de_3s, R.de_3f, R.de_3i);
    float fms = 0;
    if (out.may_set_aside) {
        HIP_CHECK(hipMemcpy(h_envs.data(), d_envs, sizeof(TuEnv) * num_tus, hipMemcpyDeviceToHost));
        std::vector<uint32_t> aside;
        for (uint32_t t = 0; t < num_tus; t++) if (tu_full_tables(h_envs[t])) aside.push_back(t);
        if (aside.size() <= 4u && aside.size() * 8u <= num_tus) { // alone, a file takes about a fourth of the time of a second pass
            for (uint32_t t : aside) {
                TuEnv& e = h_envs[t];
                if (tr) for (uint32_t k = 0, full = tu_full_tables(e); k < TBL_COUNT; k++) if (full & (1u << k)) fprintf(stderr, "[TRACE] file %u is set aside: its table of %s was full\n", t, TU_TABLE_NAMES[k]);
                e.num_types = std::min(e.num_types, e.max_types); e.num_fields = std::min(e.num_fields, e.max_fields); e.num_params = std::min(e.num_params, e.max_params);
                e.num_syms = e.rodata_size = e.data_size = e.bss_size = e.num_data_relocs = e.synth_used = e.num_custom_secs = e.num_cdata_items = 0u;
                e.asm_text_used = e.num_top_asms = e.has_real_asm = e.init_error_len = e.overflow = 0u;
                e.init_error_code = 0;
                HIP_CHECK(hipMemcpy(d_envs + t, &e, sizeof(e), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemsetAsync(d_fcnt + t, 0, sizeof(uint32_t))); // no functions
            }
            out.set_aside = std::move(aside);
        }
    }
    size_t tb = 0;
    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, tb, d_fcnt, d_foff, num_tus + 1));
    void* d_tmp = D.prim_tmp.ensure<uint8_t>(tb + 16);
    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(d_tmp, tb, d_fcnt, d_foff, num_tus + 1));
    uint32_t total_funcs = 0;
    HIP_CHECK(hipMemcpy(&total_funcs, d_foff + num_tus, sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipEventRecord(P.ev1));
    HIP_CHECK(hipEventSynchronize(P.ev1));
    HIP_CHECK(hipEventElapsedTime(&fms, P.ev0, P.ev1));
    prof.gpu_decl_pass_ms = fms;
    prof.total_funcs = total_funcs;
    if (tr) {
        uint32_t dt[6] = {};
        HIP_CHECK(hipMemcpy(dt, d_bumps + 24, sizeof(uint32_t) * 6, hipMemcpyDeviceToHost));
        uint32_t it[7] = {};
        if (h_ni_pre > 0u) HIP_CHECK(hipMemcpy(it, d_bumps + 32, sizeof(uint32_t) * 7, hipMemcpyDeviceToHost));
        float mcl = 0, mpre = 0, m3a = 0, m3sf = 0, m3ss = 0, m3sl = 0, m3s = 0, m3f = 0, m3i = 0;
        HIP_CHECK(hipEventElapsedTime(&mcl, P.ev0, de_cl));
        HIP_CHECK(hipEventElapsedTime(&mpre, de_cl, de_pre));
        HIP_CHECK(hipEventElapsedTime(&m3a, de_pre, de_3a));
        HIP_CHECK(hipEventElapsedTime(&m3sf, de_3a, de_3sf));
        HIP_CHECK(hipEventElapsedTime(&m3ss, de_3sf, de_3ss));
        HIP_CHECK(hipEventElapsedTime(&m3sl, de_3ss, de_3s));
        HIP_CHECK(hipEventElapsedTime(&m3s, de_3a, de_3s));
        HIP_CHECK(hipEventElapsedTime(&m3f, de_3s, de_3f));
        HIP_CHECK(hipEventElapsedTime(&m3i, de_3f, de_3i));
        fprintf(stderr, "[TRACE] Decl done (%.2fms [cl=%.2f pre=%.2f 3A=%.2f 3Bs=%.2f(n=%u f=%.2f s=%.2f(%u) lay=%.2f(p=%u,r0=%u)) 3Bf=LAZY(raw=%u) 3Bi=%.2f(n=%u)] funcs=%u slow_decl=%uKclk@tu=%u(%u toks,scan=%uK,brk=%u,d=%u))\n",
                fms, mcl, mpre, m3a, m3s, h_n_str_pre, m3sf, m3ss, h_n_slow_str, m3sl, layout_passes, layout_p0_rem, h_n_def_pre, m3i, h_ni_pre, total_funcs, dt[0], dt[1], dt[2], dt[3], dt[4], dt[5]);
        if (h_ni_pre > 0u && it[0] > 0u) {
            char iname[96] = "-";
            if (it[1] < num_tus && it[2] < h_envs[it[1]].max_syms) {
                SymRec sr{};
                HIP_CHECK(hipMemcpy(&sr, h_envs[it[1]].syms + it[2], sizeof(SymRec), hipMemcpyDeviceToHost));
                uint32_t nl = sr.name_len < 95 ? sr.name_len : 95;
                if (nl > 0 && !(sr.name_off & 0x80000000u)) {
                    HIP_CHECK(hipMemcpy(iname, ts.d_src + sr.name_off, nl, hipMemcpyDeviceToHost)); iname[nl] = 0;
}
            }
            fprintf(stderr, "[TRACE-3BI] slow=%uKclk@tu=%u sym=%s ntoks=%u vt=%u et=%u mode=%u fb=%u tot_fb=%u\n",
                    it[0], it[1], iname, it[3], it[4] >> 8, it[4] & 0xFFu, it[5] >> 8, it[5] & 0xFFu, it[6]);
        }
        fflush(stderr);
        hipEventDestroy(de_cl); hipEventDestroy(de_pre); hipEventDestroy(de_3a); hipEventDestroy(de_3sf); hipEventDestroy(de_3ss);
        hipEventDestroy(de_3s); hipEventDestroy(de_3f); hipEventDestroy(de_3i);
    }

    uint32_t raw_total = total_funcs;
    uint32_t raw_alloc = raw_total ? raw_total : 1;
    FuncJob*  d_flat_raw = P.raw_flat_jobs.ensure<FuncJob>(raw_alloc);
    uint32_t* d_keys_in  = P.keys_in.ensure<uint32_t>(raw_alloc);
    uint32_t* d_keys_out = D.keys_out.ensure<uint32_t>(raw_alloc);
    uint32_t* d_vals_in  = D.vals_in.ensure<uint32_t>(raw_alloc);
    uint32_t* d_vals_out = P.vals_out.ensure<uint32_t>(raw_alloc);
    uint32_t* d_sym_map  = P.sym_map.ensure<uint32_t>(n_syms);

    hipEvent_t se_0, se_1, se_2, se_2f, se_3, se_4, se_5, se_6, se_c1, se_c2;
    if (tr) {
        hipEventCreate(&se_0); hipEventCreate(&se_1); hipEventCreate(&se_2); hipEventCreate(&se_2f);
        hipEventCreate(&se_3); hipEventCreate(&se_4); hipEventCreate(&se_5);
        hipEventCreate(&se_6); hipEventCreate(&se_c1); hipEventCreate(&se_c2);
    }
    int bfs_iters = 0;
    uint32_t bfs_alive = 0;
    uint32_t n_live_def = 0;
    uint32_t n_const_cands = 0;
    uint32_t n_const_found = 0;

    HIP_CHECK(hipEventRecord(P.ev0));
    if (tr) HIP_CHECK(hipEventRecord(se_0));

    // GPU-Parallel Dead `static inline` BFS Reachability Pass + Lazy Phase 3B-Func!
    FuncJob* d_jobs = d_flat_raw;
    uint32_t* d_bfs_queue = nullptr;
    if (raw_total > 0) {
        uint32_t* d_job_alive   = D.job_alive.ensure<uint32_t>(raw_alloc);
        d_bfs_queue             = P.front_a.ensure<uint32_t>(raw_alloc);
        uint32_t* d_const_cands = D.front_b.ensure<uint32_t>(raw_alloc);
        uint32_t* d_live_cnt    = D.live_cnt.ensure<uint32_t>(num_tus + 1);
        uint32_t* d_live_off    = D.live_off.ensure<uint32_t>(num_tus + 1);
        uint32_t* d_def_claimed = nullptr;
        uint32_t* d_live_def_idx = nullptr;
        if (h_n_def_pre > 0u) {
            uint32_t claim_words = (h_n_def_pre + 31u) >> 5;
            d_def_claimed  = D.def_claimed.ensure<uint32_t>(claim_words);
            d_live_def_idx = D.live_def_idx.ensure<uint32_t>(h_n_def_pre);
            HIP_CHECK(hipMemsetAsync(d_def_claimed, 0, sizeof(uint32_t) * claim_words));
            HIP_CHECK(hipMemsetAsync(d_bumps + 22, 0, sizeof(uint32_t)));
        }

        // Zero [6]=q_tail, [7]=cand_cnt, [8]=found_cnt, [9]=next_cand, [10]=dup_cnt + d_live_cnt
        HIP_CHECK(hipMemsetAsync(d_bumps + 6, 0, sizeof(uint32_t) * 5));
        HIP_CHECK(hipMemsetAsync(d_live_cnt, 0, sizeof(uint32_t) * (num_tus + 1)));

        // Fused raw-job compaction + exact-range d_sym_map clear + BFS root seed!
        k_compact_and_seed_d<<<num_tus, 256>>>(
            d_raw_jobs, d_fcnt, d_foff, num_tus,
            d_tus, d_envs, d_flat_raw, d_sym_map, d_job_alive, d_bfs_queue, d_bumps + 6);

        uint32_t q_head = 0, q_tail = 0;
        HIP_CHECK(hipMemcpy(&q_tail, d_bumps + 6, sizeof(uint32_t), hipMemcpyDeviceToHost));
        if (tr) HIP_CHECK(hipEventRecord(se_1));

        // Monotonic flat-queue BFS (zero per-iter hipMemset, zero-stack 128-thread/func block!)
        // Simultaneously claims ONLY live/called DeferredFuncDecls into d_live_def_idx[]!
        for (int iter = 0; iter < 32 && q_head < q_tail; iter++) {
            uint32_t front_cnt = q_tail - q_head;
            bfs_iters++;
            k_reach_expand_block<<<front_cnt, 128>>>(
                ts, d_flat_raw, d_envs, d_sym_map,
                d_bfs_queue + q_head, front_cnt, d_job_alive, d_bfs_queue, d_bumps + 6,
                d_def_claimed, d_live_def_idx, d_bumps + 22, h_n_def_pre);
            q_head = q_tail;
            HIP_CHECK(hipMemcpy(&q_tail, d_bumps + 6, sizeof(uint32_t), hipMemcpyDeviceToHost));
        }
        bfs_alive = q_tail;
        if (tr) HIP_CHECK(hipEventRecord(se_2));

        // LAZY Phase 3B-Func: parse signatures ONLY for live/called deferred funcs (~4% of raw!)
        if (h_n_def_pre > 0u) {
            HIP_CHECK(hipMemcpy(&n_live_def, d_bumps + 22, sizeof(uint32_t), hipMemcpyDeviceToHost));
            if (n_live_def > h_n_def_pre) n_live_def = h_n_def_pre;
            if (n_live_def > 0u) {
                uint32_t n_chunks = (n_live_def + 31u) >> 5;
                uint32_t fg = (n_chunks < sm_cnt * 16u) ? n_chunks : (sm_cnt * 16u);
                k_decl_deferred_funcs_lazy<<<fg, 32>>>(
                    ts, d_deferred, d_live_def_idx, n_live_def, h_n_def_pre, d_envs, d_flat_raw, d_foff);
            }
        }
        if (tr) HIP_CHECK(hipEventRecord(se_2f));

        // 3-Stage Zero-Stack-Overhead Classifier on ONLY `bfs_alive` functions (~55K vs 3.04M!)
        uint32_t n_cands_p1 = 0u;
        if (tr) HIP_CHECK(hipMemsetAsync(d_bumps + 11, 0, sizeof(uint32_t) * 4));
        if (bfs_alive > 0u) {
            uint32_t bg = (bfs_alive + 127u) / 128u;
            k_classify_trivial<<<bg, 128>>>(ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs);
            k_classify_filter<<<bg, 128>>>(
                ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs,
                d_const_cands, d_bumps + 7, 0u);
            HIP_CHECK(hipMemcpy(&n_const_cands, d_bumps + 7, sizeof(uint32_t), hipMemcpyDeviceToHost));
            if (tr) HIP_CHECK(hipEventRecord(se_c1));
            if (n_const_cands > 0u) {
                k_match_cand_parens<<<(n_const_cands + 63u) / 64u, 64>>>(
                    ts, d_flat_raw, d_const_cands, n_const_cands);
                uint32_t cw = (n_const_cands < sm_cnt * 8u) ? n_const_cands : (sm_cnt * 8u);
                k_classify_const_eval<<<cw, 1>>>(
                    ts, d_flat_raw, d_const_cands, n_const_cands,
                    d_bumps + 9, d_envs, d_bumps + 8, tr ? (d_bumps + 11) : nullptr);
                HIP_CHECK(hipMemcpy(&n_const_found, d_bumps + 8, sizeof(uint32_t), hipMemcpyDeviceToHost));
                if (n_const_found > 0u) {
                    // Pass 1: re-filter ONLY functions calling at least one is_inline_asm==2 helper!
                    HIP_CHECK(hipMemsetAsync(d_bumps + 7, 0, sizeof(uint32_t) * 4));
                    k_classify_filter<<<bg, 128>>>(
                        ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs,
                        d_const_cands, d_bumps + 7, 1u);
                    HIP_CHECK(hipMemcpy(&n_cands_p1, d_bumps + 7, sizeof(uint32_t), hipMemcpyDeviceToHost));
                    if (n_cands_p1 > 0u) {
                        k_match_cand_parens<<<(n_cands_p1 + 63u) / 64u, 64>>>(
                            ts, d_flat_raw, d_const_cands, n_cands_p1);
                        uint32_t cw1 = (n_cands_p1 < sm_cnt * 8u) ? n_cands_p1 : (sm_cnt * 8u);
                        k_classify_const_eval<<<cw1, 1>>>(
                            ts, d_flat_raw, d_const_cands, n_cands_p1,
                            d_bumps + 9, d_envs, d_bumps + 8, tr ? (d_bumps + 11) : nullptr);
                    }
                }
            }
            if (tr) HIP_CHECK(hipEventRecord(se_c2));
            if (compile_flags & CF_KERNEL_MODEL) {
                k_classify_inline4<<<bg, 128>>>(
                    ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs);
            }
            uint32_t levels = 0u, passed_on = 0u;
            for (uint32_t found = 1u; found && levels < 7u; levels++) { // gen_call() inlines up to 8 levels
                HIP_CHECK(hipMemsetAsync(d_bumps + 7, 0, sizeof(uint32_t)));
                k_classify_const_params<<<bg, 128>>>(ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs, levels == 0u, d_bumps + 7);
                HIP_CHECK(hipMemcpy(&found, d_bumps + 7, sizeof(uint32_t), hipMemcpyDeviceToHost));
                if (levels) passed_on += found;
            }
            if (tr) fprintf(stderr, "[TRACE] %u functions pass a parameter on to an asm that needs a constant, %u levels\n", passed_on, levels);
        } else if (tr) {
            HIP_CHECK(hipEventRecord(se_c1));
            HIP_CHECK(hipEventRecord(se_c2));
        }
        if (tr) HIP_CHECK(hipEventRecord(se_3));

        k_reach_prune_and_count<<<num_tus, 256>>>(
            d_flat_raw, d_foff, d_fcnt, num_tus, d_envs, d_job_alive, d_live_cnt);
        size_t tb_l = 0;
        HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, tb_l, d_live_cnt, d_live_off, num_tus + 1));
        d_tmp = D.prim_tmp.ensure<uint8_t>(tb_l + 16);
        HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(d_tmp, tb_l, d_live_cnt, d_live_off, num_tus + 1));
        HIP_CHECK(hipMemcpy(&total_funcs, d_live_off + num_tus, sizeof(uint32_t), hipMemcpyDeviceToHost));
        if (tr) HIP_CHECK(hipEventRecord(se_4));

        uint32_t live_alloc = total_funcs ? total_funcs : 1;
        d_jobs = P.jobs.ensure<FuncJob>(live_alloc);
        k_reach_compact_live<<<num_tus, 256>>>(
            d_flat_raw, d_foff, d_fcnt, d_live_off, d_live_cnt, num_tus,
            d_job_alive, d_tus, d_jobs, d_keys_in, d_vals_in);
        if (tr) HIP_CHECK(hipEventRecord(se_5));
    } else if (tr) {
        HIP_CHECK(hipEventRecord(se_1)); HIP_CHECK(hipEventRecord(se_2)); HIP_CHECK(hipEventRecord(se_2f));
        HIP_CHECK(hipEventRecord(se_c1)); HIP_CHECK(hipEventRecord(se_c2));
        HIP_CHECK(hipEventRecord(se_3)); HIP_CHECK(hipEventRecord(se_4));
        HIP_CHECK(hipEventRecord(se_5));
    }
    prof.total_funcs = total_funcs;

    if (total_funcs > 1) {
        size_t tb_s = 0;
        HIP_CHECK(hipcub::DeviceRadixSort::SortPairsDescending(nullptr, tb_s, d_keys_in, d_keys_out, d_vals_in, d_vals_out, total_funcs));
        d_tmp = D.prim_tmp.ensure<uint8_t>(tb_s + 16);
        HIP_CHECK(hipcub::DeviceRadixSort::SortPairsDescending(d_tmp, tb_s, d_keys_in, d_keys_out, d_vals_in, d_vals_out, total_funcs));
    } else if (total_funcs == 1) {
        HIP_CHECK(hipMemcpy(d_vals_out, d_vals_in, sizeof(uint32_t), hipMemcpyDeviceToDevice));
    }
    uint32_t largest = 0u; // the tokens of the largest function
    if (total_funcs) HIP_CHECK(hipMemcpy(&largest, total_funcs > 1 ? d_keys_out : d_keys_in, sizeof(uint32_t), hipMemcpyDeviceToHost));
    if (tr) HIP_CHECK(hipEventRecord(se_6));
    HIP_CHECK(hipEventRecord(P.ev1));
    HIP_CHECK(hipEventSynchronize(P.ev1));
    HIP_CHECK(hipEventElapsedTime(&fms, P.ev0, P.ev1));
    prof.gpu_func_sort_ms = fms;
    if (tr) {
        float m1=0, m2=0, m2f=0, m3=0, m4=0, m5=0, m6=0, mc1=0, mc2=0, mc3=0;
        hipEventElapsedTime(&m1, se_0, se_1); hipEventElapsedTime(&m2, se_1, se_2);
        hipEventElapsedTime(&m2f, se_2, se_2f);
        hipEventElapsedTime(&m3, se_2f, se_3); hipEventElapsedTime(&m4, se_3, se_4);
        hipEventElapsedTime(&m5, se_4, se_5); hipEventElapsedTime(&m6, se_5, se_6);
        hipEventElapsedTime(&mc1, se_2f, se_c1); hipEventElapsedTime(&mc2, se_c1, se_c2);
        hipEventElapsedTime(&mc3, se_c2, se_3);
        uint32_t st[4] = {};
        HIP_CHECK(hipMemcpy(st, d_bumps + 11, sizeof(uint32_t) * 4, hipMemcpyDeviceToHost));
        char sfn[96] = "-";
        if (st[0] > 0 && st[1] < num_tus && st[2] < h_envs[st[1]].max_syms) {
            SymRec sr{};
            HIP_CHECK(hipMemcpy(&sr, h_envs[st[1]].syms + st[2], sizeof(SymRec), hipMemcpyDeviceToHost));
            uint32_t nl = sr.name_len < 95 ? sr.name_len : 95;
            if (nl > 0 && !(sr.name_off & 0x80000000u)) {
                HIP_CHECK(hipMemcpy(sfn, ts.d_src + sr.name_off, nl, hipMemcpyDeviceToHost)); sfn[nl] = 0;
}
        }
        fprintf(stderr, "[TRACE] Sort done (%.2fms [comp+seed=%.2f bfs=%.2f(it=%d,vis=%u) lazy3Bf=%.2f(n=%u/%u) cls=%.2f(f=%.2f ev=%.2f i4=%.2f c0=%u fnd=%u slow=%uKclk@tu=%u:%s(t=%u)) prune=%.2f compLive=%.2f rsort=%.2f] raw=%u live=%u)\n",
                fms, m1, m2, bfs_iters, bfs_alive, m2f, n_live_def, h_n_def_pre, m3, mc1, mc2, mc3, n_const_cands, n_const_found, st[0], st[1], sfn, st[3], m4, m5, m6, raw_total, total_funcs);
        fflush(stderr);
        hipEventDestroy(se_0); hipEventDestroy(se_1); hipEventDestroy(se_2); hipEventDestroy(se_2f);
        hipEventDestroy(se_3); hipEventDestroy(se_4); hipEventDestroy(se_5);
        hipEventDestroy(se_6); hipEventDestroy(se_c1); hipEventDestroy(se_c2);
    }

    HIP_CHECK(hipStreamSynchronize(nullptr)); // the other thread has a stream of its own

    functions = [=, &out, &prof, &scale, h_envs = std::move(h_envs)]() mutable -> uint32_t { // up to the end of run_backend_once()
    BackendPool& P = g_functions_pool;
    P.init_events();
    StackLimit stack(scale.mul[TBL_STACK]);
    if (tr) fprintf(stderr, "[TRACE] GPU memory: %.0f of %.0f MB in use\n", gpu_memory().in_use() / 1e6, gpu_memory().reserved() / 1e6);
    auto full_tables = [&]() -> uint32_t {
        HIP_CHECK(hipMemcpy(h_envs.data(), d_envs, sizeof(TuEnv) * num_tus, hipMemcpyDeviceToHost));
        uint32_t full = 0;
        for (const TuEnv& e : h_envs) { full |= tu_full_tables(e); tu_table_needs(e, scale.need); }
        return full;
    };
    if (uint32_t full = full_tables()) return full;
    uint32_t most_asm = 0u;
    for (const TuEnv& env : h_envs) most_asm = std::max(most_asm, env.num_top_asms ? env.asm_text_used : 0u);
    auto mark_asm_names = [&]() {
        const uint32_t per_file = std::max(1u, std::min(most_asm / 16384u, 1024u / num_tus));
        if (most_asm) k_post_ir_asm_names<<<num_tus * per_file, 128>>>(ts.d_src, d_envs, num_tus, per_file);
    };
    if (report_bad_init(h_envs, ts.d_src, out)) return 0u;

    // Clear sym_hash_ro right before ParseIR (Sort/ConstEval benefited from L1-cached read-only sym_hash!)
    k_clear_sym_hash_ro<<<(num_tus + 63u) / 64u, 64>>>(d_envs, num_tus);

    // ========================================================
    // Kernel D1: Zero-Divergence 1-Warp-Per-Function Parser -> Compact GPU IR Arena
    // ========================================================
    uint32_t job_alloc = total_funcs ? total_funcs : 1;
    const char* limit = getenv("HIP_CC_OPT_LIMIT"); // see ir_left_out()
    const uint32_t opt_limit = limit ? (uint32_t)strtoul(limit, nullptr, 10) : UINT32_MAX;
    uint64_t exact_ir_need = 0;
    uint64_t exact_rel_need = 0;
    uint32_t sum_toks = 0;
    if (total_funcs > 0) {
        uint32_t* d_sum_toks = d_bumps + 10;
        size_t tb_r = 0;
        HIP_CHECK(hipcub::DeviceReduce::Sum(nullptr, tb_r, d_keys_in, d_sum_toks, total_funcs));
        d_tmp = P.prim_tmp.ensure<uint8_t>(tb_r + 16);
        HIP_CHECK(hipcub::DeviceReduce::Sum(d_tmp, tb_r, d_keys_in, d_sum_toks, total_funcs));
        HIP_CHECK(hipMemcpy(&sum_toks, d_sum_toks, sizeof(uint32_t), hipMemcpyDeviceToHost));
        // What the files of Linux and other programs need, and a piece for each worker of k_parse_to_ir
        exact_ir_need  = (uint64_t)sum_toks * 4ULL + (uint64_t)largest * 8ULL + (uint64_t)total_funcs * 256ULL + sm_cnt * 20ULL * 8192ULL + 2ULL * 1024 * 1024;
        exact_rel_need = (uint64_t)sum_toks / 2ULL + (uint64_t)total_funcs * 64ULL  + 4096ULL;
    }
    exact_ir_need *= scale.mul[TBL_IR];
    exact_rel_need *= scale.mul[TBL_RELOCS];
    uint64_t max_ir_cap      = scale.mul[TBL_IR] * ((gpu_dev_info().vram_bytes >= (20ULL << 30)) ? (256ULL * 1024 * 1024) : (144ULL * 1024 * 1024));
    uint32_t IR_ARENA_CAP    = (exact_ir_need  < 4ULL * 1024 * 1024) ? (4u * 1024u * 1024u) :
                               ((exact_ir_need  > max_ir_cap) ? (uint32_t)max_ir_cap : (uint32_t)exact_ir_need);
    const uint32_t cs = scale.mul[TBL_CODE], rs = scale.mul[TBL_RELOCS];
    uint64_t est_code_cap    = cs * ((uint64_t)total_funcs * 4096ULL + 16ULL * 1024 * 1024);
    uint32_t CODE_ARENA_CAP  = (est_code_cap < 64ULL * 1024 * 1024) ? (64u * 1024u * 1024u) :
                               ((est_code_cap > cs * 256ULL * 1024 * 1024) ? (cs * 256u * 1024u * 1024u) : (uint32_t)est_code_cap);
    uint32_t RELOC_ARENA_CAP = (exact_rel_need < 2ULL * 1024 * 1024) ? (2u * 1024u * 1024u) :
                               ((exact_rel_need > rs * 16ULL * 1024 * 1024) ? (rs * 16u * 1024u * 1024u) : (uint32_t)exact_rel_need);

    IrOp*       d_ir_arena = P.ir_arena.ensure<IrOp>(IR_ARENA_CAP);
    IrFuncMeta* d_meta     = P.meta.ensure<IrFuncMeta>(job_alloc);
    auto ir_finish = [&]() {
        HIP_CHECK(hipMemsetAsync(d_bumps + 6, 0, sizeof(uint32_t)));
        const uint32_t blocks = std::max(1u, std::min((total_funcs + 1u) / 2u, sm_cnt * 8u)); // as for k_ir_optimize
        k_ir_finish<<<blocks, 64>>>(d_jobs, d_envs, total_funcs, opt_limit, d_ir_arena, d_meta, d_bumps + 6, P.flow_scratch.ensure<uint8_t>((size_t)blocks * 2u * FLOW_SCRATCH_BYTES));
    };
    HIP_CHECK(hipMemsetAsync(d_bumps, 0, sizeof(uint32_t) * 6));
    auto ir_full = [&]() {
        uint32_t used = 0;
        HIP_CHECK(hipMemcpy(&used, d_bumps + 1, sizeof(uint32_t), hipMemcpyDeviceToHost));
        scale.need[TBL_IR] = (float)used / (float)IR_ARENA_CAP;
        if (tr) fprintf(stderr, "[TRACE] room: IR was full, %u of %u, %u tokens, %u in the largest of %u functions\n", used, IR_ARENA_CAP, sum_toks, largest, total_funcs);
        return 1u << TBL_IR;
    };
    HIP_CHECK(hipMemsetAsync(d_bumps + 9, 0, sizeof(uint32_t)));

    // Multi-warp-per-block (2 warps/block x 8-10 blocks/SM = 16-20 warps/SM on all cores)
    uint32_t parse_wps = 20u;
    if (const char* wps_env = getenv("HIP_CC_PARSE_WPS")) {
        int v = atoi(wps_env);
        if (v >= 2 && v <= 24) parse_wps = (uint32_t)v;
    }
    // Larger tables for huge functions: fewer workers, so that they still fit in 2 GB.
    uint32_t table_mul            = scale.mul[TBL_FUNC];
    const size_t   scratch_stride = FuncScratch::stride(table_mul);
    uint32_t max_parse_w = sm_cnt * parse_wps;
    if (table_mul > 1u) max_parse_w = std::max(256u, std::min(max_parse_w, (uint32_t)((2ull << 30) / scratch_stride)));
    // Large functions are compiled by many workers.
    const uint32_t main_blocks = std::max(2u, std::min(max_parse_w, total_funcs + sum_toks / FORK_TOKENS) + 1u) / 2u;
    const uint32_t scratch_cnt = main_blocks * 2u;
    FuncScratch* d_scratches = (FuncScratch*)P.scratches.ensure<char>(scratch_cnt * scratch_stride);
    static const bool poison = getenv("HIP_CC_POISON") != nullptr;
    if (poison) k_poison<<<256, 256>>>((uint32_t*)d_scratches, scratch_cnt * scratch_stride / 4u);
    const uint32_t max_warp_blocks = sm_cnt * 8u;
    uint32_t warp_blocks = ((total_funcs + 3u) / 4u < max_warp_blocks) ? ((total_funcs + 3u) / 4u) : max_warp_blocks;
    if (warp_blocks < 1) warp_blocks = 1;

    enum : uint32_t { PC_HAS_ASM, PC_CHANGED, PC_STATIC_INITS, PC_NEXT, PC_SIZE };
    uint32_t* d_pctl = P.parse_ctl.ensure<uint32_t>(PC_SIZE);
    HIP_CHECK(hipMemsetAsync(d_pctl, 0, sizeof(uint32_t) * PC_SIZE));
    uint32_t* d_skip = P.job_skip.ensure<uint32_t>(job_alloc);
    HIP_CHECK(hipMemsetAsync(d_skip, 0xFF, sizeof(uint32_t) * job_alloc));
    DeferredLocalStaticInit* d_def_static = P.static_inits.ensure<DeferredLocalStaticInit>(DEF_STATIC_CAP);
    ForkQueue forks{};
    if (total_funcs && !getenv("HIP_CC_NO_TASKS")) { // the setting is for comparing
        if (const char* e = getenv("HIP_CC_TASK_TOKENS")) {
            const uint32_t n = std::max(1, atoi(e));
            forks.function = n * 3u; forks.tokens = n; forks.least = std::max(1u, n / 2u); forks.value = n;
        }
        forks.max_roots = std::min(total_funcs, sum_toks / forks.function + 1u);
        forks.max_tasks = sum_toks / forks.least * 2u + 1024u;
        forks.max_mem   = (uint32_t)std::min<size_t>(forks.max_tasks * 64ull + 65536u, 8u << 20); // times 16 bytes
        forks.tasks = P.fork_tasks.ensure<ForkTask>(forks.max_tasks);
        forks.roots = P.fork_roots.ensure<ForkRoot>(forks.max_roots);
        forks.mem   = P.fork_mem.ensure<uint4>(forks.max_mem);
    }
    forks.ctl = (uint32_t*)P.fork_again.ensure<uint32_t>(FQ_SIZE + forks.max_roots + 1u);
    uint32_t* d_again = forks.ctl + FQ_SIZE;
    HIP_CHECK(hipMemsetAsync(forks.ctl, 0, sizeof(uint32_t) * FQ_SIZE));
    if (forks.tasks) HIP_CHECK(hipMemsetAsync(forks.tasks, 0, sizeof(ForkTask) * forks.max_tasks));

    const bool enable_icf = (getenv("HIP_CC_NO_ICF") == nullptr) && (num_tus > 1u) && (total_funcs > 0u);
    IcfHtEntry* d_icf_ht      = nullptr;
    uint64_t*   d_icf_keys    = nullptr;
    uint32_t*   d_icf_canon   = nullptr;
    uint8_t*    d_icf_has_dup = nullptr;
    uint8_t*    d_icf_ok      = nullptr;
    uint32_t*   d_icf_fb      = nullptr;
    uint32_t*   d_icf_stats   = nullptr; // see k_icf_assign()
    if (enable_icf) {
        d_icf_ht      = P.icf_ht.ensure<IcfHtEntry>(ICF_HT_CAP);
        d_icf_keys    = P.icf_keys.ensure<uint64_t>(job_alloc * 2u);
        d_icf_canon   = P.icf_canon.ensure<uint32_t>(job_alloc);
        d_icf_has_dup = P.icf_has_dup.ensure<uint8_t>(job_alloc);
        d_icf_ok      = P.icf_ok.ensure<uint8_t>(job_alloc);
        d_icf_fb      = P.icf_fb.ensure<uint32_t>(job_alloc);
        d_icf_stats   = P.icf_stats.ensure<uint32_t>(2u);
        HIP_CHECK(hipMemsetAsync(d_icf_ht,      0, sizeof(IcfHtEntry) * ICF_HT_CAP));
        HIP_CHECK(hipMemsetAsync(d_icf_has_dup, 0, sizeof(uint8_t) * job_alloc));
        HIP_CHECK(hipMemsetAsync(d_icf_ok,      0, sizeof(uint8_t) * job_alloc));
        HIP_CHECK(hipMemsetAsync(d_icf_stats,   0, sizeof(uint32_t) * 2u));
    }

    ParseTraceRec* d_ptr = tr ? P.parse_trace.ensure<ParseTraceRec>(1) : nullptr;
    if (tr) HIP_CHECK(hipMemsetAsync(d_ptr, 0, sizeof(ParseTraceRec)));
    hipEvent_t pe_plan = nullptr, pe_skel = nullptr, pe_main = nullptr, pe_st = nullptr, pe_flow = nullptr;
    if (tr) {
        HIP_CHECK(hipEventCreate(&pe_plan)); HIP_CHECK(hipEventCreate(&pe_skel));
        HIP_CHECK(hipEventCreate(&pe_main)); HIP_CHECK(hipEventCreate(&pe_st)); HIP_CHECK(hipEventCreate(&pe_flow));
    }
    uint32_t h_fork[FQ_SIZE] = {};
    uint32_t has_asm = 0;
    uint32_t h_icf_stats[2] = {};
    HIP_CHECK(hipEventRecord(P.ev0));
    uint32_t* d_owners = P.data_owners.ensure<uint32_t>(n_data / 4u);
    if (total_funcs > 0) {
        uint32_t icf_blocks = (total_funcs + 255u) / 256u;

        // 0. Cross-TU GPU ICF before matching parentheses
        if (enable_icf) {
            k_icf_claim<<<icf_blocks, 256>>>(
                ts, d_envs, d_jobs, total_funcs, d_icf_ht, d_icf_keys);
            k_icf_assign<<<icf_blocks, 256>>>(
                d_jobs, total_funcs, d_icf_ht, d_icf_keys, d_skip, d_icf_canon, d_icf_has_dup, d_icf_stats);
        }

        if (tr) HIP_CHECK(hipEventRecord(pe_skel)); // pe_skel times ICF

        // 1. Match parentheses in all functions but duplicates + detect wave-wide TK_ASM!
        k_match_func_parens<<<warp_blocks, 128>>>(
            ts, d_envs, d_jobs, d_vals_out, d_skip, total_funcs, d_bumps + 9, d_pctl + PC_HAS_ASM);
        if (bfs_alive > 0u && d_bfs_queue) {
            k_match_inline_helper_parens<<<(bfs_alive + 255u) / 256u, 256>>>(
                ts, d_flat_raw, d_bfs_queue, bfs_alive, d_pctl + PC_HAS_ASM);
        }
        HIP_CHECK(hipMemcpy(&has_asm, d_pctl + PC_HAS_ASM, sizeof(uint32_t), hipMemcpyDeviceToHost));
        const bool use_kern_parse = (compile_flags & CF_KERNEL_MODEL) != 0 || has_asm;
        if (tr) HIP_CHECK(hipEventRecord(pe_plan));

        // `again`: compiles only these functions, each by one worker
        auto launch_parse = [&](uint32_t blocks, const uint32_t* again, uint32_t n_again) {
            uint32_t* d_next = d_bumps;
            if (again) {
                HIP_CHECK(hipMemsetAsync(d_next = d_pctl + PC_NEXT, 0, sizeof(uint32_t)));
                k_forget_entries<<<n_again, 64>>>(d_jobs, again, n_again, d_envs);
            }
            auto* const kernel = use_kern_parse ? k_parse_to_ir<true, true> : k_parse_to_ir<false, false>;
            kernel<<<blocks, 64u>>>(ts, d_envs, d_jobs, d_vals_out, total_funcs, d_next, d_scratches, d_ir_arena, d_bumps + 1, IR_ARENA_CAP, d_meta,
                                    forks, d_skip, again, n_again, d_def_static, d_pctl + PC_STATIC_INITS, table_mul, d_ptr);
        };
        launch_parse(main_blocks, nullptr, 0u);
        if (tr) HIP_CHECK(hipEventRecord(pe_main));
        HIP_CHECK(hipMemcpy(h_fork, forks.ctl, sizeof(h_fork), hipMemcpyDeviceToHost));
        if (const uint32_t roots = std::min(h_fork[FQ_ROOTS], forks.max_roots)) {
            k_fork_join<<<roots, 128>>>(forks, ts.d_src, d_envs, d_jobs, d_ir_arena, d_bumps + 1, IR_ARENA_CAP, d_meta, d_again);
            HIP_CHECK(hipMemcpy(&h_fork[FQ_FAILED], forks.ctl + FQ_FAILED, sizeof(uint32_t), hipMemcpyDeviceToHost));
            if (tr && getenv("HIP_CC_TRACE")[0] == '2') { // what the last task to end had waited for
                std::vector<ForkRoot> hr(roots); std::vector<ForkTask> ht(std::min(h_fork[FQ_TASKS], forks.max_tasks));
                HIP_CHECK(hipMemcpy(hr.data(), forks.roots, sizeof(ForkRoot) * roots, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(ht.data(), forks.tasks, sizeof(ForkTask) * ht.size(), hipMemcpyDeviceToHost));
                uint32_t start = UINT32_MAX, last = 0;
                for (const ForkRoot& f : hr) if (f.began) start = std::min(start, f.began);
                for (uint32_t t = 0; t < ht.size(); t++) if (ht[t].ended > ht[last].ended) last = t;
                auto at = [&](uint32_t c) { return (c - start) / 1000.0; };
                double busy = 0; for (const ForkTask& t : ht) busy += (t.ended - t.began) / 1000.0;
                fprintf(stderr, "[TRACE-CHAIN] times in Mclk; all tasks together %.0f", busy);
                for (uint32_t t = last; t != FORK_NONE; t = ht[t].parent)
                    fprintf(stderr, "\n  task of %u tokens, kind %u: made at %.1f, began %.1f, ended %.1f:%s", ht[t].tok_e - ht[t].tok_s, ht[t].kind, at(ht[t].made), at(ht[t].began), at(ht[t].ended), tokens_text(ts, ht[t].tok_s, 14u).c_str());
                const ForkRoot& f = hr[ht[last].root];
                fprintf(stderr, "\n  function of job %u: began %.1f, ended %.1f\n", f.jid, at(f.began), at(f.ended));
            }
            if (tr && h_fork[FQ_FAILED]) { // why
                std::vector<ForkRoot> hr(roots); std::vector<ForkTask> ht(std::min(h_fork[FQ_TASKS], forks.max_tasks)); std::vector<uint32_t> again(h_fork[FQ_FAILED]);
                HIP_CHECK(hipMemcpy(hr.data(), forks.roots, sizeof(ForkRoot) * roots, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(ht.data(), forks.tasks, sizeof(ForkTask) * ht.size(), hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(again.data(), d_again, 4u * again.size(), hipMemcpyDeviceToHost));
                for (const ForkRoot& f : hr) if (std::find(again.begin(), again.end(), f.jid) != again.end()) {
                    fprintf(stderr, "[TRACE-TASKS] job %u, %s", f.jid, f.code.status == FORK_FAILED ? ("itself failed: " + std::to_string(f.code.error)).c_str() : "itself fine");
                    for (uint32_t t = f.last; t != FORK_NONE; t = ht[t].next) if (ht[t].code.status != FORK_DONE) {
                        const std::string text = tokens_text(ts, ht[t].tok_s, 12u);
                        fprintf(stderr, "; task of %u tokens: %d%s", ht[t].tok_e - ht[t].tok_s, ht[t].code.error, text.c_str());
                    }
                    fprintf(stderr, "\n");
                }
            }
            if (const uint32_t n = h_fork[FQ_FAILED]) launch_parse(std::min((n + 1u) / 2u, main_blocks), d_again, n);
        }

        // 5a. Compile the few functions that outgrew their tables or the stack again, with larger ones.
        // Only what is still too small then costs a rerun of the whole batch.
        {
            static constexpr uint32_t CAP = 4096u;
            uint32_t* d_list = P.outgrown.ensure<uint32_t>(CAP + 2u);
            const uint32_t batch_mul = table_mul;
            uint32_t stack_mul = scale.mul[TBL_STACK];
            for (;;) {
                uint32_t found[2] = {0u, 0u};
                HIP_CHECK(hipMemsetAsync(d_list + CAP, 0, sizeof(found)));
                k_find_outgrown<<<(total_funcs + 255u) / 256u, 256>>>(d_jobs, total_funcs, d_list, CAP, d_list + CAP);
                HIP_CHECK(hipMemcpy(found, d_list + CAP, sizeof(found), hipMemcpyDeviceToHost));
                if (found[0] == 0u || found[0] > CAP) break;
                if (((found[1] & 1u) && table_mul >= TableScale::max_of(TBL_FUNC)) || ((found[1] & 2u) && stack_mul >= TableScale::MAX_STACK)) break;
                if (found[1] & 1u) table_mul *= 4u;
                if (found[1] & 2u) {
                    stack_mul *= 2u;
                    stack.set(stack_mul);
                    k_set_stack_bytes<<<1, 256>>>(d_envs, num_tus, GPU_STACK_BYTES * stack_mul, true);
                }
                const size_t stride = FuncScratch::stride(table_mul);
                uint32_t blks = std::min((found[0] + 1u) / 2u, (uint32_t)((1ull << 30) / (2u * stride)));
                blks = std::max(1u, std::min(blks, main_blocks));
                d_scratches = (FuncScratch*)P.scratches.ensure<char>(blks * 2u * stride);
                if (poison) k_poison<<<256, 256>>>((uint32_t*)d_scratches, blks * 2u * stride / 4u);
                launch_parse(blks, d_list, found[0]);
                if (tr) fprintf(stderr, "[TRACE] %u functions compiled again: tables x%u, stack x%u\n", found[0], table_mul, stack_mul);
            }
            table_mul = batch_mul;
            d_scratches = (FuncScratch*)P.scratches.ensure<char>(scratch_cnt * scratch_stride);
            if (stack_mul != scale.mul[TBL_STACK]) {
                stack.set(scale.mul[TBL_STACK]);
                k_set_stack_bytes<<<1, 256>>>(d_envs, num_tus, GPU_STACK_BYTES * scale.mul[TBL_STACK], false);
            }
        }

        // 5b. Cross-TU GPU ICF Verification & Rare Fallback (ONLY for canonicals with rodata/asm/mismatched linkage!)
        if (enable_icf) {
            k_icf_verify_canons<<<warp_blocks, 128>>>(
                d_envs, d_jobs, d_ir_arena, d_meta, d_icf_has_dup, d_icf_ok, total_funcs);
            k_icf_resolve_dups<<<icf_blocks, 256>>>(
                ts.d_src, d_envs, d_jobs, d_ir_arena, d_meta,
                d_icf_canon, d_icf_ok, d_icf_fb, d_icf_stats + 1u, total_funcs);
            HIP_CHECK(hipMemcpy(h_icf_stats, d_icf_stats, sizeof(h_icf_stats), hipMemcpyDeviceToHost));
            uint32_t n_icf_fb = h_icf_stats[1];
            if (n_icf_fb > 0u) {
                launch_parse(std::min((n_icf_fb + 1u) / 2u, main_blocks), d_icf_fb, n_icf_fb);
            }
        }
        // 5c. 256-Thread-Per-Array Parallel Deferred Local Static Array Initializer (xbmdec/xpmdec/etc.)!
        {
            uint32_t h_def_static = 0u;
            HIP_CHECK(hipMemcpy(&h_def_static, d_pctl + PC_STATIC_INITS, sizeof(uint32_t), hipMemcpyDeviceToHost));
            uint32_t n_def_s = (h_def_static < DEF_STATIC_CAP) ? h_def_static : DEF_STATIC_CAP;
            if (n_def_s > 0u) {
                k_par_local_static_init<<<n_def_s, 256>>>(ts, d_envs, d_def_static, n_def_s);
            }
        }
        if (tr) HIP_CHECK(hipEventRecord(pe_st));

        // 5d. Copy functions into their callers, and remove the code that can't run or whose result is unused.
        // Linux only links after that. It takes time, so it only happens from -O1 on.
        if (compile_flags & CF_OPTIMIZE) {
            const uint32_t blocks = std::max(1u, std::min((total_funcs + 1u) / 2u, sm_cnt * 8u));
            uint8_t* d_flow = P.flow_scratch.ensure<uint8_t>((size_t)sm_cnt * 16u * FLOW_SCRATCH_BYTES);
            IrInfo* d_info = P.ir_info.ensure<IrInfo>(job_alloc);
            const uint32_t* d_canon = enable_icf ? d_icf_canon : nullptr;
            uint32_t* d_next = d_bumps + 6;
            uint32_t* d_changed = d_pctl + PC_CHANGED;
            auto read_counter = [&](uint32_t* p) { uint32_t v = 0; HIP_CHECK(hipMemcpy(&v, p, sizeof(v), hipMemcpyDeviceToHost)); return v; };
            if (read_counter(d_bumps + 1) > IR_ARENA_CAP) return ir_full();
            k_ir_link<<<icf_blocks, 256>>>(ts, d_jobs, d_envs, d_info, total_funcs);
            for (bool again = enable_icf; again;) { // a function with its own code can be a new difference for its callers
                HIP_CHECK(hipMemsetAsync(d_changed, 0, sizeof(uint32_t)));
                k_ir_unshare<<<icf_blocks, 256>>>(ts.d_src, d_jobs, d_envs, d_ir_arena, d_bumps + 1, IR_ARENA_CAP, d_meta, d_canon, d_info, total_funcs, d_changed);
                again = read_counter(d_changed) != 0u;
                if (again && read_counter(d_bumps + 1) > IR_ARENA_CAP) return ir_full();
            }
            k_ir_count<<<warp_blocks, 128>>>(ts.d_src, d_jobs, d_envs, d_ir_arena, d_meta, d_canon, d_info, total_funcs);
            k_ir_count_data<<<num_tus, 128>>>(d_envs, num_tus, d_info, total_funcs);
            k_ir_len<<<icf_blocks, 256>>>(d_meta, d_info, total_funcs);
            // The order: a function after the ones that it copies
            HIP_CHECK(hipMemsetAsync(d_next, 0, sizeof(uint32_t)));
            k_ir_edges<<<warp_blocks, 128>>>(d_jobs, d_envs, d_ir_arena, d_meta, d_canon, d_info, total_funcs, d_next, nullptr);
            const uint32_t num_edges = read_counter(d_next);
            uint32_t* d_edges = P.ir_edges.ensure<uint32_t>((size_t)num_edges * 2u + 2u);
            uint32_t* d_level = P.ir_level.ensure<uint32_t>((size_t)job_alloc * 5u);
            uint32_t *d_key = d_level + job_alloc, *d_job = d_key + job_alloc, *d_key_out = d_job + job_alloc, *d_order = d_key_out + job_alloc;
            HIP_CHECK(hipMemsetAsync(d_next, 0, sizeof(uint32_t)));
            HIP_CHECK(hipMemsetAsync(d_level, 0, sizeof(uint32_t) * total_funcs));
            if (num_edges) {
                k_ir_edges<<<warp_blocks, 128>>>(d_jobs, d_envs, d_ir_arena, d_meta, d_canon, d_info, total_funcs, d_next, d_edges);
                for (uint32_t c = 1u; c;) {
                    HIP_CHECK(hipMemsetAsync(d_changed, 0, sizeof(uint32_t)));
                    for (int k = 0; k < 4; k++) k_ir_level<<<std::min((num_edges + 255u) / 256u, sm_cnt * 8u), 256>>>(d_edges, num_edges, d_level, d_changed);
                    c = read_counter(d_changed);
                }
            }
            k_ir_order<<<icf_blocks, 256>>>(d_meta, d_level, d_info, d_key, d_job, total_funcs);
            size_t tb = 0;
            HIP_CHECK(hipcub::DeviceRadixSort::SortPairs(nullptr, tb, d_key, d_key_out, d_job, d_order, (int)total_funcs));
            HIP_CHECK(hipcub::DeviceRadixSort::SortPairs(P.prim_tmp.ensure<uint8_t>(tb + 16), tb, d_key, d_key_out, d_job, d_order, (int)total_funcs));

            static const bool old_way = getenv("HIP_CC_OLD_OPT") != nullptr; // -O1 with the optimizer of -O2, to compare
            if (!(compile_flags & CF_REWRITE) && !old_way) {
                const FlatOptimize flat{ts.d_src, d_jobs, d_envs, total_funcs, d_order, d_key_out, d_edges, num_edges, d_ir_arena, d_bumps + 1, IR_ARENA_CAP, d_meta, d_canon,
                                        enable_icf ? d_icf_ok : nullptr, d_info, [&](size_t bytes) { return P.flow_scratch.ensure<uint8_t>(bytes); }, sm_cnt * 8u, getenv("HIP_CC_NO_INLINE") == nullptr, tr};
                if (!ir_optimize_flat(flat)) return ir_full();
            } else {
                FlowTrace* d_flow_trace = tr ? P.flow_trace.ensure<FlowTrace>(1) : nullptr;
                if (tr) HIP_CHECK(hipMemset(d_flow_trace, 0, sizeof(FlowTrace)));
                HIP_CHECK(hipMemsetAsync(d_next, 0, sizeof(uint32_t)));
                k_ir_optimize<<<blocks, 64>>>(ts.d_src, d_jobs, d_order, d_envs, total_funcs, d_next, d_ir_arena, d_bumps + 1, IR_ARENA_CAP, d_meta, d_canon,
                                              enable_icf ? d_icf_ok : nullptr, d_info, d_flow, getenv("HIP_CC_NO_INLINE") == nullptr, opt_limit, d_flow_trace);
                if (read_counter(d_bumps + 1) > IR_ARENA_CAP) return ir_full();
                if (tr) {
                    FlowTrace t{};
                    HIP_CHECK(hipMemcpy(&t, d_flow_trace, sizeof(t), hipMemcpyDeviceToHost));
                    fprintf(stderr, "  [TRACE-FLOW] slowest: %u Kclk (follow %u, unused %u, waited %u), %u ops, %u steps, %u labels, %u slots; all: %u Mclk, %u calls\n",
                            t.kclk, t.run_kclk, t.unused_kclk, t.wait_kclk, t.ops, t.steps, t.labels, t.slots, t.total_mclk, num_edges);
                }
            }
            if (!(compile_flags & CF_REWRITE)) ir_finish();
            if (enable_icf) k_ir_sync_copies<<<icf_blocks, 256>>>(d_jobs, d_meta, d_canon, total_funcs);
        }
        if (tr) HIP_CHECK(hipEventRecord(pe_flow));

        // 6. Warp-Parallel Global Post-IR Dead `static inline` Pruning on all cores
        mark_asm_names();
        k_post_ir_seed<<<num_tus, 128>>>(d_owners, d_all_data, ts.d_src, d_tus, d_envs, d_jobs, num_tus);
        uint32_t mark_blocks = (total_funcs + 255u) / 256u;
        for (;;) {
            k_post_ir_scan<<<warp_blocks, 128>>>(
                d_owners, d_all_data, ts.d_src, d_envs, d_jobs, d_ir_arena, d_meta,
                enable_icf ? d_icf_canon : nullptr, enable_icf ? d_icf_ok : nullptr, total_funcs);
            HIP_CHECK(hipMemsetAsync(d_pctl + PC_CHANGED, 0, sizeof(uint32_t)));
            k_post_ir_data<<<num_tus, 128>>>(d_envs, d_owners, d_all_data, num_tus, d_pctl + PC_CHANGED);
            k_post_ir_mark<<<mark_blocks, 256>>>(d_envs, d_jobs, total_funcs, d_pctl + PC_CHANGED);
            uint32_t h_chg = 0;
            HIP_CHECK(hipMemcpy(&h_chg, d_pctl + PC_CHANGED, sizeof(uint32_t), hipMemcpyDeviceToHost));
            if (!h_chg) break;
        }
        if (enable_icf) {
            k_icf_mark_keep<<<icf_blocks, 256>>>(d_jobs, d_icf_canon, total_funcs);
        }
        k_post_ir_finalize<<<num_tus, 128>>>(d_tus, d_envs, d_jobs, d_meta, num_tus);
    } else {
        mark_asm_names();
        k_post_ir_seed<<<num_tus, 128>>>(d_owners, d_all_data, ts.d_src, d_tus, d_envs, d_jobs, num_tus); // tables still use names
        k_post_ir_data<<<num_tus, 128>>>(d_envs, d_owners, d_all_data, num_tus, d_pctl + PC_CHANGED);
    }
    k_post_ir_drop_data<<<num_tus, 128>>>(d_envs, num_tus);
    HIP_CHECK(hipEventRecord(P.ev1));
    HIP_CHECK(hipEventSynchronize(P.ev1));
    HIP_CHECK(hipEventElapsedTime(&fms, P.ev0, P.ev1));
    prof.gpu_func_parse_ir_ms = fms;
    if (tr) {
        float mp = 0, ms = 0, mm = 0, mst = 0, mfl = 0, mpr = 0;
        if (total_funcs > 0) {
            HIP_CHECK(hipEventElapsedTime(&ms, P.ev0, pe_skel));      // ICF
            HIP_CHECK(hipEventElapsedTime(&mp, pe_skel, pe_plan));    // Match + Plan
            HIP_CHECK(hipEventElapsedTime(&mm, pe_plan, pe_main));    // Fused Main
            HIP_CHECK(hipEventElapsedTime(&mst, pe_main, pe_st));     // Stitch + ICF verify
            HIP_CHECK(hipEventElapsedTime(&mfl, pe_st, pe_flow));     // Dead code
            HIP_CHECK(hipEventElapsedTime(&mpr, pe_flow, P.ev1));     // Post-IR prune
        }
        hipEventDestroy(pe_plan); hipEventDestroy(pe_skel);
        hipEventDestroy(pe_main); hipEventDestroy(pe_st); hipEventDestroy(pe_flow);
        ParseTraceRec pt{};
        HIP_CHECK(hipMemcpy(&pt, d_ptr, sizeof(ParseTraceRec), hipMemcpyDeviceToHost));
        char fnm[96] = "?";
        if (pt.tu_id < num_tus && pt.sym_id < h_envs[pt.tu_id].max_syms) {
            SymRec sr{};
            HIP_CHECK(hipMemcpy(&sr, h_envs[pt.tu_id].syms + pt.sym_id, sizeof(SymRec), hipMemcpyDeviceToHost));
            uint32_t nl = sr.name_len < 95 ? sr.name_len : 95;
            if (nl > 0 && !(sr.name_off & 0x80000000u)) {
                HIP_CHECK(hipMemcpy(fnm, ts.d_src + sr.name_off, nl, hipMemcpyDeviceToHost));
                fnm[nl] = 0;
}
        }
        int occ_blks = 0;
        const bool c99 = (compile_flags & CF_KERNEL_MODEL) == 0 && !has_asm;
        if (c99) {
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ_blks, k_parse_to_ir<false, false>, 64, 0);
        } else {
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ_blks, k_parse_to_ir<true, true>, 64, 0);
        }
        fprintf(stderr, "[TRACE] ParseIR done (%.2fms [plan=%.2f skel=%.2f main=%.2f st=%.2f flow=%.2f pr=%.2f] split=%u tasks=%u fb=%u mem=%uMB/%uMB c99=%u occ=%d slow_fn=%uKclk@tu=%u:%s(%u toks -> %u ir)%s)\n",
                fms, mp, ms, mm, mst, mfl, mpr, h_fork[FQ_ROOTS], h_fork[FQ_TASKS], h_fork[FQ_FAILED], h_fork[FQ_MEM] >> 16, forks.max_mem >> 16, (uint32_t)c99,
                occ_blks, pt.max_kclk, pt.tu_id, fnm, pt.tok_len, pt.ir_len, pt.tok_s == UINT32_MAX ? "" : tokens_text(ts, pt.tok_s, 16u).c_str());
        fprintf(stderr, "  [PROF-PARSE] const=%lluK(%u) inval=%lluK(%u,%utoks) inl=%lluK(i1=%u,i4=%u,%utoks) asm=%lluK(%u) rw=%lluK(%u) sym=%lluK(%u) typep=%lluK(%u)\n",
                (unsigned long long)(pt.prof.clk_const >> 10), pt.prof.cnt_const,
                (unsigned long long)(pt.prof.clk_inval >> 10), pt.prof.cnt_inval, pt.prof.toks_inval,
                (unsigned long long)(pt.prof.clk_inline >> 10), pt.prof.cnt_inl1, pt.prof.cnt_inl4, pt.prof.toks_inl,
                (unsigned long long)(pt.prof.clk_asm >> 10), pt.prof.cnt_asm,
                (unsigned long long)(pt.prof.clk_assign_rw >> 10), pt.prof.cnt_assign_rw,
                (unsigned long long)(pt.prof.clk_sym >> 10), pt.prof.cnt_sym,
                (unsigned long long)(pt.prof.clk_type_probe >> 10), pt.prof.cnt_type_probe);
        if (enable_icf && total_funcs > 0u) {
            fprintf(stderr, "  [TRACE-ICF] dup=%u fb=%u of %u functions\n", h_icf_stats[0], h_icf_stats[1], total_funcs);
        }
        fflush(stderr);
    }

    // ========================================================
    // Kernel D2: 32-Lane Warp-Cooperative Peephole + SMEM RegAlloc!
    // ========================================================
    OptTraceRec* d_otr = tr ? P.opt_trace.ensure<OptTraceRec>(1) : nullptr;
    if (tr) HIP_CHECK(hipMemsetAsync(d_otr, 0, sizeof(OptTraceRec)));
    HIP_CHECK(hipEventRecord(P.ev0));
    if (total_funcs > 0) {
        k_opt_regalloc<<<warp_blocks, 128>>>(
            d_jobs, d_vals_out, d_envs, ts.d_src, total_funcs, d_bumps + 4, d_ir_arena, d_meta, opt_limit, d_otr);
        if (compile_flags & CF_REWRITE) {
            ir_finish();
            if (enable_icf) k_ir_sync_copies<<<(total_funcs + 255u) / 256u, 256>>>(d_jobs, d_meta, d_icf_canon, total_funcs);
        }
    }
    HIP_CHECK(hipEventRecord(P.ev1));
    HIP_CHECK(hipEventSynchronize(P.ev1));
    HIP_CHECK(hipEventElapsedTime(&fms, P.ev0, P.ev1));
    prof.gpu_ir_opt_regalloc_ms = fms;
    if (tr) {
        OptTraceRec ot{};
        HIP_CHECK(hipMemcpy(&ot, d_otr, sizeof(OptTraceRec), hipMemcpyDeviceToHost));
        fprintf(stderr, "[TRACE] OptRA done (%.2fms slow_opt=%uKclk@tu=%u(%u ir, nc=%u): s0=%uK s1=%uK sj=%uK cand=%uK lea=%uK rew=%uK s3=%uK)\n",
                fms, ot.max_kclk, ot.tu_id, ot.ir_len, ot.nc,
                ot.s0_kclk, ot.s1_kclk, ot.s2_setjmp_kclk, ot.s2_cand_kclk, ot.s2_lea_kclk, ot.s2_rew_kclk, ot.s3_kclk);
        fflush(stderr);
    }

    // ========================================================
    // Kernel D3: Zero-Divergence 32-Warps/SM x86-64 Lowering!
    // ========================================================
    if (uint32_t full = full_tables()) return full; // function bodies add symbols, types and data too
    if (tr) {
        std::vector<uint32_t> first(num_tus + 1u);
        HIP_CHECK(hipMemcpy(first.data(), d_foff, sizeof(uint32_t) * (num_tus + 1u), hipMemcpyDeviceToHost));
        fprintf(stderr, "[TRACE] tables, average and most used, and how much there is on average:");
        auto line = [&](const char* name, auto&& used, auto&& cap) {
            uint64_t sum = 0, room = 0; uint32_t most = 0;
            for (uint32_t t = 0; t < num_tus; t++) { sum += used(t); room += cap(t); most = std::max(most, (uint32_t)used(t)); }
            fprintf(stderr, " %s %u %u/%u", name, (uint32_t)(sum / num_tus), most, (uint32_t)(room / num_tus));
        };
#define LINE(name, used, cap) line(name, [&](uint32_t t) { return h_envs[t].used; }, [&](uint32_t t) { return h_envs[t].cap; })
        LINE("types", num_types, max_types);
        LINE("fields", num_fields, max_fields);
        LINE("params", num_params, max_params);
        LINE("syms", num_syms, max_syms);
        LINE("rodata", rodata_size, rodata_cap);
        LINE("data", data_size, data_cap);
        LINE("relocs", num_data_relocs, max_data_relocs);
        LINE("asm", asm_text_used, asm_text_cap);
#undef LINE
        line("functions", [&](uint32_t t) { return first[t + 1u] - first[t]; }, [&](uint32_t t) { return h_envs[t].max_jobs; });
        fprintf(stderr, "\n");
    }
    if (report_bad_init(h_envs, ts.d_src, out)) return 0u;
    uint32_t ir_used = 0;
    HIP_CHECK(hipMemcpy(&ir_used, d_bumps + 1, sizeof(uint32_t), hipMemcpyDeviceToHost));
    if (ir_used > IR_ARENA_CAP) return ir_full();
    if (tr) fprintf(stderr, "[TRACE] room: IR %u of %u, %u tokens, %u functions\n", ir_used, IR_ARENA_CAP, sum_toks, total_funcs);
    uint32_t* d_ir_to_byte  = P.ir_to_byte.ensure<uint32_t>(ir_used + 16);
    uint8_t*  d_code_arena  = P.code_arena.ensure<uint8_t>(CODE_ARENA_CAP);
    RelocRec* d_reloc_arena = P.reloc_arena.ensure<RelocRec>(RELOC_ARENA_CAP);

    HIP_CHECK(hipEventRecord(P.ev0));
    if (total_funcs > 0) {
        k_lower_x86<<<warp_blocks, 128>>>(
            d_jobs, d_vals_out, total_funcs, d_bumps + 5, d_ir_arena, d_meta, d_ir_to_byte,
            d_code_arena, d_bumps + 2, CODE_ARENA_CAP,
            d_reloc_arena, d_bumps + 3, RELOC_ARENA_CAP);
        if (enable_icf) {
            uint32_t icf_blocks = (total_funcs + 255u) / 256u;
            k_icf_scatter_code<<<icf_blocks, 256>>>(
                ts.d_src, d_envs, d_jobs, d_meta,
                d_icf_canon, d_icf_ok, d_reloc_arena, d_bumps + 3, RELOC_ARENA_CAP, total_funcs);
            k_icf_clear_dead_canons<<<icf_blocks, 256>>>(d_jobs, d_meta, total_funcs);
        }
    }
    HIP_CHECK(hipEventRecord(P.ev1));
    HIP_CHECK(hipEventSynchronize(P.ev1));
    HIP_CHECK(hipEventElapsedTime(&fms, P.ev0, P.ev1));
    prof.gpu_x86_lower_ms = fms;
    {
        uint32_t h_cr[2] = {0, 0};
        HIP_CHECK(hipMemcpy(h_cr, d_bumps + 2, sizeof(uint32_t) * 2, hipMemcpyDeviceToHost));
        if (tr) fprintf(stderr, "[TRACE] room: code %u of %u, relocations %u of %u\n", h_cr[0], CODE_ARENA_CAP, h_cr[1], RELOC_ARENA_CAP);
        if (h_cr[0] > CODE_ARENA_CAP)  return 1u << TBL_CODE;
        if (h_cr[1] > RELOC_ARENA_CAP) return 1u << TBL_RELOCS;
    }

    if (total_funcs > 0u) {
        uint32_t first = UINT32_MAX;
        uint32_t* d_first = d_bumps + 40;
        HIP_CHECK(hipMemcpy(d_first, &first, sizeof(first), hipMemcpyHostToDevice));
        k_find_failed_func<<<(total_funcs + 255u) / 256u, 256>>>(d_jobs, total_funcs, d_first);
        HIP_CHECK(hipMemcpy(&first, d_first, sizeof(first), hipMemcpyDeviceToHost));
        if (first != UINT32_MAX) {
            FailedFunc ff{}, *d_ff = nullptr;
            HIP_CHECK(gpu_malloc(&d_ff, sizeof(ff)));
            k_describe_func<<<1, 1>>>(d_jobs, d_envs, ts.d_src, ts.d_off, first, d_ff);
            HIP_CHECK(hipMemcpy(&ff, d_ff, sizeof(ff), hipMemcpyDeviceToHost));
            gpu_free(d_ff);
            if ((ff.error_code == ERR_TABLES || ff.error_code == -98) && scale.mul[TBL_FUNC] < TableScale::max_of(TBL_FUNC)) return 1u << TBL_FUNC;
            if (ff.error_code == ERR_NESTING && scale.mul[TBL_STACK] < TableScale::MAX_STACK) return 1u << TBL_STACK;
            out.error = std::string("could not compile function '") + ff.name + "' (" + std::to_string(ff.tokens) + " tokens): " +
                        error_text(ff.error_code);
            out.error_tu = ff.tu_id;
            out.error_off = ff.src_off;
            return 0u;
        }
    }

    // Fast 8-byte GPU check for files with asm: skips 945KB h_envs_post D2H on non-kernel builds!
    auto tm_t0 = std::chrono::high_resolution_clock::now();
    HIP_CHECK(hipMemsetAsync(d_bumps + 20, 0, sizeof(uint32_t) * 2));
    k_check_real_asm<<<(num_tus + 63u) / 64u, 64>>>(d_envs, num_tus, d_bumps + 20);
    uint32_t h_asm_cnts[2] = {0, 0};
    HIP_CHECK(hipMemcpy(h_asm_cnts, d_bumps + 20, sizeof(uint32_t) * 2, hipMemcpyDeviceToHost));

    std::vector<TuEnv> h_envs_post;
    std::vector<uint32_t> mini_tus;
    if (h_asm_cnts[0] > 0u) {
        h_envs_post.resize(num_tus);
        HIP_CHECK(hipMemcpy(h_envs_post.data(), d_envs, sizeof(TuEnv) * num_tus, hipMemcpyDeviceToHost));
        for (uint32_t t = 0; t < num_tus; t++) {
            if (h_envs_post[t].has_real_asm == 1u) mini_tus.push_back(t);
        }
    }

    // Compact Mini-GAS inputs ON GPU (one block of 256 threads per file)
    host_asm::MiniGasWavePack mini_pack;
    if (!mini_tus.empty()) {
        MiniTuCounts* d_mc = P.mini_cnts.ensure<MiniTuCounts>(num_tus);
        k_mini_gas_count<<<num_tus, 256>>>(
            ts.d_src, d_tus, d_envs, d_jobs, d_ir_arena, d_meta, num_tus, d_mc);
        std::vector<MiniTuCounts> h_mc(num_tus), h_mo(num_tus);
        HIP_CHECK(hipMemcpy(h_mc.data(), d_mc, sizeof(MiniTuCounts) * num_tus, hipMemcpyDeviceToHost));

        MiniTuCounts tot{0, 0, 0, 0, 0, 0};
        for (uint32_t t = 0; t < num_tus; t++) {
            h_mo[t] = tot;
            if (h_envs_post[t].has_real_asm == 1u && (h_mc[t].n_funcs > 0 || h_mc[t].n_top_asm_bytes > 0)) {
                mini_pack.tus.push_back(host_asm::MiniTuSlice{
                    t, h_envs_post[t].compile_flags,
                    tot.n_funcs, h_mc[t].n_funcs,
                    tot.n_aliases, h_mc[t].n_aliases,
                    tot.n_asm_bytes, h_mc[t].n_top_asm_bytes
                });
            }
            tot.n_funcs         += h_mc[t].n_funcs;
            tot.n_aliases       += h_mc[t].n_aliases;
            tot.n_ops           += h_mc[t].n_ops;
            tot.n_str_bytes     += h_mc[t].n_str_bytes;
            tot.n_asm_bytes     += h_mc[t].n_asm_bytes;
            tot.n_top_asm_bytes += h_mc[t].n_top_asm_bytes;
        }
        if (tot.n_funcs > 0 || tot.n_top_asm_bytes > 0) {
            MiniTuCounts* d_mo = P.mini_offs.ensure<MiniTuCounts>(num_tus);
            HIP_CHECK(hipMemcpyAsync(d_mo, h_mo.data(), sizeof(MiniTuCounts) * num_tus, hipMemcpyHostToDevice));
            auto* d_mf = P.mini_funcs.ensure<host_asm::MiniFuncDesc>(tot.n_funcs ? tot.n_funcs : 1u);
            auto* d_ma = P.mini_aliases.ensure<host_asm::MiniAliasDesc>(tot.n_aliases ? tot.n_aliases : 1u);
            auto* d_mp = P.mini_ops.ensure<IrOp>(tot.n_ops ? tot.n_ops : 1u);
            auto* d_ms = P.mini_strs.ensure<char>(tot.n_str_bytes ? tot.n_str_bytes : 1u);
            auto* d_mm = P.mini_asms.ensure<char>(tot.n_asm_bytes ? tot.n_asm_bytes : 1u);

            k_mini_gas_pack<<<num_tus, 256>>>(
                ts.d_src, d_tus, d_envs, d_jobs, d_ir_arena, d_meta, num_tus,
                d_mo, d_mf, d_ma, d_mp, d_ms, d_mm);

            mini_pack.funcs.resize(tot.n_funcs);
            mini_pack.aliases.resize(tot.n_aliases);
            mini_pack.ops.resize(tot.n_ops);
            mini_pack.strs.resize(tot.n_str_bytes);
            mini_pack.asms.resize(tot.n_asm_bytes);
            if (tot.n_funcs)     HIP_CHECK(hipMemcpyAsync(mini_pack.funcs.data(), d_mf, sizeof(host_asm::MiniFuncDesc) * tot.n_funcs, hipMemcpyDeviceToHost));
            if (tot.n_aliases)   HIP_CHECK(hipMemcpyAsync(mini_pack.aliases.data(), d_ma, sizeof(host_asm::MiniAliasDesc) * tot.n_aliases, hipMemcpyDeviceToHost));
            if (tot.n_ops)       HIP_CHECK(hipMemcpyAsync(mini_pack.ops.data(), d_mp, sizeof(IrOp) * tot.n_ops, hipMemcpyDeviceToHost));
            if (tot.n_str_bytes) HIP_CHECK(hipMemcpyAsync(mini_pack.strs.data(), d_ms, tot.n_str_bytes, hipMemcpyDeviceToHost));
            if (tot.n_asm_bytes) HIP_CHECK(hipMemcpyAsync(mini_pack.asms.data(), d_mm, tot.n_asm_bytes, hipMemcpyDeviceToHost));
            HIP_CHECK(hipStreamSynchronize(0));
        }
    }
    if (tr && !mini_tus.empty()) {
        double mpack_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tm_t0).count();
        fprintf(stderr, "[TRACE] MiniPack done (%.2fms mini=%zu)\n", mpack_ms, mini_tus.size());
        fflush(stderr);
    }

    // ========================================================
    // Kernel D4: Parallel GPU ELF64 `.o` Construction
    // ========================================================
    ElfOutputDesc* d_elf_out  = P.elf_out.ensure<ElfOutputDesc>(num_tus);
    uint32_t*      d_elf_szs  = P.elf_szs.ensure<uint32_t>(num_tus + 1);
    uint32_t*      d_elf_offs = P.elf_offs.ensure<uint32_t>(num_tus + 1);
    HIP_CHECK(hipMemsetAsync(d_elf_szs, 0, sizeof(uint32_t) * (num_tus + 1)));

    hipEvent_t ee_0, ee_1, ee_2, ee_3, ee_4;
    if (tr) {
        hipEventCreate(&ee_0); hipEventCreate(&ee_1); hipEventCreate(&ee_2);
        hipEventCreate(&ee_3); hipEventCreate(&ee_4);
    }
    HIP_CHECK(hipEventRecord(P.ev0));
    if (tr) HIP_CHECK(hipEventRecord(ee_0));
    k_elf_layout_tus<<<num_tus, 256>>>(d_tus, num_tus, d_envs, d_jobs, total_funcs, ts.d_src, d_elf_out, d_elf_szs, true);
    if (tr) HIP_CHECK(hipEventRecord(ee_1));
    size_t tb_e = 0;
    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, tb_e, d_elf_szs, d_elf_offs, num_tus + 1));
    d_tmp = P.prim_tmp.ensure<uint8_t>(tb_e + 16);
    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(d_tmp, tb_e, d_elf_szs, d_elf_offs, num_tus + 1));
    uint32_t total_elf_bytes = 0;
    HIP_CHECK(hipMemcpy(&total_elf_bytes, d_elf_offs + num_tus, sizeof(uint32_t), hipMemcpyDeviceToHost));
    uint8_t* d_elf_buf = P.elf_buf.ensure<uint8_t>(total_elf_bytes + 64);
    if (total_elf_bytes > 0u) HIP_CHECK(hipMemsetAsync(d_elf_buf, 0, total_elf_bytes));
    if (tr) HIP_CHECK(hipEventRecord(ee_2));
    k_elf_emit_tus<<<num_tus, 256>>>(d_tus, num_tus, d_envs, d_jobs, d_code_arena, d_reloc_arena,
                                     ts.d_src, d_elf_out, d_elf_offs, d_elf_buf, d_sym_map, 0u, true);
    if (tr) HIP_CHECK(hipEventRecord(ee_3));
    if (total_funcs > 0u) {
        uint32_t fg = (total_funcs + 3u) / 4u;
        if (fg > 65535u) fg = 65535u;
        k_elf_emit_funcs<<<fg, 128>>>(d_envs, d_jobs, total_funcs, d_code_arena, d_reloc_arena,
                                      d_elf_out, d_elf_buf, d_sym_map);
    }
    if (tr) HIP_CHECK(hipEventRecord(ee_4));
    HIP_CHECK(hipEventRecord(P.ev1));
    HIP_CHECK(hipEventSynchronize(P.ev1));
    HIP_CHECK(hipEventElapsedTime(&fms, P.ev0, P.ev1));
    prof.gpu_elf_build_ms = fms;
    if (tr) {
        float e1=0, e2=0, e3=0, e4=0;
        hipEventElapsedTime(&e1, ee_0, ee_1);
        hipEventElapsedTime(&e2, ee_1, ee_2);
        hipEventElapsedTime(&e3, ee_2, ee_3);
        hipEventElapsedTime(&e4, ee_3, ee_4);
        fprintf(stderr, "[TRACE] ELF done (%.2fms [layout=%.2f scan+zero=%.2f emitMeta=%.2f emitFuncs=%.2f] elf_bytes=%.2fMB)\n",
                fms, e1, e2, e3, e4, total_elf_bytes / (1024.0 * 1024.0));
        fflush(stderr);
        hipEventDestroy(ee_0); hipEventDestroy(ee_1); hipEventDestroy(ee_2);
        hipEventDestroy(ee_3); hipEventDestroy(ee_4);
    }

    // Fast D2H (joins background hipHostMalloc if overlapped with GPU kernels)
    auto td0 = std::chrono::high_resolution_clock::now();
    if (out.ensure_pinned_ready) out.ensure_pinned_ready(out.pinned_buf, out.pinned_cap);
    std::vector<ElfOutputDesc> h_elf_out(num_tus);
    out.tu_off.resize(num_tus);
    out.tu_size.resize(num_tus);
    out.tu_text_size.resize(num_tus);
    out.total_bytes = total_elf_bytes;
    HIP_CHECK(hipMemcpy(h_elf_out.data(), d_elf_out, sizeof(ElfOutputDesc) * num_tus, hipMemcpyDeviceToHost));
    bool used_pinned = (out.pinned_buf && total_elf_bytes > 0 && total_elf_bytes <= out.pinned_cap);
    if (total_elf_bytes > 0) {
        if (used_pinned) {
            HIP_CHECK(hipMemcpy(out.pinned_buf, d_elf_buf, total_elf_bytes, hipMemcpyDeviceToHost));
        } else {
            out.elf_buf.resize(total_elf_bytes);
            HIP_CHECK(hipMemcpy(out.elf_buf.data(), d_elf_buf, total_elf_bytes, hipMemcpyDeviceToHost));
        }
    }
    auto td1 = std::chrono::high_resolution_clock::now();
    prof.d2h_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

    uint64_t code_sum = 0;
    for (uint32_t i = 0; i < num_tus; i++) {
        out.tu_off[i] = h_elf_out[i].out_off;
        out.tu_size[i] = h_elf_out[i].out_size;
        out.tu_text_size[i] = h_elf_out[i].text_size;
        code_sum += h_elf_out[i].text_size;
    }

    // Files with asm still need the functions that contain it: host threads assemble those and merge them
    // with the object from the GPU while the next wave runs.
    if (!mini_pack.tus.empty()) {
        struct WaveFinalizeState {
            uint32_t num_tus;
            const uint8_t* pinned_ptr = nullptr;
            std::vector<uint8_t> owned_elf_buf;
            std::vector<uint32_t> tu_off;
            std::vector<uint32_t> tu_size;
            std::vector<uint8_t> has_asm;
            host_asm::MiniGasWavePack mini_pack;
        };
        auto st = std::make_shared<WaveFinalizeState>();
        st->num_tus = num_tus;
        if (used_pinned) st->pinned_ptr = out.pinned_buf;
        else st->owned_elf_buf = std::move(out.elf_buf);
        st->tu_off  = out.tu_off;
        st->tu_size = out.tu_size;
        st->has_asm.assign(num_tus, 0);
        for (const auto& sl : mini_pack.tus) st->has_asm[sl.tu_id] = 1;
        st->mini_pack = std::move(mini_pack);

        out.async_finalize_and_write = [st](const OutputSink& sink, bool append_archive) -> bool {
            const uint8_t* base_elf = st->pinned_ptr ? st->pinned_ptr : st->owned_elf_buf.data();
            const bool to_archive = !sink.archive_path.empty();

            std::vector<std::vector<uint8_t>> arch_owned;
            std::vector<const uint8_t*> arch_ptrs;
            std::vector<size_t> arch_sizes;
            if (to_archive) {
                arch_owned.resize(st->num_tus);
                arch_ptrs.resize(st->num_tus, nullptr);
                arch_sizes.resize(st->num_tus, 0);
            }

            auto emit_tu_bytes = [&](uint32_t t, const uint8_t* data, size_t sz, std::vector<uint8_t>* owned_move = nullptr) -> bool {
                if (to_archive) {
                    if (owned_move) {
                        arch_owned[t] = std::move(*owned_move);
                        arch_ptrs[t] = arch_owned[t].data();
                        arch_sizes[t] = arch_owned[t].size();
                    } else {
                        arch_ptrs[t] = data;
                        arch_sizes[t] = sz;
                    }
                    return true;
                }
                int fd = (sink.dir_fd >= 0 && t < sink.rel_names.size())
                             ? ::openat(sink.dir_fd, sink.rel_names[t].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644)
                             : ::open(sink.paths[t].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
                if (fd < 0) return false;
                size_t done = 0;
                while (done < sz) {
                    ssize_t w = ::write(fd, data + done, sz - done);
                    if (w <= 0) { ::close(fd); return false; }
                    done += (size_t)w;
                }
                ::close(fd);
                return true;
            };

            // The files with the most asm first, so that no thread is left with a big one at the end
            const bool do_trace = (getenv("HIP_CC_TRACE") != nullptr);
            auto tg_t0 = std::chrono::high_resolution_clock::now();
            size_t n_mini = st->mini_pack.tus.size();
            std::vector<size_t> mini_order(n_mini);
            for (size_t i = 0; i < n_mini; i++) mini_order[i] = i;
            std::sort(mini_order.begin(), mini_order.end(), [&](size_t a, size_t b) {
                const auto& sa = st->mini_pack.tus[a];
                const auto& sb = st->mini_pack.tus[b];
                uint64_t wa = (sa.top_asm_len > 0 ? 1000000ULL + (uint64_t)sa.top_asm_len : 0ULL) + (uint64_t)sa.func_cnt * 16ULL;
                uint64_t wb = (sb.top_asm_len > 0 ? 1000000ULL + (uint64_t)sb.top_asm_len : 0ULL) + (uint64_t)sb.func_cnt * 16ULL;
                return wa > wb;
            });

            std::vector<uint32_t> pure_tus;
            pure_tus.reserve(st->num_tus);
            for (uint32_t t = 0; t < st->num_tus; t++) {
                if (!st->has_asm[t]) pure_tus.push_back(t);
            }
            size_t n_pure = pure_tus.size();
            size_t total_jobs = n_mini + n_pure;
            auto tg_t1 = std::chrono::high_resolution_clock::now();

            std::atomic<bool> ok{true};
            std::atomic<size_t> stat_fns{0};
            std::atomic<uint64_t> max_us{0};
            std::mutex msg_lock;
            if (total_jobs > 0) {
                std::atomic<size_t> next_idx{0};
                unsigned nthr = std::thread::hardware_concurrency();
                if (nthr < 4) nthr = 4;
                unsigned max_thr = to_archive ? 28u : 20u;
                if (nthr > max_thr) nthr = max_thr;
                if (nthr > total_jobs) nthr = (unsigned)total_jobs;
                std::vector<std::thread> workers;
                workers.reserve(nthr);
                for (unsigned th = 0; th < nthr; th++) {
                    workers.emplace_back([&]() {
                        std::vector<uint8_t> asm_obj, merged_obj;
                        while (true) {
                            size_t idx = next_idx.fetch_add(1);
                            if (idx >= total_jobs) break;
                            if (idx < n_mini) {
                                auto tj0 = do_trace ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};
                                const auto& sl = st->mini_pack.tus[mini_order[idx]];
                                if (do_trace) stat_fns.fetch_add(sl.func_cnt, std::memory_order_relaxed);
                                asm_obj.clear();
                                merged_obj.clear();
                                host_elf::AsmSymbols syms;
                                std::string error;
                                bool good = host_asm::assemble_tu(st->mini_pack, sl, asm_obj, syms, error);
                                if (good && !host_elf::merge_elf64_objs(base_elf + st->tu_off[sl.tu_id], st->tu_size[sl.tu_id], asm_obj.data(), asm_obj.size(), merged_obj, syms)) {
                                    good = false;
                                    error = "asm: " + (syms.error.empty() ? "its object can't be merged" : syms.error);
                                }
                                if (!good || !syms.warnings.empty()) {
                                    const std::string obj = sl.tu_id < sink.rel_names.size() ? sink.rel_names[sl.tu_id] : sl.tu_id < sink.paths.size() ? sink.paths[sl.tu_id] : std::string("?");
                                    std::lock_guard<std::mutex> g(msg_lock);
                                    for (const auto& w : syms.warnings) fprintf(stderr, "hip-cc: warning: %s: %s\n", obj.c_str(), w.c_str());
                                    if (!good) fprintf(stderr, "hip-cc: error: %s: %s\n", obj.c_str(), error.c_str());
                                }
                                if (!good) { ok = false; continue; }
                                if (!emit_tu_bytes(sl.tu_id, merged_obj.data(), merged_obj.size(), &merged_obj)) ok = false;
                                if (do_trace) {
                                    uint64_t us = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                                                      std::chrono::high_resolution_clock::now() - tj0).count();
                                    uint64_t prev = max_us.load(std::memory_order_relaxed);
                                    while (us > prev && !max_us.compare_exchange_weak(prev, us, std::memory_order_relaxed)) {}
                                }
                            } else {
                                uint32_t t = pure_tus[idx - n_mini];
                                if (!emit_tu_bytes(t, base_elf + st->tu_off[t], st->tu_size[t])) ok = false;
                            }
                        }
                    });
                }
                for (auto& w : workers) w.join();
            }
            if (!ok.load()) return false;
            auto tg_t2 = std::chrono::high_resolution_clock::now();
            bool ret = true;
            if (to_archive) {
                ret = write_gnu_ar_archive(sink.archive_path, sink.rel_names, arch_ptrs, arch_sizes, append_archive);
            }
            if (do_trace) {
                auto tg_t3 = std::chrono::high_resolution_clock::now();
                double cls_ms = std::chrono::duration<double, std::milli>(tg_t1 - tg_t0).count();
                double wrk_ms = std::chrono::duration<double, std::milli>(tg_t2 - tg_t1).count();
                double ar_ms  = std::chrono::duration<double, std::milli>(tg_t3 - tg_t2).count();
                fprintf(stderr, "[TRACE-ASM] wave tus=%u without=%zu with=%zu funcs=%zu\n", st->num_tus, n_pure, n_mini, stat_fns.load());
                fprintf(stderr, "[TRACE-ASM-TIME] sort=%.2fms workers=%.2fms (longest file %.2fms) ar=%.2fms\n", cls_ms, wrk_ms, max_us.load() / 1000.0, ar_ms);
                fflush(stderr);
            }
            return ret;
        };
    }
    prof.total_code_bytes = code_sum;
    std::lock_guard<std::mutex> lk(sizes_lock);
    sizes.keep(kind, num_tus, scale);
    return 0u;
    };
    return 0u;
}

// A thread, and so a queue of the GPU, for one kind of work of all batches. A queue keeps the memory for the stacks of the most workers
// it ever had: 1 GB for the ones that read structs, half of that for functions.
class GpuThread {
    std::mutex m, one_at_a_time;
    std::condition_variable cv;
    const std::function<void()>* job = nullptr;
public:
    GpuThread() {
        std::thread([this] {
            std::unique_lock<std::mutex> lk(m);
            while (true) {
                cv.wait(lk, [&] { return job != nullptr; });
                lk.unlock();
                (*job)();
                lk.lock();
                job = nullptr;
                cv.notify_all();
            }
        }).detach();
    }
    void run(const std::function<void()>& f) { // returns when it is done
        std::lock_guard<std::mutex> turn(one_at_a_time);
        std::unique_lock<std::mutex> lk(m);
        job = &f;
        cv.notify_all();
        cv.wait(lk, [&] { return job == nullptr; });
    }
};
// Never deleted: they may still wait when the process ends
static GpuThread& declarations_thread() { static GpuThread* t = new GpuThread; return *t; }
static GpuThread& functions_thread()    { static GpuThread* t = new GpuThread; return *t; }

struct BackendRun {
    TokenStreamSoA ts;
    TuDesc* d_tus; uint32_t num_tus;
    CompileProfile& prof;
    CompiledObjResult& out;
    std::vector<uint32_t> compile_flags;
    int slot;
    TableScale scale;
    std::function<uint32_t()> functions; // none after an error
    bool can_use_sets = true, with_sets = false; // sets of declarations; the last try did

    // false: no table can grow any more
    bool grow(uint32_t full) {
        if (const char* t = scale.grow(full)) {
            out.error = std::string("too many ") + t;
            return false;
        }
        scale.trace("batch", full);
        return true;
    }
    void declarations(bool first) { declarations_thread().run([&] { declare(first); }); }
    void declare(bool first) {
        uint32_t full;
        do {
            functions = nullptr;
            full = run_backend_once(functions, g_backend_pools[slot], ts, d_tus, num_tus, prof, out, compile_flags, scale, first, with_sets = can_use_sets);
            if (!full) return;
            first = false;
        } while (grow(full));
        functions = nullptr;
    }
};

std::shared_ptr<BackendRun> gpu_start_backend(const TokenStreamSoA& ts, TuDesc* d_tus, uint32_t num_tus, CompileProfile& prof, CompiledObjResult& out,
                                              const std::vector<uint32_t>& compile_flags, int slot) {
    std::shared_ptr<BackendRun> run(new BackendRun{ts, d_tus, num_tus, prof, out, compile_flags, slot, {}, nullptr, true, false});
    run->declarations(true);
    return run;
}

void gpu_finish_backend(BackendRun& run, bool own_thread) {
    const std::function<void()> work = [&] {
        while (run.functions) {
            const uint32_t full = run.functions();
            if (!full && !run.out.error.empty() && run.with_sets) { // it should be the same without sets. To be sure that the mistake is in the program
                if (getenv("HIP_CC_TRACE")) fprintf(stderr, "[TRACE] compiled again without sets: %s\n", run.out.error.c_str());
                run.out.error.clear();
                run.can_use_sets = false;
                run.declarations(false);
                continue;
            }
            if (!full || !run.grow(full)) break;
            run.declarations(false); // which the functions have added to
        }
        run.functions = nullptr;
    };
    if (own_thread) functions_thread().run(work); else work();
}
