// Starts the optimizer for -O1 (gpu_ir_flat.hpp). In a file of its own because it builds in seconds, and the backend in minutes.
#include "backend_optimize.hpp"
#include "gpu_ir_flat.hpp"
#include "compiler_api.hpp"
#include <vector>
#include <algorithm>

namespace {
struct Room {
    void* ptr = nullptr; size_t cap = 0;
    template <class T> T* get(size_t n) {
        const size_t bytes = std::max<size_t>(n * sizeof(T), 16);
        if (bytes > cap) { if (ptr) HIP_CHECK(gpu_free(ptr)); cap = bytes + bytes / 8; HIP_CHECK(gpu_malloc(&ptr, cap)); }
        return (T*)ptr;
    }
    void release() { if (ptr) gpu_free(ptr); ptr = nullptr; cap = 0; }
} lens, state;
}

void ir_optimize_flat_release() { lens.release(); state.release(); }

bool ir_optimize_flat(const FlatOptimize& o) {
    const uint32_t F = o.total_funcs;
    if (!F) return true;
    uint32_t* d_len = lens.get<uint32_t>(F);
    k_ir_flat_sizes<<<(F + 255u) / 256u, 256>>>(o.d_order, F, o.d_jobs, o.d_meta, d_len);
    std::vector<uint32_t> len(F), key(F), order(F), edges((size_t)o.num_edges * 2u);
    HIP_CHECK(hipMemcpy(len.data(), d_len, F * 4u, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(key.data(), o.d_keys, F * 4u, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(order.data(), o.d_order, F * 4u, hipMemcpyDeviceToHost));
    if (o.num_edges) HIP_CHECK(hipMemcpy(edges.data(), o.d_edges, edges.size() * 4u, hipMemcpyDeviceToHost));

    // A function waits for those that it copies, so what has the longest work behind it comes first. `behind` of a function: its own work, and the
    // most that is behind one that waits for it. That also puts each one in front of those that wait for it.
    const uint32_t START = 500u; // the work of a small bundle, in ops
    std::vector<uint32_t> at(F); // where a function is in the order
    for (uint32_t f = 0; f < F; f++) at[order[f]] = f;
    // For each unit (a function, or a bundle), given by `unit` of the place in the order: units come by level, and wait only for lower ones
    auto behind_of = [&](const std::vector<uint32_t>& unit, uint32_t units, std::vector<uint32_t> work) {
        std::vector<uint32_t> first(units + 1u, 0u), waits;
        auto pairs = [&](auto&& what) { for (size_t e = 0; e < edges.size(); e += 2) { const uint32_t a = at[edges[e]], b = at[edges[e + 1u]]; if (key[b] >> 24 < key[a] >> 24 && len[a] && len[b]) what(unit[b], unit[a]); } };
        pairs([&](uint32_t b, uint32_t) { first[b + 1u]++; });
        for (uint32_t u = 0; u < units; u++) first[u + 1u] += first[u];
        waits.resize(first[units]);
        std::vector<uint32_t> next(first.begin(), first.end() - 1);
        pairs([&](uint32_t b, uint32_t a) { waits[next[b]++] = a; });
        for (uint32_t u = units; u-- > 0u;) { uint32_t most = 0u; for (uint32_t w = first[u]; w < first[u + 1u]; w++) most = std::max(most, work[waits[w]]); work[u] += most; }
        return work;
    };
    std::vector<uint32_t> unit(F), work(F), sorted(F);
    for (uint32_t f = 0; f < F; f++) { unit[f] = sorted[f] = f; work[f] = START + len[f]; }
    const std::vector<uint32_t> behind = behind_of(unit, F, work);
    std::sort(sorted.begin(), sorted.end(), [&](uint32_t a, uint32_t b) { return key[a] >> 24 != key[b] >> 24 ? key[a] < key[b] : !len[a] != !len[b] ? len[a] != 0u : behind[a] != behind[b] ? behind[a] > behind[b] : a < b; });
    // Bundles: functions of the same level, which come one after the other in the order
    std::vector<FxBundle> bundles;
    uint32_t longest = 0;
    for (uint32_t k = 0; k < F; k++) {
        const uint32_t f = sorted[k];
        if (!len[f]) continue; // shares its code
        longest = std::max(longest, len[f]);
        const bool more = !bundles.empty() && bundles.back().first + bundles.back().num == k && key[f] >> 24 == key[sorted[k - 1u]] >> 24 &&
                          bundles.back().num < FX_BUNDLE_FUNCS && bundles.back().ops + len[f] <= FX_BUNDLE_OPS;
        if (!more) bundles.push_back({k, 0u, 0u});
        bundles.back().num++; bundles.back().ops += len[f];
        unit[f] = (uint32_t)bundles.size() - 1u;
    }
    if (bundles.empty()) return true;
    work.assign(bundles.size(), 0u);
    for (size_t b = 0; b < bundles.size(); b++) work[b] = START + bundles[b].ops;
    const std::vector<uint32_t> last = behind_of(unit, (uint32_t)bundles.size(), work);
    std::vector<uint32_t> by(bundles.size());
    for (uint32_t b = 0; b < by.size(); b++) by[b] = b;
    std::stable_sort(by.begin(), by.end(), [&](uint32_t a, uint32_t b) { return last[a] > last[b]; });
    { std::vector<FxBundle> in(bundles.size()); for (size_t b = 0; b < by.size(); b++) in[b] = bundles[by[b]]; bundles.swap(in); }
    { std::vector<uint32_t> jobs(F); for (uint32_t k = 0; k < F; k++) jobs[k] = order[sorted[k]]; HIP_CHECK(hipMemcpy(o.d_order, jobs.data(), F * 4u, hipMemcpyHostToDevice)); }
    // A block waits for the bundles that hold the functions it copies, and sets done only when a block runs them. Blocks beyond what fits at once wait
    // for a running one to end, so a grid larger than the GPU holds can wait on itself until FX_PATIENCE. On a small GPU o.groups is larger than that.
    static const uint32_t resident = [] {
        int occ = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_ir_flat, FX_LANES, 0) != hipSuccess || occ <= 0) return 0u;
        return (uint32_t)occ * (uint32_t)gpu_dev_info().sm_count;
    }();
    uint32_t gmax = o.groups;
    if (resident && gmax > resident) gmax = resident;
    const uint32_t groups = std::min<uint32_t>((uint32_t)bundles.size(), gmax);
    // Behind a room for each group is a heap for the bundles that need more. It has to hold the largest one.
    const size_t rooms = (size_t)groups * FX_ROOM, heap = std::max<size_t>(FX_HEAP, fx_first_bytes(longest) + fx_bytes(std::max(longest, INLINE_MAX_CALLER), FX_BUNDLE_FUNCS) + 8192u);
    uint8_t* d_scratch = o.scratch(rooms + heap);
    struct State { FxHeap heap; uint32_t next; } h{};
    h.heap.cap = (uint32_t)(heap >> 12);
    uint8_t* d_state = state.get<uint8_t>(sizeof(State) + 16u + bundles.size() * sizeof(FxBundle));
    FxBundle* d_bundles = (FxBundle*)(d_state + ((sizeof(State) + 15u) & ~15u));
    HIP_CHECK(hipMemcpy(d_state, &h, sizeof(h), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_bundles, bundles.data(), bundles.size() * sizeof(FxBundle), hipMemcpyHostToDevice));
    const FxCopyArgs c{o.d_src, o.d_jobs, o.d_envs, o.d_ir_arena, o.d_meta, o.d_icf_canon, o.d_info, F, o.copy_calls};
    const FxArgs args{c, o.d_order, d_bundles, (uint32_t)bundles.size(), &((State*)d_state)->next, o.d_ir_arena, o.d_ir_bump, o.ir_arena_cap, o.d_meta, o.d_info, o.d_icf_ok, d_scratch, &((State*)d_state)->heap, d_scratch + rooms, o.trace};
    k_ir_flat<<<groups, FX_LANES>>>(args);
    HIP_CHECK(hipMemcpy(&h, d_state, sizeof(h), hipMemcpyDeviceToHost));
    if (h.heap.gave_up) { fprintf(stderr, "hip-cc: the optimizer did not end in time\n"); exit(1); } // as HIP_CHECK
    uint32_t used = 0;
    HIP_CHECK(hipMemcpy(&used, o.d_ir_bump, 4, hipMemcpyDeviceToHost));
    if (o.trace) {
        const FxHeap& s = h.heap;
        fprintf(stderr, "  [TRACE-FLAT] %zu bundles, %u groups, %u turns, %u epochs, largest %u ops, slowest %u Kclk; functions: %u without memory, %u too far; %u tables full\n",
                bundles.size(), groups, s.turns, s.epochs, s.largest, s.slowest, s.left_out, s.too_far, s.full);
        fprintf(stderr, "  [OWN] %u Kclk, %u ops:", s.own, s.own_ops);
        for (uint32_t k = 0; k < 64u; k++) if (s.own_clocks[k] > s.own / 40u) fprintf(stderr, " %s %u in %u", FX_STEP_NAMES[k], s.own_clocks[k], s.own_times[k]);
        fprintf(stderr, "\n");
        for (uint32_t k = 0; k < 64u; k++) if (s.times[k]) fprintf(stderr, "  [LAP] %s %.3f Mclk %u times\n", FX_STEP_NAMES[k], (double)s.clocks[k] / 1e3, s.times[k]);
    }
    return used <= o.ir_arena_cap;
}
